// machmallow — gate of the multi-level checkpoint (amr/TreeState.hpp,
// io/Checkpoint.hpp): a run stopped, saved to a file and taken up again by
// freshly constructed objects must give the run made in one go, BIT FOR BIT.
//
// For each case: 2 n base steps in one go, against n steps, a checkpoint
// file, new AMR and body objects restored from it (no init), n more steps.
// The gate counts the numbers that differ between the two final snapshots —
// state of every grid with its ghosts, patches of every level, regrid
// counters, geometry of the moving cut cells and its time — and between the
// two final states of the bodies. It must be ZERO, with a hierarchy that has
// fine patches and that has changed after the restart (so the regrid cadence
// and the look-ahead of the tagging are part of what is checked).
//
// Cases, 3 levels (CPU: AmrML for all of them; with MM_CHECKPOINT_GPU:
// AmrGpuMLCut for the cut-cell ones, AmrGpuML for the others):
//   - a free body (x, y and rotation) blowing off its centre of mass;
//   - a bar spinning at a prescribed rate while it blows (not subcycled);
//   - a body at rest that blows (static cut cells);
//   - a blast, MUSCL and WENO5;
//   - a blast on a bubble of another gas, MUSCL and WENO5 (two gases: the
//     scalars phi and Gamma are part of the checkpoint);
//   - a blast that burns (single-step reaction);
//   - a blast next to a solid given by a mask (staircase).
// The cases without a body take their time step from the state.
//
// Usage: ./checkpoint_tree   |   ./checkpoint_tree_gpu
#ifdef MM_CHECKPOINT_GPU
#include "amr/AmrGpuML.hpp"
#include "amr/AmrGpuMLCut.hpp"
#include "backend/metal/MetalContext.hpp"
#endif
#include "amr/AmrML.hpp"
#include "amr/BodyForce.hpp"
#include "cases/BodyDynamics.hpp"
#include "core/Boundary.hpp"
#include "geometry/CutCell.hpp"
#include "io/Checkpoint.hpp"
#include "physics/Euler.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace mm;
using cutcell::InjEdge;
using cutcell::Polygon;

namespace {

// HALF is not a multiple of regridEvery: the restart falls between two regrids
// (the counters and the saved geometry, older than its last rebuild, matter)
const int N = 32, BC = 4, LEVELS = 3, HALF = 22;
const double VN = 3.5;

enum class Kind { Free, Spin, Rest, Blast, BlastWeno, TwoGas, TwoGasWeno,
                  React, Solid };

InjEdge edgeOf(const Polygon& P, std::size_t k) {
    double area = 0;
    for (std::size_t i = 0; i < P.size(); ++i) {
        const auto& a = P[i];
        const auto& b = P[(i + 1) % P.size()];
        area += a[0] * b[1] - b[0] * a[1];
    }
    const auto& a = P[k];
    const auto& b = P[(k + 1) % P.size()];
    const double ex = b[0] - a[0], ey = b[1] - a[1], l = std::hypot(ex, ey);
    const double s = area > 0 ? 1.0 : -1.0;
    double size = 0;
    for (const auto& u : P)
        for (const auto& v : P)
            size = std::max({size, std::fabs(u[0] - v[0]), std::fabs(u[1] - v[1])});
    InjEdge e{a[0], a[1], b[0], b[1], s * ey / l, -s * ex / l, size};
    e.body = 0;
    e.vert = int(k);
    return e;
}

template <class G>
void reflect(G& g, unsigned s) {
    if (s & SideLeft) fillReflectiveLeft(g);
    if (s & SideRight) fillReflectiveRight(g);
    if (s & SideBottom) fillReflectiveBottom(g);
    if (s & SideTop) fillReflectiveTop(g);
}

Polygon turned(const Polygon& P, double angle, double cx, double cy) {
    Polygon Q;
    const double c = std::cos(angle), s = std::sin(angle);
    for (const auto& v : P)
        Q.push_back({cx + c * (v[0] - cx) - s * (v[1] - cy),
                     cy + s * (v[0] - cx) + c * (v[1] - cy)});
    return Q;
}
// quintic start (CaseDef::travel)
double travel(double t, double T) {
    if (t >= T) return t - 0.5 * T;
    const double a = t / T, a4 = a * a * a * a;
    return T * (2.5 * a4 - 3 * a4 * a + a4 * a * a);
}

Polygon outline(Kind k) {
    if (k == Kind::Spin)
        return turned({{0.35, 0.45}, {0.65, 0.45}, {0.65, 0.55}, {0.35, 0.55}},
                      0.3, 0.5, 0.5);
    return turned({{0.4, 0.4}, {0.6, 0.4}, {0.6, 0.6}, {0.4, 0.6}},
                  0.4636476090008061, 0.5, 0.5);
}
bool hasBody(Kind k) {
    return k == Kind::Free || k == Kind::Spin || k == Kind::Rest;
}
bool twoGas(Kind k) {
    return k == Kind::TwoGas || k == Kind::TwoGasWeno || k == Kind::React;
}
bool moves(Kind k) { return k == Kind::Free || k == Kind::Spin; }

AmrConfig config(Kind k) {
    AmrConfig cfg;
    cfg.blockC = BC;
    cfg.maxLevels = LEVELS;
    cfg.reflux = true;
    cfg.subcycle = k != Kind::Spin;
    cfg.regridEvery = 4;
    cfg.tagThreshold = Real(0.05);
    if (hasBody(k)) {
        cfg.cutCell = true;
        cfg.cutCellO2 = true;
    }
    cfg.weno = k == Kind::BlastWeno || k == Kind::TwoGasWeno;
    if (k == Kind::TwoGas || k == Kind::TwoGasWeno) {
        cfg.species = true;
        cfg.gamma2 = Real(1.67);
    }
    if (k == Kind::React) {
        cfg.react = true;
        cfg.reaction = Reaction{Real(40), Real(12), Real(6), Real(1.5)};
    }
    return cfg;
}

BodyDynamics bodies(Kind k) {
    BodyDynamics d;
    if (!moves(k)) return d;
    BodyDynamics::Body b;
    b.rest = outline(k);
    b.px = 0.53;
    b.py = 0.51;
    if (k == Kind::Free) {
        b.free = true;
        b.mass = 0.5;
        b.spinFree = true;
        b.inertia = 0.004;
        b.om = 1.0;
    } else {
        b.spinLaw = [](double t) { return 4.0 * travel(t, 0.05); };
    }
    d.bodies.push_back(b);
    return d;
}

// One run: the AMR object and its bodies, wired (and initialised, or not:
// a restart restores it instead).
template <class AMR>
struct Run {
    Kind kind;
    BodyDynamics dyn;
    std::unique_ptr<AMR> amr;
    InjEdge edge{};
    Prim inj{};
    double t = 0;

    template <class... Ctx>
    Run(Kind k, bool init, Ctx&... ctx) : kind(k), dyn(bodies(k)) {
        amr = std::make_unique<AMR>(ctx..., N, N, 0, 0, 1, 1, config(k));
        const unsigned all = SideLeft | SideRight | SideBottom | SideTop;
        amr->fillPhysicalGhosts = [all](auto& g, double) { reflect(g, all); };
        amr->fillPatchPhysical = [](auto& g, double, unsigned s) {
            reflect(g, s);
        };
        // (each class has its own options: `requires` keeps the others out)
        if constexpr (requires { amr->injectEdges; amr->bodiesAt; }) {
          if (hasBody(k)) {
            const Polygon P = outline(k);
            edge = edgeOf(P, 0);
            inj = Prim{Real(1.2), Real(VN * edge.nx), Real(VN * edge.ny),
                       Real(1.5)};
            amr->injectEdges = {edge};
            amr->injectState = inj;
            if (moves(k))
                amr->bodiesAt = [this](double tt) { return dyn.at(tt); };
            else
                amr->momentFn = [P](double x0, double x1, double y0,
                                    double y1) {
                    return cutcell::polygonMoments(P, x0, x1, y0, y1);
                };
          }
        }
        if constexpr (requires { amr->ghostsCopyOrData; })
            amr->ghostsCopyOrData = true; // reflective walls only
        if constexpr (requires { amr->solidAt; }) {
            if (k == Kind::Solid)
                amr->solidAt = [](Real x, Real y) {
                    return std::uint8_t(
                        std::hypot(x - Real(0.7), y - Real(0.4)) < Real(0.1));
                };
        }
        if (!init) return;
        const auto blast = [](Real x, Real y) {
            const Real r = std::hypot(x - Real(0.45), y - Real(0.55));
            return toCons({1, 0, 0, r < Real(0.12) ? Real(8) : Real(1)});
        };
        if (hasBody(k))
            amr->init([](Real, Real) { return toCons({1, 0, 0, 1}); });
        else if (twoGas(k)) { // a bubble of the other gas / unburnt everywhere
            const auto icY = [k](Real x, Real y) {
                return k != Kind::React &&
                               std::hypot(x - Real(0.62), y - Real(0.45)) <
                                   Real(0.1)
                           ? Real(1) : Real(0);
            };
            if constexpr (requires { amr->init(blast, icY); })
                amr->init(blast, icY);
        } else
            amr->init(blast);
    }
    Run(const Run&) = delete;

    void steps(int n) {
        for (int s = 0; s < n; ++s) {
            Real dt = Real(0.4) * amr->coarseRef().dx / Real(VN + 2.5 + 1.0);
            if (kind == Kind::Spin) dt /= Real(1 << (LEVELS - 1));
            if (!hasBody(kind)) dt = amr->maxStableDtAll(Real(0.3));
            amr->step(dt, t);
            t += double(dt);
            if constexpr (requires { amr->baseGeo(); }) {
                if (kind == Kind::Free)
                    dyn.advance(t, dyn.loads(*amr, t, {edge}, inj));
            }
        }
    }
};

template <class T>
std::size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    std::size_t n = 0;
    for (std::size_t k = 0; k < a.size(); ++k)
        n += std::memcmp(&a[k], &b[k], sizeof(T)) != 0;
    return n;
}
bool sameBlocks(const TreeState& a, const TreeState& b) {
    if (a.levels.size() != b.levels.size()) return false;
    for (std::size_t l = 0; l < a.levels.size(); ++l) {
        if (a.levels[l].size() != b.levels[l].size()) return false;
        for (std::size_t k = 0; k < a.levels[l].size(); ++k)
            if (a.levels[l][k].bi != b.levels[l][k].bi ||
                a.levels[l][k].bj != b.levels[l][k].bj)
                return false;
    }
    return true;
}

template <class AMR, class... Ctx>
bool roundTrip(const char* name, Kind kind, Ctx&... ctx) {
    Run<AMR> whole(kind, true, ctx...);
    whole.steps(2 * HALF);
    const TreeState A = whole.amr->snapshot();

    const std::string path = "out/checkpoint_tree.ck";
    TreeState mid;
    {
        Run<AMR> first(kind, true, ctx...);
        first.steps(HALF);
        RunCheckpoint ck;
        ck.t = first.t;
        ck.steps = HALF;
        ck.bodies = first.dyn.state();
        ck.tree = first.amr->snapshot();
        mid = ck.tree;
        writeRunCheckpoint(path, ck);
    } // the first half is gone: only the file is left
    Run<AMR> second(kind, false, ctx...);
    const RunCheckpoint ck = readRunCheckpoint(path);
    second.dyn.setState(ck.bodies);
    second.amr->restore(ck.tree);
    second.t = ck.t;
    const std::size_t dRead = differ(second.amr->snapshot().base, mid.base);
    second.steps(HALF);
    const TreeState B = second.amr->snapshot();
    std::filesystem::remove(path);

    std::size_t d = differ(A.base, B.base) + differ(A.baseGeo, B.baseGeo) +
                    differ(A.baseS, B.baseS) +
                    differ(A.stepCounts, B.stepCounts) + dRead +
                    (A.tGeo != B.tGeo) + (A.horizon != B.horizon);
    const bool same = sameBlocks(A, B);
    std::size_t values = A.base.size() * 4, fine = 0;
    if (same)
        for (std::size_t l = 0; l < A.levels.size(); ++l)
            for (std::size_t k = 0; k < A.levels[l].size(); ++k) {
                d += differ(A.levels[l][k].q, B.levels[l][k].q) +
                     differ(A.levels[l][k].s, B.levels[l][k].s) +
                     differ(A.levels[l][k].geo, B.levels[l][k].geo);
                values += A.levels[l][k].q.size() * 4 +
                          A.levels[l][k].s.size();
            }
    fine = A.levels.empty() ? 0 : A.levels.back().size();
    const std::size_t dBody = differ(whole.dyn.state(), second.dyn.state());
    const bool regridded = !sameBlocks(mid, B);
    const bool geoSaved = (!moves(kind) || !mid.baseGeo.empty()) &&
                          (!twoGas(kind) || !mid.baseS.empty());
    std::printf("  %-44s %d + %d steps against %d: %zu values differ out of "
                "%zu (state, scalars, ghosts, geometry, counters), %zu in the body "
                "state | same hierarchy: %s, %zu finest patches, changed "
                "after the restart: %s\n",
                name, HALF, HALF, 2 * HALF, d, values, dBody,
                same ? "yes" : "NO", fine, regridded ? "yes" : "NO");
    return d == 0 && dBody == 0 && same && fine > 0 && regridded && geoSaved &&
           whole.t == second.t;
}

} // namespace

int main() {
    std::filesystem::create_directories("out");
    bool ok = true;
#ifdef MM_CHECKPOINT_GPU
    MetalContext ctx;
    std::printf("multi-level checkpoint, hybrid path (AmrGpuMLCut with a "
                "body, AmrGpuML without): restart against the run in one "
                "go\n");
    ok = roundTrip<AmrGpuMLCut>("free body that blows, 3 subcycled levels",
                                Kind::Free, ctx) && ok;
    ok = roundTrip<AmrGpuMLCut>("bar spinning at a prescribed rate, 3 levels",
                                Kind::Spin, ctx) && ok;
    ok = roundTrip<AmrGpuMLCut>("body at rest that blows, 3 subcycled levels",
                                Kind::Rest, ctx) && ok;
    using Plain = AmrGpuML;
#define MM_CTX , ctx
#else
    using Plain = AmrML;
#define MM_CTX
    std::printf("multi-level checkpoint, CPU path (AmrML): restart against "
                "the run in one go\n");
    ok = roundTrip<AmrML>("free body that blows, 3 subcycled levels",
                          Kind::Free) && ok;
    ok = roundTrip<AmrML>("bar spinning at a prescribed rate, 3 levels",
                          Kind::Spin) && ok;
    ok = roundTrip<AmrML>("body at rest that blows, 3 subcycled levels",
                          Kind::Rest) && ok;
#endif
    ok = roundTrip<Plain>("blast", Kind::Blast MM_CTX) && ok;
    ok = roundTrip<Plain>("blast, WENO5", Kind::BlastWeno MM_CTX) && ok;
    ok = roundTrip<Plain>("blast on a bubble, two gases",
                          Kind::TwoGas MM_CTX) && ok;
    ok = roundTrip<Plain>("blast on a bubble, two gases, WENO5",
                          Kind::TwoGasWeno MM_CTX) && ok;
    ok = roundTrip<Plain>("blast that burns (reaction)",
                          Kind::React MM_CTX) && ok;
    ok = roundTrip<Plain>("blast next to a solid mask",
                          Kind::Solid MM_CTX) && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
