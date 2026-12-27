// machmallow — GPU gate of the ROTATING bodies (cf. body_rotation for the
// CPU gates): AmrML against AmrGpuMLCut, 3 subcycled levels. The kernels are
// those of the translating bodies (the rotation is in the geometry of the
// step and in the wall velocity of each cell, both built on the CPU); the
// gate locks the two classes on it.
//
// Gates, for a bar spinning at a prescribed rate while it blows, and for a
// free body (x, y and rotation) blowing off its centre of mass:
//   1. lock-step on the state (1e-5 over the first 4 steps, 1e-4 over the
//      run), same hierarchy;
//   2. free body: same trajectory and same angle (relative gap < 1e-5);
//   3. the GPU run keeps the mass: fluid + body, to 1e-5 of the mass blown.
//
// Usage: ./body_rotation_gpu
#include "amr/AmrGpuMLCut.hpp"
#include "amr/AmrML.hpp"
#include "amr/BodyForce.hpp"
#include "cases/BodyDynamics.hpp"
#include "backend/metal/MetalContext.hpp"
#include "core/Boundary.hpp"
#include "geometry/CutCell.hpp"
#include "physics/Euler.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace mm;
using cutcell::InjEdge;
using cutcell::Polygon;

namespace {

const int N = 32, BC = 4, LEVELS = 3;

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
    return InjEdge{a[0], a[1], b[0], b[1], s * ey / l, -s * ex / l, size};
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

// `free`: the body is driven by the fluid; else it spins at 4 rad per unit
// time about a point off its centre (smooth start)
bool run(MetalContext& ctx, const char* name, const Polygon& P, bool free) {
    AmrConfig cfg;
    cfg.blockC = BC;
    cfg.maxLevels = LEVELS;
    cfg.cutCell = true;
    cfg.cutCellO2 = true;
    cfg.reflux = true;
    cfg.subcycle = true;
    cfg.regridEvery = 4;
    cfg.tagThreshold = Real(0.05);
    const double vn = 3.5;
    InjEdge e = edgeOf(P, 0);
    e.body = 0;
    e.vert = 0;
    const Prim inj{Real(1.2), Real(vn * e.nx), Real(vn * e.ny), Real(1.5)};
    const unsigned all = SideLeft | SideRight | SideBottom | SideTop;
    BodyDynamics dc, dg; // one per side
    for (BodyDynamics* d : {&dc, &dg}) {
        BodyDynamics::Body b;
        b.rest = P;
        b.px = 0.53;
        b.py = 0.51;
        if (free) {
            b.free = true;
            b.mass = 0.5;
            b.spinFree = true;
            b.inertia = 0.004;
            b.om = 1.0;
        } else {
            b.spinLaw = [](double t) { return 4.0 * travel(t, 0.05); };
        }
        d->bodies.push_back(b);
    }
    const auto wire = [&](auto& amr, BodyDynamics& d) {
        amr.bodiesAt = [&d](double t) { return d.at(t); };
        amr.injectEdges = {e};
        amr.injectState = inj;
        amr.fillPhysicalGhosts = [all](auto& g, double) { reflect(g, all); };
        amr.fillPatchPhysical = [](auto& g, double, unsigned s) {
            reflect(g, s);
        };
        amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
    };
    AmrML cpu(N, N, 0, 0, 1, 1, cfg);
    AmrGpuMLCut gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    wire(cpu, dc);
    wire(gpu, dg);
    gpu.ghostsCopyOrData = true; // reflective walls only

    const double m0 = gpu.totalMass(), M0 = dg.bodies[0].mass;
    double worst = 0, worst4 = 0, t = 0, eTraj = 0, blown = 0;
    bool same = true;
    std::size_t fine = 0;
    int steps = 0;
    while (t < 0.08) {
        const Real dt = Real(0.4) * cpu.base.dx / Real(vn + 2.5 + 1.0);
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
        ++steps;
        const std::vector<BodyLoad> lc = dc.loads(cpu, t, {e}, inj);
        const std::vector<BodyLoad> lg = dg.loads(gpu, t, {e}, inj);
        blown += double(dt) * lg[0].mdot;
        dc.advance(t, lc);
        dg.advance(t, lg);
        const BodyDynamics::Body& a = dc.bodies[0];
        const BodyDynamics::Body& b = dg.bodies[0];
        if (free)
            eTraj = std::max({eTraj,
                              std::hypot(a.vx - b.vx, a.vy - b.vy) /
                                  std::max(std::hypot(a.vx, a.vy), 1e-3),
                              std::hypot(a.ox - b.ox, a.oy - b.oy) /
                                  std::max(std::hypot(a.ox, a.oy), 1e-3),
                              std::fabs(a.om - b.om) /
                                  std::max(std::fabs(a.om), 1e-1),
                              std::fabs(a.th - b.th) /
                                  std::max(std::fabs(a.th), 1e-3)});
        const auto gap = [&](const Cons& u, const Cons& v) {
            worst = std::max({worst,
                              std::fabs(double(u.rho) - double(v.rho)) /
                                  std::max(std::fabs(double(u.rho)), 1e-3),
                              std::fabs(double(u.E) - double(v.E)) /
                                  std::max(std::fabs(double(u.E)), 1e-3)});
        };
        const GridRef gb = gpu.coarseRef();
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i)
                if (!cpu.covered(1, i / BC, j / BC))
                    gap(cpu.base.at(NG + i, NG + j), gb.at(NG + i, NG + j));
        for (int l = 1; l < LEVELS; ++l) {
            const auto& cp = cpu.level(l).patches;
            const auto& gp = gpu.level(l).patches;
            if (cp.size() != gp.size()) { same = false; continue; }
            for (std::size_t k = 0; k < cp.size(); ++k) {
                const GridRef g = gpu.patchRef(l, gp[k]);
                const Grid& pg = cp[k].grid;
                if (cp[k].ci0 != gp[k].ci0 || cp[k].cj0 != gp[k].cj0)
                    same = false;
                for (int j = NG; j < NG + pg.ny; ++j)
                    for (int i = NG; i < NG + pg.nx; ++i)
                        gap(pg.at(i, j), g.at(i, j));
            }
        }
        if (steps == 4) worst4 = worst;
        fine = std::max(fine, gpu.patchCount(LEVELS - 1));
    }
    const BodyDynamics::Body& B = dg.bodies[0];
    // mass blown: what the body lost (free), else the time integral of the
    // rate of the force integral
    const double lost = free ? M0 - B.mass : blown;
    const double eMass = std::fabs((gpu.totalMass() - m0) - lost) / lost;
    std::printf("  %-34s (%d steps, up to %zu finest patches): angle %.4f, "
                "spin %.3f | state %.3e over the first 4 steps (%.3e over "
                "the run), same hierarchy: %s | CPU/GPU trajectories %.2e | "
                "fluid + body mass off by %.2e of the mass blown\n",
                name, steps, fine, dg.angle(0, t), dg.spin(0, t), worst4,
                worst, same ? "yes" : "NO", eTraj, eMass);
    return eTraj < 1e-5 && worst4 < 1e-5 && worst < 1e-4 && same &&
           eMass < 1e-5 && fine > 0 &&
           (free ? std::fabs(dg.spin(0, t) - 1.0) > 0.3 // the torque acted
                 : std::fabs(dg.angle(0, t)) > 0.1);
}

} // namespace

int main() {
    MetalContext ctx;
    const Polygon bar = turned({{0.35, 0.45}, {0.65, 0.45}, {0.65, 0.55},
                                {0.35, 0.55}}, 0.3, 0.5, 0.5);
    const Polygon box = turned({{0.4, 0.4}, {0.6, 0.4}, {0.6, 0.6},
                                {0.4, 0.6}}, 0.4636476090008061, 0.5, 0.5);
    std::printf("rotating bodies that blow, hybrid path, 3 subcycled "
                "levels\n");
    bool ok = run(ctx, "bar spinning at a prescribed rate", bar, false);
    ok = run(ctx, "free body, off its centre of mass", box, true) && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
