// Injection through a face of a MOVING cut-cell body on the hybrid path
// (AmrGpuMLCut), locked on the CPU reference (AmrML).
//
// The GPU computes the rate of the moving cut cells, then corrects the rate
// of the few injecting cells with a kernel (mv_inject), mirror of the code of
// the CPU class (moving::injectWith): a stage needs no synchronisation for
// the injection. Gates, on 3 subcycled levels, body moving away from the jet
// (lift-off), sideways, and oblique body in oblique motion:
//   1. the GPU run blows the mass rate of the injected state (closed box),
//      with the same hierarchy as AmrML over the run — every case;
//   2. lock-step on the state: 1e-5 over the first 4 steps, 1e-4 over the
//      run;
//   3. a body at rest on the moving path still blows (its patches are not
//      skipped as "nothing moves here");
//   4. the kernel against the same class correcting on the CPU
//      (`injectOnCpu`): state within 1e-5 over the run, same hierarchy, and
//      fewer synchronisations per stage (the kernel is really the one used).
// The axis-aligned box is the case that used to drift (1e-3 in 4 steps, 5e-2
// over the run): the limiter of the gradients amplified rounding along rows
// of identical cut cells (cf. lsqGradients). Smooth start, and half speed
// sideways, as in cutcell_inject_moving.

#include "amr/AmrGpuMLCut.hpp"
#include "amr/AmrML.hpp"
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

// Displacement factor of a body brought to full speed over T with the C2
// quintic law of the case files (cf. cutcell_inject_moving).
double travel(double t) {
    const double T = 0.05;
    if (t >= T) return t - 0.5 * T;
    const double a = t / T;
    return T * (2.5 * a * a * a * a - 3 * a * a * a * a * a +
                a * a * a * a * a * a);
}

bool run(MetalContext& ctx, const char* name, const Polygon& P, double wx,
         double wy, bool lock) {
    const std::size_t edge = 0;
    const double t2 = 0.08;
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
    InjEdge e = edgeOf(P, edge);
    e.body = 0;
    e.vert = int(edge);
    const double L = std::hypot(e.x1 - e.x0, e.y1 - e.y0);
    const unsigned all = SideLeft | SideRight | SideBottom | SideTop;
    const auto wire = [&](auto& amr) {
        amr.bodiesAt = [&, wx, wy](double t) {
            Polygon Q = P;
            const double s = travel(t);
            for (auto& v : Q) { v[0] += wx * s; v[1] += wy * s; }
            return std::vector<Polygon>{Q};
        };
        amr.injectEdges = {e};
        amr.injectState =
            Prim{Real(1.2), Real(vn * e.nx), Real(vn * e.ny), Real(1.5)};
        amr.fillPhysicalGhosts = [all](auto& g, double) { reflect(g, all); };
        amr.fillPatchPhysical = [](auto& g, double, unsigned s) {
            reflect(g, s);
        };
        amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
    };
    AmrML cpu(N, N, 0, 0, 1, 1, cfg);
    AmrGpuMLCut gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    AmrGpuMLCut ref(ctx, N, N, 0, 0, 1, 1, cfg); // injection on the CPU
    ref.injectOnCpu = true;
    wire(cpu);
    wire(gpu);
    wire(ref);
    gpu.ghostsCopyOrData = true; // reflective walls only
    ref.ghostsCopyOrData = true;
    double kern = 0;
    bool sameK = true;

    double worst = 0, worst4 = 0, t = 0, m1 = 0, ta = 0;
    bool same = true, first = true;
    std::size_t fine = 0;
    int steps = 0;
    const double t1 = 0.03;
    while (t < t2) {
        const Real dt = Real(0.4) * cpu.base.dx /
                        Real(vn + 2.5 + std::hypot(wx, wy));
        if (first && t >= t1) { m1 = gpu.totalMass(); ta = t; first = false; }
        cpu.step(dt, t);
        gpu.step(dt, t);
        ref.step(dt, t);
        t += double(dt);
        ++steps;
        const auto gap = [&](const Cons& a, const Cons& b) {
            worst = std::max({worst,
                              std::fabs(double(a.rho) - double(b.rho)) /
                                  std::max(std::fabs(double(a.rho)), 1e-3),
                              std::fabs(double(a.E) - double(b.E)) /
                                  std::max(std::fabs(double(a.E)), 1e-3)});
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
        { // kernel against the CPU correction, every cell of every level
            const auto gapK = [&](const Cons& a, const Cons& b) {
                kern = std::max({kern,
                                 std::fabs(double(a.rho) - double(b.rho)) /
                                     std::max(std::fabs(double(a.rho)), 1e-3),
                                 std::fabs(double(a.E) - double(b.E)) /
                                     std::max(std::fabs(double(a.E)), 1e-3)});
            };
            const GridRef rb = ref.coarseRef();
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < N; ++i)
                    if (!cpu.covered(1, i / BC, j / BC))
                        gapK(rb.at(NG + i, NG + j), gb.at(NG + i, NG + j));
            for (int l = 1; l < LEVELS; ++l) {
                const auto& rp = ref.level(l).patches;
                const auto& gp = gpu.level(l).patches;
                if (rp.size() != gp.size()) { sameK = false; continue; }
                for (std::size_t k = 0; k < rp.size(); ++k) {
                    const GridRef a = ref.patchRef(l, rp[k]);
                    const GridRef b = gpu.patchRef(l, gp[k]);
                    if (rp[k].ci0 != gp[k].ci0 || rp[k].cj0 != gp[k].cj0)
                        sameK = false;
                    for (int j = NG; j < NG + a.ny; ++j)
                        for (int i = NG; i < NG + a.nx; ++i)
                            gapK(a.at(i, j), b.at(i, j));
                }
            }
        }
        if (steps == 4) worst4 = worst;
        fine = std::max(fine, gpu.patchCount(LEVELS - 1));
    }
    const double rate = (gpu.totalMass() - m1) / (t - ta);
    const double eMass = std::fabs(rate / (1.2 * vn * L) - 1);
    std::printf("  %-22s %d steps, up to %zu finest patches: CPU/GPU gap "
                "%.3e over the first 4 steps (%.3e over the run), same "
                "hierarchy: %s | GPU mass rate, gap to the injected state "
                "%.2e\n",
                name, steps, fine, worst4, worst, same ? "yes" : "NO", eMass);
    const auto ck = gpu.movingStats(), cr = ref.movingStats();
    const double sk = double(ck.syncs) / double(ck.stages);
    const double sr = double(cr.syncs) / double(cr.stages);
    std::printf("  %-22s kernel against the CPU correction: gap %.3e over "
                "the run, same hierarchy: %s, synchronisations per stage "
                "%.2f against %.2f\n",
                "", kern, sameK ? "yes" : "NO", sk, sr);
    return (!lock || (worst4 < 1e-5 && worst < 1e-4)) && same && eMass < 1e-5 &&
           fine > 0 && kern < 1e-5 && sameK && sk < sr;
}

} // namespace

int main() {
    MetalContext ctx;
    const Polygon box{{0.375, 0.375}, {0.625, 0.375}, {0.625, 0.625}, {0.375, 0.625}};
    Polygon tilted;
    for (const auto& v : box) {
        const double c = 2 / std::sqrt(5.0), s = 1 / std::sqrt(5.0);
        const double x = v[0] - 0.5, y = v[1] - 0.5;
        tilted.push_back({0.5 + c * x - s * y, 0.5 + s * x + c * y});
    }
    std::printf("injection through an edge of a MOVING cut-cell body, hybrid "
                "path, 3 subcycled levels\n");
    // tilted: its bottom edge blows along (0.45, -0.89)
    bool ok = run(ctx, "oblique, away from jet", tilted, -0.25, 0.5, true);
    ok = run(ctx, "oblique, sideways", tilted, 0.5, 0.25, true) && ok;
    ok = run(ctx, "oblique, oblique", tilted, 0.35, 0.45, true) && ok;
    ok = run(ctx, "box at rest", box, 0, 0, true) && ok;
    ok = run(ctx, "box, lift-off", box, 0, 1.0, true) && ok;
    ok = run(ctx, "box, sideways", box, 0.5, 0, true) && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
