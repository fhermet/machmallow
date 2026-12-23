// Injection through a face of a static cut-cell body on the hybrid path
// (AmrGpuMLCut), locked on the CPU reference (AmrML).
//
// The GPU class corrects the conservative divergence of the few injecting
// cells on the CPU, in the shared buffers, where the divergence is
// synchronised anyway — with the very code of the CPU class. Gates, on 3
// subcycled levels, edge on a grid line and oblique edge:
//   1. lock-step: same hierarchy as AmrML over the whole run, same state over
//      the first steps. Not over the whole run: the impulsive start of a
//      supersonic jet is a strong discontinuity, on which the limited scheme
//      amplifies rounding differences (without any injection, a symmetric
//      high-pressure slab loses its left-right symmetry by 6e-4 in 12 steps
//      on the CPU alone); the whole-run gap is printed for information;
//   2. the GPU run blows the mass rate of the injected state (closed box),
//      over the whole run — also with the jet hitting a wall of the box,
//      where fine patches lie along a domain side: their fluxes must
//      reconstruct constant on that side (setPoolSides), as the CPU does,
//      or the wall leaks (mass rate off by up to 18 % before the fix).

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

bool run(MetalContext& ctx, const char* name, const Polygon& P,
         std::size_t edge = 2, double t2 = 0.08) {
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
    const InjEdge e = edgeOf(P, edge);
    const double L = std::hypot(e.x1 - e.x0, e.y1 - e.y0);
    const unsigned all = SideLeft | SideRight | SideBottom | SideTop;
    const auto wire = [&](auto& amr) {
        amr.momentFn = [&](double x0, double x1, double y0, double y1) {
            return cutcell::polygonMoments(P, x0, x1, y0, y1);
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
    wire(cpu);
    wire(gpu);

    double worst = 0, worst4 = 0, t = 0, m1 = 0, ta = 0;
    bool same = true, first = true;
    std::size_t fine = 0;
    int steps = 0;
    const double t1 = 0.03;
    while (t < t2) {
        const Real dt = Real(0.4) * cpu.base.dx / Real(vn + 2.5);
        if (first && t >= t1) { m1 = gpu.totalMass(); ta = t; first = false; }
        cpu.step(dt, t);
        gpu.step(dt, t);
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
    // (a wrong or missing injection flux is an O(0.1) gap at the first step)
    return worst4 < 1e-4 && same && eMass < 1e-5 && fine > 0;
}

} // namespace

int main() {
    MetalContext ctx;
    const Polygon box{{0.375, 0.25}, {0.625, 0.25}, {0.625, 0.5}, {0.375, 0.5}};
    Polygon tilted;
    for (const auto& v : box) {
        const double c = 2 / std::sqrt(5.0), s = 1 / std::sqrt(5.0);
        const double x = v[0] - 0.5, y = v[1] - 0.375;
        tilted.push_back({0.5 + c * x - s * y, 0.375 + s * x + c * y});
    }
    std::printf("injection through an edge of a cut-cell body, hybrid path, "
                "3 subcycled levels\n");
    bool ok = run(ctx, "edge on a grid line", box);
    ok = run(ctx, "oblique edge", tilted) && ok;
    // the jet of the bottom edge hits the bottom wall of the box (t ~ 0.07):
    // fine patches along a reflective domain side under a strong shock
    ok = run(ctx, "jet onto a wall", box, 0, 0.2) && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
