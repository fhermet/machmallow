// machmallow — GPU gate of the FREE bodies (cf. body_dynamics for the CPU
// gates): bodies driven by the thrust of their own jet, AmrML against
// AmrGpuMLCut, 3 subcycled levels. The force is evaluated on each side from
// its own state (bodyLoads reads the shared buffers of the hybrid class), so
// the two trajectories are independent.
//
// Gates:
//   1. same trajectory: speed and position of the body, relative gap < 1e-5;
//   2. lock-step on the state (1e-5 over the first 4 steps, 1e-4 over the
//      run), same hierarchy;
//   3. the GPU run keeps the total mass: fluid + body, to 1e-5 of the mass
//      blown.
//
// Usage: ./body_dynamics_gpu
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

bool run(MetalContext& ctx, const char* name, const Polygon& P, bool yOnly) {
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
        b.free = true;
        b.mass = 0.5;
        b.axisX = !yOnly;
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
    double worst = 0, worst4 = 0, t = 0, eTraj = 0;
    bool same = true;
    std::size_t fine = 0;
    int steps = 0;
    while (t < 0.08) {
        const Real dt = Real(0.4) * cpu.base.dx / Real(vn + 2.5 + 1.0);
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
        ++steps;
        dc.advance(t, dc.loads(cpu, t, {e}, inj));
        dg.advance(t, dg.loads(gpu, t, {e}, inj));
        const BodyDynamics::Body& a = dc.bodies[0];
        const BodyDynamics::Body& b = dg.bodies[0];
        eTraj = std::max({eTraj,
                          std::hypot(a.vx - b.vx, a.vy - b.vy) /
                              std::max(std::hypot(a.vx, a.vy), 1e-3),
                          std::hypot(a.ox - b.ox, a.oy - b.oy) /
                              std::max(std::hypot(a.ox, a.oy), 1e-3)});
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
    const double lost = M0 - B.mass;
    const double eMass = std::fabs((gpu.totalMass() - m0) - lost) / lost;
    std::printf("  %-30s (%d steps, up to %zu finest patches): speed %.4f, travel "
                "%.4f | CPU/GPU trajectories %.2e | state %.3e over the first "
                "4 steps (%.3e over the run), same hierarchy: %s | fluid + "
                "body mass off by %.2e of the mass blown\n",
                name, steps, fine, std::hypot(B.vx, B.vy),
                std::hypot(B.ox, B.oy), eTraj, worst4, worst,
                same ? "yes" : "NO", eMass);
    return eTraj < 1e-5 && worst4 < 1e-5 && worst < 1e-4 && same &&
           eMass < 1e-5 && fine > 0 && std::hypot(B.vx, B.vy) > 0.3;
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
    std::printf("free bodies driven by their jet, hybrid path, 3 subcycled "
                "levels\n");
    // (the symmetric box is free along its axis only: cf. body_dynamics)
    bool ok = run(ctx, "box, free along y", box, true);
    ok = run(ctx, "oblique body, free in x and y", tilted, false) && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
