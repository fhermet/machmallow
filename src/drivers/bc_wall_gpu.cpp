// Lock-step gate of the viscous walls with options on the GPU:
// `noslip [speed U] [T TW | flux Q]` (cf. bc_wall.cpp for the exact
// solutions). AmrGpuML against AmrML on a start from rest in a square: the
// upper wall moves and is isothermal, the lower one lets a heat flux in,
// the left one is isothermal, the right one moves and is adiabatic; 2
// subcycled levels with fine patches against the walls. These ghosts are
// built from the state: the hybrid class fills them on the CPU.

#include "amr/AmrGpuML.hpp"
#include "amr/AmrML.hpp"
#include "backend/metal/MetalContext.hpp"
#include "cases/CaseDef.hpp"
#include "core/Config.hpp"
#include "physics/Euler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace mm;

int main() {
    constexpr int N = 32, LEVELS = 2;
    const std::string path =
        (std::filesystem::temp_directory_path() / "mm_bc_wall_gpu.ini")
            .string();
    std::ofstream(path)
        << "mu = 0.02\n[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\nnx = "
        << N << "\nny = " << N
        << "\n[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\n[ic]\ndefault = amb\n"
           "[bc]\ntop = noslip speed 0.3 T 1.2\nbottom = noslip flux 0.05\n"
           "left = noslip T 0.9\nright = noslip speed -0.2\n";
    const CaseDef cd = CaseDef::parse(Config::load(path));

    AmrConfig cfg;
    cfg.blockC = 8;
    cfg.maxLevels = LEVELS;
    cfg.tagThreshold = Real(0.01);
    cfg.regridEvery = 2;
    cfg.subcycle = true;
    cfg.mu = Real(0.02);

    MetalContext ctx;
    AmrML cpu(N, N, 0, 0, 1, 1, cfg);
    AmrGpuML gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    const auto wire = [&](auto& amr) {
        amr.fillPhysicalGhosts = [&cd](auto& g, double t) {
            cd.fillGhosts(g, t);
        };
        amr.fillPatchPhysical = [&cd](auto& g, double t, unsigned s) {
            cd.fillGhostSides(g, t, s);
        };
        amr.init([](Real, Real) { return toCons(Prim{1, 0, 0, 1}); });
    };
    wire(cpu);
    wire(gpu);

    double gap = 0, t = 0, umax = 0, Tmax = 0;
    bool same = true;
    int steps = 0;
    std::size_t fine = 0;
    while (t < 1.0 - 1e-12) {
        Real dt = cpu.maxStableDtAll(Real(0.4));
        if (t + double(dt) > 1.0) dt = Real(1.0 - t);
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
        ++steps;
        const GridRef gb = gpu.coarseRef();
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                const Cons& a = cpu.base.at(i, j);
                const Cons& b = gb.at(i, j);
                gap = std::max(
                    {gap,
                     std::fabs(double(a.rho) - double(b.rho)) / double(a.rho),
                     std::fabs(double(a.mx) - double(b.mx)) / double(a.rho),
                     std::fabs(double(a.my) - double(b.my)) / double(a.rho),
                     std::fabs(double(a.E) - double(b.E)) / double(a.E)});
            }
        same = same && cpu.patchCount(1) == gpu.patchCount(1);
        fine = std::max(fine, gpu.patchCount(1));
    }
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            const Prim w = toPrim(cpu.base.at(i, j));
            umax = std::max(umax, std::hypot(double(w.u), double(w.v)));
            Tmax = std::max(Tmax, std::fabs(double(w.p / w.rho) - 1));
        }
    std::printf("viscous walls with options (moving, isothermal, heat "
                "flux), start from rest in a square, 2 subcycled levels, "
                "AmrGpuML against AmrML\n  %d steps, up to %zu fine patches, "
                "largest speed %.3f and |T - 1| %.3f at t = 1\n  state %.2e "
                "(gate 1e-4), same hierarchy: %s\n",
                steps, fine, umax, Tmax, gap, same ? "yes" : "NO");
    const bool ok = gap < 1e-4 && same && fine > 0 && umax > 0.1 &&
                    Tmax > 0.05;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
