// Lock-step gate of the thermal options of the walls of the bodies on the
// GPU, staircase bodies then cut cells at rest: `[solid] wall.N = T TW | flux Q` (cf. body_wall.cpp for
// the exact solutions). AmrGpuML against AmrML, and AmrGpu against Amr2 (the
// 2-level classes the runner picks for such a case), on a start from rest in
// a square whose sides are tight walls at T = 1: a disk held at T = 1.5, a
// rectangle that lets a heat flux in and a rectangle left adiabatic; 2
// subcycled levels with fine patches against the bodies. The gas, heated,
// expands and moves. The option of each body rides the solid mask (values
// 3 + k) down to the Metal kernels.
// The same bodies as cut cells (AmrGpuMLCut against AmrML, AmrGpuCut against
// Amr2), where the option rides the per-cell geometry of the kernels.
// Witness: the same GPU run with the table of options emptied (adiabatic
// walls), where the gas must stay at T = 1.

#include "amr/Amr2.hpp"
#include "amr/AmrGpu.hpp"
#include "amr/AmrGpuCut.hpp"
#include "amr/AmrGpuML.hpp"
#include "amr/AmrGpuMLCut.hpp"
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

namespace {

constexpr int N = 32;

template <class Cpu, class Gpu>
bool compare(MetalContext& ctx, const char* name, const CaseDef& cd,
             const AmrConfig& cfg, bool cut = false) {
    Cpu cpu(N, N, 0, 0, 1, 1, cfg);
    Gpu gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    const auto wire = [&](auto& amr) {
        amr.fillPhysicalGhosts = [&cd](auto& g, double t) {
            cd.fillGhosts(g, t);
        };
        amr.fillPatchPhysical = [&cd](auto& g, double t, unsigned s) {
            cd.fillGhostSides(g, t, s);
        };
        if (cut) {
            if constexpr (requires { amr.momentFn; })
                amr.momentFn = [&cd](double xa, double xb, double ya,
                                     double yb) {
                    return cd.cutCellMoments(xa, xb, ya, yb);
                };
        } else {
            if constexpr (requires { amr.solidAt; }) {
                amr.wallAt = [&cd](Real x, Real y) { return cd.wallAt(x, y); };
                amr.solidAt = [&cd](Real x, Real y) {
                    return cd.solidAt(x, y);
                };
            }
        }
        amr.init([](Real, Real) { return toCons(Prim{1, 0, 0, 1}); });
    };
    wire(cpu);
    wire(gpu);
    const auto baseOf = [](auto& a) -> auto& {
        if constexpr (requires { a.base; }) return a.base;
        else return a.coarse;
    };
    const auto fineOf = [](const auto& a) {
        if constexpr (requires { a.patchCount(1); }) return a.patchCount(1);
        else return a.patches.size();
    };

    double gap = 0, t = 0, umax = 0;
    bool same = true;
    int steps = 0;
    std::size_t fine = 0;
    const auto& b = baseOf(cpu);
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
                if (cd.solidAt(b.xc(i), b.yc(j))) continue;
                const Cons& a = b.at(i, j);
                const Cons& c = gb.at(i, j);
                gap = std::max(
                    {gap,
                     std::fabs(double(a.rho) - double(c.rho)) / double(a.rho),
                     std::fabs(double(a.mx) - double(c.mx)) / double(a.rho),
                     std::fabs(double(a.my) - double(c.my)) / double(a.rho),
                     std::fabs(double(a.E) - double(c.E)) / double(a.E)});
            }
        same = same && fineOf(cpu) == fineOf(gpu);
        fine = std::max(fine, fineOf(gpu));
    }
    // On the GPU state: T in the fluid cell next to each body
    const GridRef gb = gpu.coarseRef();
    const auto Tat = [&](double x, double y) {
        const int i = NG + int(x * N), j = NG + int(y * N);
        const Prim w = toPrim(gb.at(i, j));
        return double(w.p) / double(w.rho);
    };
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            if (cd.solidAt(b.xc(i), b.yc(j))) continue;
            const Prim w = toPrim(gb.at(i, j));
            umax = std::max(umax, std::hypot(double(w.u), double(w.v)));
        }
    // right of the disk, above the rectangle with a flux
    const double Td = Tat(0.52, 0.64), Tq = Tat(0.72, 0.36);
    std::printf("  %s: %d steps, up to %zu fine patches, largest speed %.1e "
                "at t = 1\n    T next to the disk at 1.5: %.3f, to the body "
                "with a flux: %.3f\n    state %.2e (gate 1e-4), same "
                "hierarchy: %s\n", name, steps, fine, umax, Td, Tq, gap,
                same ? "yes" : "NO");
    return gap < 1e-4 && same && fine > 0 && Td > 1.2 && Tq > 1.05;
}

// The GPU class alone, to t = 0.2: largest |T - 1| in the gas.
template <class Gpu>
double heating(MetalContext& ctx, const CaseDef& cd, const AmrConfig& cfg) {
    Gpu gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    gpu.fillPhysicalGhosts = [&cd](auto& g, double t) { cd.fillGhosts(g, t); };
    gpu.fillPatchPhysical = [&cd](auto& g, double t, unsigned s) {
        cd.fillGhostSides(g, t, s);
    };
    gpu.wallAt = [&cd](Real x, Real y) { return cd.wallAt(x, y); };
    gpu.solidAt = [&cd](Real x, Real y) { return cd.solidAt(x, y); };
    gpu.init([](Real, Real) { return toCons(Prim{1, 0, 0, 1}); });
    double t = 0, dT = 0;
    while (t < 0.2 - 1e-12) {
        Real dt = gpu.maxStableDtAll(Real(0.4));
        if (t + double(dt) > 0.2) dt = Real(0.2 - t);
        gpu.step(dt, t);
        t += double(dt);
    }
    const GridRef g = gpu.coarseRef();
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            if (cd.solidAt(g.xc(i), g.yc(j))) continue;
            const Prim w = toPrim(g.at(i, j));
            dT = std::max(dT, std::fabs(double(w.p) / double(w.rho) - 1));
        }
    return dT;
}

} // namespace

int main() {
    const std::string path =
        (std::filesystem::temp_directory_path() / "mm_body_wall_gpu.ini")
            .string();
    std::ofstream(path)
        << "mu = 0.02\n[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\nnx = "
        << N << "\nny = " << N
        << "\n[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\n[ic]\ndefault = amb\n"
           "[bc]\ntop = noslip T 1\nbottom = noslip T 1\nleft = noslip T 1\n"
           "right = noslip T 1\n[solid]\n"
           "region.1 = circle 0.36 0.66 0.13\nwall.1 = T 1.5\n"
           "region.2 = rect 0.625 0.8125 0.1875 0.34375\nwall.2 = flux 0.05\n"
           "region.3 = rect 0.125 0.28125 0.1875 0.34375\n";
    const CaseDef cd = CaseDef::parse(Config::load(path));

    AmrConfig cfg;
    cfg.blockC = 8;
    cfg.maxLevels = 2;
    cfg.tagThreshold = Real(0.01);
    cfg.regridEvery = 2;
    cfg.subcycle = true;
    cfg.mu = Real(0.02);
    for (std::size_t k = 0; k < cd.bodyWalls().size(); ++k)
        cfg.bodyWalls[k] = cd.bodyWalls()[k];

    MetalContext ctx;
    std::printf("heated staircase bodies (a disk at T = 1.5, a rectangle "
                "with a heat flux, an adiabatic one), start from rest in a "
                "square, 2 subcycled levels\n");
    bool ok = compare<AmrML, AmrGpuML>(ctx, "AmrGpuML against AmrML", cd, cfg);
    ok = compare<Amr2, AmrGpu>(ctx, "AmrGpu against Amr2", cd, cfg) && ok;
    AmrConfig c = cfg;
    c.cutCell = c.cutCellO2 = true;
    c.tightSides = cd.tightSides();
    std::printf("the same bodies as cut cells\n");
    ok = compare<AmrML, AmrGpuMLCut>(ctx, "AmrGpuMLCut against AmrML", cd, c,
                                     true) && ok;
    ok = compare<Amr2, AmrGpuCut>(ctx, "AmrGpuCut against Amr2", cd, c, true)
         && ok;
    AmrConfig off = cfg; // the same masks, the table emptied
    for (WallHeat& w : off.bodyWalls) w = WallHeat{};
    const double hOn = heating<AmrGpuML>(ctx, cd, cfg);
    const double hOff = heating<AmrGpuML>(ctx, cd, off);
    std::printf("  AmrGpuML alone to t = 0.2, largest |T - 1|: %.3f with "
                "the options, %.1e with the table emptied (gate 1e-5)\n",
                hOn, hOff);
    ok = ok && hOn > 0.1 && hOff < 1e-5;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
