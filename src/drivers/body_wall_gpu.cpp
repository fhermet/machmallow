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
// And MOVING bodies (AmrGpuMLCut against AmrML), in the driven square of
// bc_wall_gpu (moving and heated sides), where the option rides the per-step
// record of the moving kernels: a rectangle that translates and lets a heat
// flux in next to a rectangle at rest at T = 1.5, to t = 1; then the
// translating rectangle held at T = 1.5, over the first 0.015 only. With a
// moving ISOTHERMAL wall on two levels the scheme amplifies rounding
// differences from the 18th step on: the CPU class run twice with initial
// pressures 2.4e-7 apart ends 1.6e-3 apart (5e-7 with an adiabatic wall), so
// a lock-step gate over a long time has no meaning there.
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
             const AmrConfig& cfg, bool cut = false, bool moving = false,
             double xd = 0.52, double yd = 0.64, double xq = 0.72,
             double yq = 0.36, double tEnd = 1.0, double gate = 1e-4) {
    Cpu cpu(N, N, 0, 0, 1, 1, cfg);
    Gpu gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    const auto wire = [&](auto& amr) {
        amr.fillPhysicalGhosts = [&cd](auto& g, double t) {
            cd.fillGhosts(g, t);
        };
        amr.fillPatchPhysical = [&cd](auto& g, double t, unsigned s) {
            cd.fillGhostSides(g, t, s);
        };
        if (moving) {
            if constexpr (requires { amr.bodiesAt; }) {
                amr.bodiesAt = [&cd](double t) { return cd.bodiesAt(t); };
                amr.bodyWalls = cd.wallOfBodies();
            }
        } else if (cut) {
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
        // two gases (cut cells, moving path): gas 2 in the right half, and
        // the ghosts of the viscous sides built in the gas of their cell
        if constexpr (requires { amr.fillSpeciesPhysical; }) {
            if (cfg.species) {
                amr.fillSpeciesPhysical = [&cd](auto& g, Real* phi, Real* Gm,
                                                int st, double t,
                                                unsigned sd) {
                    cd.fillGhostSidesSpecies(
                        g, t, sd,
                        [&](int i, int j) -> Real& {
                            return phi[std::size_t(st) * g.idx(i, j)];
                        },
                        [&](int i, int j) -> Real& {
                            return Gm[std::size_t(st) * g.idx(i, j)];
                        });
                };
                const GasPair gp{cfg.gamma1, cfg.gamma2};
                const auto icY = [](Real x, Real) {
                    return x > Real(0.5) ? Real(1) : Real(0);
                };
                amr.init([&](Real x, Real y) {
                             return toConsG(Prim{1, 0, 0, 1},
                                            gp.Gamma(icY(x, y)));
                         }, icY);
                return;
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
    bool gases = false; // the two-gas fields have been compared
    bool same = true;
    int steps = 0;
    std::size_t fine = 0;
    const auto& b = baseOf(cpu);
    while (t < tEnd - 1e-12) {
        Real dt = cpu.maxStableDtAll(Real(0.4));
        if (t + double(dt) > tEnd) dt = Real(tEnd - t);
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
        ++steps;
        const GridRef gb = gpu.coarseRef();
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                if (!moving && cd.solidAt(b.xc(i), b.yc(j))) continue;
                const Cons& a = b.at(i, j);
                const Cons& c = gb.at(i, j);
                gap = std::max(
                    {gap,
                     std::fabs(double(a.rho) - double(c.rho)) / double(a.rho),
                     std::fabs(double(a.mx) - double(c.mx)) / double(a.rho),
                     std::fabs(double(a.my) - double(c.my)) / double(a.rho),
                     std::fabs(double(a.E) - double(c.E)) / double(a.E)});
                if constexpr (requires { cpu.basePhi(); gpu.baseScalars(); })
                    if (cfg.species) { // Cons{phi, Gamma, 0, 0}
                        const std::size_t id = b.idx(i, j);
                        const Cons& sg = gpu.baseScalars()[id];
                        gap = std::max(
                            {gap,
                             std::fabs(double(cpu.basePhi()[id]) -
                                       double(sg.rho)) / double(a.rho),
                             std::fabs(double(cpu.baseGm()[id]) -
                                       double(sg.mx)) / double(sg.mx)});
                        gases = true;
                    }
            }
        same = same && fineOf(cpu) == fineOf(gpu);
        fine = std::max(fine, fineOf(gpu));
    }
    // On the GPU state: T in the fluid cell next to each body
    const GridRef gb = gpu.coarseRef();
    const auto primAt = [&](int i, int j) {
        if constexpr (requires { gpu.baseScalars(); })
            if (cfg.species)
                return toPrimG(gb.at(i, j), gpu.baseScalars()[gb.idx(i, j)].mx);
        return toPrim(gb.at(i, j));
    };
    const auto Tat = [&](double x, double y) {
        const Prim w = primAt(NG + int(x * N), NG + int(y * N));
        return double(w.p) / double(w.rho);
    };
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            if (!moving && cd.solidAt(b.xc(i), b.yc(j))) continue;
            const Prim w = primAt(i, j);
            umax = std::max(umax, std::hypot(double(w.u), double(w.v)));
        }
    // next to the body held at a temperature, and to the one with a flux
    const double Td = Tat(xd, yd), Tq = xq > 0 ? Tat(xq, yq) : 0;
    std::printf("  %s: %d steps, up to %zu fine patches, largest speed %.1e "
                "at t = %g\n    T next to the body at 1.5: %.3f", name,
                steps, fine, umax, tEnd, Td);
    if (xq > 0) std::printf(", to the body with a flux: %.3f", Tq);
    std::printf("\n    state %.2e (gate %.0e), same hierarchy: %s\n", gap,
                gate, same ? "yes" : "NO");
    if (cfg.species && !gases) std::printf("    TWO-GAS FIELDS NOT COMPARED\n");
    return gap < gate && same && fine > 0 && Td > 1.2 &&
           (!cfg.species || gases) &&
           (xq <= 0 || Tq > 1.05);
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
    {
        const std::string pm =
            (std::filesystem::temp_directory_path() / "mm_body_wall_gpu_m.ini")
                .string();
        const auto moving = [&](const std::string& solid) {
            std::ofstream(pm)
                << "mu = 0.02\n[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n"
                   "[grid]\nnx = " << N << "\nny = " << N
                << "\n[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\n[ic]\n"
                   "default = amb\n[bc]\ntop = noslip speed 0.3 T 1.2\n"
                   "bottom = noslip flux 0.05\nleft = noslip T 0.9\n"
                   "right = noslip speed -0.2\n[solid]\n"
                   "region.1 = rect 0.4 0.6 0.4 0.6\nvelocity.1 = 0.1 0.05\n"
                << solid;
            return CaseDef::parse(Config::load(pm));
        };
        const CaseDef cdM = moving(
            "wall.1 = flux 0.05\n"
            "region.2 = rect 0.125 0.28125 0.1875 0.34375\nwall.2 = T 1.5\n");
        AmrConfig m = c;
        m.tightSides = cdM.tightSides();
        std::printf("a moving rectangle (velocity 0.1, 0.05) with a heat "
                    "flux, a rectangle at rest at T = 1.5, sides of "
                    "bc_wall_gpu\n");
        ok = compare<AmrML, AmrGpuMLCut>(ctx, "AmrGpuMLCut against AmrML", cdM,
                                         m, true, true, 0.20, 0.36, 0.74,
                                         0.55) && ok;
        AmrConfig y = m; // two gases: gamma 1.4 on the left, 5/3 on the right
        y.species = true;
        y.gamma2 = Real(5.0 / 3.0);
        std::printf("the same with two gases (gamma 1.4 and 5/3)\n");
        ok = compare<AmrML, AmrGpuMLCut>(ctx, "AmrGpuMLCut against AmrML", cdM,
                                         y, true, true, 0.20, 0.36, 0.74,
                                         0.55) && ok;
        const CaseDef cdT = moving("wall.1 = T 1.5\n");
        std::printf("the moving rectangle held at T = 1.5, first steps\n");
        ok = compare<AmrML, AmrGpuMLCut>(ctx, "AmrGpuMLCut against AmrML", cdT,
                                         m, true, true, 0.62, 0.48, -1, 0,
                                         0.015, 1e-5) && ok;
    }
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
