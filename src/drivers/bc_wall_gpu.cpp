// Lock-step gate of the viscous walls with options on the GPU:
// `noslip [speed U] [T TW | flux Q]` (cf. bc_wall.cpp for the exact
// solutions). AmrGpuML against AmrML, and AmrGpu against Amr2 (the 2-level
// classes the runner picks for such a case), on a start from rest in a
// square: the
// upper wall moves and is isothermal, the lower one lets a heat flux in,
// the left one is isothermal, the right one moves and is adiabatic; 2
// subcycled levels with fine patches against the walls. These ghosts are
// built from the state: the hybrid classes fill them on the CPU. These
// walls are tight (`wallAt`): mask value 2 on their ghost cells, wall flux
// in the Metal kernels as on the CPU.
// The same with WENO5 (AmrGpuML against AmrML) and with cut cells around a
// square body: at rest (AmrGpuMLCut against AmrML, AmrGpuCut against Amr2)
// and moving (AmrGpuMLCut against AmrML), where the tight walls are given
// side by side (`tightSides`).
// And with two gases of gamma 1.4 and 5/3 (MUSCL and WENO5, gas 2 in the
// right half): the two-gas flux kernels read the same mask, the viscous
// flux takes the pressure and the conductivity of each gas, and the ghosts
// of the walls are built with the Gamma of the gas (`fillSpeciesPhysical`);
// the mass of gas 2 and Gamma are compared too. Two gases with cut cells are Euler only: there the gas
// is set in motion by a pressure jump, around the body at rest (lock-step)
// and moving (masses only).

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

// One class pair advanced step by step with the same dt. `kind`: 0 walls
// through the mask (`wallAt`), 1 cut cells with the body at rest
// (`momentFn`), 2 cut cells with the moving body (`bodiesAt`); 3 to 5:
// cut cells in Euler with two gases, set in motion by a pressure jump (the
// mass is the one of the fluid, `totalMass`): 3 gated like the others, 4
// only the masses are gated (no longer used: the moving body is gated since
// the slope limiter of the cut cells acts direction by direction), 5 the
// witness, walls not tight: passes if mass does cross them.
template <class Cpu, class Gpu>
bool compare(MetalContext& ctx, const char* name, const CaseDef& cd,
             const AmrConfig& cfg, int kind = 0) {
    Cpu cpu(N, N, 0, 0, 1, 1, cfg);
    Gpu gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    const auto wire = [&](auto& amr) {
        amr.fillPhysicalGhosts = [&cd](auto& g, double t) {
            cd.fillGhosts(g, t);
        };
        amr.fillPatchPhysical = [&cd](auto& g, double t, unsigned s) {
            cd.fillGhostSides(g, t, s);
        };
        // two gases with viscosity: the ghosts of the walls take the Gamma
        // of the gas (as the runner does)
        if constexpr (requires { amr.fillSpeciesPhysical; })
            if (cfg.species && cfg.mu > 0)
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
        if (kind == 0) {
            if constexpr (requires { amr.wallAt; })
                amr.wallAt = [&cd](Real x, Real y) { return cd.wallAt(x, y); };
        } else if (kind == 1) {
            if constexpr (requires { amr.momentFn; })
                amr.momentFn = [&cd](double xa, double xb, double ya,
                                     double yb) {
                    return cd.cutCellMoments(xa, xb, ya, yb);
                };
        } else { // the two-gas cut cells go through the moving path
            if constexpr (requires { amr.bodiesAt; })
                amr.bodiesAt = [&cd](double t) { return cd.bodiesAt(t); };
        }
        const GasPair gp{cfg.gamma1, cfg.gamma2};
        const auto ic = [kind, gp, &cfg](Real x, Real) {
            const Prim w{1, 0, 0, kind >= 3 && x > Real(0.5) ? Real(1.5)
                                                             : Real(1)};
            return cfg.species
                       ? toConsG(w, gp.Gamma(x > Real(0.5) ? Real(1) : Real(0)))
                       : toCons(w);
        };
        const auto icY = [](Real x, Real) { // gas 2 in the right half
            return x > Real(0.5) ? Real(1) : Real(0);
        };
        if constexpr (requires { amr.init(ic, icY); }) {
            if (cfg.species) amr.init(ic, icY);
            else amr.init(ic);
        } else {
            amr.init(ic);
        }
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

    const double tm0 = kind >= 3 ? double(cpu.totalMass()) : 1;
    double gap = 0, t = 0, umax = 0, Tmax = 0, mass = 0, mass0 = 0;
    double massG = 0; // the same sum on the GPU class
    bool gases = false; // the two-gas fields have been compared
    bool same = true;
    int steps = 0;
    std::size_t fine = 0;
    const auto& b = baseOf(cpu);
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) mass0 += double(b.at(i, j).rho);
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
                const Cons& a = b.at(i, j);
                const Cons& c = gb.at(i, j);
                gap = std::max(
                    {gap,
                     std::fabs(double(a.rho) - double(c.rho)) / double(a.rho),
                     std::fabs(double(a.mx) - double(c.mx)) / double(a.rho),
                     std::fabs(double(a.my) - double(c.my)) / double(a.rho),
                     std::fabs(double(a.E) - double(c.E)) / double(a.E)});
                // two gases: mass of gas 2 and Gamma = 1 / (gamma - 1) too
                if constexpr (requires { cpu.basePhi(); gpu.baseScalars(); }) {
                    if (cfg.species) { // Cons{phi, Gamma, 0, 0}
                        const std::size_t id = b.idx(i, j);
                        const Cons& s = gpu.baseScalars()[id];
                        gap = std::max(
                            {gap,
                             std::fabs(double(cpu.basePhi()[id]) -
                                       double(s.rho)) / double(a.rho),
                             std::fabs(double(cpu.baseGm()[id]) -
                                       double(s.mx)) / double(s.mx)});
                        gases = true;
                    }
                } else if constexpr (requires { cpu.basePhi(); gpu.baseS(); })
                    if (cfg.species) {
                        const std::size_t id = b.idx(i, j);
                        const auto& s = gpu.baseS()[id];
                        gap = std::max(
                            {gap,
                             std::fabs(double(cpu.basePhi()[id]) -
                                       double(s.phi)) / double(a.rho),
                             std::fabs(double(cpu.baseGm()[id]) -
                                       double(s.G)) / double(s.G)});
                        gases = true;
                    }
            }
        same = same && fineOf(cpu) == fineOf(gpu);
        fine = std::max(fine, fineOf(gpu));
    }
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            Prim w = toPrim(b.at(i, j));
            if constexpr (requires { cpu.baseGm(); })
                if (cfg.species)
                    w = toPrimG(b.at(i, j), cpu.baseGm()[b.idx(i, j)]);
            mass += double(w.rho);
            massG += double(gpu.coarseRef().at(i, j).rho);
            umax = std::max(umax, std::hypot(double(w.u), double(w.v)));
            Tmax = std::max(Tmax, std::fabs(double(w.p / w.rho) - 1));
        }
    std::printf("  %s: %d steps, up to %zu fine patches, largest speed %.3f "
                "and |T - 1| %.3f at t = 1", name, steps, fine, umax, Tmax);
    if (kind == 0)
        std::printf(", mass drift %+.1e (GPU %+.1e)", mass / mass0 - 1,
                    massG / mass0 - 1);
    if (cfg.species)
        std::printf(gases ? " (gas 2 and Gamma compared too)"
                          : " (TWO-GAS FIELDS NOT COMPARED)");
    double tmC = 0, tmG = 0;
    if (kind >= 3) {
        tmC = double(cpu.totalMass()) / tm0 - 1;
        tmG = double(gpu.totalMass()) / tm0 - 1;
        std::printf(", fluid mass drift %+.1e (GPU %+.1e)", tmC, tmG);
    }
    std::printf("\n    state %.2e (%s), same hierarchy: %s\n", gap,
                kind >= 4 ? "not gated" : "gate 1e-4", same ? "yes" : "NO");
    if (kind == 5) return std::fabs(tmC) > 1e-4 && std::fabs(tmG) > 1e-4;
    if (kind >= 3)
        return (kind == 4 || gap < 1e-4) && same && fine > 0 && umax > 0.1 &&
               gases && std::fabs(tmC) < 1e-6 && std::fabs(tmG) < 1e-6;
    // with a body the sum above runs over its cells too: no mass gate
    return gap < 1e-4 && same && fine > 0 && umax > 0.1 && Tmax > 0.05 &&
           (!cfg.species || gases) &&
           (kind != 0 || (std::fabs(mass / mass0 - 1) < 1e-6 &&
                          std::fabs(massG / mass0 - 1) < 1e-6));
}

} // namespace

int main() {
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
    // the same square with a body in the middle, at rest and moving
    const std::string body = "[solid]\nregion.1 = rect 0.4 0.6 0.4 0.6\n";
    { std::ofstream f(path, std::ios::app); f << body; }
    const CaseDef cdB = CaseDef::parse(Config::load(path));
    { std::ofstream f(path, std::ios::app); f << "velocity.1 = 0.1 0.05\n"; }
    const CaseDef cdM = CaseDef::parse(Config::load(path));

    AmrConfig cfg;
    cfg.blockC = 8;
    cfg.maxLevels = 2;
    cfg.tagThreshold = Real(0.01);
    cfg.regridEvery = 2;
    cfg.subcycle = true;
    cfg.mu = Real(0.02);

    MetalContext ctx;
    std::printf("viscous walls with options (moving, isothermal, heat "
                "flux; tight), start from rest in a square, "
                "2 subcycled levels\n");
    bool ok = compare<AmrML, AmrGpuML>(ctx, "AmrGpuML against AmrML", cd, cfg);
    ok = compare<Amr2, AmrGpu>(ctx, "AmrGpu against Amr2", cd, cfg) && ok;
    AmrConfig w = cfg;
    w.weno = true;
    ok = compare<AmrML, AmrGpuML>(ctx, "WENO5, AmrGpuML against AmrML", cd,
                                  w) && ok;
    AmrConfig y = cfg;
    y.species = true;
    y.gamma2 = Real(5.0 / 3.0); // gas 1: 1.4
    // every wall stays refined to the end: at 0.01 a patch comes back near
    // t = 0.84 one regrid apart on the two classes (a tag at the threshold,
    // decided by the rounding), and the states differ by 8e-5 for a while;
    // at 0.005 the same happened once the kernels of the two-gas viscous
    // flux were compiled with the branch of the gases with their own
    // properties (states 1.25e-5 apart, GPU rounding only)
    y.tagThreshold = Real(0.002);
    ok = compare<AmrML, AmrGpuML>(ctx, "two gases (gamma 1.4 and 5/3), AmrGpuML against AmrML", cd,
                                  y) && ok;
    y.weno = true;
    ok = compare<AmrML, AmrGpuML>(ctx, "two gases, WENO5, AmrGpuML against "
                                  "AmrML", cd, y) && ok;
    AmrConfig c = cfg;
    c.cutCell = c.cutCellO2 = true;
    c.tightSides = cdB.tightSides();
    ok = compare<AmrML, AmrGpuMLCut>(
             ctx, "cut cells, AmrGpuMLCut against AmrML", cdB, c, 1) && ok;
    ok = compare<Amr2, AmrGpuCut>(
             ctx, "cut cells, AmrGpuCut against Amr2", cdB, c, 1) && ok;
    ok = compare<AmrML, AmrGpuMLCut>(
             ctx, "moving body, AmrGpuMLCut against AmrML", cdM, c, 2) && ok;
    c.species = true; // two gases with cut cells: Euler only
    c.gamma2 = Real(5.0 / 3.0);
    c.mu = 0;
    std::printf("Euler, two gases, cut cells, pressure jump (fluid mass gate "
                "1e-6)\n");
    ok = compare<AmrML, AmrGpuMLCut>(
             ctx, "body at rest, AmrGpuMLCut against AmrML", cdB, c, 3) && ok;
    ok = compare<AmrML, AmrGpuMLCut>(
             ctx, "moving body, AmrGpuMLCut against AmrML", cdM, c, 3) && ok;
    c.tightSides = 0;
    ok = compare<AmrML, AmrGpuMLCut>(
             ctx, "body at rest, walls left as ghost cells (witness: mass "
             "crosses them)", cdB, c, 5) && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
