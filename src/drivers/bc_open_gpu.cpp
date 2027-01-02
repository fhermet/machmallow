// GPU gate of the open boundary conditions built from the waves (`outflow`,
// `farfield`; cf. bc_open for what they do): AmrGpuML against AmrML, its
// reference, step for step with the same time step, on 3 subcycled levels.
// The GPU class fills these ghosts on the CPU, in its shared buffers, with
// the code of the CPU class: the two hierarchies must hold the same values.
//
//   1. one gas: a blast in a square, `outflow` on two sides and `farfield`
//      on the two others;
//   2. two gases: the same blast, of gas 2 (gamma 1.25) in a gas 1 whose
//      gamma (1.6) is not the default one: the sides must close the
//      pressure on the Gamma of the cells;
//   3. one gas, relaxed outflow sides (`outflow P relax T`): their memory
//      follows the base grid of each class;
//   4. two gases, subsonic inlets (`massflow`, `inlet`) letting gas 2 in.
//
// Usage: ./bc_open_gpu
#include "amr/AmrGpuML.hpp"
#include "amr/AmrML.hpp"
#include "backend/metal/MetalContext.hpp"
#include "cases/CaseDef.hpp"
#include "core/Config.hpp"
#include "physics/TwoGas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace mm;

namespace {

constexpr int N = 64, BC = 8, LEVELS = 3;

struct Gap {
    double state = 0, scal = 0; // largest relative gaps over the base grid
    // Largest gap between the numbers of patches of a level, relative.
    // Not required to be 0: the two classes agree to 1e-6, not bit for
    // bit, so a cell next to the tagging threshold can be tagged on one
    // side only (a few patches out of 170). With the former test of
    // equality, 4 of 6 thresholds within 5 % of this one failed.
    double hier = 0;
    int steps = 0;
    std::size_t fine = 0;
};

// `relax`: four `outflow 1 relax 0.3` sides instead (each class has its own
// case: the memory of these sides follows its own base grid).
// `inlets`: the left side lets gas in instead (`massflow` on its lower half,
// `inlet` on the upper one; gas 2 with two gases).
Gap blast(MetalContext& ctx, bool species, bool relax = false,
          bool inlets = false) {
    const std::string path =
        (std::filesystem::temp_directory_path() / "mm_bc_open_gpu.ini")
            .string();
    std::ofstream(path)
        << "[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\nnx = " << N
        << "\nny = " << N << "\n"
        << (species ? "[species]\ngamma1 = 1.6\ngamma2 = 1.25\n" : "")
        << "[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\n[ic]\ndefault = amb\n"
        << "[state.jet]\nrho = 1\nu = 0.3\nv = 0\np = 1\n"
        << (species ? "gas = 2\n" : "")
        << (inlets ? "[bc]\nleft = massflow jet if y < 0.5 else inlet jet\n"
                     "bottom = outflow 1\nright = farfield amb\n"
                     "top = farfield amb\n"
            : relax ? "[bc]\nleft = outflow 1 relax 0.3\n"
                    "bottom = outflow 1 relax 0.3\n"
                    "right = outflow 1 relax 0.3\ntop = outflow 1 relax 0.3\n"
                  : "[bc]\nleft = outflow 1\nbottom = outflow 1\n"
                    "right = farfield amb\ntop = farfield amb\n");
    const CaseDef cdC = CaseDef::parse(Config::load(path));
    const CaseDef cdG = CaseDef::parse(Config::load(path));
    const GasPair gas = cdC.gases();

    AmrConfig cfg;
    cfg.blockC = BC;
    cfg.maxLevels = LEVELS;
    cfg.tagThreshold = Real(0.02);
    cfg.regridEvery = 2;
    cfg.subcycle = true;
    cfg.species = species;
    cfg.gamma1 = gas.gamma1;
    cfg.gamma2 = gas.gamma2;

    const auto inDisk = [](Real x, Real y) {
        return std::hypot(double(x) - 0.4, double(y) - 0.55) < 0.12;
    };
    const auto icY = [&](Real x, Real y) { return Real(inDisk(x, y)); };
    const auto ic = [&](Real x, Real y) {
        const Prim w = inDisk(x, y) ? Prim{2, 0, 0, 3} : Prim{1, 0, 0, 1};
        return species ? toConsG(w, gas.Gamma(icY(x, y))) : toCons(w);
    };
    const auto wire = [&](auto& amr, const CaseDef& cd) {
        amr.fillPhysicalGhosts = [&cd](auto& g, double t) {
            cd.fillGhosts(g, t);
        };
        amr.fillPatchPhysical = [&cd](auto& g, double t, unsigned s) {
            cd.fillGhostSides(g, t, s);
        };
        if (species)
            amr.fillSpeciesPhysical = [&cd](auto& g, Real* phi, Real* Gm,
                                            int st, double t, unsigned s) {
                cd.fillGhostSidesSpecies(
                    g, t, s,
                    [&](int i, int j) -> Real& {
                        return phi[std::size_t(st) * g.idx(i, j)];
                    },
                    [&](int i, int j) -> Real& {
                        return Gm[std::size_t(st) * g.idx(i, j)];
                    });
            };
        if (species) amr.init(ic, icY);
        else amr.init(ic);
    };
    AmrML cpu(N, N, 0, 0, 1, 1, cfg);
    AmrGpuML gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    wire(cpu, cdC);
    wire(gpu, cdG);

    Gap r;
    double t = 0;
    const double T = 0.6; // the front is out of the four sides
    while (t < T - 1e-12) {
        Real dt = cpu.maxStableDtAll(Real(0.4));
        if (t + double(dt) > T) dt = Real(T - t);
        cpu.step(dt, t);
        gpu.step(dt, t);
        if (relax) {
            cdC.relaxOpenSides(cpu.base, double(dt));
            cdG.relaxOpenSides(gpu.coarseRef(), double(dt));
        }
        t += double(dt);
        ++r.steps;
        const GridRef gb = gpu.coarseRef();
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                const Cons& a = cpu.base.at(i, j);
                const Cons& b = gb.at(i, j);
                r.state = std::max(
                    {r.state,
                     std::fabs(double(a.rho) - double(b.rho)) / double(a.rho),
                     std::fabs(double(a.mx) - double(b.mx)) / double(a.rho),
                     std::fabs(double(a.my) - double(b.my)) / double(a.rho),
                     std::fabs(double(a.E) - double(b.E)) / double(a.E)});
                if (species) {
                    const std::size_t id = cpu.base.idx(i, j);
                    r.scal = std::max(
                        {r.scal,
                         std::fabs(double(cpu.basePhi()[id]) -
                                   double(gpu.baseS()[id].phi)) /
                             double(a.rho),
                         std::fabs(double(cpu.baseGm()[id]) -
                                   double(gpu.baseS()[id].G)) /
                             double(cpu.baseGm()[id])});
                }
            }
        for (int l = 1; l < LEVELS; ++l)
            r.hier = std::max(
                r.hier, std::fabs(double(cpu.patchCount(l)) -
                                  double(gpu.patchCount(l))) /
                            std::max(1.0, double(cpu.patchCount(l))));
        r.fine = std::max(r.fine, gpu.patchCount(LEVELS - 1));
    }
    return r;
}

} // namespace

int main() {
    MetalContext ctx;
    const Gap a = blast(ctx, false), b = blast(ctx, true);
    const Gap c = blast(ctx, false, true);
    const Gap d = blast(ctx, true, false, true);
    std::printf("open sides (outflow + farfield), blast leaving a square, 3 "
                "subcycled levels, AmrGpuML against AmrML\n"
                "  one gas   (%d steps, up to %zu finest patches): state "
                "%.2e, patches within %.1f %%\n"
                "  two gases (%d steps, up to %zu finest patches): state "
                "%.2e, scalars %.2e, patches within %.1f %%\n"
                "  one gas, four `outflow 1 relax 0.3` sides (%d steps): "
                "state %.2e, patches within %.1f %%\n"
                "  two gases, left side `massflow` / `inlet` of gas 2 (%d "
                "steps): state %.2e, scalars %.2e, patches within %.1f %%\n"
                "  gates: 1e-4, patches within 5 %%\n",
                a.steps, a.fine, a.state, 100 * a.hier, b.steps,
                b.fine, b.state, b.scal, 100 * b.hier, c.steps,
                c.state, 100 * c.hier, d.steps, d.state, d.scal,
                100 * d.hier);
    const bool ok = c.state < 1e-4 && c.hier < 0.05 && d.state < 1e-4 &&
                    d.scal < 1e-4 && d.hier < 0.05 &&
                    a.state < 1e-4 && a.hier < 0.05 && a.fine > 0 &&
                    b.state < 1e-4 && b.scal < 1e-4 && b.hier < 0.05 && b.fine > 0;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
