// GPU gate of the gases with their own viscosity, Prandtl number and gas
// constant (`[species] mu1, mu2, pr1, pr2, r1, r2`): AmrGpuML against AmrML
// step by step with the same dt, MUSCL then WENO5, on 2 subcycled levels.
// The driven square of bc_wall_gpu (moving, isothermal and heat-flux
// walls), gas 1 in the left half and gas 2 in the right half, at rest at
// p = 1 and T = 1 (so rho = 1 / R in each gas).
// Then AmrGpuMLCut against AmrML: the same square with a body that moves
// and lets a heat flux in and a body at rest held at T = 1.5, cut cells.
// Witness: the same GPU run with the properties of gas 1 for both gases
// must differ from it (the kernels do read the properties).

#include "amr/AmrGpuML.hpp"
#include "amr/AmrGpuMLCut.hpp"
#include "amr/AmrML.hpp"
#include "backend/metal/MetalContext.hpp"
#include "cases/CaseDef.hpp"
#include "core/Config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace mm;

namespace {

constexpr int N = 32;

// `solid`: a [solid] section (cut-cell bodies).
CaseDef parse(bool own, const std::string& solid = "") {
    const std::string path =
        (std::filesystem::temp_directory_path() / "mm_gas_props_gpu.ini")
            .string();
    std::ofstream(path)
        << "mu = 0.04\n[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\nnx = "
        << N << "\nny = " << N
        << "\n[species]\ngamma1 = 1.4\ngamma2 = 1.6667\n"
        << (own ? "mu1 = 0.04\nmu2 = 0.02\npr1 = 0.72\npr2 = 1\nr1 = 1\n"
                  "r2 = 2\n"
                : "mu1 = 0.04\nmu2 = 0.04\nr2 = 2\n")
        << "[state.a]\nrho = 1\nu = 0\nv = 0\np = 1\n"
           "[state.b]\nrho = 0.5\nu = 0\nv = 0\np = 1\ngas = 2\n"
           "[ic]\ndefault = a\nregion.1 = rect 0.5 2 -1 2 : b\n"
           "[bc]\ntop = noslip speed 0.3 T 1.2\nbottom = noslip flux 0.05\n"
           "left = noslip T 0.9\nright = noslip speed -0.2\n"
        << solid;
    return CaseDef::parse(Config::load(path));
}

template <class Amr>
void wire(Amr& amr, const CaseDef& cd, bool cut = false) {
    amr.fillPhysicalGhosts = [&cd](auto& g, double t) { cd.fillGhosts(g, t); };
    amr.fillPatchPhysical = [&cd](auto& g, double t, unsigned s) {
        cd.fillGhostSides(g, t, s);
    };
    if constexpr (requires { amr.bodiesAt; }) {
        if (cut) {
            amr.bodiesAt = [&cd](double t) { return cd.bodiesAt(t); };
            amr.bodyWalls = cd.wallOfBodies();
        }
    }
    if constexpr (requires { amr.wallAt; }) {
        if (!cut)
            amr.wallAt = [&cd](Real x, Real y) { return cd.wallAt(x, y); };
    }
    amr.fillSpeciesPhysical = [&cd](auto& g, Real* phi, Real* Gm, int st,
                                    double t, unsigned sd) {
        cd.fillGhostSidesSpecies(
            g, t, sd,
            [&](int i, int j) -> Real& {
                return phi[std::size_t(st) * g.idx(i, j)];
            },
            [&](int i, int j) -> Real& {
                return Gm[std::size_t(st) * g.idx(i, j)];
            });
    };
    amr.init([&](Real x, Real y) { return cd.state(x, y, 0); },
             [&](Real x, Real y) { return cd.massFraction(x, y, 0); });
}

AmrConfig config(const CaseDef& cd, bool weno) {
    AmrConfig a;
    a.blockC = 8;
    a.maxLevels = 2;
    a.tagThreshold = Real(0.005);
    a.regridEvery = 2;
    a.subcycle = true;
    a.mu = cd.mu;
    a.weno = weno;
    a.species = true;
    a.gamma1 = cd.gases().gamma1;
    a.gamma2 = cd.gases().gamma2;
    a.gasTransport = cd.hasGasTransport();
    a.transport = cd.transport();
    return a;
}

// A rectangle that translates and lets a heat flux in, next to a rectangle
// at rest held at T = 1.5 (the bodies of body_wall_gpu), across the two
// gases.
const char* const BODIES =
    "[solid]\nregion.1 = rect 0.4 0.6 0.4 0.6\nvelocity.1 = 0.1 0.05\n"
    "wall.1 = flux 0.05\nregion.2 = rect 0.125 0.28125 0.1875 0.34375\n"
    "wall.2 = T 1.5\n";

// Largest relative gap of the base states; `rho` returns the GPU densities.
// `Gpu` = AmrGpuMLCut: the same square with the bodies, cut cells.
template <class Gpu>
bool pair(MetalContext& ctx, bool weno, std::vector<double>& rho) {
    const bool cut = requires(Gpu& g) { g.bodiesAt; };
    const CaseDef cd = parse(true, cut ? BODIES : "");
    AmrConfig a = config(cd, weno);
    if (cut) {
        a.cutCell = a.cutCellO2 = true;
        a.tagThreshold = Real(0.01);
        a.tightSides = cd.tightSides();
    }
    AmrML cpu(N, N, 0, 0, 1, 1, a);
    Gpu gpu(ctx, N, N, 0, 0, 1, 1, a);
    wire(cpu, cd, cut);
    wire(gpu, cd, cut);
    const double tEnd = 0.5;
    double t = 0, gap = 0, umax = 0, Tmax = 0;
    bool same = true;
    int steps = 0;
    std::size_t fine = 0;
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
                const Cons& x = cpu.base.at(i, j);
                const Cons& y = gb.at(i, j);
                if (cut && cpu.baseGeo().at(i, j).vol <= Real(1e-9)) continue;
                gap = std::max(
                    {gap,
                     std::fabs(double(x.rho) - double(y.rho)) / double(x.rho),
                     std::fabs(double(x.mx) - double(y.mx)) / double(x.rho),
                     std::fabs(double(x.my) - double(y.my)) / double(x.rho),
                     std::fabs(double(x.E) - double(y.E)) / double(x.E)});
            }
        same = same && cpu.patchCount(1) == gpu.patchCount(1);
        fine = std::max(fine, gpu.patchCount(1));
    }
    const GridRef gb = gpu.coarseRef();
    const GasTransport& tr = cd.transport();
    rho.clear();
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            const std::size_t id = cpu.base.idx(i, j);
            rho.push_back(double(gb.at(i, j).rho));
            if (cut && cpu.baseGeo().at(i, j).vol <= Real(1e-9)) continue;
            const Prim w = toPrimG(cpu.base.q[id], cpu.baseGm()[id]);
            const Real Y = GasTransport::Yof(cpu.basePhi()[id], w.rho);
            umax = std::max(umax, std::hypot(double(w.u), double(w.v)));
            Tmax = std::max(Tmax, std::fabs(double(w.p) / (double(w.rho) *
                                                           double(tr.R(Y))) -
                                            1));
        }
    const double rdt = double(gpu.maxStableDtAll(Real(0.4))) /
                       double(cpu.maxStableDtAll(Real(0.4)));
    std::printf("  %s: %d steps, up to %zu fine patches, largest speed %.3f "
                "and |T - 1| %.3f at t = %g\n    state %.2e (gate 1e-4), "
                "same hierarchy: %s; GPU time step bound / CPU %.4f (gate 1e-3)\n",
                cut ? "cut cells, moving and heated bodies"
                    : weno ? "WENO5" : "MUSCL", steps, fine, umax, Tmax, tEnd, gap,
                same ? "yes" : "NO", rdt);
    return gap < 1e-4 && same && fine > 0 && umax > 0.05 && Tmax > 0.05 &&
           std::fabs(rdt - 1) < 1e-3;
}

// The GPU class alone with the properties `own` or those of gas 1.
template <class Gpu>
std::vector<double> alone(MetalContext& ctx, bool own) {
    const bool cut = requires(Gpu& g) { g.bodiesAt; };
    const CaseDef cd = parse(own, cut ? BODIES : "");
    AmrConfig a = config(cd, false);
    if (cut) {
        a.cutCell = a.cutCellO2 = true;
        a.tagThreshold = Real(0.01);
        a.tightSides = cd.tightSides();
    }
    Gpu gpu(ctx, N, N, 0, 0, 1, 1, a);
    wire(gpu, cd, cut);
    double t = 0;
    while (t < 0.5 - 1e-12) {
        Real dt = gpu.maxStableDtAll(Real(0.4));
        if (t + double(dt) > 0.5) dt = Real(0.5 - t);
        gpu.step(dt, t);
        t += double(dt);
    }
    std::vector<double> rho;
    const GridRef gb = gpu.coarseRef();
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) rho.push_back(double(gb.at(i, j).rho));
    return rho;
}

} // namespace

int main() {
    MetalContext ctx;
    std::printf("gases with their own mu, Pr and R (gas 1: 0.04, 0.72, 1; "
                "gas 2: 0.02, 1, 2), driven square with heated walls, 2 "
                "subcycled levels, AmrGpuML against AmrML\n");
    std::vector<double> rho;
    bool ok = pair<AmrGpuML>(ctx, false, rho);
    std::vector<double> rw;
    ok = pair<AmrGpuML>(ctx, true, rw) && ok;
    ok = pair<AmrGpuMLCut>(ctx, false, rw) && ok;
    const auto apart = [](const std::vector<double>& a,
                          const std::vector<double>& b) {
        double d = 0;
        for (std::size_t k = 0; k < a.size(); ++k)
            d = std::max(d, std::fabs(a[k] - b[k]) / a[k]);
        return d;
    };
    const double d = apart(alone<AmrGpuML>(ctx, true),
                           alone<AmrGpuML>(ctx, false));
    const double dc = apart(alone<AmrGpuMLCut>(ctx, true),
                            alone<AmrGpuMLCut>(ctx, false));
    std::printf("  witness, the GPU classes alone: density with these "
                "properties against mu and Pr of gas 1 for both gases: "
                "%.2e apart, %.2e with the cut cells (gate > 1e-3)\n", d, dc);
    ok = ok && d > 1e-3 && dc > 1e-3;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
