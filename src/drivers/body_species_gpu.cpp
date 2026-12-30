// machmallow — GPU gate of the TWO GASES with cut-cell bodies (cf.
// body_species for the CPU gates): AmrGpuMLCut (kernels mv_*_g of
// shaders/cutcell.metal) against AmrML, its reference, step for step with
// the same time step, on 3 subcycled levels.
//
// Gates:
//   1. a moving box blowing gas 2 (gamma 1.25) in gas 1 (gamma 1.4),
//      periodic domain: same state and same scalars (phi, Gamma) on every
//      leaf, same hierarchy, same species mass blown;
//   2. an interface carried with a box it goes through (cells covered and
//      uncovered while they hold both gases): same fields, pressure uniform
//      on the GPU too, species mass conserved;
//   3. a free body driven by its own jet of gas 2 between reflective walls,
//      over a layer of gas 2 that slides along the floor: same trajectory
//      (bodyLoads closes the wall pressure on the Gamma of each cell), and
//      the ghosts of the predictor filled on the GPU give the bits of the
//      CPU fill;
//   4. open sides (`farfield`, `outflow` of the case files, built from the
//      waves with the Gamma of each cell): same fields with an interface
//      and a box crossing the domain, the CPU filling the ghosts of both
//      classes;
//   5. WENO5 away from the bodies (cfg.weno, cf. weno_bodies): gate 2 again
//      on 3 levels, the two-gas kernel against moving::rateG, and the
//      reflux of Gamma from the face registers of the GPU (FS.w = s Gf):
//      without it the pressure is off by 2.2e-5 there.
//
// Usage: ./body_species_gpu
#include "amr/AmrGpuMLCut.hpp"
#include "amr/AmrML.hpp"
#include "cases/BodyDynamics.hpp"
#include "cases/CaseDef.hpp"
#include "core/Config.hpp"
#include "backend/metal/MetalContext.hpp"
#include "core/Boundary.hpp"
#include "geometry/CutCell.hpp"
#include "physics/TwoGas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace mm;
using cutcell::InjEdge;
using cutcell::Polygon;

namespace {

constexpr int N = 32, BC = 4, LEVELS = 3;
constexpr double VN = 3.5, RHOE = 1.2, PE = 1.5; // what a box blows
bool WENO = false; // gate 5: the runs that follow use cfg.weno

InjEdge edgeOf(const Polygon& P, std::size_t k) {
    double area = 0, size = 0;
    for (std::size_t i = 0; i < P.size(); ++i) {
        const auto& a = P[i];
        const auto& b = P[(i + 1) % P.size()];
        area += a[0] * b[1] - b[0] * a[1];
        for (const auto& v : P)
            size = std::max({size, std::fabs(a[0] - v[0]), std::fabs(a[1] - v[1])});
    }
    const auto& a = P[k];
    const auto& b = P[(k + 1) % P.size()];
    const double ex = b[0] - a[0], ey = b[1] - a[1], l = std::hypot(ex, ey);
    const double s = area > 0 ? 1.0 : -1.0;
    InjEdge e{a[0], a[1], b[0], b[1], s * ey / l, -s * ex / l, size};
    e.body = 0;
    e.vert = int(k);
    return e;
}

AmrConfig config(double g1, double g2, int levels = LEVELS) {
    AmrConfig cfg;
    cfg.blockC = BC;
    cfg.maxLevels = levels;
    cfg.cutCell = true;
    cfg.cutCellO2 = true;
    cfg.reflux = true;
    cfg.subcycle = levels > 1;
    cfg.regridEvery = 2;
    cfg.tagThreshold = Real(0.05);
    cfg.species = true;
    cfg.gamma1 = Real(g1);
    cfg.gamma2 = Real(g2);
    cfg.weno = WENO;
    return cfg;
}

// Largest gap between the two hierarchies over the cells the levels own:
// density and energy (relative), phi (relative to the density), Gamma.
struct Gap {
    double state = 0, scal = 0;
    double pErr = 0; // GPU: max |p - 1| over the fluid cells
    bool same = true;
};
Gap compare(AmrML& cpu, AmrGpuMLCut& gpu) {
    Gap r;
    const int levels = cpu.numLevels();
    const auto cell = [&](const Cons& u, Real phi, Real Gm, const Cons& v,
                          const Cons& s, Real vol) {
        const double rho = std::max(std::fabs(double(u.rho)), 1e-3);
        r.state = std::max({r.state,
                            std::fabs(double(u.rho) - double(v.rho)) / rho,
                            std::fabs(double(u.E) - double(v.E)) /
                                std::max(std::fabs(double(u.E)), 1e-3)});
        r.scal = std::max({r.scal,
                           std::fabs(double(phi) - double(s.rho)) / rho,
                           std::fabs(double(Gm) - double(s.mx)) / double(Gm)});
        if (vol > Real(1e-9))
            r.pErr = std::max(r.pErr,
                              std::fabs(double(toPrimG(v, s.mx).p) - 1));
    };
    const GridRef gb = gpu.coarseRef();
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            if (levels > 1 && cpu.covered(1, (i - NG) / BC, (j - NG) / BC))
                continue;
            const std::size_t id = cpu.base.idx(i, j);
            cell(cpu.base.q[id], cpu.basePhi()[id], cpu.baseGm()[id],
                 gb.at(i, j), gpu.baseScalars()[id],
                 gpu.baseGeo().at(i, j).vol);
        }
    for (int l = 1; l < levels; ++l) {
        const auto& cp = cpu.level(l).patches;
        const auto& gp = gpu.level(l).patches;
        if (cp.size() != gp.size()) { r.same = false; continue; }
        for (std::size_t k = 0; k < cp.size(); ++k) {
            if (cp[k].ci0 != gp[k].ci0 || cp[k].cj0 != gp[k].cj0) {
                r.same = false;
                continue;
            }
            const GridRef g = gpu.patchRef(l, gp[k]);
            const Cons* S = gpu.patchScalars(l, gp[k]);
            const Grid& pg = cp[k].grid;
            for (int j = NG; j < NG + pg.ny; ++j)
                for (int i = NG; i < NG + pg.nx; ++i) {
                    const std::size_t id = pg.idx(i, j);
                    cell(pg.q[id], cp[k].phi[id], cp[k].Gmf[id], g.at(i, j),
                         S[id], gp[k].geo.at(i, j).vol);
                }
        }
    }
    return r;
}

template <class A>
void periodic(A& amr) {
    amr.fillPhysicalGhosts = [](auto& g, double) {
        fillPeriodicX(g);
        fillPeriodicY(g);
    };
    amr.fillPatchPhysical = [](auto&, double, unsigned) {};
}
template <class G>
void reflect(G& g, unsigned s) {
    if (s & SideLeft) fillReflectiveLeft(g);
    if (s & SideRight) fillReflectiveRight(g);
    if (s & SideBottom) fillReflectiveBottom(g);
    if (s & SideTop) fillReflectiveTop(g);
}

const Polygon BOX{{0.372, 0.381}, {0.612, 0.381}, {0.612, 0.621},
                  {0.372, 0.621}};

// ---- gate 1: moving box blowing gas 2 in gas 1 -----------------------------
bool blowingGate(MetalContext& ctx) {
    const double g1 = 1.4, g2 = 1.25, wx = 0.31, wy = 0.23, T = 0.08;
    AmrConfig cfg = config(g1, g2);
    cfg.periodicX = cfg.periodicY = true;
    const InjEdge e = edgeOf(BOX, 0); // bottom edge, blowing downwards
    const GasPair gas{Real(g1), Real(g2)};
    const auto wire = [&](auto& amr) {
        periodic(amr);
        amr.bodiesAt = [&](double t) {
            return std::vector<Polygon>{
                cutcell::translated(BOX, wx * t, wy * t)};
        };
        amr.injectEdges = {e};
        amr.injectState =
            Prim{Real(RHOE), Real(VN * e.nx), Real(VN * e.ny), Real(PE)};
        amr.injectY = Real(1);
        amr.init([&](Real, Real) { return toConsG({1, 0, 0, 1}, gas.Gamma(0)); },
                 [](Real, Real) { return Real(0); });
    };
    AmrML cpu(N, N, 0, 0, 1, 1, cfg);
    AmrGpuMLCut gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    wire(cpu);
    wire(gpu);
    gpu.ghostsCopyOrData = true; // periodic images
    double t = 0, s0c = 0, s0g = 0, m0g = 0, t0 = 0;
    Gap worst, worst4;
    int steps = 0;
    std::size_t fine = 0;
    while (t < T - 1e-12) {
        Real dt = std::min(cpu.maxStableDtAll(Real(0.4)),
                           Real(0.4 * double(cpu.base.dx) / (VN + 2.5)));
        if (t + double(dt) > T) dt = Real(T - t);
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
        if (++steps == 1) { // (the geometry exists from the first step on)
            s0c = cpu.totalSpeciesMass();
            s0g = gpu.totalSpeciesMass();
            m0g = gpu.totalMass();
            t0 = t;
        }
        const Gap g = compare(cpu, gpu);
        worst.state = std::max(worst.state, g.state);
        worst.scal = std::max(worst.scal, g.scal);
        worst.same = worst.same && g.same;
        if (steps == 4) worst4 = worst;
        fine = std::max(fine, gpu.patchCount(LEVELS - 1));
    }
    const double in = RHOE * VN * 0.24 * (t - t0);
    const double dc = cpu.totalSpeciesMass() - s0c;
    const double dg = gpu.totalSpeciesMass() - s0g;
    const double dm = gpu.totalMass() - m0g;
    const double eS = std::fabs(dg - in) / in, eM = std::fabs(dm - in) / in;
    const double eCG = std::fabs(dg - dc) / in;
    const auto st = gpu.movingStats();
    std::printf("gate 1 — moving box blowing gas 2 (gamma 1.25) in gas 1, 3 "
                "subcycled levels, %d steps, up to %zu finest patches: "
                "CPU/GPU state %.2e, scalars %.2e over the first 4 steps "
                "(gates 1e-5); %.2e, %.2e over the run (gates 1e-4); same "
                "hierarchy: %s; species mass in on the GPU %.6f (rho vn L t "
                "= %.6f, error %.1e; mass %.1e; gates 2e-3), against the CPU "
                "%.1e (gate 1e-5); predictor ghosts filled on the GPU "
                "%zu times, on the CPU %zu\n",
                steps, fine, worst4.state, worst4.scal, worst.state,
                worst.scal, worst.same ? "yes" : "NO", dg, in, eS, eM, eCG,
                st.gpuFills, st.cpuFills);
    return worst4.state < 1e-5 && worst4.scal < 1e-5 && worst.state < 1e-4 &&
           worst.scal < 1e-4 && worst.same && eS < 2e-3 && eM < 2e-3 &&
           eCG < 1e-5 && fine > 0 && st.gpuFills > 0 && st.cpuFills == 0;
}

// ---- gate 2: interface carried with a box ----------------------------------
struct IfaceRun {
    Gap worst;
    double drift;
    int steps;
    std::size_t fine;
    std::size_t gpuFills = 0, cpuFills = 0;
};
// `open`: 0, periodic domain; 1, four `farfield` sides on the gas moving
// with the box; 2, four `outflow` sides, box and gas at rest, a pressure
// pulse going round the box, through the interface and out.
IfaceRun interfaceRun(MetalContext& ctx, int levels, int open = 0) {
    const double g1 = 1.4, g2 = 1.2, T = open ? 0.4 : 0.25, wx = 0.4,
                 wy = 0.25;
    const double ux = open == 2 ? 0 : wx, uy = open == 2 ? 0 : wy;
    AmrConfig cfg = config(g1, g2, levels);
    cfg.periodicX = cfg.periodicY = !open;
    const GasPair gas{Real(g1), Real(g2)};
    // open sides: those of a case file (CaseDef), as the runner wires them
    CaseDef cd;
    if (open) {
        const std::string path = (std::filesystem::temp_directory_path() /
                                  "mm_body_species_gpu.ini").string();
        const std::string side =
            open == 1 ? "farfield far" : "outflow 1";
        std::ofstream(path)
            << "[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\nnx = "
            << N << "\nny = " << N
            << "\n[species]\ngamma1 = 1.4\ngamma2 = 1.2\n"
               "[state.far]\nrho = 1\nu = "
            << ux << "\nv = " << uy
            << "\np = 1\n[ic]\ndefault = far\n[bc]\nleft = " << side
            << "\nright = " << side << "\nbottom = " << side << "\ntop = "
            << side << "\n";
        cd = CaseDef::parse(Config::load(path));
    }
    // gas 2 (light) in the slab 0.5 < x < 0.9: one face goes through the box
    const auto Yat = [](Real x, Real) {
        return x > Real(0.5) && x < Real(0.9) ? Real(1) : Real(0);
    };
    const auto wire = [&](auto& amr) {
        if (!open) {
            periodic(amr);
        } else {
            amr.fillPhysicalGhosts = [&cd](auto& g, double t) {
                cd.fillGhosts(g, t);
            };
            amr.fillPatchPhysical = [&cd](auto& g, double t, unsigned sd) {
                cd.fillGhostSides(g, t, sd);
            };
            amr.fillSpeciesPhysical = [&cd](auto& g, Real* phi, Real* Gm,
                                            int st, double t, unsigned sd) {
                cd.fillGhostSidesSpecies(
                    g, t, sd,
                    [&](int i, int j) -> Real& {
                        return phi[std::size_t(st) * g.idx(i, j)];
                    },
                    [&](int i, int j) -> Real& {
                        return Gm[std::size_t(st) * g.idx(i, j)];
                    });
            };
        }
        amr.bodiesAt = [&](double t) {
            return std::vector<Polygon>{
                cutcell::translated(BOX, ux * t, uy * t)};
        };
        amr.init(
            [&](Real x, Real y) {
                const Real Y = Yat(x, y);
                // open == 2: a pressure pulse next to the box
                const double r2 = (double(x) - 0.2) * (double(x) - 0.2) +
                                  (double(y) - 0.25) * (double(y) - 0.25);
                const Real p = open == 2
                                   ? Real(1 + 0.2 * std::exp(-r2 / 0.0036))
                                   : Real(1);
                return toConsG(
                    {Y > 0 ? Real(0.5) : Real(1), Real(ux), Real(uy), p},
                    gas.Gamma(Y));
            },
            Yat);
    };
    AmrML cpu(N, N, 0, 0, 1, 1, cfg);
    AmrGpuMLCut gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    wire(cpu);
    wire(gpu);
    // sides built from the waves: the GPU cannot fill them (CPU fallback)
    gpu.ghostsCopyOrData = open ? cd.ghostsCopyOrData() : true;
    double t = 0, s0 = 0;
    Gap worst;
    int steps = 0;
    std::size_t fine = 0;
    while (t < T - 1e-12) {
        Real dt = cpu.maxStableDtAll(Real(0.4));
        if (t + double(dt) > T) dt = Real(T - t);
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
        if (++steps == 1) s0 = gpu.totalSpeciesMass();
        const Gap g = compare(cpu, gpu);
        worst.state = std::max(worst.state, g.state);
        worst.scal = std::max(worst.scal, g.scal);
        worst.pErr = std::max(worst.pErr, g.pErr);
        worst.same = worst.same && g.same;
        if (levels > 1) fine = std::max(fine, gpu.patchCount(levels - 1));
    }
    const auto cost = gpu.movingStats();
    return {worst, std::fabs(gpu.totalSpeciesMass() - s0) / s0, steps, fine,
            cost.gpuFills, cost.cpuFills};
}

// ---- gate 4: open sides ----------------------------------------------------
bool openGate(MetalContext& ctx) {
    const IfaceRun f = interfaceRun(ctx, LEVELS, 1);
    const IfaceRun o = interfaceRun(ctx, LEVELS, 2);
    std::printf("gate 4 — open sides, 3 subcycled levels: farfield, the "
                "gas, its interface and the box moving together, the "
                "interface leaving (%d steps, up to %zu finest patches): "
                "CPU/GPU state %.2e, scalars %.2e (gates 1e-4), same "
                "hierarchy: %s, on the GPU max |p - 1| %.2e (gate 1e-4)\n"
                "         outflow, box and gas at rest, a pressure pulse "
                "going round the box, through the interface and out (%d "
                "steps, %zu finest patches): CPU/GPU state %.2e, scalars "
                "%.2e (gates 1e-4), same hierarchy: %s; ghost fills between "
                "the stages GPU/CPU: %zu/%zu (the CPU fills the sides built "
                "from the waves)\n",
                f.steps, f.fine, f.worst.state, f.worst.scal,
                f.worst.same ? "yes" : "NO", f.worst.pErr, o.steps, o.fine,
                o.worst.state, o.worst.scal, o.worst.same ? "yes" : "NO",
                o.gpuFills, o.cpuFills);
    const auto ok = [](const IfaceRun& r) {
        return r.worst.state < 1e-4 && r.worst.scal < 1e-4 && r.worst.same &&
               r.fine > 0;
    };
    return ok(f) && ok(o) && f.worst.pErr < 1e-4 && o.cpuFills > 0 &&
           o.gpuFills == 0;
}
bool interfaceGate(MetalContext& ctx) {
    const IfaceRun a = interfaceRun(ctx, LEVELS);
    // one level: the leaves reach the periodic sides, so the ghosts of the
    // base grid (state and scalars, filled on the GPU) are what is tested
    const IfaceRun b = interfaceRun(ctx, 1);
    std::printf("gate 2 — interface carried with a box, 3 subcycled levels, "
                "%d steps, up to %zu finest patches: CPU/GPU state %.2e, "
                "scalars %.2e (gates 1e-4), same hierarchy: %s; on the GPU "
                "max |p - 1| %.2e (gate 2e-5), species mass drift %.2e "
                "(gate 5e-6)\n"
                "         the same on one level (%d steps): CPU/GPU state "
                "%.2e, scalars %.2e (gates 1e-4), max |p - 1| %.2e, species "
                "mass drift %.2e\n",
                a.steps, a.fine, a.worst.state, a.worst.scal,
                a.worst.same ? "yes" : "NO", a.worst.pErr, a.drift, b.steps,
                b.worst.state, b.worst.scal, b.worst.pErr, b.drift);
    const auto ok = [](const IfaceRun& r) {
        return r.worst.state < 1e-4 && r.worst.scal < 1e-4 && r.worst.same &&
               r.worst.pErr < 2e-5 && r.drift < 5e-6;
    };
    return ok(a) && ok(b) && a.fine > 0;
}

bool wenoGate(MetalContext& ctx) {
    WENO = true;
    const IfaceRun a = interfaceRun(ctx, LEVELS);
    WENO = false;
    std::printf("gate 5 — WENO5 away from the bodies, interface carried with "
                "a box, 3 subcycled levels, %d steps, up to %zu finest "
                "patches: CPU/GPU state %.2e, scalars %.2e (gates 1e-4), "
                "same hierarchy: %s; on the GPU max |p - 1| %.2e (gate "
                "5e-6), species mass drift %.2e (gate 5e-6)\n",
                a.steps, a.fine, a.worst.state, a.worst.scal,
                a.worst.same ? "yes" : "NO", a.worst.pErr, a.drift);
    return a.worst.state < 1e-4 && a.worst.scal < 1e-4 && a.worst.same &&
           a.worst.pErr < 5e-6 && a.drift < 5e-6 && a.fine > 0;
}

// ---- gate 3: free body driven by a jet of gas 2 ----------------------------
bool freeGate(MetalContext& ctx) {
    const double g1 = 1.4, g2 = 1.25;
    AmrConfig cfg = config(g1, g2);
    cfg.regridEvery = 4;
    const Polygon P{{0.40, 0.42}, {0.60, 0.42}, {0.60, 0.62}, {0.40, 0.62}};
    const InjEdge e = edgeOf(P, 0);
    const Prim inj{Real(RHOE), Real(VN * e.nx), Real(VN * e.ny), Real(PE)};
    const unsigned all = SideLeft | SideRight | SideBottom | SideTop;
    const GasPair gas{Real(g1), Real(g2)};
    BodyDynamics dc, dg, dh; // CPU, GPU, GPU with the CPU ghost fill
    for (BodyDynamics* d : {&dc, &dg, &dh}) {
        BodyDynamics::Body b;
        b.rest = P;
        b.free = true;
        b.mass = 0.5;
        b.axisX = false;
        d->bodies.push_back(b);
    }
    const auto wire = [&](auto& amr, BodyDynamics& d) {
        amr.bodiesAt = [&d](double t) { return d.at(t); };
        amr.injectEdges = {e};
        amr.injectState = inj;
        amr.injectY = Real(1);
        amr.fillPhysicalGhosts = [all](auto& g, double) { reflect(g, all); };
        amr.fillPatchPhysical = [](auto& g, double, unsigned s) {
            reflect(g, s);
        };
        // a layer of gas 2 along the floor, and the whole gas sliding
        // towards a side wall: the composition next to the walls changes
        // from the first step on, under fine patches (what the ghost fill of
        // the scalars has to follow)
        const auto Yat = [](Real, Real y) {
            return y < Real(0.25) ? Real(1) : Real(0);
        };
        amr.init(
            [&](Real x, Real y) {
                const Real Y = Yat(x, y);
                return toConsG({Y > 0 ? Real(0.6) : Real(1), Real(0.3), 0, 1},
                               gas.Gamma(Y));
            },
            Yat);
    };
    AmrML cpu(N, N, 0, 0, 1, 1, cfg);
    AmrGpuMLCut gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    AmrGpuMLCut ref(ctx, N, N, 0, 0, 1, 1, cfg);
    wire(cpu, dc);
    wire(gpu, dg);
    wire(ref, dh);
    gpu.ghostsCopyOrData = true; // reflective walls only
    ref.ghostsCopyOrData = true;
    ref.mvCpuGhosts = true;
    const double m0 = gpu.totalMass(), M0 = dg.bodies[0].mass;
    const double sp0 = gpu.totalSpeciesMass();
    double t = 0, eTraj = 0;
    Gap worst, worst4;
    std::size_t diff = 0, fine = 0;
    int steps = 0;
    while (t < 0.08) {
        const Real dt = Real(0.4) * cpu.base.dx / Real(VN + 2.5 + 1.0);
        cpu.step(dt, t);
        gpu.step(dt, t);
        ref.step(dt, t);
        t += double(dt);
        ++steps;
        dc.advance(t, dc.loads(cpu, t, {e}, inj));
        dg.advance(t, dg.loads(gpu, t, {e}, inj));
        dh.advance(t, dh.loads(ref, t, {e}, inj));
        const BodyDynamics::Body& a = dc.bodies[0];
        const BodyDynamics::Body& b = dg.bodies[0];
        eTraj = std::max({eTraj,
                          std::hypot(a.vx - b.vx, a.vy - b.vy) /
                              std::max(std::hypot(a.vx, a.vy), 1e-3),
                          std::hypot(a.ox - b.ox, a.oy - b.oy) /
                              std::max(std::hypot(a.ox, a.oy), 1e-3)});
        const Gap g = compare(cpu, gpu);
        worst.state = std::max(worst.state, g.state);
        worst.scal = std::max(worst.scal, g.scal);
        worst.same = worst.same && g.same;
        if (steps == 4) worst4 = worst;
        fine = std::max(fine, gpu.patchCount(LEVELS - 1));
        // GPU fill of the predictor ghosts against the CPU fill: same bits
        const std::size_t nb = std::size_t(N + 2 * NG) * (N + 2 * NG);
        const auto bits = [&](const Cons* x, const Cons* y, std::size_t n) {
            for (std::size_t k = 0; k < n; ++k)
                if (std::memcmp(&x[k], &y[k], sizeof(Cons)) != 0) ++diff;
        };
        bits(gpu.coarseRef().q, ref.coarseRef().q, nb);
        bits(gpu.baseScalars(), ref.baseScalars(), nb);
        for (int l = 1; l < LEVELS; ++l) {
            const auto& gp = gpu.level(l).patches;
            const auto& rp = ref.level(l).patches;
            if (gp.size() != rp.size()) { ++diff; continue; }
            const std::size_t np =
                std::size_t(2 * BC + 2 * NG) * (2 * BC + 2 * NG);
            for (std::size_t k = 0; k < gp.size(); ++k) {
                bits(gpu.patchRef(l, gp[k]).q, ref.patchRef(l, rp[k]).q, np);
                bits(gpu.patchScalars(l, gp[k]), ref.patchScalars(l, rp[k]),
                     np);
            }
        }
    }
    const BodyDynamics::Body& B = dg.bodies[0];
    const double lost = M0 - B.mass;
    const double eMass = std::fabs((gpu.totalMass() - m0) - lost) / lost;
    const double eSp =
        std::fabs((gpu.totalSpeciesMass() - sp0) - lost) / lost;
    const auto sg = gpu.movingStats(), sr = ref.movingStats();
    std::printf("gate 3 — free box driven by its jet of gas 2 (gamma 1.25), "
                "reflective walls, layer of gas 2 on the floor, %d steps, up to %zu finest patches: speed "
                "%.4f, travel %.4f; CPU/GPU trajectories %.2e (gate 1e-5), "
                "state %.2e, scalars %.2e over the first 4 steps (gates "
                "1e-5), %.2e, %.2e over the run (gates 1e-4), same "
                "hierarchy: %s; fluid + body mass off by %.1e of the mass "
                "blown, species mass by %.1e (gates 1e-5); ghosts filled on "
                "the GPU (%zu fills) against the CPU fill (%zu): %zu values "
                "differ (gate 0)\n",
                steps, fine, std::hypot(B.vx, B.vy), std::hypot(B.ox, B.oy),
                eTraj, worst4.state, worst4.scal, worst.state, worst.scal,
                worst.same ? "yes" : "NO", eMass, eSp, sg.gpuFills,
                sr.cpuFills, diff);
    return eTraj < 1e-5 && worst4.state < 1e-5 && worst4.scal < 1e-5 &&
           worst.state < 1e-4 && worst.scal < 1e-4 && worst.same &&
           eMass < 1e-5 && eSp < 1e-5 && diff == 0 && sg.gpuFills > 0 &&
           sg.cpuFills == 0 && sr.gpuFills == 0 && fine > 0 &&
           std::hypot(B.vx, B.vy) > 0.3;
}

} // namespace

int main() {
    MetalContext ctx;
    bool ok = blowingGate(ctx);
    ok = interfaceGate(ctx) && ok;
    ok = freeGate(ctx) && ok;
    ok = openGate(ctx) && ok;
    ok = wenoGate(ctx) && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
