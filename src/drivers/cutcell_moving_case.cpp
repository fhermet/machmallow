// Moving cut cells, increment 6: the declarative path. `velocity.N` (and
// `ramp.N`) in [solid] turn a region into a body in prescribed translation;
// this gate runs the shipped cases through the chain of the runner
// (Config -> CaseDef::bodiesAt -> AmrGpuMLCut) and checks them on exact
// solutions:
//   1. the grammar: displacement law of a ramped start, rejected inputs;
//   2. cases/piston_moving.ini: shock and expansion plateaus (exact Riemann
//      piston problem);
//   3. cases/train_tunnel_entry.ini at half resolution: nothing reaches the
//      tunnel before the sound of the train does; across the moving nose, in
//      the train frame, the flow conserves mass and total enthalpy between
//      the section ahead and the annulus; the wave ahead is a simple wave.
//      Cost counters: GPU synchronisations per level stage, units advanced
//      without geometry;
//   4. the state ghosts between the two stages filled on the GPU give the
//      same bits as the CPU fill (every kind of side the GPU handles), and a
//      side it cannot handle keeps the CPU fill.
//   5. a concave `polygon` body carried by a uniform flow leaves it uniform.

#include "amr/AmrGpuMLCut.hpp"
#include "backend/metal/MetalContext.hpp"
#include "cases/CaseDef.hpp"
#include "core/Config.hpp"
#include "physics/Euler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using namespace mm;

namespace {

const double G = double(GAMMA);

// f(grid, geo, i, j) on every cell of the composite (finest available data)
template <class F>
void forComposite(const AmrGpuMLCut& amr, int levels, int bc, F f) {
    const int nf = amr.fineCells();
    const GridRef b = amr.coarseRef();
    for (int j = 0; j < b.ny; ++j)
        for (int i = 0; i < b.nx; ++i)
            if (levels < 2 || !amr.covered(1, i / bc, j / bc))
                f(b, amr.baseGeo(), NG + i, NG + j);
    for (int l = 1; l < levels; ++l)
        for (const auto& p : amr.level(l).patches) {
            const GridRef g = amr.patchRef(l, p);
            for (int j = 0; j < nf; ++j)
                for (int i = 0; i < nf; ++i) {
                    const int gi = 2 * p.ci0 + i, gj = 2 * p.cj0 + j;
                    if (l < levels - 1 && amr.covered(l + 1, gi / bc, gj / bc))
                        continue;
                    f(g, p.geo, NG + i, NG + j);
                }
        }
}

// The time loop of the runner for a moving-body case; `probe(amr, t)` is
// called when t reaches each of `stops` (ascending, the last one = t_end).
struct Run {
    int levels = 2, bc = 8, steps = 0;
    AmrGpuMLCut::MovingStats cost; // cost counters of the moving path
};
Run runCase(MetalContext& ctx, const Config& cfg, const CaseDef& cd,
            const std::vector<double>& stops,
            const std::function<void(const AmrGpuMLCut&, const Run&, double)>&
                probe,
            bool cpuGhosts = false) {
    AmrConfig a;
    a.blockC = cfg.getInt("amr.block", 8);
    a.maxLevels = cfg.getInt("amr.levels", 2);
    a.tagThreshold = Real(cfg.getReal("amr.tag_threshold", 0.08));
    a.regridEvery = cfg.getInt("amr.regrid_every", 4);
    a.subcycle = cfg.getBool("amr.subcycle", false);
    a.reflux = true;
    a.periodicX = cd.periodicX;
    a.periodicY = cd.periodicY;
    a.cutCell = true;
    a.cutCellO2 = true;
    AmrGpuMLCut amr(ctx, cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, a);
    amr.mvCpuGhosts = cpuGhosts;
    amr.ghostsCopyOrData = cd.ghostsCopyOrData();
    amr.bodiesAt = [&cd](double t) { return cd.bodiesAt(t); };
    amr.fillPhysicalGhosts = [&cd](GridRef& g, double t) {
        cd.fillGhosts(g, t);
    };
    amr.fillPatchPhysical = [&cd](GridRef& g, double t, unsigned s) {
        cd.fillGhostSides(g, t, s);
    };
    amr.init([&](Real x, Real y) { return cd.state(x, y, 0); });

    Run r;
    r.levels = a.maxLevels;
    r.bc = a.blockC;
    const Real cfl = Real(cfg.getReal("cfl", 0.4));
    const double h = double(cd.lx) / cd.nx, w = cd.maxBodySpeed();
    double t = 0;
    for (const double stop : stops) {
        while (t < stop * (1 - 1e-9)) {
            Real dt = std::min(amr.maxStableDtAll(cfl), Real(stop - t));
            if (r.steps < 10) dt *= Real(0.3);
            if (w > 0) dt = std::min(dt, Real(0.5 * h / w));
            amr.step(dt, t);
            t += double(dt);
            ++r.steps;
        }
        probe(amr, r, t);
    }
    r.cost = amr.movingStats();
    return r;
}

// ---- 1. grammar ---------------------------------------------------------------
Config fromText(const std::string& text) {
    const std::string path =
        (std::filesystem::temp_directory_path() / "mm_cutcell_moving_case.ini")
            .string();
    std::ofstream(path) << text;
    return Config::load(path);
}
const char* kHead =
    "[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\nnx = 16\nny = 16\n"
    "[state.a]\nrho = 1\nu = 0\nv = 0\np = 1\n[ic]\ndefault = a\n"
    "[bc]\nleft = transmissive\nright = transmissive\n"
    "bottom = transmissive\ntop = transmissive\n";

bool grammar() {
    bool ok = true;
    // displacement law: at rest at 0, C1 at the end of the ramp, then uniform
    const double T = 8;
    const auto s = [&](double t) { return CaseDef::travel(t, T); };
    const double e0 = std::fabs(s(0)), e1 = std::fabs(s(T) - 0.5 * T),
                 e2 = std::fabs(s(2.5 * T) - 2.0 * T);
    const double d = 1e-5;
    const double v0 = (s(d) - s(0)) / d, vT = (s(T + d) - s(T - d)) / (2 * d),
                 vh = (s(0.5 * T + d) - s(0.5 * T - d)) / (2 * d);
    ok = ok && e0 < 1e-14 && e1 < 1e-12 && e2 < 1e-12 && std::fabs(v0) < 1e-8 &&
         std::fabs(vT - 1) < 1e-8 && std::fabs(vh - 0.5) < 1e-8 &&
         CaseDef::travel(3, 0) == 3;
    // bodies: one polygon per region, moved by vel * s(t)
    const CaseDef cd = CaseDef::parse(fromText(
        std::string(kHead) +
        "[solid]\nregion.1 = rect 0.2 0.4 0.1 0.3\n"
        "region.2 = triangle 0.6 0.6 0.8 0.6 0.7 0.8\n"
        "velocity.2 = 0.5 -0.25\nramp.2 = 2\n"));
    const auto b = cd.bodiesAt(3);          // s = 3 - 1 = 2
    ok = ok && cd.hasMovingSolids() && cd.movingSupported() && b.size() == 2 &&
         b[0].size() == 4 && b[1].size() == 3 &&
         std::fabs(b[0][0][0] - 0.2) < 1e-7 &&
         std::fabs(b[1][0][0] - 1.6) < 1e-6 &&
         std::fabs(b[1][0][1] - 0.1) < 1e-6 &&
         std::fabs(cd.maxBodySpeed() - std::hypot(0.5, 0.25)) < 1e-7;
    // rejected inputs
    const auto throws = [&](const std::string& solid) {
        try {
            CaseDef::parse(fromText(std::string(kHead) + solid));
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    const bool r1 = throws("[solid]\nregion.1 = rect 0 1 0 1\nramp.1 = 2\n");
    const bool r2 = throws("[solid]\nregion.1 = rect 0 1 0 1\nvelocity.1 = 3\n");
    const bool r3 = throws(
        "[solid]\nregion.1 = rect 0 1 0 1\nvelocity.1 = 1 0\nramp.1 = -1\n");
    const CaseDef circ = CaseDef::parse(fromText(
        std::string(kHead) +
        "[solid]\nregion.1 = circle 0.5 0.5 0.1\nvelocity.1 = 1 0\n"));
    ok = ok && r1 && r2 && r3 && circ.hasMovingSolids() &&
         !circ.movingSupported();
    std::printf("grammar: ramp law |s(0)| %.1e, |s(T) - T/2| %.1e, speed at "
                "0 / T/2 / T = %.3f / %.3f / %.3f; bodies and rejected inputs "
                "%s\n", e0, e1, v0, vh, vT, ok ? "ok" : "WRONG");
    return ok;
}

// ---- 2. piston ----------------------------------------------------------------
bool piston(MetalContext& ctx, const std::string& dir) {
    const Config cfg = Config::load(dir + "/piston_moving.ini");
    const CaseDef cd = CaseDef::parse(cfg);
    const auto b0 = cd.bodiesAt(0)[0], b1 = cd.bodiesAt(1)[0];
    const double w = b1[0][0] - b0[0][0];
    double xb = 1e30, xf = -1e30;
    for (const auto& v : b0) {
        xb = std::min(xb, v[0]);
        xf = std::max(xf, v[0]);
    }
    const Prim w0 = toPrim(cd.state(cd.x0, cd.y0, 0));
    const double p0 = double(w0.p), c0 = std::sqrt(G * p0 / double(w0.rho));
    double lo = 1, hi = 50; // exact shock: w(P) by bisection
    for (int it = 0; it < 200; ++it) {
        const double P = 0.5 * (lo + hi);
        const double u = c0 / G * (P - 1) *
                         std::sqrt((2 * G / (G + 1)) / (P + (G - 1) / (G + 1)));
        (u < w ? lo : hi) = P;
    }
    const double p2 = 0.5 * (lo + hi) * p0;
    const double Ws = c0 * std::sqrt(1 + (G + 1) / (2 * G) * (p2 / p0 - 1));
    const double c3 = c0 - 0.5 * (G - 1) * w;
    const double p3 = p0 * std::pow(c3 / c0, 2 * G / (G - 1));
    const double T = cfg.getReal("t_end", 1.6);

    double eF = 1, eB = 1;
    const Run r = runCase(ctx, cfg, cd, {T},
        [&](const AmrGpuMLCut& amr, const Run& run, double) {
            double sf = 0, nf = 0, sb = 0, nb = 0;
            forComposite(amr, run.levels, run.bc,
                [&](const GridRef& g, const cutcell::Geometry& geo, int i,
                    int j) {
                    const double k = double(geo.at(i, j).vol);
                    if (k <= 0) return;
                    const double x = double(g.xc(i));
                    const double p = double(toPrim(g.at(i, j)).p);
                    const double face = xf + w * T, shock = xf + Ws * T;
                    if (x > face + 0.25 * (shock - face) &&
                        x < shock - 0.25 * (shock - face)) {
                        sf += k * p; nf += k;
                    }
                    const double back = xb + w * T;
                    const double tail = xb + (0.5 * (G + 1) * w - c0) * T;
                    if (x > tail + 0.25 * (back - tail) &&
                        x < back - 0.25 * (back - tail)) {
                        sb += k * p; nb += k;
                    }
                });
            eF = std::fabs(sf / nf - p2) / (p2 - p0);
            eB = std::fabs(sb / nb - p3) / (p0 - p3);
        });
    std::printf("piston_moving.ini (%d steps): plateaus, as a fraction of the "
                "jump: shock %.3e, expansion %.3e\n", r.steps, eF, eB);
    return eF < 2e-3 && eB < 2e-3;
}

// ---- 3. tunnel entry ----------------------------------------------------------
bool tunnel(MetalContext& ctx, const std::string& dir) {
    Config cfg = Config::load(dir + "/train_tunnel_entry.ini");
    cfg.set("grid.nx", std::to_string(cfg.getInt("grid.nx", 0) / 2));
    cfg.set("grid.ny", std::to_string(cfg.getInt("grid.ny", 0) / 2));
    const CaseDef cd = CaseDef::parse(cfg);
    const double T = cfg.getReal("t_end", 40);

    // geometry of the case, read back from the bodies: train = every moving
    // region, tunnel = the static one
    const auto b0 = cd.bodiesAt(0), bT = cd.bodiesAt(T);
    double U = 0, nose0 = -1e30, noseT = -1e30, top = 0, portal = 1e30,
           roof = 1e30;
    for (std::size_t k = 0; k < b0.size(); ++k) {
        const bool moves = bT[k][0][0] != b0[k][0][0];
        for (std::size_t v = 0; v < b0[k].size(); ++v) {
            if (moves) {
                nose0 = std::max(nose0, b0[k][v][0]);
                noseT = std::max(noseT, bT[k][v][0]);
                top = std::max(top, b0[k][v][1]);
            } else {
                portal = std::min(portal, b0[k][v][0]);
                roof = std::min(roof, b0[k][v][1]);
            }
        }
    }
    U = cd.maxBodySpeed();
    const double beta = top / roof;
    const Prim w0 = toPrim(cd.state(cd.x0, cd.y0, 0));
    const double p0 = double(w0.p), rho0 = double(w0.rho);
    const double c0 = std::sqrt(G * p0 / rho0);

    // Reference plateau of the ideal quasi-1D model: gas velocity u1 behind
    // the simple wave such that the flow, steady and isentropic in the train
    // frame, leaves the annulus (1 - beta) at the ambient pressure.
    double lo = 0, hi = U;
    for (int it = 0; it < 200; ++it) {
        const double u1 = 0.5 * (lo + hi);
        const double c1 = c0 + 0.5 * (G - 1) * u1;
        const double rho1 = rho0 * std::pow(c1 / c0, 2 / (G - 1));
        const double v2 = rho1 * (U - u1) / (rho0 * (1 - beta));
        const double res = c1 * c1 / (G - 1) + 0.5 * (U - u1) * (U - u1) -
                           c0 * c0 / (G - 1) - 0.5 * v2 * v2;
        (res < 0 ? lo : hi) = u1;
    }
    const double cId = c0 + 0.5 * (G - 1) * 0.5 * (lo + hi);
    const double dpIdeal = p0 * (std::pow(cId / c0, 2 * G / (G - 1)) - 1);

    // (a) at tQuiet no sound emitted since t = 0 can have reached x > xQuiet
    const double tQuiet = 10, xQuiet = nose0 + c0 * tQuiet + 6;
    // (b) at t_end, two control sections of the tunnel, on base-grid faces:
    // "ahead" of the nose tip and in the "annulus" behind the nose ramp
    const double h = double(cd.lx) / cd.nx;
    const auto snap = [&](double x) { return std::round(x / h) * h; };
    struct Section {
        double xa, xb;
        double m = 0, mH = 0, vol = 0, p = 0, u = 0;   // sums over the cells
    };
    Section ahead{snap(noseT + 0.5 * roof), snap(noseT + 2.0 * roof)};
    Section annulus{snap(noseT - 5.0 * roof), snap(noseT - 2.0 * roof)};
    double quiet = 0;
    const Run r = runCase(ctx, cfg, cd, {tQuiet, T},
        [&](const AmrGpuMLCut& amr, const Run& run, double t) {
            forComposite(amr, run.levels, run.bc,
                [&](const GridRef& g, const cutcell::Geometry& geo, int i,
                    int j) {
                    const double k = double(geo.at(i, j).vol) * double(g.dx) *
                                     double(g.dy);
                    const double x = double(g.xc(i));
                    if (k <= 0 || double(g.yc(j)) > roof) return;
                    const Prim w = toPrim(g.at(i, j));
                    if (t < 0.5 * (tQuiet + T)) {
                        if (x > xQuiet)
                            quiet = std::max(
                                quiet, std::fabs(double(w.p) - p0) / p0);
                        return;
                    }
                    for (Section* s : {&ahead, &annulus}) {
                        if (x < s->xa || x > s->xb) continue;
                        // in the train frame the gas moves at u - U
                        const double rel = U - double(w.u);
                        const double flux = k * double(w.rho) * rel;
                        s->m += flux;
                        s->mH += flux * (G / (G - 1) * double(w.p) /
                                             double(w.rho) +
                                         0.5 * (rel * rel +
                                                double(w.v) * double(w.v)));
                        s->vol += k;
                        s->p += k * double(w.p);
                        s->u += k * double(w.u);
                    }
                });
        });
    // mass flow rate through each section (train frame), per unit span
    const double m1 = ahead.m / (ahead.xb - ahead.xa);
    const double m2 = annulus.m / (annulus.xb - annulus.xa);
    const double eMass = std::fabs(m1 - m2) / m1;
    // total enthalpy carried by that flow, against the kinetic energy the
    // gas gains through the contraction
    const double H1 = ahead.mH / ahead.m, H2 = annulus.mH / annulus.m;
    const double u1 = ahead.u / ahead.vol, u2 = annulus.u / annulus.vol;
    const double gain = 0.5 * ((U - u2) * (U - u2) - (U - u1) * (U - u1));
    const double eBern = std::fabs(H1 - H2) / gain;
    // simple compression wave ahead of the train: p(u) along the C+ family
    const double p1 = ahead.p / ahead.vol, p2 = annulus.p / annulus.vol;
    const double pWave =
        p0 * std::pow(1 + 0.5 * (G - 1) * u1 / c0, 2 * G / (G - 1));
    const double eWave = std::fabs(p1 - pWave) / (p1 - p0);
    std::printf(
        "train_tunnel_entry.ini at %dx%d (%d steps), blockage %.2f, Mach "
        "%.3f, portal at x = %.0f, nose at x = %.1f:\n"
        "  ahead of every sound wave at t = %.0f (x > %.0f): max |p - p0|/p0 "
        "= %.2e\n"
        "  across the nose at t = %.0f, in the train frame: mass flow rate "
        "%.5f ahead / %.5f in the annulus (gap %.2e), total enthalpy gap "
        "%.2e of the kinetic energy gained\n"
        "  compression wave ahead: dp/p0 = %.5f for u/c0 = %.5f, simple wave "
        "%.5f (error %.2e of the rise)\n"
        "  for reference: annulus at dp/p0 = %.5f; the ideal quasi-1D model "
        "(annulus at ambient pressure) gives %.5f ahead\n",
        cd.nx, cd.ny, r.steps, beta, U / c0, portal, noseT, tQuiet, xQuiet,
        quiet, T, m1, m2, eMass, eBern, (p1 - p0) / p0, u1 / c0,
        (pWave - p0) / p0, eWave, (p2 - p0) / p0, dpIdeal / p0);
    // Cost of the moving path, on counters (deterministic, unlike a timing):
    // one GPU synchronisation per level stage, plus one where cells are
    // uncovered or covered; and no geometry at all for the units (base grid,
    // patches) out of reach of the train.
    // (the ghosts between the two stages are filled on the GPU: a level step
    // is one synchronisation for its two stages)
    const double syncs = double(r.cost.syncs) / double(r.cost.stages);
    const double skip = double(r.cost.skipped) / double(r.cost.units);
    std::printf("  cost: %.2f GPU synchronisations per level stage (%zu "
                "stages), %.0f %% of the units advanced without rebuilding "
                "their geometry\n", syncs, r.cost.stages, 100 * skip);
    return quiet < 1e-6 && eMass < 2e-4 && eBern < 5e-3 && eWave < 2e-3 &&
           syncs < 0.8 && skip > 0.2 && r.cost.cpuFills == 0;
}

// ---- 4. ghost fill between the stages: GPU == CPU -------------------------------
// The state ghosts of the predictor are filled on the GPU from maps derived
// by probing the boundary conditions. Same bits as the CPU fill, with every
// kind of condition the GPU handles (copies with signs: transmissive,
// reflective, no-slip; content-independent: inflow) on the base grid and on
// subcycled patches; and with a condition it cannot handle (back pressure:
// the case says so, cf. CaseDef::ghostsCopyOrData) the fill stays on the CPU.
bool ghosts(MetalContext& ctx) {
    const auto text = [](const char* right) {
        return std::string(
                   "solid_method = cutcell\n[domain]\nx0 = 0\nx1 = 2\ny0 = 0\ny1 = 1\n"
                   "[grid]\nnx = 32\nny = 16\n"
                   "[state.a]\nrho = 1\nu = 0\nv = 0\np = 1\n"
                   "[state.in]\nrho = 1.2\nu = 0.3\nv = 0\np = 1.3\n"
                   "[ic]\ndefault = a\n"
                   "[bc]\nleft = inflow in\nbottom = reflective\n"
                   "top = noslip\nright = ") +
               right +
               "\n[solid]\n"
               "region.1 = rect 0.31 0.57 -1 0.23\n"
               "region.2 = triangle 0.57 0 0.57 0.23 0.68 0\n"
               "velocity.1 = 0.4 0\nvelocity.2 = 0.4 0\n"
               "[amr]\nlevels = 3\nblock = 8\nsubcycle = true\n"
               "tag_threshold = 0.01\nregrid_every = 2\n";
    };
    const auto run = [&](const char* right, bool cpu, std::vector<Cons>& out) {
        const Config cfg = fromText(text(right));
        const CaseDef cd = CaseDef::parse(cfg);
        return runCase(ctx, cfg, cd, {0.6},
            [&](const AmrGpuMLCut& amr, const Run& r, double) {
                forComposite(amr, r.levels, r.bc,
                    [&](const GridRef& g, const cutcell::Geometry&, int i,
                        int j) { out.push_back(g.at(i, j)); });
            }, cpu);
    };
    std::vector<Cons> a, b, c;
    const Run rg = run("transmissive", false, a);
    const Run rc = run("transmissive", true, b);
    const Run rb = run("backpressure 0 1 1 1", false, c);
    std::size_t diff = a.size() == b.size() ? 0 : 1;
    for (std::size_t k = 0; !diff && k < a.size(); ++k)
        if (std::memcmp(&a[k], &b[k], sizeof(Cons)) != 0) ++diff;
    std::printf(
        "ghost fill between the stages, 3 subcycled levels, inflow / "
        "reflective / no-slip / transmissive sides (%d steps, %zu cells): "
        "GPU vs CPU fill, cells that differ: %zu | fills GPU/CPU: %zu/%zu, "
        "forced CPU %zu/%zu, with a back-pressure side %zu/%zu\n",
        rg.steps, a.size(), diff, rg.cost.gpuFills, rg.cost.cpuFills,
        rc.cost.gpuFills, rc.cost.cpuFills, rb.cost.gpuFills,
        rb.cost.cpuFills);
    return diff == 0 && !a.empty() && rg.cost.gpuFills > 0 &&
           rg.cost.cpuFills == 0 && rc.cost.gpuFills == 0 &&
           rb.cost.cpuFills > 0 && rg.cost.syncs < rc.cost.syncs;
}

} // namespace

// ---- 5. polygon region, moving --------------------------------------------------
// A concave "polygon" body carried by a uniform flow (same velocity) must
// leave it uniform: geometry, covered / uncovered cells and wall work of a
// body given by its outline, through the declarative path.
bool polygonBody(MetalContext& ctx) {
    const double u = 0.3, v = 0.1;
    const Config cfg = fromText(
        "solid_method = cutcell\n[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n"
        "[grid]\nnx = 32\nny = 32\n"
        "[state.a]\nrho = 1.4\nu = 0.3\nv = 0.1\np = 1\n[ic]\ndefault = a\n"
        "[bc]\nleft = transmissive\nright = transmissive\n"
        "bottom = transmissive\ntop = transmissive\n"
        "[solid]\n"
        "region.1 = polygon 0.20 0.22 0.52 0.36 0.21 0.50 0.33 0.36\n"
        "velocity.1 = 0.3 0.1\n"
        "[amr]\nlevels = 3\nblock = 4\nsubcycle = true\n"
        "tag_threshold = 1e30\nregrid_every = 2\n");
    const CaseDef cd = CaseDef::parse(cfg);
    double err = 0;
    std::size_t cells = 0;
    const Run r = runCase(ctx, cfg, cd, {0.8},
        [&](const AmrGpuMLCut& amr, const Run& run, double) {
            forComposite(amr, run.levels, run.bc,
                [&](const GridRef& g, const cutcell::Geometry& geo, int i,
                    int j) {
                    if (geo.at(i, j).vol <= Real(1e-9)) return;
                    const Prim w = toPrim(g.at(i, j));
                    ++cells;
                    err = std::max({err, std::fabs(double(w.rho) - 1.4) / 1.4,
                                    std::fabs(double(w.u) - u),
                                    std::fabs(double(w.v) - v),
                                    std::fabs(double(w.p) - 1.0)});
                });
        });
    std::printf("concave polygon body carried by a uniform flow, 3 subcycled "
                "levels (%d steps, %zu fluid cells): max deviation %.3e\n",
                r.steps, cells, err);
    return err < 1e-5 && cells > 1000 && r.steps > 40;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : std::string("cases");
    MetalContext ctx;
    bool ok = true;
    ok = grammar() && ok;
    ok = piston(ctx, dir) && ok;
    ok = tunnel(ctx, dir) && ok;
    ok = ghosts(ctx) && ok;
    ok = polygonBody(ctx) && ok;
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
