// Validation of the declarative case system (CaseDef) against the
// historical C++ presets and exact solutions.
// Gates:
//   1. declarative Sod (parsed from cases/sod.ini) run on AMR: L1 vs the
//      exact Riemann solution matches the preset-era value
//   2. DMR ghost fill: CaseDef's analytic/segmented/reflective sides
//      reproduce dmr::fillGhosts cell for cell — any differing ghost must
//      sit on the moving front line (fp tie-break zone), nowhere else
//   3. declarative KH initial condition matches the analytic formula

#include "amr/Amr2.hpp"
#include "amr/AmrGpu.hpp"
#include "backend/metal/MetalContext.hpp"
#include "cases/CaseDef.hpp"
#include "cases/Dmr.hpp"
#include "core/Boundary.hpp"
#include "core/Config.hpp"
#include "numerics/ExactRiemann.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

using namespace mm;

bool gate1_sodL1() {
    const Config cfg = Config::load("cases/sod.ini");
    const CaseDef cd = CaseDef::parse(cfg);

    AmrConfig acfg;
    acfg.tagThreshold = Real(0.03);
    Amr2 amr(128, 32, cd.x0, cd.y0, cd.lx, cd.ly, acfg);
    amr.fillPhysicalGhosts = [&](Grid& g, double t) {
        cd.fillGhosts(g, t);
    };
    amr.fillPatchPhysical = [&](Grid& g, double t, unsigned s) {
        cd.fillGhostSides(g, t, s);
    };
    amr.init([&](Real x, Real y) { return cd.state(x, y, 0); });

    double t = 0;
    while (t < 0.2) {
        const Real dt =
            std::min(amr.maxStableDtAll(Real(0.4)), Real(0.2 - t));
        amr.step(dt, t);
        t += dt;
    }
    constexpr exact::State L = {1.0, 0.0, 1.0}, R = {0.125, 0.0, 0.1};
    double err = 0;
    for (int j = 0; j < 32; ++j)
        for (int i = 0; i < 128; ++i)
            if (!amr.covered(i / 8, j / 8)) {
                const Grid& g = amr.coarse;
                err += std::fabs(
                           double(toPrim(g.at(NG + i, NG + j)).rho) -
                           exact::sample(L, R, (g.xc(NG + i) - 0.5) / 0.2)
                               .rho) *
                       g.dx * g.dy;
            }
    for (const auto& p : amr.patches)
        for (int j = NG; j < NG + p.grid.ny; ++j)
            for (int i = NG; i < NG + p.grid.nx; ++i)
                err += std::fabs(
                           double(toPrim(p.grid.at(i, j)).rho) -
                           exact::sample(L, R,
                                         (p.grid.xc(i) - 0.5) / 0.2)
                               .rho) *
                       p.grid.dx * p.grid.dy;
    err /= 0.25;
    std::printf("gate 1 — declarative Sod on AMR: L1 = %.4e (gate "
                "2.4e-3)\n",
                err);
    return err < 2.4e-3;
}

bool gate2_dmrGhosts() {
    const Config cfg = Config::load("cases/dmr.ini");
    const CaseDef cd = CaseDef::parse(cfg);

    const int nx = 128, ny = 32;
    Grid a(nx, ny, 0, 0, 4, 1), b(nx, ny, 0, 0, 4, 1);
    for (int j = NG; j < NG + ny; ++j)
        for (int i = NG; i < NG + nx; ++i)
            a.at(i, j) = b.at(i, j) =
                dmr::behindShock(a.xc(i), a.yc(j), 0) ? dmr::POST
                                                      : dmr::PRE;
    const double t = 0.07;
    dmr::fillGhosts(a, t);
    cd.fillGhosts(b, t);

    int diff = 0, offFront = 0;
    for (int j = 0; j < a.toty(); ++j)
        for (int i = 0; i < a.totx(); ++i) {
            if (j >= NG && j < NG + ny && i >= NG && i < NG + nx)
                continue; // ghosts only
            const Real* pa = &a.at(i, j).rho;
            const Real* pb = &b.at(i, j).rho;
            bool same = true;
            for (int k = 0; k < NVARS; ++k)
                same = same && pa[k] == pb[k];
            if (same) continue;
            ++diff;
            // distance to the moving front line x = xw + (y+20t)/sqrt(3)
            const double xs =
                1.0 / 6.0 + (double(a.yc(j)) + 20.0 * t) / std::sqrt(3.0);
            if (std::fabs(double(a.xc(i)) - xs) > 2 * double(a.dx))
                ++offFront;
        }
    std::printf("gate 2 — DMR ghosts CaseDef vs preset: %d differing "
                "cells, %d away from the front (gate 0)\n",
                diff, offFront);
    return offFront == 0;
}

bool gate3_khIc() {
    const Config cfg = Config::load("cases/kh.ini");
    const CaseDef cd = CaseDef::parse(cfg);

    double maxd = 0;
    for (int j = 0; j < 64; ++j)
        for (int i = 0; i < 64; ++i) {
            const Real x = Real((i + 0.5) / 64), y = Real((j + 0.5) / 64);
            const bool band = std::fabs(y - Real(0.5)) < Real(0.25);
            const Cons want =
                toCons({band ? Real(2) : Real(1),
                        band ? Real(0.25) : Real(-0.25),
                        Real(0.01 * std::sin(4 * M_PI * double(x))),
                        Real(2.5)});
            const Cons got = cd.state(x, y, 0);
            const Real* pw = &want.rho;
            const Real* pg = &got.rho;
            for (int k = 0; k < NVARS; ++k)
                maxd = std::max(maxd,
                                double(std::fabs(pw[k] - pg[k])));
        }
    std::printf("gate 3 — declarative KH IC vs analytic: max |diff| = "
                "%.3e (gate 1e-6)\n",
                maxd);
    return maxd < 1e-6;
}

bool gate4_rankineHugoniot() {
    // bubble.ini derives its post-shock state (Mach 1.22 into rho = 1.4,
    // p = 1 at rest — the Haas & Sturtevant shock); reference values
    // computed by hand.
    const Config cfg = Config::load("cases/bubble.ini");
    const CaseDef cd = CaseDef::parse(cfg);
    Prim post{};
    Real speed = 0;
    for (const auto& s : cd.listStates())
        if (s.shockSpeed != 0) {
            post = s.w;
            speed = s.shockSpeed;
        }
    const double e =
        std::max({std::fabs(double(post.rho) - 1.9269096),
                  std::fabs(double(post.u) - 0.3336066),
                  std::fabs(double(post.p) - 1.5698000),
                  std::fabs(double(speed) - 1.22)});
    std::printf("gate 4 — Rankine-Hugoniot state (Ms=1.22): max |diff| = "
                "%.3e (gate 1e-5)\n",
                e);
    return e < 1e-5;
}

bool gate5_freeFall() {
    // Uniform gas under gravity, no gradients: only the split source
    // acts, so v(t) = g*t and E(t) = E0 + rho*v^2/2 to fp32 precision.
    AmrConfig cfg;
    cfg.tagThreshold = Real(1e30);
    cfg.gy = Real(-0.1);
    Amr2 amr(32, 32, 0, 0, 1, 1, cfg);
    amr.fillPhysicalGhosts = [](Grid& g, double) {
        fillTransmissiveLeft(g);
        fillTransmissiveRight(g);
        fillTransmissiveBottom(g);
        fillTransmissiveTop(g);
    };
    amr.init([](Real, Real) { return toCons({Real(1), 0, 0, Real(1)}); });

    const double E0 = double(amr.coarse.at(NG, NG).E);
    double t = 0;
    for (int s = 0; s < 50; ++s) {
        const Real dt = amr.maxStableDtAll(Real(0.4));
        amr.step(dt, t);
        t += dt;
    }
    const Cons q = amr.coarse.at(NG + 16, NG + 16);
    const double vWant = -0.1 * t;
    const double eWant = E0 + 0.5 * vWant * vWant; // rho = 1
    const double err = std::max(std::fabs(double(q.my) - vWant),
                                std::fabs(double(q.E) - eWant));
    std::printf("gate 5 — free fall under gravity, 50 steps: max |diff| "
                "= %.3e (gate 1e-5)\n",
                err);
    return err < 1e-5;
}

bool gate6_gravityGpuParity() {
    // RT-like stratified setup, CPU vs GPU lock-step with gravity on.
    MetalContext ctx;
    AmrConfig cfg;
    cfg.tagThreshold = Real(0.04);
    cfg.gy = Real(-0.1);
    cfg.periodicX = true;
    const auto ic = [](Real x, Real y) {
        Prim w{y > Real(0.75) ? Real(2) : Real(1), 0,
               Real(0.01 * std::sin(2 * M_PI * double(x) / 0.5) *
                    std::exp(-std::pow((double(y) - 0.75) / 0.05, 2))),
               Real(2.5)};
        w.p += w.rho * Real(-0.1) * (y - Real(0.75));
        return toCons(w);
    };
    const auto bc = [](auto& g, double) {
        fillPeriodicX(g);
        fillReflectiveBottom(g);
        fillReflectiveTop(g);
    };
    Amr2 cpu(32, 96, 0, 0, Real(0.5), Real(1.5), cfg);
    AmrGpu gpu(ctx, 32, 96, 0, 0, Real(0.5), Real(1.5), cfg);
    cpu.fillPhysicalGhosts = bc;
    gpu.fillPhysicalGhosts = bc;
    cpu.init(ic);
    gpu.init(ic);

    double t = 0;
    for (int s = 0; s < 30; ++s) {
        const Real dt = cpu.maxStableDtAll(Real(0.4));
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += dt;
    }
    const GridRef g = gpu.coarseRef();
    double maxRel = 0;
    for (int j = NG; j < NG + 96; ++j)
        for (int i = NG; i < NG + 32; ++i) {
            const Real* pa = &cpu.coarse.at(i, j).rho;
            const Real* pb = &g.at(i, j).rho;
            for (int k = 0; k < NVARS; ++k)
                maxRel = std::max(maxRel,
                                  std::fabs(double(pa[k]) - pb[k]) /
                                      (std::fabs(double(pa[k])) + 1e-3));
        }
    // Near hydrostatic balance my ~ 0 everywhere, so the relative
    // metric divides fp32-level absolute differences (~3e-7) by the
    // 1e-3 floor — 1e-3 here is the roundoff regime, not a bug.
    std::printf("gate 6 — gravity CPU/GPU lock-step, 30 steps: max rel "
                "diff = %.3e (gate 1e-3), patches %zu | %zu\n",
                maxRel, cpu.patches.size(), gpu.patches.size());
    return maxRel < 1e-3 && cpu.patches.size() == gpu.patches.size();
}

} // namespace

// ---- gate 7: polygon solid regions --------------------------------------------
// "polygon x1 y1 ... xn yn" in [solid]: exact cut-cell moments whatever the
// orientation, same geometry as the rect + triangle assembly it replaces,
// Region::inside consistent with the moments, translation as a moving body,
// and malformed polygons rejected.
bool gate7_polygon() {
    const auto parse = [](const std::string& solid) {
        const std::string path = "/tmp/mm_casedef_polygon.ini";
        std::FILE* f = std::fopen(path.c_str(), "w");
        std::fputs(("[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\n"
                    "nx = 16\nny = 16\n[state.a]\nrho = 1\nu = 0\nv = 0\n"
                    "p = 1\n[ic]\ndefault = a\n[bc]\nleft = transmissive\n"
                    "right = transmissive\nbottom = transmissive\n"
                    "top = transmissive\n[solid]\n" + solid).c_str(), f);
        std::fclose(f);
        return CaseDef::parse(Config::load(path));
    };
    const int N = 64;
    const double h = 1.0 / N;
    // concave arrow, both orientations: area and agreement
    const CaseDef ccw = parse(
        "region.1 = polygon 0.2 0.2 0.8 0.5 0.2 0.8 0.45 0.5\n");
    const CaseDef cw = parse(
        "region.1 = polygon 0.2 0.2 0.45 0.5 0.2 0.8 0.8 0.5\n");
    const double exact = 0.5 * std::fabs(
        (0.2 * 0.5 - 0.8 * 0.2) + (0.8 * 0.8 - 0.2 * 0.5) +
        (0.2 * 0.5 - 0.45 * 0.8) + (0.45 * 0.2 - 0.2 * 0.5));
    double area = 0, dOrient = 0;
    long badInside = 0;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            const double x0 = i * h, y0 = j * h;
            const CellMoments a = ccw.cutCellMoments(x0, x0 + h, y0, y0 + h);
            const CellMoments b = cw.cutCellMoments(x0, x0 + h, y0, y0 + h);
            area += (1 - double(a.vol)) * h * h;
            dOrient = std::max({dOrient, std::fabs(double(a.vol - b.vol)),
                                std::fabs(double(a.apXlo - b.apXlo)),
                                std::fabs(double(a.apYlo - b.apYlo))});
            const bool in = ccw.solidAt(Real(x0 + 0.5 * h), Real(y0 + 0.5 * h));
            if ((a.vol <= 0 && !in) || (a.vol >= 1 && in)) ++badInside;
        }
    const double eArea = std::fabs(area - exact);
    // one polygon == the touching rect + triangle pieces it replaces
    const CaseDef one = parse(
        "region.1 = polygon 0.25 0 0.4375 0.3 0.8125 0.3 0.8125 -1 "
        "0.25 -1\n");
    const CaseDef many = parse(
        "region.1 = triangle 0.25 0 0.4375 0 0.4375 0.3\n"
        "region.2 = rect 0.4375 0.8125 -1 0.3\n"
        "region.3 = rect 0.25 0.4375 -1 0\n");
    // Same volumes everywhere, same apertures away from the junction of the
    // pieces. ON the junction face (x = 0.4375, where the triangle and the
    // rect both end at y = 0.3) the assembly counts the solid part of the
    // face twice; the single polygon has the exact aperture there.
    double dPieces = 0, eJunction = 1;
    long apOff = 0;
    for (int j = -2; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            const double x0 = i * h, y0 = j * h;
            const CellMoments a = one.cutCellMoments(x0, x0 + h, y0, y0 + h);
            const CellMoments b = many.cutCellMoments(x0, x0 + h, y0, y0 + h);
            dPieces = std::max(dPieces, std::fabs(double(a.vol - b.vol)));
            const double dAp =
                std::max({std::fabs(double(a.apXlo - b.apXlo)),
                          std::fabs(double(a.apXhi - b.apXhi)),
                          std::fabs(double(a.apYlo - b.apYlo)),
                          std::fabs(double(a.apYhi - b.apYhi))});
            const bool junction = std::fabs(x0 - 0.4375) < 1e-9 ||
                                  std::fabs(x0 + h - 0.4375) < 1e-9;
            if (dAp > 1e-6 && !junction) ++apOff;
            if (i == 27 && j == 19) // face x = 0.4375, y in [0.296875, 0.3125]
                eJunction = std::fabs(double(a.apXhi) - (0.3125 - 0.3) / h);
        }
    // moving body: the polygon translated, vertex for vertex
    const CaseDef mv = parse(
        "region.1 = polygon 0.2 0.2 0.8 0.5 0.2 0.8 0.45 0.5\n"
        "velocity.1 = 0.5 -0.25\n");
    const auto b0 = mv.bodiesAt(0), b2 = mv.bodiesAt(2);
    bool moved = mv.hasMovingSolids() && mv.movingSupported() &&
                 mv.cutCellSupported() && b2.size() == 1 && b2[0].size() == 4;
    for (std::size_t k = 0; moved && k < 4; ++k)
        moved = std::fabs(b2[0][k][0] - b0[0][k][0] - 1.0) < 1e-6 &&
                std::fabs(b2[0][k][1] - b0[0][k][1] + 0.5) < 1e-6;
    // rejected
    const auto throws = [&](const char* solid) {
        try { parse(solid); } catch (const std::exception&) { return true; }
        return false;
    };
    const bool rej =
        throws("region.1 = polygon 0.2 0.2 0.8 0.5\n") &&            // 2 pts
        throws("region.1 = polygon 0.2 0.2 0.8 0.5 0.2\n") &&        // odd
        throws("region.1 = polygon 0 0 1 1 1 0 0 1\n") &&            // bow tie
        throws("region.1 = polygon 0 0 1 0 1 0 0 1\n") &&            // repeat
        throws("region.1 = polygon 0 0 0.5 0.5 1 1\n") &&            // flat
        throws("region.1 = polygon 0 0 1 0 0.5 0 0.5 1\n");          // fold
    const bool ok = eArea < 1e-5 && dOrient < 1e-6 && dPieces < 1e-6 &&
                    apOff == 0 && eJunction < 1e-6 && badInside == 0 &&
                    moved && rej;
    std::printf("gate 7 (polygon regions): area error %.2e, CW vs CCW %.2e, "
                "one polygon vs rect+triangle pieces: volumes %.2e, "
                "apertures differing away from the junction %ld, exact "
                "aperture on the junction face %.2e; inside() "
                "mismatches %ld, moving %s, malformed rejected %s -> %s\n",
                eArea, dOrient, dPieces, apOff, eJunction, badInside, moved ? "ok" : "WRONG",
                rej ? "yes" : "NO", ok ? "PASS" : "FAIL");
    return ok;
}

// ---- gate 8: injection through edges of a solid region --------------------------
// "inject.N = EDGE [EDGE ...] STATE": the edges and their outward normals
// whatever the orientation of the outline, the injected state, and the
// malformed inputs rejected.
bool gate8_inject() {
    const auto parse = [](const std::string& solid) {
        const std::string path = "/tmp/mm_casedef_inject.ini";
        std::FILE* f = std::fopen(path.c_str(), "w");
        std::fputs(("[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\n"
                    "nx = 16\nny = 16\n[state.a]\nrho = 1\nu = 0\nv = 0\n"
                    "p = 1\n[state.jet]\nrho = 0.5\nu = 0\nv = -3\np = 2\n"
                    "[state.other]\nrho = 0.7\nu = 0\nv = -3\np = 2\n"
                    "[ic]\ndefault = a\n[bc]\nleft = transmissive\n"
                    "right = transmissive\nbottom = transmissive\n"
                    "top = transmissive\n[solid]\n" + solid).c_str(), f);
        std::fclose(f);
        return CaseDef::parse(Config::load(path));
    };
    // the same pentagon both ways: bottom edge, then the right side
    const CaseDef ccw = parse(
        "region.1 = polygon 0.4 0.3 0.6 0.3 0.6 0.6 0.5 0.8 0.4 0.6\n"
        "inject.1 = 1 2 jet\n");
    const CaseDef cw = parse(
        "region.1 = polygon 0.4 0.3 0.4 0.6 0.5 0.8 0.6 0.6 0.6 0.3\n"
        "inject.1 = 5 4 jet\n");
    const CaseDef rect = parse("region.1 = rect 0.4 0.6 0.3 0.6\n"
                               "inject.1 = 3 jet\n");
    bool ok = ccw.hasInjection() && ccw.injectEdges().size() == 2 &&
              cw.injectEdges().size() == 2 && rect.injectEdges().size() == 1;
    double eN = 1;
    if (ok) {
        const auto& a = ccw.injectEdges();
        const auto& b = cw.injectEdges();
        const auto& r = rect.injectEdges()[0];
        eN = std::max({std::fabs(a[0].nx), std::fabs(a[0].ny + 1),   // down
                       std::fabs(a[1].nx - 1), std::fabs(a[1].ny),   // right
                       std::fabs(b[0].nx), std::fabs(b[0].ny + 1),
                       std::fabs(b[1].nx - 1), std::fabs(b[1].ny),
                       std::fabs(r.nx), std::fabs(r.ny - 1),          // up
                       std::fabs(std::hypot(a[0].x1 - a[0].x0,
                                            a[0].y1 - a[0].y0) - 0.2),
                       std::fabs(a[0].size - 0.5)});
        const Prim w = ccw.injectState();
        ok = std::fabs(double(w.rho) - 0.5) < 1e-7 &&
             std::fabs(double(w.v) + 3) < 1e-7 && std::fabs(double(w.p) - 2) < 1e-7;
    }
    // two gases: the gas blown is the `gas` of the injected state
    const CaseDef hot = parse(
        "region.1 = rect 0.4 0.6 0.3 0.6\ninject.1 = 1 hot\n"
        "[species]\ngamma1 = 1.4\ngamma2 = 1.25\n"
        "[state.hot]\nrho = 0.5\nu = 0\nv = -3\np = 2\ngas = 2\n");
    ok = ok && ccw.injectY() == Real(0) && hot.injectY() == Real(1) &&
         hot.species();
    const auto throws = [&](const char* solid) {
        try { parse(solid); } catch (const std::exception&) { return true; }
        return false;
    };
    const char* P = "region.1 = polygon 0.4 0.3 0.6 0.3 0.6 0.6 0.4 0.6\n";
    const bool rej =
        throws((std::string(P) + "inject.1 = jet\n").c_str()) &&       // no edge
        throws((std::string(P) + "inject.1 = 5 jet\n").c_str()) &&     // 4 edges
        throws((std::string(P) + "inject.1 = 0 jet\n").c_str()) &&
        throws((std::string(P) + "inject.1 = 1 nope\n").c_str()) &&    // state
        throws("region.1 = circle 0.5 0.5 0.1\ninject.1 = 1 jet\n") &&
        throws((std::string(P) + "inject.1 = 1 jet\n"
                "region.2 = rect 0.1 0.2 0.1 0.2\ninject.2 = 1 other\n")
                   .c_str());                                          // 2 states
    // ignition ramp: from the [ic] default state (or a named one) to the jet
    const CaseDef rmp = parse(std::string(P) + "inject.1 = 1 jet\n"
                                               "inject_ramp.1 = 0.2\n");
    const CaseDef rmp2 = parse(std::string(P) + "inject.1 = 1 jet\n"
                                                "inject_ramp.1 = 0.2 other\n");
    const Prim r0 = rmp.injectStateAt(0), rh = rmp.injectStateAt(0.1),
               r1 = rmp.injectStateAt(0.2), q0 = rmp2.injectStateAt(0);
    const double eR = std::max(
        {std::fabs(double(r0.rho) - 1), std::fabs(double(r0.v)),
         std::fabs(double(r0.p) - 1), std::fabs(double(rh.rho) - 0.75),
         std::fabs(double(rh.v) + 1.5), std::fabs(double(rh.p) - 1.5),
         std::fabs(double(r1.rho) - 0.5), std::fabs(double(r1.v) + 3),
         std::fabs(double(q0.rho) - 0.7), std::fabs(double(q0.v) + 3),
         std::fabs(double(ccw.injectStateAt(0).v) + 3)}); // no ramp: at once
    const bool rejR =
        throws((std::string(P) + "inject_ramp.1 = 0.2\n").c_str()) &&
        throws((std::string(P) + "inject.1 = 1 jet\ninject_ramp.1 = -1\n")
                   .c_str()) &&
        throws((std::string(P) + "inject.1 = 1 jet\ninject_ramp.1 = 0.2 nope\n")
                   .c_str());
    // moving body: the pieces carry their region and their edge
    const CaseDef mv = parse("region.1 = rect 0.1 0.2 0.1 0.2\n" +
                             std::string("region.2 = polygon 0.4 0.3 0.6 0.3 "
                                         "0.6 0.6 0.4 0.6\n"
                                         "velocity.2 = 0 1\n"
                                         "inject.2 = 1 3 jet\n"));
    const bool mvOk = mv.injectEdges().size() == 2 &&
                      mv.injectEdges()[0].body == 1 &&
                      mv.injectEdges()[0].vert == 0 &&
                      mv.injectEdges()[1].body == 1 &&
                      mv.injectEdges()[1].vert == 2 && mv.hasMovingSolids();
    ok = ok && eN < 1e-6 && rej && !parse(P).hasInjection() && eR < 1e-6 &&
         rejR && mvOk;
    std::printf("gate 8 (inject.N on a moving region): body and edge of the "
                "pieces %s\n", mvOk ? "ok" : "WRONG");
    std::printf("gate 8 (inject_ramp.N): states at 0, T/2, T, error %.2e; "
                "malformed rejected %s\n", eR, rejR ? "yes" : "NO");
    std::printf("gate 8 (inject.N): edges and outward normals, both "
                "orientations and a rect, error %.2e; malformed rejected %s "
                "-> %s\n", eN, rej ? "yes" : "NO", ok ? "PASS" : "FAIL");
    return ok;
}

// "[solid] mass.N / hold.N / body_gravity": a free body (driven by the force
// of the fluid), its freedoms, its initial velocity; the hold on the pad
// released when the force beats the gravity; malformed inputs rejected.
bool gate9_freeBody() {
    const auto parse = [](const std::string& solid) {
        const std::string path = "/tmp/mm_casedef_free.ini";
        std::FILE* f = std::fopen(path.c_str(), "w");
        std::fputs(("[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\n"
                    "nx = 16\nny = 16\n[state.a]\nrho = 1\nu = 0\nv = 0\n"
                    "p = 1\n[ic]\ndefault = a\n[bc]\nleft = transmissive\n"
                    "right = transmissive\nbottom = transmissive\n"
                    "top = transmissive\n[solid]\n" + solid).c_str(), f);
        std::fclose(f);
        return CaseDef::parse(Config::load(path));
    };
    const auto throws = [&](const std::string& solid) {
        try { parse(solid); } catch (const std::exception&) { return true; }
        return false;
    };
    const std::string R = "region.1 = rect 0.1 0.2 0.1 0.2\n"
                          "region.2 = rect 0.4 0.6 0.3 0.6\n";
    const CaseDef cd = parse(R + "velocity.1 = 0.5 0\nmass.2 = 2 y\n"
                                 "velocity.2 = 0 0.25\nhold.2 = 1\n"
                                 "body_gravity = 0 -3\n");
    BodyDynamics d = cd.bodyDynamics();
    bool okP = cd.hasFreeBodies() && cd.hasMovingSolids() &&
               !parse(R + "velocity.1 = 0.5 0\n").hasFreeBodies() &&
               d.bodies.size() == 2 && !d.bodies[0].free && d.bodies[1].free &&
               d.bodies[1].mass == 2 && !d.bodies[1].axisX &&
               d.bodies[1].axisY && d.bodies[1].held && d.gy == -3 &&
               d.gx == 0 && d.bodies[1].vy == 0.25;
    // prescribed body 1 follows its law; body 2 is held while the force
    // (1 < weight 6) is too weak, released at 8 > 6, and blows 0.1 per unit t
    double eH = 1;
    if (okP) {
        d.bodies[1].vy = 0;
        std::vector<BodyLoad> L(2);
        L[1] = {5.0, 1.0, 0.1};
        d.advance(0.5, L);
        const double v1 = d.bodies[1].vy, m1 = d.bodies[1].mass;
        L[1] = {5.0, 8.0, 0.1};
        d.advance(1.0, L);
        const double a = 8.0 / m1 - 3.0;
        eH = std::max({std::fabs(v1), std::fabs(m1 - 1.95),
                       std::fabs(d.bodies[1].vy - 0.5 * a),
                       std::fabs(d.bodies[1].vx), std::fabs(d.bodies[1].oy),
                       std::fabs(d.bodies[1].mass - 1.9),
                       std::fabs(d.offset(0, 1.0)[0] - 0.5),
                       d.bodies[1].held ? 1.0 : 0.0});
    }
    const bool rej =
        throws(R + "mass.2 = 0\n") && throws(R + "mass.2 = -1\n") &&
        throws(R + "mass.2 = 2 z\n") && throws(R + "mass.2 = 2 x y\n") &&
        throws(R + "mass.2 = 2\nramp.2 = 1\n") &&
        throws(R + "hold.2 = 1\n") && throws(R + "body_gravity = 1\n");
    const bool ok = okP && eH < 1e-12 && rej;
    std::printf("gate 9 (mass.N, hold.N, body_gravity): free body parsed %s, "
                "hold then release error %.2e; malformed rejected %s -> %s\n",
                okP ? "ok" : "WRONG", eH, rej ? "yes" : "NO",
                ok ? "PASS" : "FAIL");
    return ok;
}

// "[solid] spin.N / center.N / inertia.N": rotation of a body about its
// centre, prescribed or free; the update of a free rotation (angular
// momentum, inertia following the mass); malformed inputs rejected.
bool gate10_rotation() {
    const auto parse = [](const std::string& solid) {
        const std::string path = "/tmp/mm_casedef_spin.ini";
        std::FILE* f = std::fopen(path.c_str(), "w");
        std::fputs(("[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\n"
                    "nx = 16\nny = 16\n[state.a]\nrho = 1\nu = 0\nv = 0\n"
                    "p = 1\n[ic]\ndefault = a\n[bc]\nleft = transmissive\n"
                    "right = transmissive\nbottom = transmissive\n"
                    "top = transmissive\n[solid]\n" + solid).c_str(), f);
        std::fclose(f);
        return CaseDef::parse(Config::load(path));
    };
    const auto throws = [&](const std::string& solid) {
        try { parse(solid); } catch (const std::exception&) { return true; }
        return false;
    };
    const std::string R = "region.1 = rect 0.1 0.3 0.1 0.2\n"
                          "region.2 = rect 0.4 0.6 0.3 0.6\n";
    // prescribed: region 1 turns at 2 rad per unit time about its centroid
    // (0.2, 0.15), smooth start over [0, 1], while it translates
    const CaseDef pr = parse(R + "spin.1 = 2\nramp.1 = 1\n"
                                 "velocity.1 = 0.1 0\n");
    double eP = 1;
    {
        const double a = 2 * CaseDef::travel(2, 1), ox = 0.1 * 1.5; // 3 rad
        const auto b = pr.bodiesAt(2);
        const auto d = pr.bodyDynamics().at(2);
        // corner (0.1, 0.1): (-0.1, -0.05) from the centre
        const double x = 0.2 + ox + std::cos(a) * -0.1 - std::sin(a) * -0.05;
        const double y = 0.15 + std::sin(a) * -0.1 + std::cos(a) * -0.05;
        eP = std::max({std::fabs(b[0][0][0] - x), std::fabs(b[0][0][1] - y),
                       std::fabs(d[0][0][0] - x), std::fabs(d[0][0][1] - y),
                       std::fabs(b[1][0][0] - 0.4), std::fabs(b[1][0][1] - 0.3),
                       std::fabs(pr.maxBodySpeed() -
                                 (0.1 + 2 * std::hypot(0.1, 0.05)))});
    }
    // free: region 2 turns under the torque about center.2, and translates
    const CaseDef fr = parse(R + "mass.2 = 2\ninertia.2 = 0.5\nspin.2 = 1\n"
                                 "center.2 = 0.45 0.5\n");
    BodyDynamics d = fr.bodyDynamics();
    const bool okP =
        pr.hasMovingSolids() && !pr.hasFreeBodies() && fr.hasFreeBodies() &&
        d.bodies.size() == 2 && d.bodies[1].spinFree && d.bodies[1].free &&
        d.bodies[1].inertia == 0.5 && d.bodies[1].om == 1 &&
        std::fabs(d.bodies[1].px - 0.45) < 1e-7 && d.bodies[1].py == 0.5;
    // rotation alone (no mass): the centre stays, the body is free to turn
    const BodyDynamics van = parse(R + "inertia.1 = 3\n").bodyDynamics();
    const bool okV = van.bodies[0].spinFree && !van.bodies[0].free &&
                     van.anyFree() &&
                     std::fabs(van.bodies[0].px - 0.2) < 1e-7 &&
                     std::fabs(van.bodies[0].py - 0.15) < 1e-7;
    double eH = 1;
    if (okP) {
        std::vector<BodyLoad> L(2);
        L[1].mdot = 0.2;
        L[1].tz = 0.4;
        L[1].jz = 0.1;
        L[1].jx = 0.2;
        d.advance(0.5, L);
        const BodyDynamics::Body& b = d.bodies[1];
        const double I1 = 0.5 * 1.9 / 2, om = (0.5 + 0.5 * 0.3) / I1;
        eH = std::max({std::fabs(b.th - 0.5), std::fabs(b.om - om),
                       std::fabs(b.inertia - I1), std::fabs(b.mass - 1.9),
                       std::fabs(b.vx + 0.05), std::fabs(b.vy),
                       std::fabs(d.angle(1, 0.75) - (0.5 + 0.25 * om)),
                       std::fabs(d.spin(1, 0.75) - om)});
    }
    const bool rej =
        throws(R + "center.1 = 0.2 0.2\n") &&
        throws(R + "spin.1 = 1\ncenter.1 = 0.2\n") &&
        throws(R + "inertia.1 = 0\n") && throws(R + "inertia.1 = -2\n") &&
        throws(R + "inertia.1 = 1\nspin.1 = 1\nramp.1 = 1\n") &&
        throws("region.1 = circle 0.5 0.5 0.1\nspin.1 = 1\n") &&
        throws(R + "ramp.1 = 1\n");
    const bool ok = okP && okV && eP < 1e-7 && eH < 1e-12 && rej;
    std::printf("gate 10 (spin.N, center.N, inertia.N): parsed %s, pose of "
                "the prescribed rotation error %.2e, free rotation update "
                "error %.2e; malformed rejected %s -> %s\n",
                okP && okV ? "ok" : "WRONG", eP, eH, rej ? "yes" : "NO",
                ok ? "PASS" : "FAIL");
    return ok;
}

// ---- 11. a wall the case puts on a grid line is on it ----------------------
// A domain of 2.4 x 1.6 on 240 x 160 cells and a rect, a triangle and a
// polygon with walls on grid lines (0.6, 1.75, ...: numbers fp32 does not
// hold). The cut-cell geometry is built on the cells of 3 levels (1/400),
// on the lattice of the case in double (CaseDef::lattice) and, for the
// record, on the one of the fp32 grid (what the classes did): there, the
// walls are ~1e-8 off the lines and leave rows of slivers, cells of a
// volume fraction ~1e-5 whose state is barely tied to the flow (on
// cases/ogive_cutcell_weno5.ini one of them drifted and cost 29 % of the
// steps). Counted: the cells with a volume fraction in ]0, 1e-3[.
bool gate11_alignedWalls() {
    const std::string path = "/tmp/mm_casedef_aligned.ini";
    std::FILE* f = std::fopen(path.c_str(), "w");
    std::fputs("[domain]\nx0 = 0\nx1 = 2.4\ny0 = 0\ny1 = 1.6\n[grid]\n"
               "nx = 240\nny = 160\n[state.a]\nrho = 1\nu = 0\nv = 0\n"
               "p = 1\n[ic]\ndefault = a\n[bc]\nleft = transmissive\n"
               "right = transmissive\nbottom = transmissive\n"
               "top = transmissive\n[solid]\n"
               "region.1 = rect 0.3 0.7 0.6 1.1\n"
               "region.2 = triangle 1.1 0.3 1.75 0.3 1.1 0.9\n"
               "region.3 = polygon 1.75 1.0 2.3 1.0 2.3 1.3 2.05 1.45 1.75 "
               "1.3\n", f);
    std::fclose(f);
    const CaseDef cd = CaseDef::parse(Config::load(path));
    const int R = 4; // cells of the third level
    Grid g(cd.nx * R, cd.ny * R, cd.x0, cd.y0, cd.lx, cd.ly);
    const auto fn = [&](double x0, double x1, double y0, double y1) {
        return cd.cutCellMoments(x0, x1, y0, y1);
    };
    const cutcell::Lattice fp32{double(cd.x0), double(cd.y0),
                                double(cd.lx / Real(cd.nx)),
                                double(cd.ly / Real(cd.ny))};
    const auto slivers = [&](const cutcell::Lattice& lat, std::size_t& cut) {
        const cutcell::Geometry G = cutcell::build(g, fn, lat);
        std::size_t n = 0;
        cut = G.nCut;
        for (const CellMoments& m : G.cell)
            if (m.vol > Real(0) && m.vol < Real(1e-3)) ++n;
        return n;
    };
    std::size_t cutD = 0, cutF = 0;
    const std::size_t nD = slivers(cd.lattice(), cutD);
    const std::size_t nF = slivers(fp32, cutF);
    std::printf("gate 11: walls on grid lines, cells of 3 levels: slivers "
                "(volume fraction below 1e-3) %zu on the lattice of the case "
                "(%zu cut cells), %zu on the lattice of the fp32 grid (%zu "
                "cut cells)\n", nD, cutD, nF, cutF);
    return nD == 0 && nF > 100 && cutD > 100;
}

int main() {
    bool ok = true;
    ok = gate1_sodL1() && ok;
    ok = gate2_dmrGhosts() && ok;
    ok = gate3_khIc() && ok;
    ok = gate4_rankineHugoniot() && ok;
    ok = gate5_freeFall() && ok;
    ok = gate6_gravityGpuParity() && ok;
    ok = gate7_polygon() && ok;
    ok = gate8_inject() && ok;
    ok = gate9_freeBody() && ok;
    ok = gate10_rotation() && ok;
    ok = gate11_alignedWalls() && ok;
    if (!ok) {
        std::fprintf(stderr, "FAIL\n");
        return EXIT_FAILURE;
    }
    std::printf("PASS\n");
    return EXIT_SUCCESS;
}
