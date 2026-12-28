// Gate of the open boundary conditions built from the waves
// (numerics/CharBC.hpp): `outflow P` and `farfield NAME`, through the same
// path as the runner (CaseDef -> AmrML).
//
//   1. an acoustic pulse leaves through the right side: what comes back,
//      over the amplitude of the pulse (reflection coefficient), on one
//      level and on 3 subcycled levels (the fine patches fill their own
//      physical ghosts);
//   2. the boundary as the interface of a Riemann problem with the exterior
//      medium: an expansion and a shock entering the domain, against the
//      exact solution, and against the same scheme computing the problem
//      with the exterior inside a domain twice as long;
//   3. a uniform oblique flow, subsonic or supersonic, entering through two
//      sides and leaving through the two others, stays uniform;
//   4. a blast in an open square: the field once the waves are out, against
//      the same blast in a domain five times as large (waves at every
//      incidence).
//
//   5. two gases: the pulse in a gas whose gamma is not the default one, and
//      interfaces entering and leaving through far-field sides.
//   6. `outflow P relax T`: a stream that keeps leaving settles at the
//      ambient pressure, and a short wave still leaves.
//   7. subsonic inlets `inlet NAME` and `massflow NAME`: steady states,
//      piston problem, mass let in.
//
// The older types (`transmissive`, `inflow`, `backpressure`) run the same
// tests, for the record: the numbers printed are the measured ones.

#include "amr/AmrML.hpp"
#include "cases/CaseDef.hpp"
#include "core/Config.hpp"
#include "numerics/ExactRiemann.hpp"
#include "physics/Euler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace mm;

namespace {

Config fromText(const std::string& text) {
    const std::string path =
        (std::filesystem::temp_directory_path() / "mm_bc_open.ini").string();
    std::ofstream(path) << text;
    return Config::load(path);
}

struct Box {
    double x0, x1, y0, y1;
    int nx, ny;
};
struct Out {
    std::vector<Prim> w; // interior cells of the base grid, row by row
    std::vector<Real> Y; // two gases: their mass fraction of gas 2
    double pDev = 0;     // largest |p - 1| seen at the end of a step
    double mass = 0, smass = 0; // gain of mass / of mass of gas 2 (1 level)
    int nx = 0, ny = 0, steps = 0;
    std::size_t maxPatches = 0, fineFills = 0;
    const Prim& at(int i, int j) const {
        return w[std::size_t(j) * nx + i];
    }
};

// One run: domain `b`, named states + [bc] lines in `ini`, initial state
// `ic(x, y)`, up to time T, on `levels` levels.
// Two gases ([species] in `ini`): `icY(x, y)` is the mass fraction of gas 2
// and `ic` is closed on the Gamma of that mixture; `hook` = false leaves
// out the species-aware fill of the wave-based sides (sensitivity).
Out run(const Box& b, const std::string& ini,
        const std::function<Prim(Real, Real)>& ic, double T, int levels = 1,
        Real tag = Real(0.01),
        const std::function<Real(Real, Real)>& icY = nullptr,
        bool hook = true) {
    char head[256];
    std::snprintf(head, sizeof head,
                  "[domain]\nx0 = %.9g\nx1 = %.9g\ny0 = %.9g\ny1 = %.9g\n"
                  "[grid]\nnx = %d\nny = %d\n",
                  b.x0, b.x1, b.y0, b.y1, b.nx, b.ny);
    const Config cfg = fromText(std::string(head) + ini);
    const CaseDef cd = CaseDef::parse(cfg);

    AmrConfig a;
    a.blockC = 8;
    a.maxLevels = levels;
    a.tagThreshold = levels > 1 ? tag : Real(1e30);
    a.regridEvery = 2;
    a.subcycle = levels > 1;
    a.periodicX = cd.periodicX;
    a.periodicY = cd.periodicY;
    const bool sp = cd.species();
    const GasPair gas = cd.gases();
    a.species = sp;
    a.gamma1 = gas.gamma1;
    a.gamma2 = gas.gamma2;
    AmrML amr(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, a);
    Out o;
    amr.fillPhysicalGhosts = [&cd](Grid& g, double t) {
        cd.fillGhosts(g, t);
    };
    amr.fillPatchPhysical = [&](Grid& g, double t, unsigned s) {
        ++o.fineFills;
        cd.fillGhostSides(g, t, s);
    };
    if (sp && hook)
        amr.fillSpeciesPhysical = [&cd](Grid& g, Real* phi, Real* Gm, int st,
                                        double t, unsigned s) {
            cd.fillGhostSidesSpecies(
                g, t, s,
                [&](int i, int j) -> Real& {
                    return phi[std::size_t(st) * g.idx(i, j)];
                },
                [&](int i, int j) -> Real& {
                    return Gm[std::size_t(st) * g.idx(i, j)];
                });
        };
    if (sp)
        amr.init([&](Real x, Real y) {
                     return toConsG(ic(x, y), gas.Gamma(icY(x, y)));
                 },
                 icY);
    else
        amr.init([&](Real x, Real y) { return toCons(ic(x, y)); });
    const auto masses = [&](double& m, double& sm) {
        const Grid& g = amr.base;
        m = sm = 0;
        for (int j = NG; j < NG + g.ny; ++j)
            for (int i = NG; i < NG + g.nx; ++i) {
                m += double(g.at(i, j).rho);
                if (sp) sm += double(amr.basePhi()[g.idx(i, j)]);
            }
        m *= double(g.dx) * double(g.dy);
        sm *= double(g.dx) * double(g.dy);
    };
    double m0, sm0;
    masses(m0, sm0);
    const auto prim = [&](int i, int j) {
        const Grid& g = amr.base;
        return sp ? toPrimG(g.at(i, j), amr.baseGm()[g.idx(i, j)])
                  : toPrim(g.at(i, j));
    };

    double t = 0;
    while (t < T * (1 - 1e-9)) {
        const Real dt = std::min(amr.maxStableDtAll(Real(0.4)), Real(T - t));
        amr.step(dt, t);
        t += double(dt);
        ++o.steps;
        if (cd.hasRelaxSides()) cd.relaxOpenSides(amr.base, double(dt));
        std::size_t n = 0;
        for (int l = 1; l < levels; ++l) n += amr.patchCount(l);
        o.maxPatches = std::max(o.maxPatches, n);
        for (int j = 0; j < amr.base.ny; ++j)
            for (int i = 0; i < amr.base.nx; ++i)
                o.pDev = std::max(
                    o.pDev, std::fabs(double(prim(NG + i, NG + j).p) - 1));
    }
    masses(o.mass, o.smass);
    o.mass -= m0;
    o.smass -= sm0;
    const Grid& g = amr.base;
    o.nx = g.nx;
    o.ny = g.ny;
    for (int j = 0; j < g.ny; ++j)
        for (int i = 0; i < g.nx; ++i) {
            o.w.push_back(prim(NG + i, NG + j));
            if (sp)
                o.Y.push_back(amr.basePhi()[g.idx(NG + i, NG + j)] /
                              g.at(NG + i, NG + j).rho);
        }
    return o;
}

const char* kAmb = "[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\n"
                   "[ic]\ndefault = amb\n";

// ---- 1. acoustic pulse leaving through the right side ----------------------
bool pulse() {
    const double g = double(GAMMA), c0 = std::sqrt(g);
    const auto ic = [&](double amp) {
        return [=](Real x, Real) {
            // simple wave running to the right: R- and the entropy uniform
            const double e = (double(x) - 0.6) / 0.04;
            const double c = c0 * (1 + amp * std::exp(-e * e));
            return Prim{Real(std::pow(c / c0, 2 / (g - 1))),
                        Real(2 * (c - c0) / (g - 1)), 0,
                        Real(std::pow(c / c0, 2 * g / (g - 1)))};
        };
    };
    const Box b{0, 1, 0, 0.04, 200, 8};
    const auto back = [&](const char* right, double amp, int levels,
                          Out* out = nullptr) {
        const std::string ini = std::string(kAmb) +
                                "[bc]\ny = periodic\nleft = transmissive\n"
                                "right = " + right + "\n";
        // amplitude of the pulse: the pressure of the initial state
        double p0 = 0;
        for (int i = 0; i < b.nx; ++i) {
            const Real x = Real((i + 0.5) / b.nx);
            p0 = std::max(p0, std::fabs(double(ic(amp)(x, 0).p) - 1));
        }
        // the pulse is out at t ~ 0.45; what the side sent back is then
        // around x = 0.6
        const Out o = run(b, ini, ic(amp), 0.75, levels, Real(0.002));
        double r = 0;
        for (const Prim& w : o.w) r = std::max(r, std::fabs(double(w.p) - 1));
        if (out) *out = o;
        return r / p0;
    };
    std::printf("1. acoustic pulse leaving through the right side (200 "
                "cells, what comes back / amplitude)\n");
    bool ok = true;
    for (const double amp : {0.01, 0.05}) {
        const double rT = back("transmissive", amp, 1);
        const double rO = back("outflow 1", amp, 1);
        const double rF = back("farfield amb", amp, 1);
        const double rI = back("inflow amb", amp, 1);
        const double rB = back("backpressure 0 1 1 1", amp, 1);
        std::printf("   pressure amplitude %4.1f%%: outflow %.2e | farfield "
                    "%.2e | transmissive %.2e | inflow %.2e | backpressure "
                    "%.2e\n",
                    100 * (std::pow(1 + amp, 2 * g / (g - 1)) - 1), rO, rF,
                    rT, rI, rB);
        ok = ok && rO < 5e-3 && rF < 5e-3 && rB > 0.5;
    }
    Out oa;
    const double rA = back("outflow 1", 0.01, 3, &oa);
    Out fa;
    const double rFa = back("farfield amb", 0.01, 3, &fa);
    std::printf("   3 subcycled levels: outflow %.2e | farfield %.2e (up to "
                "%zu patches, %zu fills of fine physical ghosts)\n",
                rA, rFa, oa.maxPatches, oa.fineFills);
    ok = ok && rA < 5e-3 && rFa < 5e-3 && oa.fineFills > 0;
    std::printf("   gates: outflow and farfield < 5e-3, backpressure "
                "(reflecting by design) > 0.5: %s\n", ok ? "ok" : "FAIL");
    return ok;
}

// ---- 2. Riemann problem with the exterior medium ---------------------------
bool riemann() {
    const double g = double(GAMMA), T = 0.25;
    struct Ext {
        const char* name;
        const char* bc;       // right side of the open domain
        const char* dirichlet; // older equivalent, for the record (or null)
        double rho, p;
    };
    const double pLow = 0.4;
    const Ext cases[] = {
        {"expansion entering, gas leaving (farfield)", "farfield ext",
         "inflow ext", 0.5, pLow},
        {"shock entering, gas entering (farfield)", "farfield ext",
         "inflow ext", 2.0, 2.5},
        {"expansion entering (outflow 0.4)", "outflow 0.4", nullptr,
         std::pow(pLow, 1 / g), pLow},
    };
    std::printf("2. Riemann problem with the exterior medium, L1 error on "
                "the density at t = %.2f (200 cells)\n", T);
    bool ok = true;
    for (const Ext& e : cases) {
        char st[256];
        std::snprintf(st, sizeof st,
                      "[state.ext]\nrho = %.9g\nu = 0\nv = 0\np = %.9g\n",
                      e.rho, e.p);
        const auto ini = [&](const char* right) {
            return std::string(kAmb) + st +
                   "[bc]\ny = periodic\nleft = transmissive\nright = " +
                   right + "\n";
        };
        const auto amb = [](Real, Real) { return Prim{1, 0, 0, 1}; };
        const exact::State L{1, 0, 1}, R{e.rho, 0, e.p};
        const auto err = [&](const Out& o, double dx) {
            double s = 0;
            for (int i = 0; i < 200; ++i) {
                const double x = (i + 0.5) * dx;
                s += std::fabs(double(o.at(i, 0).rho) -
                               exact::sample(L, R, (x - 1) / T).rho);
            }
            return s / 200;
        };
        const Out open = run({0, 1, 0, 0.04, 200, 8}, ini(e.bc), amb, T);
        // the exterior inside the domain: twice as long, same cells
        const Out wide = run(
            {0, 2, 0, 0.04, 400, 8}, ini("transmissive"),
            [&](Real x, Real) {
                return x < 1 ? Prim{1, 0, 0, 1}
                             : Prim{Real(e.rho), 0, 0, Real(e.p)};
            },
            T);
        const double eo = err(open, 1.0 / 200), ew = err(wide, 1.0 / 200);
        std::printf("   %-44s: open boundary %.2e | exterior inside the "
                    "domain %.2e", e.name, eo, ew);
        if (e.dirichlet) {
            const Out d = run({0, 1, 0, 0.04, 200, 8}, ini(e.dirichlet), amb,
                              T);
            std::printf(" | %s %.2e", e.dirichlet, err(d, 1.0 / 200));
        }
        std::printf("\n");
        ok = ok && eo < 1.5 * ew + 2e-4;
    }
    std::printf("   gate: open boundary < 1.5 x (exterior inside the domain)"
                " + 2e-4: %s\n", ok ? "ok" : "FAIL");
    return ok;
}

// ---- 3. uniform flow -------------------------------------------------------
bool uniform() {
    struct Flow {
        const char* name;
        const char* bc;
        double u, v;
    };
    const Flow flows[] = {
        {"subsonic oblique, farfield", "farfield f", 0.5, 0.3},
        {"supersonic oblique, farfield", "farfield f", 2.0, 1.5},
        {"at rest, outflow 1", "outflow 1", 0, 0},
    };
    std::printf("3. uniform flow through four open sides, 64 x 64, 200 "
                "steps: largest deviation of rho, u, v, p\n");
    bool ok = true;
    for (const Flow& f : flows) {
        char st[512];
        std::snprintf(st, sizeof st,
                      "[state.f]\nrho = 1\nu = %.9g\nv = %.9g\np = 1\n"
                      "[ic]\ndefault = f\n[bc]\nleft = %s\nright = %s\n"
                      "bottom = %s\ntop = %s\n",
                      f.u, f.v, f.bc, f.bc, f.bc, f.bc);
        const Prim w0{1, Real(f.u), Real(f.v), 1};
        // 200 steps at CFL 0.4
        const double T = 200 * 0.4 / 64 /
                         (std::max(std::fabs(f.u), std::fabs(f.v)) +
                          std::sqrt(double(GAMMA)));
        const Out o = run({0, 1, 0, 1, 64, 64}, st,
                          [&](Real, Real) { return w0; }, T);
        double d = 0;
        for (const Prim& w : o.w)
            d = std::max({d, std::fabs(double(w.rho - w0.rho)),
                          std::fabs(double(w.u - w0.u)),
                          std::fabs(double(w.v - w0.v)),
                          std::fabs(double(w.p - w0.p))});
        std::printf("   %-30s: %.2e (%d steps)\n", f.name, d, o.steps);
        ok = ok && d < 2e-5;
    }
    std::printf("   gate: < 2e-5: %s\n", ok ? "ok" : "FAIL");
    return ok;
}

// ---- 4. blast in an open square --------------------------------------------
// The waves of a blast leave a square through its four sides, at every
// incidence. In two dimensions a wave has a tail: behind the front the
// pressure of the unbounded problem stays under the ambient one for a
// while. A boundary that only knows the ambient state cannot carry that
// tail (it would take the solution outside): while it lasts, every type is
// off by its size. What separates them is the end: the open sides bring the
// square back to the ambient state, as the unbounded problem does, when
// `transmissive` keeps the pressure where the waves left it.
bool blast() {
    const int N = 96, R = 5; // reference: R times as large, same cells
    const auto ic = [](Real x, Real y) {
        const double r = std::hypot(double(x) - 0.4, double(y) - 0.55);
        return r < 0.12 ? Prim{2, 0, 0, 3} : Prim{1, 0, 0, 1};
    };
    const auto ini = [&](const char* bc) {
        return std::string(kAmb) + "[bc]\nleft = " + bc + "\nright = " + bc +
               "\nbottom = " + bc + "\ntop = " + bc + "\n";
    };
    std::printf("4. blast in an open square (%d x %d), against the same in "
                "a domain %d times as large: mean |p - p_ref| / p_amb\n", N,
                N, R);
    const double times[] = {1.2, 2.4};
    const char* bcs[] = {"outflow 1", "farfield amb", "transmissive",
                         "inflow amb"};
    const int o0 = (R - 1) / 2 * N; // the square inside the reference
    double e[2][4], tail[2];
    for (int k = 0; k < 2; ++k) {
        const Out ref = run({-2, 3, -2, 3, R * N, R * N},
                            ini("transmissive"), ic, times[k]);
        tail[k] = 0;
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i)
                tail[k] += double(ref.at(o0 + i, o0 + j).p) - 1;
        tail[k] /= N * N;
        for (int m = 0; m < 4; ++m) {
            const Out o = run({0, 1, 0, 1, N, N}, ini(bcs[m]), ic, times[k]);
            double s = 0;
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < N; ++i)
                    s += std::fabs(double(o.at(i, j).p) -
                                   double(ref.at(o0 + i, o0 + j).p));
            e[k][m] = s / (N * N);
        }
        std::printf("   t = %.1f (tail of the unbounded problem: mean p - "
                    "p_amb = %+.2e): outflow %.2e | farfield %.2e | "
                    "transmissive %.2e | inflow %.2e\n",
                    times[k], tail[k], e[k][0], e[k][1], e[k][2], e[k][3]);
    }
    const bool ok = e[1][0] < 3e-3 && e[1][1] < 3e-3 &&
                    e[1][2] > 3 * std::max(e[1][0], e[1][1]);
    std::printf("   gates at t = 2.4: outflow and farfield < 3e-3, "
                "transmissive more than 3 times as far: %s\n",
                ok ? "ok" : "FAIL");
    return ok;
}

// ---- 5. two gases ----------------------------------------------------------
// The wave-based sides take the gamma of the cell next to the boundary and
// set the composition of their ghosts.
bool twoGas() {
    const double g2 = 1.25, c0 = std::sqrt(g2);
    const std::string sp = "[species]\ngamma1 = 1.4\ngamma2 = 1.25\n";
    const Box b{0, 1, 0, 0.04, 200, 8};
    std::printf("5. two gases (gamma 1.4 and 1.25)\n");

    // (a) the pulse of test 1 in gas 2
    const auto ic = [&](Real x, Real) {
        const double e = (double(x) - 0.6) / 0.04;
        const double c = c0 * (1 + 0.01 * std::exp(-e * e));
        return Prim{Real(std::pow(c / c0, 2 / (g2 - 1))),
                    Real(2 * (c - c0) / (g2 - 1)), 0,
                    Real(std::pow(c / c0, 2 * g2 / (g2 - 1)))};
    };
    const auto one = [](Real, Real) { return Real(1); };
    double p0 = 0;
    for (int i = 0; i < b.nx; ++i)
        p0 = std::max(p0, std::fabs(double(ic(Real((i + 0.5) / b.nx), 0).p) -
                                    1));
    const auto back = [&](const char* right, bool hook) {
        const std::string ini =
            sp + "[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\ngas = 2\n"
                 "[ic]\ndefault = amb\n[bc]\ny = periodic\n"
                 "left = transmissive\nright = " + right + "\n";
        const Out o = run(b, ini, ic, 0.75, 1, Real(0.01), one, hook);
        double r = 0;
        for (const Prim& w : o.w) r = std::max(r, std::fabs(double(w.p) - 1));
        return r / p0;
    };
    const double rO = back("outflow 1", true), rF = back("farfield amb", true);
    const double rN = back("outflow 1", false);
    std::printf("   pulse leaving in gas 2, what comes back / amplitude: "
                "outflow %.2e | farfield %.2e | outflow closed on gamma 1.4 "
                "(no species fill) %.2e\n", rO, rF, rN);

    // (b) gas 1 then gas 2 carried at u = 0.5 through the right side while
    // gas 2 enters through the left one: the domain ends up filled with
    // what the left side lets in, and the pressure is disturbed no more
    // than by the same interface inside the domain (the scheme itself
    // leaves a blip on a sharp interface: measured with transmissive sides
    // before the interface reaches one)
    const auto flow = [&](const char* left, const char* right) {
        return sp + "[state.g1]\nrho = 1\nu = 0.5\nv = 0\np = 1\n"
                    "[state.g2]\nrho = 0.5\nu = 0.5\nv = 0\np = 1\n"
                    "gas = 2\n[ic]\ndefault = g1\n[bc]\ny = periodic\n"
                    "left = " + left + "\nright = " + right + "\n";
    };
    const auto icY = [](Real x, Real) { return x < 0.5 ? Real(0) : Real(1); };
    const auto icW = [](Real x, Real) {
        return Prim{x < 0.5 ? Real(1) : Real(0.5), 0.5, 0, 1};
    };
    const Out in = run(b, flow("transmissive", "transmissive"), icW, 0.2, 1,
                       Real(0.01), icY);
    const Out o = run(b, flow("farfield g2", "farfield g1"), icW, 2.6, 1,
                      Real(0.01), icY);
    double dY = 0, dR = 0, dU = 0;
    for (std::size_t k = 0; k < o.w.size(); ++k) {
        dY = std::max(dY, std::fabs(double(o.Y[k]) - 1));
        dR = std::max(dR, std::fabs(double(o.w[k].rho) - 0.5));
        dU = std::max(dU, std::fabs(double(o.w[k].u) - 0.5));
    }
    std::printf("   interfaces entering and leaving at u = 0.5: largest "
                "|p - 1| over the run %.2e (interface inside the domain: "
                "%.2e) | at the end |Y - 1| %.2e, |rho - 0.5| %.2e, |u - "
                "0.5| %.2e\n", o.pDev, in.pDev, dY, dR, dU);
    const bool ok = rO < 5e-3 && rF < 5e-3 && rN > 10 * rO &&
                    o.pDev < 1.2 * in.pDev && dY < 1e-3 && dR < 1e-3 &&
                    dU < 2e-3;
    std::printf("   gates: reflection < 5e-3 (10 times more without the "
                "species fill), pressure < 1.2 x the interface inside, "
                "composition and density 1e-3, velocity 2e-3: %s\n",
                ok ? "ok" : "FAIL");
    return ok;
}

// ---- 6. relaxed outflow ----------------------------------------------------
// `outflow P relax T`: the exterior follows the stream that leaves, with
// the time constant T. A stream that keeps leaving settles at the ambient
// pressure (an exterior at rest pushes it back), and a wave shorter than T
// still leaves.
bool relaxed() {
    const Box b{0, 1, 0, 0.04, 200, 8};
    std::printf("6. relaxed outflow (`outflow 1 relax T`)\n");
    // (a) gas at rest, set in motion from the left side at u = 0.3: once
    // the starting wave is out, the duct should hold (1, 0.3, 1)
    const auto duct = [&](const char* right, double T) {
        const std::string ini =
            std::string(kAmb) +
            "[state.in]\nrho = 1\nu = 0.3\nv = 0\np = 1\n"
            "[bc]\ny = periodic\nleft = inflow in\nright = " + right + "\n";
        const Out o = run(b, ini, [](Real, Real) { return Prim{1, 0, 0, 1}; },
                          T);
        double dp = 0, du = 0;
        for (const Prim& w : o.w) {
            dp = std::max(dp, std::fabs(double(w.p) - 1));
            du = std::max(du, std::fabs(double(w.u) - 0.3));
        }
        return std::pair<double, double>{dp, du};
    };
    const auto pO = duct("outflow 1", 20), pT = duct("transmissive", 20);
    const auto pB = duct("backpressure 0 1 1 1", 20);
    const auto pR = duct("outflow 1 relax 0.5", 20);
    const auto pR5 = duct("outflow 1 relax 0.5", 5);
    std::printf("   stream at u = 0.3 leaving a duct, t = 20, largest |p - "
                "1| and |u - 0.3|: relax 0.5: %.2e, %.2e (at t = 5: %.2e, "
                "%.2e) | outflow: %.2e, %.2e | transmissive: %.2e, %.2e | "
                "backpressure: %.2e, %.2e\n",
                pR.first, pR.second, pR5.first, pR5.second, pO.first,
                pO.second, pT.first, pT.second, pB.first, pB.second);

    // (b) the pulse of test 1 (it crosses the side in 0.1)
    const double g = double(GAMMA), c0 = std::sqrt(g);
    const auto ic = [=](Real x, Real) {
        const double e = (double(x) - 0.6) / 0.04;
        const double c = c0 * (1 + 0.01 * std::exp(-e * e));
        return Prim{Real(std::pow(c / c0, 2 / (g - 1))),
                    Real(2 * (c - c0) / (g - 1)), 0,
                    Real(std::pow(c / c0, 2 * g / (g - 1)))};
    };
    double p0 = 0;
    for (int i = 0; i < b.nx; ++i)
        p0 = std::max(p0, std::fabs(double(ic(Real((i + 0.5) / b.nx), 0).p) -
                                    1));
    const auto back = [&](const char* right) {
        const std::string ini = std::string(kAmb) +
                                "[bc]\ny = periodic\nleft = transmissive\n"
                                "right = " + right + "\n";
        const Out o = run(b, ini, ic, 0.75);
        double r = 0;
        for (const Prim& w : o.w) r = std::max(r, std::fabs(double(w.p) - 1));
        return r / p0;
    };
    const double r2 = back("outflow 1 relax 2"), r05 = back("outflow 1 relax 0.5");
    const double r005 = back("outflow 1 relax 0.05");
    std::printf("   acoustic pulse leaving, what comes back / amplitude: "
                "relax 2: %.2e | relax 0.5: %.2e | relax 0.05 (shorter than "
                "the pulse): %.2e\n", r2, r05, r005);
    const bool ok = pR.first < 2e-3 && pR.second < 2e-3 && pO.first > 0.05 &&
                    r05 < 0.1 && r2 < r05 && r05 < r005;
    std::printf("   gates: stream at the ambient pressure and at u to 2e-3 "
                "with the relaxation (more than 5e-2 off without), pulse "
                "under 0.1 for relax 0.5 and smaller as T grows: %s\n",
                ok ? "ok" : "FAIL");
    return ok;
}

// ---- 7. subsonic inlets ----------------------------------------------------
// `inlet NAME` (velocity and temperature imposed) and `massflow NAME` (mass
// flux and temperature imposed): the pressure comes from the interior.
bool inlets() {
    const Box b{0, 1, 0, 0.04, 200, 8};
    const double g = double(GAMMA);
    std::printf("7. subsonic inlets (`inlet`, `massflow`), duct of 200 "
                "cells\n");
    const std::string jet =
        std::string(kAmb) + "[state.jet]\nrho = 1\nu = 0.3\nv = 0\np = 1\n";
    const auto rest = [](Real, Real) { return Prim{1, 0, 0, 1}; };
    const auto bc = [](const std::string& left, const std::string& right) {
        return "[bc]\ny = periodic\nleft = " + left + "\nright = " + right +
               "\n";
    };

    // (a) against an exit that holds a pressure of 1.2 (not that of the
    // state): the duct must settle at the state the inlet imposes,
    //   inlet:    u = 0.3,  T = 1  ->  (1.2, 0.3,  1.2)
    //   massflow: rho u = 0.3, T = 1  ->  (1.2, 0.25, 1.2)
    const auto steady = [&](const char* left, double rho, double u) {
        const Out o = run(b, jet + bc(std::string(left) + " jet",
                                      "outflow 1.2 relax 0.5"),
                          rest, 40);
        double d = 0;
        for (const Prim& w : o.w)
            d = std::max({d, std::fabs(double(w.rho) - rho),
                          std::fabs(double(w.u) - u),
                          std::fabs(double(w.p) - 1.2)});
        return d;
    };
    const double sI = steady("inlet", 1.2, 0.3);
    const double sM = steady("massflow", 1.2, 0.25);
    const Out oD = run(b, jet + bc("inflow jet", "outflow 1.2 relax 0.5"),
                       rest, 40);
    std::printf("   exit held at p = 1.2, t = 40, distance to the state "
                "imposed: inlet %.2e (to (1.2, 0.3, 1.2)) | massflow %.2e "
                "(to (1.2, 0.25, 1.2)) | `inflow` settles at rho u = %.4f, "
                "u = %.4f\n",
                sI, sM, double(oD.at(100, 0).rho * oD.at(100, 0).u),
                double(oD.at(100, 0).u));

    // (b) inlet started at once in gas at rest = a piston: shock ahead,
    // contact with the gas let in (hotter: T = 1.5) behind
    const double U = 0.3, Te = 1.5, T = 0.4;
    const exact::State L{1, 2 * U, 1}, R{1, 0, 1};
    const double pS = exact::sample(L, R, U + 1e-9).p;
    const Out oP = run(b,
                       std::string(kAmb) + "[state.hot]\nrho = 0.8\nu = 0.3\n"
                                           "v = 0\np = 1.2\n" +
                           bc("inlet hot", "transmissive"),
                       rest, T);
    double eP = 0;
    for (int i = 0; i < b.nx; ++i) {
        const double x = (i + 0.5) / b.nx;
        const double rho = x < U * T ? pS / Te : exact::sample(L, R, x / T).rho;
        eP += std::fabs(double(oP.at(i, 0).rho) - rho);
    }
    eP /= b.nx;
    std::printf("   inlet started at once (piston, exact solution): L1 "
                "error on the density %.2e, pressure behind the shock %.5f "
                "(exact %.5f)\n", eP, double(oP.at(10, 0).p), pS);

    // (c) duct closed at the other end: the mass let in by `massflow` is
    // rho u x time, whatever the pressure does
    const auto gain = [&](const char* left) {
        const Out o = run(b, jet + bc(std::string(left) + " jet",
                                      "reflective"), rest, 2);
        return std::pair<double, double>{o.mass / (0.3 * 0.04 * 2) - 1,
                                         double(o.at(100, 0).p)};
    };
    const auto gM = gain("massflow"), gI = gain("inlet"), gD = gain("inflow");
    std::printf("   closed duct, t = 2 (pressure %.2f at the end), mass let "
                "in / (rho u t) - 1: massflow %+.2e | inlet %+.2e | inflow "
                "%+.2e\n", gM.second, gM.first, gI.first, gD.first);

    // (d) two gases: gas 2 (gamma 1.25) let in a closed duct of a gas 1
    // whose gamma (1.6) is not the default one
    const Out o2 = run(
        b,
        "[species]\ngamma1 = 1.6\ngamma2 = 1.25\n" + jet +
            "[state.jet2]\nrho = 1\nu = 0.3\nv = 0\np = 1\ngas = 2\n" +
            bc("massflow jet2", "reflective"),
        rest, 2, 1, Real(0.01), [](Real, Real) { return Real(0); });
    const double g2m = o2.mass / (0.3 * 0.04 * 2) - 1,
                 g2s = o2.smass / (0.3 * 0.04 * 2) - 1;
    std::printf("   the same with gas 2 let in gas 1: mass %+.2e, mass of "
                "gas 2 %+.2e\n", g2m, g2s);

    // (e) a uniform flow equal to the state of the inlet goes through
    const Out oU = run(b, jet + "[ic]\ndefault = jet\n" +
                              bc("inlet jet", "farfield jet"),
                       [](Real, Real) { return Prim{1, 0.3, 0, 1}; }, 2);
    const Out oV = run(b, jet + "[ic]\ndefault = jet\n" +
                              bc("massflow jet", "farfield jet"),
                       [](Real, Real) { return Prim{1, 0.3, 0, 1}; }, 2);
    double dU = 0;
    for (const Out* o : {&oU, &oV})
        for (const Prim& w : o->w)
            dU = std::max({dU, std::fabs(double(w.rho) - 1),
                           std::fabs(double(w.u) - 0.3),
                           std::fabs(double(w.p) - 1)});
    std::printf("   uniform flow equal to the state, t = 2: largest "
                "deviation %.2e\n", dU);

    // (f) for the record: an acoustic pulse reaching an inlet (gas moving
    // to the left at 0.1, inlet on the right)
    const double c0 = std::sqrt(g);
    const auto ic = [=](Real x, Real) {
        const double e = (double(x) - 0.6) / 0.04;
        const double c = c0 * (1 + 0.01 * std::exp(-e * e));
        return Prim{Real(std::pow(c / c0, 2 / (g - 1))),
                    Real(-0.1 + 2 * (c - c0) / (g - 1)), 0,
                    Real(std::pow(c / c0, 2 * g / (g - 1)))};
    };
    double p0 = 0;
    for (int i = 0; i < b.nx; ++i)
        p0 = std::max(p0, std::fabs(double(ic(Real((i + 0.5) / b.nx), 0).p) -
                                    1));
    const auto back = [&](const char* right) {
        const Out o = run(b,
                          std::string(kAmb) +
                              "[state.f]\nrho = 1\nu = -0.1\nv = 0\np = 1\n" +
                              bc("farfield f", std::string(right) + " f"),
                          ic, 0.8);
        double r = 0;
        for (const Prim& w : o.w) r = std::max(r, std::fabs(double(w.p) - 1));
        return r / p0;
    };
    const double rI = back("inlet"), rM = back("massflow"),
                 rF = back("farfield");
    std::printf("   acoustic pulse reaching the inlet, what comes back / "
                "amplitude: inlet %.2f | massflow %.2f | farfield %.1e\n",
                rI, rM, rF);

    const bool ok = sI < 2e-3 && sM < 2e-3 && eP < 5e-3 &&
                    std::fabs(gM.first) < 1e-3 && std::fabs(g2m) < 1e-3 &&
                    std::fabs(g2s) < 1e-3 && dU < 2e-5 && rI > 0.5;
    std::printf("   gates: steady states 2e-3, piston 5e-3, mass let in by "
                "massflow 1e-3 (one and two gases), uniform flow 2e-5; an "
                "inlet reflects (> 0.5): %s\n", ok ? "ok" : "FAIL");
    return ok;
}

} // namespace

int main() {
    bool ok = pulse();
    ok = riemann() && ok;
    ok = uniform() && ok;
    ok = blast() && ok;
    ok = twoGas() && ok;
    ok = relaxed() && ok;
    ok = inlets() && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
