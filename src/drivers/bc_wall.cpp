// Gate of the viscous walls with options: `noslip [speed U] [T TW | flux Q]`
// (moving wall, isothermal wall, wall with an imposed heat flux), through
// the same path as the runner (CaseDef -> AmrML), against exact steady
// solutions between two plates a distance 1 apart (x periodic, constant mu
// and conductivity k = mu gamma / ((gamma - 1) Pr), T = p / rho):
//
//   1. Couette flow, both walls at the temperature 1, the upper one moving
//      at U:  u = U y,  T = 1 + (mu U^2 / 2k) y (1 - y);
//   2. the same with an adiabatic moving wall (plain `noslip speed U`):
//      T = 1 + (mu U^2 / 2k) (2y - y^2), recovery temperature at the wall;
//   3. conduction in a gas at rest between a wall that lets a heat flux Q
//      in and a wall at the temperature 1:  T = 1 + Q (1 - y) / k;
//   4. test 1 on two levels (fine patches against both walls: they fill
//      their own physical ghosts);
//   5. test 1 with the WENO5 scheme and with the cut-cell scheme (no body:
//      every cell is full), where these walls are tight too;
//   6. test 1 with two gases (MUSCL then WENO5, gas 2 in the upper half,
//      same gamma),
//      on one and on two levels: no mass and no gas 2 through the walls.
//      What is left on the mass of gas 2 is the fp32 rounding of the
//      smeared interface (about 1e-8 per step; 1e-15 over the run in a
//      one-off double-precision build).
//
// Also printed: the observed order of test 1, what a wall without the
// option gives, and the drift of mass. Walls with options are TIGHT: the AMR
// class gives their faces the wall flux (`wallAt` hook), the ghost cells
// serving the viscous flux only. As plain ghost-cell walls they let mass in
// under shear, at a constant rate (the ghost cells are not the mirror of the
// interior: the half-step predictor heats them and the wall face sees a
// pressure jump): kept as the witness of the gate.
// WENO and cut cells have no predictor: left as ghost-cell walls they only
// leak while the flow settles (about 1.3e-5 here), which the wall flux
// removes. Test 5 also holds the SSP-RK3 stage combination of WENO: written
// a u0 + b adv, its fp32 weights 1/3 and 2/3 sum to 1 + 3e-8 and the mass
// grew by that much per step (+1.5e-4 here, walls tight or not).

#include "amr/AmrML.hpp"
#include "cases/CaseDef.hpp"
#include "core/Config.hpp"
#include "physics/Euler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using namespace mm;

namespace {

constexpr double MU = 0.05, U = 1.5;
const double KT = MU * double(GAMMA) / ((double(GAMMA) - 1) * double(PRANDTL));

struct Out {
    std::vector<double> y, u, T, p; // means over x, row by row
    double mass = 0;                // relative drift of the mass
    double spec = 0;                // the same for the mass of gas 2
    double vmax = 0;                // largest |v|
    int steps = 0;
    std::size_t fine = 0;
};

// `tight` = false: the walls with options left as plain ghost-cell walls, for
// the record. `scheme`: 0 MUSCL, 1 WENO5, 2 cut cells (2nd order, no body),
// 3 MUSCL with two gases (gas 2 in the upper half, same gamma), 4 WENO5
// with two gases.
Out run(const std::string& bc, int ny, double tEnd, int levels = 1,
        bool tight = true, int scheme = 0) {
    const int nx = 8;
    const std::string path =
        (std::filesystem::temp_directory_path() / "mm_bc_wall.ini").string();
    std::ofstream(path)
        << "mu = " << MU << "\n[domain]\nx0 = 0\nx1 = " << double(nx) / ny
        << "\ny0 = 0\ny1 = 1\n[grid]\nnx = " << nx << "\nny = " << ny
        << "\n[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\n[ic]\ndefault = amb\n"
        << "[bc]\nx = periodic\n" << bc;
    const CaseDef cd = CaseDef::parse(Config::load(path));

    AmrConfig a;
    a.blockC = 8;
    a.maxLevels = levels;
    a.tagThreshold = levels > 1 ? Real(1e-4) : Real(1e30);
    a.regridEvery = 2;
    a.subcycle = levels > 1;
    a.periodicX = cd.periodicX;
    a.periodicY = cd.periodicY;
    a.mu = Real(MU);
    a.weno = scheme == 1 || scheme == 4;
    a.cutCell = a.cutCellO2 = scheme == 2;
    a.species = scheme >= 3;
    // cut cells take the tight walls side by side, the others face by face
    if (scheme == 2 && tight) a.tightSides = cd.tightSides();
    AmrML amr(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, a);
    amr.fillPhysicalGhosts = [&cd](Grid& g, double t) { cd.fillGhosts(g, t); };
    amr.fillPatchPhysical = [&cd](Grid& g, double t, unsigned s) {
        cd.fillGhostSides(g, t, s);
    };
    if (scheme == 2)
        amr.momentFn = [&cd](double xa, double xb, double ya, double yb) {
            return cd.cutCellMoments(xa, xb, ya, yb);
        };
    else if (tight)
        amr.wallAt = [&cd](Real x, Real y) { return cd.wallAt(x, y); };
    const auto ic = [](Real, Real) { return toCons(Prim{1, 0, 0, 1}); };
    if (scheme >= 3)
        amr.init(ic, [](Real, Real y) {
            return y > Real(0.5) ? Real(1) : Real(0);
        });
    else
        amr.init(ic);

    const auto mass = [&] {
        double m = 0;
        for (int j = NG; j < NG + ny; ++j)
            for (int i = NG; i < NG + nx; ++i)
                m += double(amr.base.at(i, j).rho);
        return m;
    };
    const auto spec = [&] {
        double m = 0;
        for (int j = NG; j < NG + ny; ++j)
            for (int i = NG; i < NG + nx; ++i)
                m += double(amr.basePhi()[amr.base.idx(i, j)]);
        return m;
    };
    const double m0 = mass(), s0 = scheme >= 3 ? spec() : 1;
    Out o;
    double t = 0;
    while (t < tEnd * (1 - 1e-9)) {
        const Real dt =
            std::min(amr.maxStableDtAll(Real(0.4)), Real(tEnd - t));
        amr.step(dt, t);
        t += double(dt);
        ++o.steps;
        if (levels > 1) o.fine = std::max(o.fine, amr.patchCount(1));
    }
    o.mass = mass() / m0 - 1;
    if (scheme >= 3) o.spec = spec() / s0 - 1;
    for (int j = NG; j < NG + ny; ++j) {
        double u = 0, T = 0, p = 0;
        for (int i = NG; i < NG + nx; ++i) {
            const Prim w = toPrim(amr.base.at(i, j));
            u += double(w.u);
            T += double(w.p) / double(w.rho);
            p += double(w.p);
            o.vmax = std::max(o.vmax, std::fabs(double(w.v)));
        }
        o.y.push_back(double(amr.base.yc(j)));
        o.u.push_back(u / nx);
        o.T.push_back(T / nx);
        o.p.push_back(p / nx);
    }
    return o;
}

struct Err {
    double u = 0, T = 0, p = 0; // largest errors; p: largest spread
};
Err errors(const Out& o, const std::function<double(double)>& u,
           const std::function<double(double)>& T) {
    Err e;
    const auto [pmin, pmax] = std::minmax_element(o.p.begin(), o.p.end());
    e.p = (*pmax - *pmin) / *pmin;
    for (std::size_t k = 0; k < o.y.size(); ++k) {
        e.u = std::max(e.u, std::fabs(o.u[k] - u(o.y[k])));
        e.T = std::max(e.T, std::fabs(o.T[k] - T(o.y[k])));
    }
    return e;
}

} // namespace

int main() {
    const double A = MU * U * U / (2 * KT); // viscous heating scale
    const auto uC = [](double y) { return U * y; };
    const auto zero = [](double) { return 0.0; };
    bool ok = true;

    // ---- 1. Couette, two isothermal walls ---------------------------------
    const std::string bc1 = "top = noslip speed 1.5 T 1\nbottom = noslip T 1\n";
    const auto T1 = [&](double y) { return 1 + A * y * (1 - y); };
    Err e1[4];
    Out o1[4];
    for (int k = 0; k < 4; ++k) {
        o1[k] = run(bc1, 8 << k, 40);
        e1[k] = errors(o1[k], uC, T1);
    }
    // u is linear: the scheme holds it to rounding, only T has an order
    const double ordT = std::log2(e1[0].T / e1[2].T) / 2;
    std::printf("1. Couette flow, walls at T = 1, upper wall at U = %.1f "
                "(mu = %.2f, heating scale %.4f), t = 40\n", U, MU, A);
    for (int k = 0; k < 4; ++k)
        std::printf("   ny = %2d: error on u %.2e, on T %.2e, pressure "
                    "spread %.1e, mass drift %+.1e (%d steps)\n",
                    8 << k, e1[k].u, e1[k].T, e1[k].p, o1[k].mass,
                    o1[k].steps);
    std::printf("   observed order of T, 8 -> 32: %.2f (ny = 64 for the "
                "record: the fp32 steady state stalls at about 3e-4 on u "
                "there)\n", ordT);
    const double mA = run(bc1, 16, 5).mass, mB = run(bc1, 16, 80).mass;
    const double lA = run(bc1, 16, 40, 1, false).mass,
                 lB = run(bc1, 16, 80, 1, false).mass;
    std::printf("   mass drift at ny = 16 against time: t = 5: %+.2e, t = "
                "40: %+.2e, t = 80: %+.2e\n   the same walls left as "
                "ghost-cell walls (not tight): t = 40: %+.2e, t = 80: "
                "%+.2e\n", mA, o1[1].mass, mB, lA, lB);
    ok = ok && std::fabs(mB) < 1e-4 && std::fabs(lA) > 50 * std::fabs(mB);
    {
        // for the record: the wall options left out
        const Err a = errors(run("top = noslip speed 1.5\nbottom = noslip\n",
                                 32, 40), uC, T1);
        std::printf("   adiabatic walls instead (no steady state: the gas "
                    "heats up): error on T at t = 40 %.2e\n", a.T);
        ok = ok && a.T > 20 * e1[2].T;
    }
    ok = ok && e1[2].u < 5e-4 && e1[2].T < 5e-4 && ordT > 1.5;
    for (int k = 0; k < 4; ++k) ok = ok && std::fabs(o1[k].mass) < 1e-4;

    // ---- 2. adiabatic moving wall ------------------------------------------
    const auto T2 = [&](double y) { return 1 + A * (2 * y - y * y); };
    const Out o2 = run("top = noslip speed 1.5\nbottom = noslip T 1\n", 32, 80);
    const Err e2 = errors(o2, uC, T2);
    std::printf("2. upper wall moving and adiabatic, lower wall at T = 1, "
                "ny = 32, t = 80\n   error on u %.2e, on T %.2e; temperature "
                "next to the moving wall %.5f (recovery %.5f), mass drift "
                "%+.1e\n", e2.u, e2.T, o2.T.back(), 1 + A, o2.mass);
    ok = ok && e2.u < 5e-4 && e2.T < 1e-3 && std::fabs(o2.mass) < 2e-4;

    // ---- 3. conduction, imposed heat flux -----------------------------------
    const double Q = 0.05;
    const auto T3 = [&](double y) { return 1 + Q * (1 - y) / KT; };
    const Out o3 = run("top = noslip T 1\nbottom = noslip flux 0.05\n", 32, 80);
    const Err e3 = errors(o3, zero, T3);
    // heat leaving through the upper wall (one-sided, as the scheme sees it)
    const double qOut = KT * (o3.T.back() - 1) / (0.5 / 32);
    std::printf("3. gas at rest, lower wall letting the flux Q = %.2f in, "
                "upper wall at T = 1, ny = 32, t = 80\n   error on T %.2e "
                "(T at the lower wall %.4f), largest velocity %.1e, heat "
                "leaving / Q - 1 = %+.1e, mass drift %+.1e\n",
                Q, e3.T, 1 + Q / KT, std::max(e3.u, o3.vmax), qOut / Q - 1,
                o3.mass);
    {
        const Err a = errors(run("top = noslip T 1\nbottom = noslip\n", 32, 80),
                             zero, T3);
        std::printf("   adiabatic lower wall instead: error on T %.2e\n", a.T);
        ok = ok && a.T > 20 * e3.T;
    }
    ok = ok && e3.T < 1e-3 && std::fabs(qOut / Q - 1) < 5e-3;

    // ---- 4. two levels ------------------------------------------------------
    const Out o4 = run(bc1, 16, 40, 2);
    const Err e4 = errors(o4, uC, T1);
    std::printf("4. test 1 on 2 subcycled levels (ny = 16 + up to %zu fine "
                "patches): error on u %.2e, on T %.2e (one level: %.2e, "
                "%.2e), mass drift %+.1e\n", o4.fine, e4.u, e4.T, e1[1].u,
                e1[1].T, o4.mass);
    ok = ok && o4.fine > 0 && e4.u < 5e-4 && e4.T < Real(0.7) * e1[1].T &&
         std::fabs(o4.mass) < 1e-4;

    // ---- 5. WENO5 and cut cells -------------------------------------------
    std::printf("5. test 1 with the other schemes, ny = 16, t = 40 (MUSCL: "
                "error on u %.2e, on T %.2e)\n", e1[1].u, e1[1].T);
    for (int sch = 1; sch <= 2; ++sch) {
        const Out o = run(bc1, 16, 40, 1, true, sch);
        const Out l = run(bc1, 16, 40, 1, false, sch);
        const Err e = errors(o, uC, T1);
        std::printf("   %s: error on u %.2e, on T %.2e, mass drift %+.1e; "
                    "left as ghost-cell walls: %+.1e\n",
                    sch == 1 ? "WENO5    " : "cut cells", e.u, e.T, o.mass,
                    l.mass);
        ok = ok && e.u < 1e-4 && e.T < 5e-4 && std::fabs(o.mass) < 3e-6 &&
             std::fabs(l.mass) > 5 * std::fabs(o.mass);
    }

    // ---- 6. two gases ------------------------------------------------------
    std::printf("6. test 1 with two gases (gas 2 in the upper half), ny = "
                "16, t = 40\n");
    for (int sch = 3; sch <= 4; ++sch) {
        const Out o = run(bc1, 16, 40, 1, true, sch);
        const Out l = run(bc1, 16, 40, 1, false, sch);
        const Out o2l = run(bc1, 16, 40, 2, true, sch);
        const Err e = errors(o, uC, T1), e2l = errors(o2l, uC, T1);
        std::printf("   %s: error on u %.2e, on T %.2e, mass drift %+.1e, "
                    "of gas 2 %+.1e (%.1e per step); left as ghost-cell "
                    "walls: %+.1e, %+.1e\n          on 2 levels (up to %zu "
                    "fine patches): error on u %.2e, on T %.2e, mass drift "
                    "%+.1e, of gas 2 %+.1e (%.1e per base step)\n",
                    sch == 3 ? "MUSCL" : "WENO5", e.u, e.T, o.mass, o.spec,
                    std::fabs(o.spec) / o.steps, l.mass, l.spec, o2l.fine,
                    e2l.u, e2l.T, o2l.mass, o2l.spec,
                    std::fabs(o2l.spec) / o2l.steps);
        // MUSCL as ghost-cell walls leaks at a constant rate, WENO only
        // while the flow settles (cf. test 5)
        ok = ok && e.u < 1e-4 && e.T < 5e-4 && std::fabs(o.mass) < 3e-6 &&
             std::fabs(o.spec) < 5e-8 * o.steps &&
             std::fabs(l.mass) > (sch == 3 ? 50 : 5) * std::fabs(o.mass) &&
             o2l.fine > 0 && e2l.u < 5e-4 && e2l.T < 5e-4 &&
             std::fabs(o2l.mass) < 1e-4 &&
             std::fabs(o2l.spec) < 2e-7 * o2l.steps;
        if (sch == 3)
            ok = ok && std::fabs(l.spec) > 20 * std::fabs(o.spec);
    }
    std::printf("   the drift of gas 2 is the fp32 rounding of the smeared "
                "interface (MUSCL: 1e-15 over the run in double precision), not "
                "the walls\n");

    std::printf("gates at ny = 32: u 5e-4, T 5e-4 (1e-3 in tests 2 and "
                "3), order of T > 1.5, mass drift 1e-4 on every grid (2e-4 "
                "in test 2) and 50 times the one of ghost-cell walls, heat "
                "balance 5e-3, the options matter, T better "
                "on 2 levels than on one; test 5: u 1e-4, T 5e-4, mass "
                "drift 3e-6 and 5 times the one of ghost-cell walls; test 6: "
                "errors as test 5, mass drift 3e-6 and 50 times the one of "
                "ghost-cell walls (WENO: 5 times), gas 2: 5e-8 per step "
                "(MUSCL: 20 times less than ghost-cell walls); on 2 levels "
                "errors 5e-4, mass 1e-4, gas 2 2e-7 per base step\n%s\n",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
