// Gate of the gases with their own viscosity, Prandtl number and gas
// constant, `[species] mu1, mu2, pr1, pr2, r1, r2`, through the path of the
// runner (CaseDef -> AmrML), MUSCL and WENO5. T = p / (rho R), R(Y)
// mass-weighted; conductivity k_i = mu_i r_i gamma_i / ((gamma_i - 1) pr_i).
//
// Between two walls (y = 0 at rest, y = 1), x periodic, gas at rest at
// p = 1 and T = 1 at the start:
//   1. gas 2 alone (gamma 5/3, mu 0.04, Pr 1, R 2), Couette flow with
//      viscous heating between walls at T = 1:
//        u = U y,  T = 1 + mu2 U^2 y (1 - y) / (2 k2);  observed order;
//   2. gas 1 (gamma 1.4, mu 0.08, Pr 0.72, R 1) under gas 2: the shear
//      mu u' is the same in both layers (u is piecewise linear), the energy
//      flux k T' + u mu u' too, T is continuous. The layers keep their
//      mass, rho = p / (R T): the interface settles where they do, found
//      by bisection (it lies inside a cell: order 1 at most);
//   3. the same two layers at rest, a heat flux Q through the lower wall;
//   4. tests 2 and 3 between two CUT-CELL bodies whose walls fall inside
//      the cells (`[solid] wall.N`, the upper body sliding): the two-gas
//      moving cut-cell balance with the same properties.
// Witness: the solution with the properties of gas 1 in both layers.

#include "amr/AmrML.hpp"
#include "cases/CaseDef.hpp"
#include "core/Config.hpp"
#include "physics/TwoGas.hpp"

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

constexpr double U = 1.5, Q = 0.05, TEND = 25;
constexpr double G1 = 1.4, MU1 = 0.08, PR1 = 0.72, R1 = 1;
constexpr double G2 = 5.0 / 3.0, MU2 = 0.04, PR2 = 1.0, R2 = 2;
const double K1 = MU1 * R1 * G1 / ((G1 - 1) * PR1);
const double K2 = MU2 * R2 * G2 / ((G2 - 1) * PR2);

struct Out {
    std::vector<double> y, u, T; // means over x, row by row
    double mass = 0, spec = 0;   // relative drifts: mass, mass of gas 2
    int steps = 0;
};

// `yi0`: gas 2 above it at the start (< 0: gas 2 everywhere).
// `solid`: a [solid] section, the bodies being the walls (cut cells, moving
// path); the rows are then those of the full cells between YA and YB.
constexpr double YA = 0.27, YB = 0.81; // walls of the two flat bodies
Out run(const std::string& bc, int ny, double tEnd, bool weno, double yi0,
        const std::string& solid = "") {
    const int nx = 8;
    const std::string path =
        (std::filesystem::temp_directory_path() / "mm_gas_props.ini").string();
    std::ofstream(path)
        << "[domain]\nx0 = 0\nx1 = " << double(nx) / ny
        << "\ny0 = 0\ny1 = 1\n[grid]\nnx = " << nx << "\nny = " << ny
        << "\n[species]\ngamma1 = " << G1 << "\ngamma2 = " << G2
        << "\nmu1 = " << MU1 << "\nmu2 = " << MU2 << "\npr1 = " << PR1
        << "\npr2 = " << PR2 << "\nr1 = " << R1 << "\nr2 = " << R2
        << "\n[state.low]\nrho = " << 1 / R1 << "\nu = 0\nv = 0\np = 1\n"
        << "[state.up]\nrho = " << 1 / R2 << "\nu = 0\nv = 0\np = 1\ngas = 2\n"
        << "[ic]\ndefault = " << (yi0 < 0 ? "up" : "low") << "\n"
        << (yi0 < 0 ? std::string()
                    : "region.1 = rect -1 2 " + std::to_string(yi0) +
                          " 2 : up\n")
        << "[bc]\nx = periodic\n" << bc << solid;
    const CaseDef cd = CaseDef::parse(Config::load(path));
    const bool cut = !solid.empty();

    AmrConfig a;
    a.blockC = 8;
    a.maxLevels = 1;
    a.periodicX = true;
    a.mu = cd.mu;
    a.weno = weno;
    a.species = true;
    a.gamma1 = cd.gases().gamma1;
    a.gamma2 = cd.gases().gamma2;
    a.gasTransport = cd.hasGasTransport();
    a.transport = cd.transport();
    a.cutCell = a.cutCellO2 = cut;
    AmrML amr(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, a);
    amr.fillPhysicalGhosts = [&cd](Grid& g, double t) { cd.fillGhosts(g, t); };
    amr.fillPatchPhysical = [&cd](Grid& g, double t, unsigned s) {
        cd.fillGhostSides(g, t, s);
    };
    if (cut) {
        amr.bodiesAt = [&cd](double t) { return cd.bodiesAt(t); };
        amr.bodyWalls = cd.wallOfBodies();
    } else {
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

    const auto sum = [&](bool gas2) {
        if (cut) // the fluid only, kappa-weighted
            return gas2 ? amr.totalSpeciesMass() : double(amr.totalMass());
        double m = 0;
        for (int j = NG; j < NG + ny; ++j)
            for (int i = NG; i < NG + nx; ++i)
                m += gas2 ? double(amr.basePhi()[amr.base.idx(i, j)])
                          : double(amr.base.at(i, j).rho);
        return m;
    };
    const double m0 = sum(false), s0 = sum(true);
    Out o;
    double t = 0;
    while (t < tEnd * (1 - 1e-9)) {
        const Real dt =
            std::min(amr.maxStableDtAll(Real(0.4)), Real(tEnd - t));
        amr.step(dt, t);
        t += double(dt);
        ++o.steps;
    }
    o.mass = sum(false) / m0 - 1;
    o.spec = sum(true) / s0 - 1;
    const GasTransport& tr = cd.transport();
    for (int j = NG; j < NG + ny; ++j) {
        double u = 0, T = 0;
        const double yc = double(amr.base.yc(j)), hy = 0.5 / ny;
        if (cut && (yc - hy < YA || yc + hy > YB)) continue; // full cells
        for (int i = NG; i < NG + nx; ++i) {
            const std::size_t id = amr.base.idx(i, j);
            const Prim w = toPrimG(amr.base.q[id], amr.baseGm()[id]);
            const Real Y = GasTransport::Yof(amr.basePhi()[id], w.rho);
            u += double(w.u);
            T += double(w.p) / (double(w.rho) * double(tr.R(Y)));
        }
        o.y.push_back(double(amr.base.yc(j)));
        o.u.push_back(u / nx);
        o.T.push_back(T / nx);
    }
    return o;
}

// Steady state between the walls for two layers (mu, k)a below yi and
// (mu, k)b above, the upper wall at T = 1 and at the speed `Uw`. Lower wall
// at T = 1 (`Qw` < 0) or letting the flux Qw in. Midpoint quadrature.
struct Exact {
    std::vector<double> u, T; // at the nodes k / n
    double yi = 0, y0 = 0, y1 = 1;
    double at(const std::vector<double>& f, double y) const {
        const double s = (y - y0) / (y1 - y0) * double(f.size() - 1);
        const std::size_t k =
            std::min(std::size_t(s), f.size() - 2);
        return f[k] + (s - double(k)) * (f[k + 1] - f[k]);
    }
};
Exact profile(double yi, double mua, double ka, double mub, double kb,
              double Uw, double Qw, double y0 = 0, double y1 = 1) {
    const int n = 4000;
    const double h = (y1 - y0) / n;
    const auto mu = [&](double y) { return y < yi ? mua : mub; };
    const auto kk = [&](double y) { return y < yi ? ka : kb; };
    Exact e;
    e.yi = yi;
    e.y0 = y0;
    e.y1 = y1;
    e.u.assign(n + 1, 0);
    e.T.assign(n + 1, 1);
    double im = 0;
    for (int k = 0; k < n; ++k) im += h / mu(y0 + (k + 0.5) * h);
    const double tau = Uw / im;
    for (int k = 0; k < n; ++k)
        e.u[k + 1] = e.u[k] + tau * h / mu(y0 + (k + 0.5) * h);
    // k T' = c - tau u
    double a = 0, b = 0;
    for (int k = 0; k < n; ++k) {
        const double y = y0 + (k + 0.5) * h;
        a += h * tau * 0.5 * (e.u[k] + e.u[k + 1]) / kk(y);
        b += h / kk(y);
    }
    const double c = Qw < 0 ? a / b : -Qw;
    for (int k = n - 1; k >= 0; --k) {
        const double y = y0 + (k + 0.5) * h;
        e.T[k] = e.T[k + 1] -
                 h * (c - tau * 0.5 * (e.u[k] + e.u[k + 1])) / kk(y);
    }
    return e;
}
// The interface where both layers hold the mass they had at T = 1 on each
// side of `yi0`: p int dy / T = their first thickness, with the same p.
Exact settled(double yi0, double mua, double ka, double mub, double kb,
              double Uw, double Qw, double y0 = 0, double y1 = 1) {
    const double L = y1 - y0;
    double lo = y0 + 0.05 * L, hi = y1 - 0.05 * L;
    Exact e;
    for (int it = 0; it < 50; ++it) {
        const double yi = 0.5 * (lo + hi);
        e = profile(yi, mua, ka, mub, kb, Uw, Qw, y0, y1);
        const int n = int(e.T.size()) - 1;
        double ia = 0, ib = 0;
        for (int k = 0; k < n; ++k) {
            const double y = y0 + (k + 0.5) * L / n;
            (y < yi ? ia : ib) += 2.0 / (n * (e.T[k] + e.T[k + 1]));
        }
        (ia / (yi0 - y0) < ib / (y1 - yi0) ? lo : hi) = yi;
    }
    return e;
}

struct Err {
    double u = 0, T = 0;
};
Err errors(const Out& o, const std::function<double(double)>& u,
           const std::function<double(double)>& T) {
    Err e;
    for (std::size_t k = 0; k < o.y.size(); ++k) {
        e.u = std::max(e.u, std::fabs(o.u[k] - u(o.y[k])));
        e.T = std::max(e.T, std::fabs(o.T[k] - T(o.y[k])));
    }
    return e;
}

} // namespace

int main() {
    const std::string bcC = "top = noslip speed 1.5 T 1\nbottom = noslip T 1\n";
    const std::string bcQ = "top = noslip T 1\nbottom = noslip flux 0.05\n";
    bool ok = true;
    std::printf("gas 1: gamma %.2f, mu %.3f, Pr %.2f, R %.0f (k = %.4f); "
                "gas 2: gamma %.3f, mu %.3f, Pr %.2f, R %.0f (k = %.4f)\n",
                G1, MU1, PR1, R1, K1, G2, MU2, PR2, R2, K2);

    // ---- 1. gas 2 alone ----------------------------------------------------
    const auto uC = [](double y) { return U * y; };
    const auto T1 = [](double y) {
        return 1 + MU2 * U * U * y * (1 - y) / (2 * K2);
    };
    // with the properties of gas 1 (and R = 1 to read T), for the record
    const auto T1w = [](double y) {
        return 1 + MU1 * U * U * y * (1 - y) / (2 * K1);
    };
    for (int w = 0; w < 2; ++w) {
        const Out a = run(bcC, 16, TEND, w, -1), b = run(bcC, 32, TEND, w, -1);
        const Err ea = errors(a, uC, T1), eb = errors(b, uC, T1);
        const double ord = std::log2(ea.T / eb.T);
        std::printf("1. %s  gas 2 alone, Couette, t = 25: error on T %.2e "
                    "(ny = 16), %.2e (ny = 32), order %.2f; on u %.2e; "
                    "against the solution of gas 1 %.2e; mass drift %+.1e\n",
                    w ? "WENO5" : "MUSCL", ea.T, eb.T, ord, eb.u,
                    errors(b, uC, T1w).T, b.mass);
        ok = ok && eb.T < 5e-4 && eb.u < 5e-4 && ord > 1.5 &&
             errors(b, uC, T1w).T > 20 * eb.T &&
             std::fabs(b.mass) < 2e-8 * b.steps;
    }

    // ---- 2 and 3. gas 1 under gas 2 ---------------------------------------
    const Exact eC = settled(0.5, MU1, K1, MU2, K2, U, -1);
    const Exact eQ = settled(0.5, MU1, K1, MU2, K2, 0, Q);
    const Exact wC = settled(0.5, MU1, K1, MU1, K1, U, -1); // witness
    const Exact wQ = settled(0.5, MU1, K1, MU1, K1, 0, Q);
    const auto f = [](const Exact& e, bool T) {
        return [&e, T](double y) { return e.at(T ? e.T : e.u, y); };
    };
    std::printf("2. gas 1 below y = 1/2, gas 2 above, Couette, t = 25 (the "
                "interface settles at y = %.4f; u = %.3f there for %.3f "
                "with one mu)\n", eC.yi, eC.at(eC.u, eC.yi), U * eC.yi);
    for (int w = 0; w < 2; ++w) {
        const Out a = run(bcC, 16, TEND, w, 0.5), b = run(bcC, 32, TEND, w, 0.5);
        const Err ea = errors(a, f(eC, false), f(eC, true));
        const Err eb = errors(b, f(eC, false), f(eC, true));
        const Err ew = errors(b, f(wC, false), f(wC, true));
        std::printf("   %s  error on u %.2e (ny = 16), %.2e (ny = 32); on T "
                    "%.2e, %.2e; against the solution with the properties "
                    "of gas 1: u %.2e, T %.2e; drift of the mass %+.1e, of "
                    "gas 2 %+.1e (%d steps)\n", w ? "WENO5" : "MUSCL", ea.u, eb.u, ea.T,
                    eb.T, ew.u, ew.T, b.mass, b.spec, b.steps);
        ok = ok && eb.u < 2e-2 && eb.T < 5e-3 && eb.u < ea.u &&
             ew.u > 10 * eb.u && ew.T > 5 * eb.T &&
             std::fabs(b.mass) < 2e-8 * b.steps &&
             std::fabs(b.spec) < 5e-8 * b.steps;
    }
    std::printf("3. the same layers at rest, heat flux %.2f through the "
                "lower wall, t = 25 (interface at y = %.4f)\n", Q, eQ.yi);
    {
        const auto zero = [](double) { return 0.0; };
        const Out a = run(bcQ, 16, TEND, false, 0.5);
        const Out b = run(bcQ, 32, TEND, false, 0.5);
        const Err ea = errors(a, zero, f(eQ, true));
        const Err eb = errors(b, zero, f(eQ, true));
        const Err ew = errors(b, zero, f(wQ, true));
        std::printf("   MUSCL  error on T %.2e (ny = 16), %.2e (ny = 32); "
                    "against the solution with the properties of gas 1 "
                    "%.2e; largest |u| %.1e\n", ea.T, eb.T, ew.T, eb.u);
        ok = ok && eb.T < 5e-3 && ew.T > 5 * eb.T && eb.u < 1e-4;
    }
    // ---- 4. the same between two cut-cell bodies --------------------------
    // walls inside the cells (y = 0.27 and 0.81); the upper body slides at
    // U; gas 2 above y = 0.5625 at the start
    {
        const std::string side = "top = reflective\nbottom = reflective\n";
        const auto bodies = [](const std::string& w1, bool slide) {
            return "[solid]\nregion.1 = rect -50 50 -1 " + std::to_string(YA) +
                   "\n" + w1 + "region.2 = rect -50 50 " + std::to_string(YB) +
                   " 2\nwall.2 = T 1\n" +
                   (slide ? "velocity.2 = 1.5 0\n" : "");
        };
        const double YM = 0.5625;
        const Exact cC = settled(YM, MU1, K1, MU2, K2, U, -1, YA, YB);
        const Exact cQ = settled(YM, MU1, K1, MU2, K2, 0, Q, YA, YB);
        const Exact cW = settled(YM, MU1, K1, MU1, K1, U, -1, YA, YB);
        const Exact cV = settled(YM, MU1, K1, MU1, K1, 0, Q, YA, YB);
        const std::string sC = bodies("wall.1 = T 1\n", true);
        const std::string sQ = bodies("wall.1 = flux 0.05\n", false);
        const Out a = run(side, 16, TEND, false, YM, sC);
        const Out b = run(side, 32, TEND, false, YM, sC);
        const Out q = run(side, 32, TEND, false, YM, sQ);
        const Err ea = errors(a, f(cC, false), f(cC, true));
        const Err eb = errors(b, f(cC, false), f(cC, true));
        const Err ew = errors(b, f(cW, false), f(cW, true));
        const auto zero = [](double) { return 0.0; };
        const Err eq = errors(q, zero, f(cQ, true));
        const Err ev = errors(q, zero, f(cV, true));
        std::printf("4. cut cells: the same layers between two bodies "
                    "(walls at y = %.2f and %.2f, the upper one slides; "
                    "interface from %.4f to %.4f), t = 25\n   Couette: "
                    "error on u %.2e (ny = 16), %.2e (ny = 32); on T %.2e, "
                    "%.2e; with the properties of gas 1: u %.2e, T %.2e; "
                    "drift of the mass %+.1e, of gas 2 %+.1e (%d steps)\n"
                    "   heat flux %.2f through the lower body (interface "
                    "at %.4f): error on T %.2e (with the properties of gas "
                    "1: %.2e)\n", YA, YB, YM, cC.yi, ea.u, eb.u, ea.T, eb.T,
                    ew.u, ew.T, b.mass, b.spec, b.steps, Q, cQ.yi, eq.T,
                    ev.T);
        ok = ok && eb.u < 2e-2 && eb.T < 5e-3 && ew.u > 10 * eb.u &&
             ew.T > 5 * eb.T && eq.T < 5e-3 && ev.T > 5 * eq.T &&
             std::fabs(b.mass) < 2e-8 * b.steps &&
             std::fabs(b.spec) < 5e-8 * b.steps;
    }

    std::printf("gates at ny = 32: gas 2 alone, u and T 5e-4, order > 1.5, "
                "20 times better than the solution of gas 1; layers: u "
                "2e-2, T 5e-3, 10 and 5 times better than with the "
                "properties of gas 1 (cut cells too); drift of the mass 2e-8 per step, of gas 2 "
                "5e-8 (the fp32 rounding of the smeared interface)\n%s\n",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
