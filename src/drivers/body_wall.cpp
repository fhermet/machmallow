// Gate of the thermal options of the walls of the bodies, `[solid] wall.N =
// T TW | flux Q`, on cut cells at rest (tests 1 to 4), on staircase bodies
// (tests 5 and 6) and on moving cut-cell bodies (test 7), through the path
// of the runner (CaseDef -> AmrML / Amr2). Gas at rest, constant mu and conductivity
// k = mu gamma / ((gamma - 1) Pr), T = p / rho.
//
//   1. conduction between two bodies with flat walls that fall INSIDE the
//      cells (y = 0.27 and y = 0.81, x periodic), one at T = 1.5, the other
//      at T = 1:  T linear between the two; observed order;
//   2. the same with a body that lets the heat flux Q in and a body at
//      T = 1:  T = 1 + Q (yb - y) / k. The two bodies have different
//      options: the gate of the option per body;
//   3. test 1 on two levels (AmrML and Amr2);
//   4. a disk at T = 1.5 in a square whose sides are at T = 1: no exact
//      field, so the heat BALANCE (what the sides take is what the disk
//      gives, measured through the energy the gas no longer gains) and the
//      conduction shape factor of a cylinder in a square duct,
//      2 pi / ln(1.08 w / D), an engineering formula good to a few percent.
//
//   5. staircase bodies, flat walls ON cell faces (y = 0.25 and y = 0.75):
//      tests 1 and 2 again, where the linear field is exact for the scheme,
//      on one level and on two (AmrML and Amr2), where the error left is
//      that of the interpolation between levels (order 2);
//   6. test 4 with a staircase disk: heat balance, and the heat rate against
//      that of the cut cells.
//   7. MOVING bodies: the lower body of test 1 slides along x at the speed
//      U = 0.8 (Couette flow with viscous heating), the upper one is at
//      rest. With T1 and T2 on the walls, eta = (y - ya) / L:
//        u = U (1 - eta),  T = T1 + (T2 - T1) eta + mu U^2 eta (1 - eta) / 2k
//      and with the flux Q on the sliding wall:
//        T = T2 + (Q L (1 - eta) + mu U^2 (1 - eta^2) / 2) / k.
//   8. test 7 with TWO GASES (the two-gas cut cells are the moving path):
//      gas 2 (gamma 5/3) alone, same solution with its conductivity
//      mu (1 + Gamma) / Pr; then gas 1 (gamma 1.4) under gas 2: the heat
//      flux k T' is continuous across the interface, which settles where
//      both layers keep their mass (cf. twoLayers).
//
// Witness: the same bodies left adiabatic.

#include "amr/Amr2.hpp"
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

constexpr double MU = 0.05;
const double KT = MU * double(GAMMA) / ((double(GAMMA) - 1) * double(PRANDTL));
constexpr double YA = 0.27, YB = 0.81; // walls of the two flat bodies

CaseDef parse(const std::string& text) {
    const std::string path =
        (std::filesystem::temp_directory_path() / "mm_body_wall.ini").string();
    std::ofstream(path) << text;
    return CaseDef::parse(Config::load(path));
}

template <class Amr>
void wire(Amr& amr, const CaseDef& cd, bool stair = false) {
    amr.fillPhysicalGhosts = [&cd](Grid& g, double t) { cd.fillGhosts(g, t); };
    amr.fillPatchPhysical = [&cd](Grid& g, double t, unsigned s) {
        cd.fillGhostSides(g, t, s);
    };
    if (stair) {
        amr.solidAt = [&cd](Real x, Real y) { return cd.solidAt(x, y); };
        amr.wallAt = [&cd](Real x, Real y) { return cd.wallAt(x, y); };
    } else {
        amr.momentFn = [&cd](double xa, double xb, double ya, double yb) {
            return cd.cutCellMoments(xa, xb, ya, yb);
        };
    }
    amr.init([](Real, Real) { return toCons(Prim{1, 0, 0, 1}); });
}

template <class Amr>
const Grid& baseOf(const Amr& a) {
    if constexpr (requires { a.base; }) return a.base;
    else return a.coarse;
}

struct Flat {
    double eT = 0;   // largest error on T over the full cells of the gap
    double vmax = 0; // largest speed
    std::size_t fine = 0;
};

// Method of the bodies in an AmrConfig: cut cells, or the staircase mask
// that carries the options of the walls.
void method(AmrConfig& a, const CaseDef& cd, bool stair) {
    a.cutCell = a.cutCellO2 = !stair;
    if (!stair) return;
    for (std::size_t k = 0; k < cd.bodyWalls().size(); ++k)
        a.bodyWalls[k] = cd.bodyWalls()[k];
}

// Two flat bodies with walls at ya and yb, x periodic. `walls`: the two
// wall.N lines. `stair`: staircase bodies instead of cut cells.
template <class Amr>
Flat flat(const std::string& walls, int ny, double tEnd, int levels,
          const std::function<double(double)>& exact, double ya = YA,
          double yb = YB, bool stair = false) {
    const int nx = 8;
    const CaseDef cd = parse(
        "mu = " + std::to_string(MU) + "\n[domain]\nx0 = 0\nx1 = " +
        std::to_string(double(nx) / ny) + "\ny0 = 0\ny1 = 1\n[grid]\nnx = " +
        std::to_string(nx) + "\nny = " + std::to_string(ny) +
        "\n[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\n[ic]\ndefault = amb\n"
        "[bc]\nx = periodic\ntop = reflective\nbottom = reflective\n"
        "[solid]\nregion.1 = rect -1 2 -1 " + std::to_string(ya) +
        "\nregion.2 = rect -1 2 " + std::to_string(yb) + " 2\n" + walls);
    AmrConfig a;
    a.blockC = 8;
    a.maxLevels = levels;
    // the band of the walls only (a staircase band needs a finite threshold)
    a.tagThreshold = stair ? Real(10) : Real(1e30);
    a.regridEvery = 2;
    a.subcycle = levels > 1;
    a.periodicX = true;
    a.mu = Real(MU);
    method(a, cd, stair);
    Amr amr(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, a);
    wire(amr, cd, stair);
    Flat o;
    double t = 0;
    while (t < tEnd * (1 - 1e-9)) {
        const Real dt =
            std::min(amr.maxStableDtAll(Real(0.4)), Real(tEnd - t));
        amr.step(dt, t);
        t += double(dt);
        if constexpr (requires { amr.patchCount(1); }) {
            if (levels > 1) o.fine = std::max(o.fine, amr.patchCount(1));
        } else {
            o.fine = std::max(o.fine, amr.patches.size());
        }
    }
    const Grid& b = baseOf(amr);
    const double dy = 1.0 / ny;
    for (int j = NG; j < NG + ny; ++j) {
        const double y = double(b.yc(j));
        if (y - dy / 2 < ya - 1e-9 || y + dy / 2 > yb + 1e-9)
            continue; // full cells only
        for (int i = NG; i < NG + nx; ++i) {
            const Prim w = toPrim(b.at(i, j));
            o.eT = std::max(o.eT,
                            std::fabs(double(w.p) / double(w.rho) - exact(y)));
            o.vmax = std::max(o.vmax, std::hypot(double(w.u), double(w.v)));
        }
    }
    return o;
}

// Test 7: the two flat bodies of test 1 through the MOVING path (bodiesAt),
// the lower one sliding at (U, 0). Errors on T and on u over the full cells.
struct Slide {
    double eT = 0, eU = 0, vmax = 0;
};
// `gam2` > 0: two gases, gas 1 (gamma 1.4) below `ym` and gas 2 (gamma
// `gam2`) above, both at rest at p = 1 and T = 1 (ym < 0: gas 2 only).
constexpr double YM = 0.5625; // on a cell face at ny = 16 and 32
Slide slide(const std::string& walls, int ny, double tEnd, double U,
            const std::function<double(double)>& exactT, int levels = 1,
            double gam2 = 0, double ym = YM) {
    const int nx = 8;
    const CaseDef cd = parse(
        "mu = " + std::to_string(MU) + "\n[domain]\nx0 = 0\nx1 = " +
        std::to_string(double(nx) / ny) + "\ny0 = 0\ny1 = 1\n[grid]\nnx = " +
        std::to_string(nx) + "\nny = " + std::to_string(ny) +
        "\n[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\n[ic]\ndefault = amb\n"
        "[bc]\nx = periodic\ntop = reflective\nbottom = reflective\n"
        "[solid]\nregion.1 = rect -50 50 -1 " + std::to_string(YA) +
        "\nvelocity.1 = " + std::to_string(U) + " 0\nregion.2 = rect -50 50 " +
        std::to_string(YB) + " 2\n" + walls);
    AmrConfig a;
    a.blockC = 8;
    a.maxLevels = levels;
    a.tagThreshold = Real(1e30); // the band of the walls only
    a.regridEvery = 2;
    a.subcycle = levels > 1;
    a.periodicX = true;
    a.mu = Real(MU);
    a.cutCell = a.cutCellO2 = true;
    a.species = gam2 > 0;
    if (gam2 > 0) a.gamma2 = Real(gam2);
    AmrML amr(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, a);
    amr.fillPhysicalGhosts = [&cd](Grid& g, double t) { cd.fillGhosts(g, t); };
    amr.fillPatchPhysical = [&cd](Grid& g, double t, unsigned s) {
        cd.fillGhostSides(g, t, s);
    };
    amr.bodiesAt = [&cd](double t) { return cd.bodiesAt(t); };
    amr.bodyWalls = cd.wallOfBodies();
    if (gam2 > 0) {
        const GasPair gp{Real(1.4), Real(gam2)};
        const auto icY = [ym](Real, Real y) {
            return y > Real(ym) ? Real(1) : Real(0);
        };
        amr.init([&](Real x, Real y) {
                     return toConsG(Prim{1, 0, 0, 1}, gp.Gamma(icY(x, y)));
                 }, icY);
    } else {
        amr.init([](Real, Real) { return toCons(Prim{1, 0, 0, 1}); });
    }
    double t = 0;
    while (t < tEnd * (1 - 1e-9)) {
        const Real dt =
            std::min(amr.maxStableDtAll(Real(0.4)), Real(tEnd - t));
        amr.step(dt, t);
        t += double(dt);
    }
    Slide o;
    const Grid& b = amr.base;
    const double dy = 1.0 / ny;
    for (int j = NG; j < NG + ny; ++j) {
        const double y = double(b.yc(j));
        if (y - dy / 2 < YA || y + dy / 2 > YB) continue; // full cells only
        for (int i = NG; i < NG + nx; ++i) {
            const Prim w = gam2 > 0 ? toPrimG(b.at(i, j),
                                              amr.baseGm()[b.idx(i, j)])
                                    : toPrim(b.at(i, j));
            o.eT = std::max(o.eT,
                            std::fabs(double(w.p) / double(w.rho) - exactT(y)));
            o.eU = std::max(o.eU, std::fabs(double(w.u) - U * (YB - y) /
                                                              (YB - YA)));
            o.vmax = std::max(o.vmax, std::fabs(double(w.v)));
        }
    }
    return o;
}

// Test 8: steady temperature between the sliding wall (YA, speed U) and the
// wall at rest (YB, temperature TB) through two layers of conductivities k1
// (below the interface yi) and k2. The heat flux is k T' = c - s (y - YA),
// s = mu U^2 / L^2. `TA` >= 0: temperature of the sliding wall (it gives c);
// < 0: the flux Q = -TA enters there (c = -Q). yi is where the two layers
// keep the mass they had at rest (thicknesses YM - YA and YB - YM at the
// same density) under one pressure: found by bisection.
std::function<double(double)> twoLayers(double k1, double k2, double U,
                                        double TA, double TB, double* yiOut) {
    const double L = YB - YA, s = MU * U * U / (L * L);
    const auto solve = [=](double yi, double& c) {
        // I(a, b) = int_a^b (c - s (y - YA)) dy = c (b - a) - s J(a, b)
        const auto J = [=](double a, double b) {
            return ((b - YA) * (b - YA) - (a - YA) * (a - YA)) / 2;
        };
        if (TA >= 0)
            c = (TB - TA + s * (J(yi, YB) / k2 + J(YA, yi) / k1)) /
                ((YB - yi) / k2 + (yi - YA) / k1);
        else
            c = TA;
        const double cc = c;
        return [=](double y) {
            const auto I = [=](double a, double b) {
                return cc * (b - a) - s * J(a, b);
            };
            return y > yi ? TB - I(y, YB) / k2
                          : TB - I(yi, YB) / k2 - I(y, yi) / k1;
        };
    };
    const auto ratio = [&](double yi) { // mass below / mass above
        double c = 0;
        const auto T = solve(yi, c);
        const auto mass = [&](double a, double b) {
            const int n = 400;
            double m = 0;
            for (int k = 0; k < n; ++k)
                m += (b - a) / n / T(a + (k + 0.5) * (b - a) / n);
            return m;
        };
        return mass(YA, yi) / mass(yi, YB);
    };
    double lo = YA + 0.01, hi = YB - 0.01;
    for (int it = 0; it < 60; ++it) {
        const double m = 0.5 * (lo + hi);
        (ratio(m) < (YM - YA) / (YB - YM) ? lo : hi) = m;
    }
    double c = 0;
    if (yiOut) *yiOut = 0.5 * (lo + hi);
    return solve(0.5 * (lo + hi), c);
}

// A disk of diameter 0.4 at T = 1.5 in a unit square with sides at T = 1.
// Returns the heat taken by the sides and the energy the gas still gains.
struct Disk {
    double q = 0, gain = 0;
};
Disk disk(bool stair, double tEnd) {
    const int n = 64;
    const CaseDef cd = parse(
        "mu = " + std::to_string(MU) +
        "\n[domain]\nx0 = 0\nx1 = 1\ny0 = 0\ny1 = 1\n[grid]\nnx = " +
        std::to_string(n) + "\nny = " + std::to_string(n) +
        "\n[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\n[ic]\ndefault = amb"
        "\n[bc]\ntop = noslip T 1\nbottom = noslip T 1\nleft = noslip T 1"
        "\nright = noslip T 1\n[solid]\nregion.1 = circle 0.5 0.5 0.2\n"
        "wall.1 = T 1.5\n");
    AmrConfig a;
    a.blockC = 8;
    a.maxLevels = 1;
    a.tagThreshold = Real(1e30);
    a.mu = Real(MU);
    method(a, cd, stair);
    if (!stair) a.tightSides = cd.tightSides();
    AmrML amr(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, a);
    wire(amr, cd, stair);
    // heat taken by the four sides, one-sided as the scheme sees it
    const auto sides = [&] {
        const Grid& b = amr.base;
        const double h = 1.0 / n;
        double q = 0;
        const auto T = [&](int i, int j) {
            const Prim w = toPrim(b.at(i, j));
            return double(w.p) / double(w.rho);
        };
        for (int k = NG; k < NG + n; ++k)
            q += KT * h *
                 ((T(k, NG) - 1) + (T(k, NG + n - 1) - 1) +
                  (T(NG, k) - 1) + (T(NG + n - 1, k) - 1)) / (h / 2);
        return q;
    };
    // energy of the gas (the cells of a staircase body do not count)
    const auto energy = [&] {
        if (!stair) return amr.fluidIntegral(3);
        const Grid& b = amr.base;
        double e = 0;
        for (int j = NG; j < NG + n; ++j)
            for (int i = NG; i < NG + n; ++i)
                if (!cd.solidAt(b.xc(i), b.yc(j)))
                    e += double(b.at(i, j).E) / (double(n) * n);
        return e;
    };
    double t = 0, e0 = 0, e1 = 0, tA = 0;
    while (t < tEnd * (1 - 1e-9)) {
        const Real dt =
            std::min(amr.maxStableDtAll(Real(0.4)), Real(tEnd - t));
        if (tA == 0 && t >= tEnd - 1) {
            tA = t;
            e0 = energy();
        }
        amr.step(dt, t);
        t += double(dt);
    }
    e1 = energy();
        return {sides(), (e1 - e0) / (t - tA)};
}

} // namespace

int main() {
    bool ok = true;

    // ---- 1. two isothermal bodies ------------------------------------------
    const std::string w1 = "wall.1 = T 1.5\nwall.2 = T 1\n";
    const auto T1 = [](double y) {
        return 1.5 - 0.5 * (y - YA) / (YB - YA);
    };
    Flat f1[3];
    for (int k = 0; k < 3; ++k) f1[k] = flat<AmrML>(w1, 16 << k, 10, 1, T1);
    const double ord = std::log2(f1[0].eT / f1[2].eT) / 2;
    std::printf("1. conduction between a body at T = 1.5 (wall at y = %.2f) "
                "and a body at T = 1 (y = %.2f), t = 10\n", YA, YB);
    for (int k = 0; k < 3; ++k)
        std::printf("   ny = %2d: error on T %.2e, largest speed %.1e\n",
                    16 << k, f1[k].eT, f1[k].vmax);
    std::printf("   observed order, 16 -> 64: %.2f\n", ord);
    {
        const Flat a = flat<AmrML>("", 32, 10, 1, T1);
        std::printf("   the same bodies left adiabatic: error on T %.2e\n",
                    a.eT);
        ok = ok && a.eT > 20 * f1[1].eT;
    }
    ok = ok && f1[1].eT < 3e-4 && ord > 1.5 && f1[1].vmax < 1e-3;

    // ---- 2. imposed flux on one body, temperature on the other -------------
    const double Q = 0.05;
    const auto T2 = [&](double y) { return 1 + Q * (YB - y) / KT; };
    const Flat f2 = flat<AmrML>("wall.1 = flux 0.05\nwall.2 = T 1\n", 32, 25,
                                1, T2);
    std::printf("2. lower body letting the flux Q = %.2f in, upper body at "
                "T = 1, ny = 32, t = 25\n   error on T %.2e (T at the lower "
                "wall %.4f), largest speed %.1e\n",
                Q, f2.eT, T2(YA), f2.vmax);
    ok = ok && f2.eT < 3e-4 && f2.vmax < 1e-3;

    // ---- 3. two levels -----------------------------------------------------
    const Flat f3 = flat<AmrML>(w1, 16, 10, 2, T1);
    const Flat f3b = flat<Amr2>(w1, 16, 10, 2, T1);
    std::printf("3. test 1 on 2 subcycled levels, ny = 16: AmrML error on T "
                "%.2e (up to %zu fine patches), Amr2 %.2e (%zu); one level: "
                "%.2e\n", f3.eT, f3.fine, f3b.eT, f3b.fine, f1[0].eT);
    ok = ok && f3.fine > 0 && f3b.fine > 0 && f3.eT < f1[0].eT &&
         f3b.eT < f1[0].eT;

    // ---- 4. a disk in a square ---------------------------------------------
    const double D = 0.4;
    const double qRef = 2 * M_PI / std::log(1.08 / D) * KT * 0.5;
    const Disk d4 = disk(false, 8);
    std::printf("4. disk of diameter %.1f at T = 1.5 in a unit square with "
                "sides at T = 1, 64 cells, t = 8\n   heat taken by the "
                "sides %.5f; shape factor formula %.5f (%+.1f%%); energy "
                "still gained by the gas / heat of the sides %.1e\n", D,
                d4.q, qRef, 100 * (d4.q / qRef - 1), d4.gain / d4.q);
    ok = ok && std::fabs(d4.q / qRef - 1) < 0.02 &&
         std::fabs(d4.gain / d4.q) < 1e-6;

    // ---- 5. staircase bodies, flat walls on cell faces ---------------------
    const double ya = 0.25, yb = 0.75;
    const auto T5 = [&](double y) { return 1.5 - 0.5 * (y - ya) / (yb - ya); };
    const auto T5q = [&](double y) { return 1 + Q * (yb - y) / KT; };
    const std::string w5q = "wall.1 = flux 0.05\nwall.2 = T 1\n";
    const Flat s1 = flat<AmrML>(w1, 16, 8, 1, T5, ya, yb, true);
    const Flat s2 = flat<AmrML>(w5q, 16, 25, 1, T5q, ya, yb, true);
    const Flat s0 = flat<AmrML>("", 16, 8, 1, T5, ya, yb, true);
    const Flat s3 = flat<AmrML>(w1, 16, 8, 2, T5, ya, yb, true);
    const Flat s4 = flat<Amr2>(w5q, 16, 25, 2, T5q, ya, yb, true);
    const Flat s3b = flat<AmrML>(w1, 32, 8, 2, T5, ya, yb, true);
    const double ord5 = std::log2(s3.eT / s3b.eT);
    std::printf("5. staircase bodies, walls on the faces y = %.2f and %.2f, "
                "ny = 16\n   T 1.5 / T 1: error on T %.2e (adiabatic: %.2e); "
                "flux %.2f / T 1: %.2e; largest speed %.1e\n   2 levels "
                "(the error is that of the interpolation between levels): "
                "AmrML T / T %.2e (up to %zu fine patches), %.2e with ny = "
                "32 (order %.2f); Amr2 flux / T %.2e (%zu)\n", ya, yb, s1.eT,
                s0.eT, Q, s2.eT, std::max(s1.vmax, s2.vmax), s3.eT, s3.fine,
                s3b.eT, ord5, s4.eT, s4.fine);
    ok = ok && s1.eT < 1e-4 && s2.eT < 1e-4 && s0.eT > 0.1 &&
         std::max(s1.vmax, s2.vmax) < 1e-3 && s3.fine > 0 && s4.fine > 0 &&
         s3.eT < 4e-4 && s4.eT < 4e-4 && ord5 > 1.5;

    // ---- 6. a staircase disk in a square -----------------------------------
    const Disk d6 = disk(true, 8);
    std::printf("6. test 4 with a staircase disk: heat taken by the sides "
                "%.5f (%+.1f%% of the cut cells, %+.1f%% of the formula); "
                "energy still gained by the gas / heat of the sides %.1e\n",
                d6.q, 100 * (d6.q / d4.q - 1), 100 * (d6.q / qRef - 1),
                d6.gain / d6.q);
    ok = ok && std::fabs(d6.q / d4.q - 1) < 0.05 &&
         std::fabs(d6.gain / d6.q) < 1e-6;

    // ---- 7. moving bodies ---------------------------------------------------
    const double U = 0.8, L = YB - YA;
    const auto eta = [&](double y) { return (y - YA) / L; };
    const auto T7 = [&](double y) {
        return 1.5 - 0.5 * eta(y) + MU * U * U * eta(y) * (1 - eta(y)) / (2 * KT);
    };
    const auto T7q = [&](double y) {
        return 1 + (Q * L * (1 - eta(y)) +
                    MU * U * U * (1 - eta(y) * eta(y)) / 2) / KT;
    };
    const Slide m1 = slide(w1, 16, 10, U, T7);
    const Slide m2 = slide(w1, 32, 10, U, T7);
    const Slide mq = slide("wall.1 = flux 0.05\nwall.2 = T 1\n", 32, 25, U, T7q);
    const Slide m0 = slide("", 32, 10, U, T7);
    const Slide ml = slide(w1, 16, 10, U, T7, 2);
    const double ord7 = std::log2(m1.eT / m2.eT);
    std::printf("7. moving bodies: the lower body slides at U = %.1f (viscous "
                "heating up to %.4f), t = 10\n   T 1.5 / T 1: error on T "
                "%.2e (ny = 16), %.2e (ny = 32), order %.2f; on u %.2e; "
                "largest |v| %.1e\n   flux %.2f on the sliding body / T 1, "
                "ny = 32, t = 25: error on T %.2e, on u %.2e\n   2 "
                "subcycled levels, ny = 16, T 1.5 / T 1: error on T %.2e "
                "(one level: %.2e)\n   the same bodies left adiabatic: "
                "error on T %.2e\n", U, MU * U * U / (8 * KT), m1.eT, m2.eT,
                ord7, m2.eU, m2.vmax, Q, mq.eT, mq.eU, ml.eT, m1.eT, m0.eT);
    ok = ok && m2.eT < 5e-4 && mq.eT < 5e-4 && m2.eU < 5e-4 && ord7 > 1.5 &&
         m0.eT > 20 * m2.eT && ml.eT < m1.eT;

    // ---- 8. two gases --------------------------------------------------------
    {
        const double G2 = 5.0 / 3.0;
        const double k2 = MU * G2 / ((G2 - 1) * double(PRANDTL));
        double yiT = 0, yiQ = 0;
        const auto T8 = twoLayers(KT, k2, U, 1.5, 1, &yiT);
        const auto T8q = twoLayers(KT, k2, U, -Q, 1, &yiQ);
        const Slide a1 = slide(w1, 16, 10, U, T8, 1, G2);
        const Slide a2 = slide(w1, 32, 10, U, T8, 1, G2);
        const Slide aq = slide("wall.1 = flux 0.05\nwall.2 = T 1\n", 32, 25,
                               U, T8q, 1, G2);
        const Slide al = slide(w1, 16, 10, U, T8, 2, G2);
        // the one-gas solution, for the record
        const Slide a0 = slide(w1, 32, 10, U, T7, 1, G2);
        // gas 2 alone: the solution of test 7 with its conductivity, and no
        // interface to limit the order
        const auto T8u = [&](double y) {
            return 1.5 - 0.5 * eta(y) +
                   MU * U * U * eta(y) * (1 - eta(y)) / (2 * k2);
        };
        const Slide u1 = slide(w1, 16, 10, U, T8u, 1, G2, -1);
        const Slide u2 = slide(w1, 32, 10, U, T8u, 1, G2, -1);
        const double ord8 = std::log2(u1.eT / u2.eT);
        std::printf("8. test 7 with two gases (gamma 1.4 and 5/3: k = %.4f "
                    "and %.4f)\n   gas 2 alone, T 1.5 / T 1: error on T "
                    "%.2e (ny = 16), %.2e (ny = 32), order %.2f; on u "
                    "%.2e\n   gas 1 below y = %.4f, gas 2 above (the "
                    "interface settles at %.4f, inside a cell: order 1 at "
                    "most): error on T %.2e (ny = 16), %.2e (ny = 32); on u "
                    "%.2e; largest |v| %.1e; against the one-gas solution "
                    "%.2e\n   flux %.2f on the sliding body / T 1 "
                    "(interface at %.4f), ny = 32, t = 25: error on T "
                    "%.2e, on u %.2e\n   2 subcycled levels, ny = 16: "
                    "error on T %.2e\n", KT, k2, u1.eT, u2.eT, ord8, u2.eU,
                    YM, yiT, a1.eT, a2.eT, a2.eU, a2.vmax, a0.eT, Q, yiQ,
                    aq.eT, aq.eU, al.eT);
        ok = ok && u2.eT < 5e-4 && ord8 > 1.5 && u2.eU < 5e-4 &&
             a2.eT < 4e-3 && a2.eT < a1.eT && aq.eT < 2e-3 &&
             a2.eU < 5e-4 && a0.eT > 5 * a2.eT && al.eT < a1.eT;
    }

    std::printf("gates: error on T 3e-4 at ny = 32 (tests 1 and 2), order > "
                "1.5, gas at rest to 1e-3, the option matters (20 times), "
                "better on 2 levels than on one, shape factor to 2%%, steady "
                "to 1e-6; staircase: error on T 1e-4 on one level, 4e-4 on "
                "two with order > 1.5, disk within 5%% of the cut cells; "
                "moving: error on T and u 5e-4 at ny = 32, order > 1.5, "
                "better on 2 levels; two gases: the same for gas 2 alone, "
                "layers: T 4e-3 (2e-3 with the flux), 5 times better than "
                "the one-gas solution, better on 2 levels\n%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
