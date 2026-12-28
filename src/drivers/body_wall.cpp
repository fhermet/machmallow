// Gate of the thermal options of the walls of the bodies, `[solid] wall.N =
// T TW | flux Q`, on cut cells at rest, through the path of the runner
// (CaseDef -> AmrML / Amr2). Gas at rest, constant mu and conductivity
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
void wire(Amr& amr, const CaseDef& cd, Real h) {
    amr.fillPhysicalGhosts = [&cd](Grid& g, double t) { cd.fillGhosts(g, t); };
    amr.fillPatchPhysical = [&cd](Grid& g, double t, unsigned s) {
        cd.fillGhostSides(g, t, s);
    };
    amr.momentFn = [&cd](double xa, double xb, double ya, double yb) {
        return cd.cutCellMoments(xa, xb, ya, yb);
    };
    if (cd.hasBodyWalls())
        amr.bodyWallAt = [&cd, h](Real x, Real y, Real nx, Real ny) {
            return cd.bodyWallAt(x, y, nx, ny, h);
        };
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

// Two flat bodies, x periodic. `walls`: the two wall.N lines.
template <class Amr>
Flat flat(const std::string& walls, int ny, double tEnd, int levels,
          const std::function<double(double)>& exact) {
    const int nx = 8;
    const CaseDef cd = parse(
        "mu = " + std::to_string(MU) + "\n[domain]\nx0 = 0\nx1 = " +
        std::to_string(double(nx) / ny) + "\ny0 = 0\ny1 = 1\n[grid]\nnx = " +
        std::to_string(nx) + "\nny = " + std::to_string(ny) +
        "\n[state.amb]\nrho = 1\nu = 0\nv = 0\np = 1\n[ic]\ndefault = amb\n"
        "[bc]\nx = periodic\ntop = reflective\nbottom = reflective\n"
        "[solid]\nregion.1 = rect -1 2 -1 " + std::to_string(YA) +
        "\nregion.2 = rect -1 2 " + std::to_string(YB) + " 2\n" + walls);
    AmrConfig a;
    a.blockC = 8;
    a.maxLevels = levels;
    a.tagThreshold = Real(1e30); // the band of the walls only
    a.regridEvery = 2;
    a.subcycle = levels > 1;
    a.periodicX = true;
    a.mu = Real(MU);
    a.cutCell = a.cutCellO2 = true;
    Amr amr(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, a);
    wire(amr, cd, Real(1.0 / ny) / Real(1 << (levels - 1)));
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
        if (y - dy / 2 < YA || y + dy / 2 > YB) continue; // full cells only
        for (int i = NG; i < NG + nx; ++i) {
            const Prim w = toPrim(b.at(i, j));
            o.eT = std::max(o.eT,
                            std::fabs(double(w.p) / double(w.rho) - exact(y)));
            o.vmax = std::max(o.vmax, std::hypot(double(w.u), double(w.v)));
        }
    }
    return o;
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
    for (int k = 0; k < 3; ++k) f1[k] = flat<AmrML>(w1, 16 << k, 40, 1, T1);
    const double ord = std::log2(f1[0].eT / f1[2].eT) / 2;
    std::printf("1. conduction between a body at T = 1.5 (wall at y = %.2f) "
                "and a body at T = 1 (y = %.2f), t = 40\n", YA, YB);
    for (int k = 0; k < 3; ++k)
        std::printf("   ny = %2d: error on T %.2e, largest speed %.1e\n",
                    16 << k, f1[k].eT, f1[k].vmax);
    std::printf("   observed order, 16 -> 64: %.2f\n", ord);
    {
        const Flat a = flat<AmrML>("", 32, 40, 1, T1);
        std::printf("   the same bodies left adiabatic: error on T %.2e\n",
                    a.eT);
        ok = ok && a.eT > 20 * f1[1].eT;
    }
    ok = ok && f1[1].eT < 3e-4 && ord > 1.5 && f1[1].vmax < 1e-3;

    // ---- 2. imposed flux on one body, temperature on the other -------------
    const double Q = 0.05;
    const auto T2 = [&](double y) { return 1 + Q * (YB - y) / KT; };
    const Flat f2 = flat<AmrML>("wall.1 = flux 0.05\nwall.2 = T 1\n", 32, 80,
                                1, T2);
    std::printf("2. lower body letting the flux Q = %.2f in, upper body at "
                "T = 1, ny = 32, t = 80\n   error on T %.2e (T at the lower "
                "wall %.4f), largest speed %.1e\n",
                Q, f2.eT, T2(YA), f2.vmax);
    ok = ok && f2.eT < 3e-4 && f2.vmax < 1e-3;

    // ---- 3. two levels -----------------------------------------------------
    const Flat f3 = flat<AmrML>(w1, 16, 40, 2, T1);
    const Flat f3b = flat<Amr2>(w1, 16, 40, 2, T1);
    std::printf("3. test 1 on 2 subcycled levels, ny = 16: AmrML error on T "
                "%.2e (up to %zu fine patches), Amr2 %.2e (%zu); one level: "
                "%.2e\n", f3.eT, f3.fine, f3b.eT, f3b.fine, f1[0].eT);
    ok = ok && f3.fine > 0 && f3b.fine > 0 && f3.eT < f1[0].eT &&
         f3b.eT < f1[0].eT;

    // ---- 4. a disk in a square ---------------------------------------------
    {
        const int n = 64;
        const double D = 0.4;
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
        a.cutCell = a.cutCellO2 = true;
        a.tightSides = cd.tightSides();
        AmrML amr(cd.nx, cd.ny, cd.x0, cd.y0, cd.lx, cd.ly, a);
        wire(amr, cd, Real(1.0 / n));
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
        double t = 0, e0 = 0, e1 = 0, tA = 0;
        const double tEnd = 30;
        while (t < tEnd * (1 - 1e-9)) {
            const Real dt =
                std::min(amr.maxStableDtAll(Real(0.4)), Real(tEnd - t));
            if (tA == 0 && t >= tEnd - 1) {
                tA = t;
                e0 = amr.fluidIntegral(3);
            }
            amr.step(dt, t);
            t += double(dt);
        }
        e1 = amr.fluidIntegral(3);
        const double qS = sides();
        const double gain = (e1 - e0) / (t - tA); // energy the gas still gains
        const double shape = 2 * M_PI / std::log(1.08 / D);
        const double qRef = shape * KT * 0.5;
        std::printf("4. disk of diameter %.1f at T = 1.5 in a unit square "
                    "with sides at T = 1, %d cells, t = %.0f\n   heat taken "
                    "by the sides %.5f; shape factor formula %.5f (%+.1f%%); "
                    "energy still gained by the gas / heat of the sides "
                    "%.1e\n", D, n, tEnd, qS, qRef, 100 * (qS / qRef - 1),
                    gain / qS);
        ok = ok && std::fabs(qS / qRef - 1) < 0.02 &&
             std::fabs(gain / qS) < 1e-6;
    }

    std::printf("gates: error on T 3e-4 at ny = 32 (tests 1 and 2), order > "
                "1.5, gas at rest to 1e-3, the option matters (20 times), "
                "better on 2 levels than on one, shape factor to 2%%, steady "
                "to 1e-6\n%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
