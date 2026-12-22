// Moving cut cells, increment 2: single-grid 1st-order solver for bodies in
// prescribed rigid translation (solver/CutCellMoving.hpp). Gates:
//   1. free stream — a uniform flow moving WITH the body stays uniform while
//      the body crosses the grid (the discrete geometric conservation law),
//      for an oblique motion and for a grid-aligned box moving along x;
//   2. conservation — a body moving through a closed box: the mass is
//      conserved and the energy gained equals the work of the walls;
//   3. piston — a full-height block started impulsively at 0.25 c0: exact
//      shock ahead (Rankine-Hugoniot) and exact centred expansion behind;
//      plateau pressures, L1 convergence, and the pressure ripple the wall
//      leaves as it sweeps the cells.

#include "core/Boundary.hpp"
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "physics/Euler.hpp"
#include "solver/CutCellMoving.hpp"
#include "solver/Muscl2D.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace mm;
using cutcell::Body;
using cutcell::Polygon;

namespace {

const double G = double(GAMMA);

// ---- gate 1 ----------------------------------------------------------------
double freeStream(const Polygon& poly, double wx, double wy, int nsteps) {
    const int N = 64;
    Grid g(N, N, 0, 0, 1, 1);
    const Prim w0{Real(1.4), Real(wx), Real(wy), Real(1)};
    for (auto& q : g.q) q = toCons(w0);
    const auto fill = [](Grid& gg) {
        fillTransmissiveLeft(gg); fillTransmissiveRight(gg);
        fillTransmissiveBottom(gg); fillTransmissiveTop(gg);
    };
    const Real dt = Real(0.4) * g.dx / Real(1.0 + std::hypot(wx, wy));
    Polygon p = poly;
    double err = 0;
    for (int n = 0; n < nsteps; ++n) {
        const Body b{p, wx * double(dt), wy * double(dt)};
        const auto M = cutcell::buildMoving(g, {b}, double(dt));
        stepCutCellMoving(g, M, dt, fill);
        p = cutcell::translated(p, b.dx, b.dy);
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                if (M.g1.at(i, j).vol <= Real(1e-9)) continue;
                const Prim w = toPrim(g.at(i, j));
                err = std::max({err, std::fabs(double(w.rho) - 1.4) / 1.4,
                                std::fabs(double(w.u) - wx),
                                std::fabs(double(w.v) - wy),
                                std::fabs(double(w.p) - 1.0)});
            }
    }
    return err;
}

// ---- gate 3: exact piston solution -----------------------------------------
struct Piston {
    double w, rho0 = 1.4, p0 = 1.0, c0 = 1.0;
    double p2, rho2, Ws;        // shock ahead
    double p3, rho3, c3;        // uniform region behind the tail of the fan
    explicit Piston(double w_) : w(w_) {
        // shock: w = (c0/G)(P-1) sqrt( (2G/(G+1)) / (P + (G-1)/(G+1)) )
        double lo = 1, hi = 50;
        for (int it = 0; it < 200; ++it) {
            const double P = 0.5 * (lo + hi);
            const double u = c0 / G * (P - 1) *
                             std::sqrt((2 * G / (G + 1)) /
                                       (P + (G - 1) / (G + 1)));
            (u < w ? lo : hi) = P;
        }
        const double P = 0.5 * (lo + hi);
        p2 = P * p0;
        Ws = c0 * std::sqrt(1 + (G + 1) / (2 * G) * (P - 1));
        rho2 = rho0 * Ws / (Ws - w);
        c3 = c0 - 0.5 * (G - 1) * w;
        p3 = p0 * std::pow(c3 / c0, 2 * G / (G - 1));
        rho3 = rho0 * std::pow(c3 / c0, 2 / (G - 1));
    }
    // state at (x,t); the block occupies [xb + w t, xf + w t]
    Prim at(double x, double t, double xb, double xf) const {
        if (x > xf + w * t) {                       // ahead: shock
            if (x < xf + Ws * t) return {Real(rho2), Real(w), 0, Real(p2)};
            return {Real(rho0), 0, 0, Real(p0)};
        }
        const double xi = (x - xb) / t;             // behind: centred fan
        if (xi <= -c0) return {Real(rho0), 0, 0, Real(p0)};
        const double xiTail = 0.5 * (G + 1) * w - c0;
        if (xi >= xiTail) return {Real(rho3), Real(w), 0, Real(p3)};
        const double u = 2 / (G + 1) * (c0 + xi), c = c0 - 0.5 * (G - 1) * u;
        return {Real(rho0 * std::pow(c / c0, 2 / (G - 1))), Real(u), 0,
                Real(p0 * std::pow(c / c0, 2 * G / (G - 1)))};
    }
};

struct PistonResult {
    double l1 = 0, pFront = 0, pBack = 0, ripple = 0;
};

PistonResult runPiston(int nx, const Piston& ex, double T) {
    const int ny = 4;
    const double L = 5.0, xb = 2.0, xf = 2.5;
    const double h = L / nx;
    Grid g(nx, ny, 0, 0, Real(L), Real(ny * h));
    for (auto& q : g.q) q = toCons({Real(ex.rho0), 0, 0, Real(ex.p0)});
    const auto fill = [](Grid& gg) {
        fillTransmissiveLeft(gg); fillTransmissiveRight(gg);
        fillPeriodicY(gg);
    };
    Polygon p{{xb, -1}, {xf, -1}, {xf, 2}, {xb, 2}};   // full-height block
    double t = 0, pmin = 1e30, pmax = -1e30;
    cutcell::Geometry last;
    while (t < T - 1e-12) {
        // acoustic CFL, and the wall crosses at most half a cell per step
        Real dt = std::min(maxStableDt(g, Real(0.4)),
                           Real(0.5) * g.dx / Real(ex.w));
        if (t + double(dt) > T) dt = Real(T - t);
        const Body b{p, ex.w * double(dt), 0};
        const auto M = cutcell::buildMoving(g, {b}, double(dt));
        stepCutCellMoving(g, M, dt, fill);
        p = cutcell::translated(p, b.dx, 0);
        t += double(dt);
        last = M.g1;
        // pressure felt 3 cells ahead of the moving face (ripple of the wall)
        if (t > 0.3 * T) {
            const int ip = NG + int((xf + ex.w * t) / h) + 3;
            const double pp = double(toPrim(g.at(ip, NG + 1)).p);
            pmin = std::min(pmin, pp);
            pmax = std::max(pmax, pp);
        }
    }
    PistonResult r;
    r.ripple = (pmax - pmin) / (ex.p2 - ex.p0);
    double sf = 0, nf = 0, sb = 0, nb = 0, vol = 0;
    const int j = NG + 1;
    for (int i = NG; i < NG + nx; ++i) {
        const double k = double(last.at(i, j).vol);
        if (k <= 1e-9) continue;
        const double x = double(g.xc(i));
        const Prim w = toPrim(g.at(i, j));
        const Prim e = ex.at(x, T, xb, xf);
        r.l1 += k * h * std::fabs(double(w.rho) - double(e.rho));
        vol += k * h;
        const double face = xf + ex.w * T, shock = xf + ex.Ws * T;
        if (x > face + 0.25 * (shock - face) && x < shock - 0.25 * (shock - face)) {
            sf += double(w.p); nf += 1;
        }
        const double back = xb + ex.w * T;
        const double tail = xb + (0.5 * (G + 1) * ex.w - ex.c0) * T;
        if (x > tail + 0.25 * (back - tail) && x < back - 0.25 * (back - tail)) {
            sb += double(w.p); nb += 1;
        }
    }
    r.l1 /= vol;
    r.pFront = sf / nf;
    r.pBack = sb / nb;
    return r;
}

} // namespace

int main() {
    bool ok = true;

    // ---- gate 1: free stream moving with the body ---------------------------
    {
        const Polygon quad{{0.22, 0.20}, {0.47, 0.26}, {0.41, 0.49},
                           {0.18, 0.43}};
        const Polygon box{{0.125, 0.375}, {0.375, 0.375}, {0.375, 0.625},
                          {0.125, 0.625}};         // on cell faces at t = 0
        const double e1 = freeStream(quad, 0.30, 0.17, 150);
        const double e2 = freeStream(box, 0.30, 0.0, 150);
        const double e3 = freeStream(box, 0.0, -0.25, 150);
        std::printf("free stream moving with the body (150 steps)\n");
        std::printf("  oblique quad, w=(0.30,0.17) : max error %.3e\n", e1);
        std::printf("  aligned box,  w=(0.30,0)    : max error %.3e\n", e2);
        std::printf("  aligned box,  w=(0,-0.25)   : max error %.3e\n", e3);
        ok = ok && e1 < 1e-5 && e2 < 1e-5 && e3 < 1e-5;
    }

    // ---- gate 2: conservation in a closed box -------------------------------
    {
        const int N = 64;
        Grid g(N, N, 0, 0, 1, 1);
        for (auto& q : g.q) q = toCons({Real(1.4), 0, 0, Real(1)});
        const auto fill = [](Grid& gg) {
            fillReflectiveLeft(gg); fillReflectiveRight(gg);
            fillReflectiveBottom(gg); fillReflectiveTop(gg);
        };
        Polygon p{{0.22, 0.30}, {0.40, 0.26}, {0.47, 0.44}, {0.27, 0.52}};
        const double wx = 0.20, wy = 0.10;
        const Real dt = Real(0.4) * g.dx / Real(1.6);
        double m0 = 0, e0 = 0, work = 0, m1 = 0, e1 = 0;
        const int nsteps = 300;
        for (int n = 0; n < nsteps; ++n) {
            const Body b{p, wx * double(dt), wy * double(dt)};
            const auto M = cutcell::buildMoving(g, {b}, double(dt));
            if (n == 0) {
                m0 = cutTotalMass(g, M.g0);
                e0 = cutTotalEnergy(g, M.g0);
            }
            work += stepCutCellMoving(g, M, dt, fill);
            p = cutcell::translated(p, b.dx, b.dy);
            if (n == nsteps - 1) {
                m1 = cutTotalMass(g, M.g1);
                e1 = cutTotalEnergy(g, M.g1);
            }
        }
        const double dm = std::fabs(m1 - m0) / m0;
        const double de = std::fabs(e1 - e0 - work) / e0;
        std::printf("closed box, body moving %d steps (%.2f cells/step)\n",
                    nsteps, std::hypot(wx, wy) * double(dt) / double(g.dx));
        std::printf("  mass drift %.3e | energy gained %.4e, wall work %.4e, "
                    "imbalance %.3e\n", dm, e1 - e0, work, de);
        // measured 7e-9 / 2e-8: the fp32 floor
        ok = ok && dm < 1e-6 && de < 1e-6;
    }

    // ---- gate 3: piston -----------------------------------------------------
    {
        // subsonic (the train regime) and sonic piston; T keeps the shock
        // and the head of the fan inside the domain
        for (const double wp : {0.25, 1.0}) {
        const Piston ex(wp);
        const double T = std::min(1.6, 0.9 * 2.5 / ex.Ws);
        std::printf("piston at %.2f c0: exact shock p2/p0 = %.5f (Ws = %.4f),"
                    " expansion p3/p0 = %.5f\n", wp, ex.p2, ex.Ws, ex.p3);
        std::printf("%6s %12s %12s %12s %12s\n", "nx", "L1(rho)", "p front",
                    "p back", "ripple");
        double prev = 0, order = 0;
        PistonResult r;
        for (int nx : {200, 400, 800}) {
            r = runPiston(nx, ex, T);
            std::printf("%6d %12.4e %12.5f %12.5f %11.2f%%\n", nx, r.l1,
                        r.pFront, r.pBack, 100 * r.ripple);
            if (prev > 0) order = std::log2(prev / r.l1);
            prev = r.l1;
        }
        const double ef = std::fabs(r.pFront - ex.p2) / (ex.p2 - ex.p0);
        const double eb = std::fabs(r.pBack - ex.p3) / (ex.p0 - ex.p3);
        std::printf("  L1 order %.2f | plateau errors (fraction of the jump): "
                    "front %.3e, back %.3e\n", order, ef, eb);
        // 1st-order scheme on a shock + a fan: order ~0.8; plateaus measured
        // at 1e-4 of the jump, ripple at 0.02-0.04% on the finest grid
        ok = ok && order > 0.7 && ef < 2e-3 && eb < 2e-3 && r.ripple < 0.005;
        }
    }

    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
