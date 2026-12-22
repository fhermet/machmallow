// Moving cut cells, increment 3: 2nd order (stepCutCellMovingO2 — LSQ
// reconstruction + two-stage time integration on the extensive balance).
// Gates:
//   1. free stream moving with the body, and closed-box conservation, still
//      hold at 2nd order (the reconstruction must not break the GCL);
//   2. design order in 2D — a smooth entropy blob carried by a uniform flow,
//      with an oblique body moving at the flow velocity THROUGH the blob: the
//      wall moves with the fluid, so the rigidly advected blob is an exact
//      solution whatever the body shape. Unlimited gradients (the limiter
//      clips smooth extrema), L1 order vs the 1st-order scheme;
//   3. design order with a wall that DRIVES the flow — a piston withdrawn
//      smoothly: exact simple wave by characteristics;
//   4. shock piston with the limiter on: plateaus, wall ripple, and an L1
//      error below the 1st-order scheme's.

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

template <class Fill>
double advance(Grid& g, const cutcell::MovingGeometry& M, Real dt, Fill fill,
               int order, bool limited) {
    return order == 1 ? stepCutCellMoving(g, M, dt, fill)
                      : stepCutCellMovingO2(g, M, dt, fill, limited);
}

// ---- gate 1 ----------------------------------------------------------------
double freeStream(const Polygon& poly, double wx, double wy, bool limited) {
    const int N = 64;
    Grid g(N, N, 0, 0, 1, 1);
    for (auto& q : g.q) q = toCons({Real(1.4), Real(wx), Real(wy), Real(1)});
    const auto fill = [](Grid& gg) {
        fillTransmissiveLeft(gg); fillTransmissiveRight(gg);
        fillTransmissiveBottom(gg); fillTransmissiveTop(gg);
    };
    const Real dt = Real(0.4) * g.dx / Real(1.0 + std::hypot(wx, wy));
    Polygon p = poly;
    double err = 0;
    for (int n = 0; n < 150; ++n) {
        const Body b{p, wx * double(dt), wy * double(dt)};
        const auto M = cutcell::buildMoving(g, {b}, double(dt));
        stepCutCellMovingO2(g, M, dt, fill, limited);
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

// ---- gate 2: entropy blob, body moving with the flow ------------------------
double blobError(int N, int order) {
    const double ux = 0.6, uy = 0.3, A = 0.2, sig = 0.07, tEnd = 0.3;
    const double bx0 = 0.36, by0 = 0.33;          // blob centre: on the body
    const auto exact = [&](double x, double y, double t) {
        const double cx = bx0 + ux * t, cy = by0 + uy * t;
        const double r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
        return Prim{Real(1 + A * std::exp(-r2 / (2 * sig * sig))), Real(ux),
                    Real(uy), Real(1)};
    };
    Grid g(N, N, 0, 0, 1, 1);
    for (int j = 0; j < g.toty(); ++j)
        for (int i = 0; i < g.totx(); ++i)
            g.at(i, j) = toCons(exact(g.xc(i), g.yc(j), 0));
    double tNow = 0;
    const auto fill = [&](Grid& gg) {             // exact Dirichlet in ghosts
        for (int j = 0; j < gg.toty(); ++j)
            for (int i = 0; i < gg.totx(); ++i)
                if (i < NG || i >= NG + gg.nx || j < NG || j >= NG + gg.ny)
                    gg.at(i, j) = toCons(exact(gg.xc(i), gg.yc(j), tNow));
    };
    Polygon p{{0.22, 0.20}, {0.40, 0.24}, {0.36, 0.33}, {0.25, 0.37}};
    double t = 0;
    cutcell::Geometry last;
    while (t < tEnd - 1e-12) {
        Real dt = Real(0.4) * g.dx / Real(1.0 + std::hypot(ux, uy));
        if (t + double(dt) > tEnd) dt = Real(tEnd - t);
        const Body b{p, ux * double(dt), uy * double(dt)};
        const auto M = cutcell::buildMoving(g, {b}, double(dt));
        tNow = t;
        advance(g, M, dt, fill, order, /*limited=*/false);
        p = cutcell::translated(p, b.dx, b.dy);
        t += double(dt);
        last = M.g1;
    }
    double l1 = 0, area = 0;
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            const double k = double(last.at(i, j).vol);
            if (k <= 1e-9) continue;
            const double re = double(exact(g.xc(i), g.yc(j), tEnd).rho);
            l1 += k * std::fabs(double(toPrim(g.at(i, j)).rho) - re);
            area += k;
        }
    return l1 / area;
}

// ---- gate 3: smoothly withdrawn piston (exact simple wave) ------------------
// Gas at rest on the right of a wall that moves to the left with velocity
// -W s(t), s ramping smoothly from 0 to 1 over T1: a pure expansion, smooth
// for all times (no characteristic crossing). Along the C+ characteristic leaving the wall at time tau,
// u = w(tau), c = c0 + (G-1)/2 u, x = xp(tau) + (u + c)(t - tau).
struct SmoothPiston {
    double W = 0.3, T1 = 0.5, xf = 1.0, rho0 = 1.4, p0 = 1.0, c0 = 1.0;
    // quintic ramp 10a^3 - 15a^4 + 6a^5: velocity AND acceleration
    // continuous at both ends, so the exact wave is C2 (a mere cosine ramp
    // leaves curvature jumps that cap the measured order at ~1.7)
    double vel(double t) const {
        if (t >= T1) return -W;
        const double a = t / T1;
        return -W * (10 * a * a * a - 15 * a * a * a * a +
                     6 * a * a * a * a * a);
    }
    Prim at(double x, double t) const {
        if (x >= xf + c0 * t) return {Real(rho0), 0, 0, Real(p0)};
        double lo = 0, hi = t;                    // F(lo) >= 0 >= F(hi)
        for (int it = 0; it < 100; ++it) {
            const double tau = 0.5 * (lo + hi);
            const double u = vel(tau), c = c0 + 0.5 * (G - 1) * u;
            const double F = posAt(tau) + (u + c) * (t - tau) - x;
            (F > 0 ? lo : hi) = tau;
        }
        const double u = vel(0.5 * (lo + hi)), c = c0 + 0.5 * (G - 1) * u;
        return {Real(rho0 * std::pow(c / c0, 2 / (G - 1))), Real(u), 0,
                Real(p0 * std::pow(c / c0, 2 * G / (G - 1)))};
    }
    double posAt(double t) const {
        const double a = std::min(t / T1, 1.0);
        const double I = T1 * (2.5 * a * a * a * a - 3 * a * a * a * a * a +
                               a * a * a * a * a * a);
        return xf - W * I - (t > T1 ? W * (t - T1) : 0.0);
    }
};

double smoothPistonError(int nx, int order) {
    const SmoothPiston ex;
    const int ny = 4;
    const double L = 4.0, T = 1.0, h = L / nx;
    Grid g(nx, ny, 0, 0, Real(L), Real(ny * h));
    for (auto& q : g.q) q = toCons({Real(ex.rho0), 0, 0, Real(ex.p0)});
    const auto fill = [](Grid& gg) {
        fillTransmissiveLeft(gg); fillTransmissiveRight(gg);
        fillPeriodicY(gg);
    };
    double t = 0;
    cutcell::Geometry last;
    while (t < T - 1e-12) {
        Real dt = maxStableDt(g, Real(0.4));
        if (t + double(dt) > T) dt = Real(T - t);
        const double xa = ex.posAt(t), xb = ex.posAt(t + double(dt));
        const Polygon p{{-1, -1}, {xa, -1}, {xa, 2}, {-1, 2}};
        const Body b{p, xb - xa, 0};
        const auto M = cutcell::buildMoving(g, {b}, double(dt));
        advance(g, M, dt, fill, order, /*limited=*/false);
        t += double(dt);
        last = M.g1;
    }
    double l1 = 0, vol = 0;
    const int j = NG + 1;
    for (int i = NG; i < NG + nx; ++i) {
        const double k = double(last.at(i, j).vol);
        if (k <= 1e-9) continue;
        const double re = double(ex.at(double(g.xc(i)), T).rho);
        l1 += k * std::fabs(double(toPrim(g.at(i, j)).rho) - re);
        vol += k;
    }
    return l1 / vol;
}

// ---- gate 4: shock piston (same exact solution as cutcell_piston) -----------
struct ShockPiston {
    double w, rho0 = 1.4, p0 = 1.0, c0 = 1.0, p2, rho2, Ws, p3, rho3, c3;
    explicit ShockPiston(double w_) : w(w_) {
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
    double rho(double x, double t, double xb, double xf) const {
        if (x > xf + w * t) return x < xf + Ws * t ? rho2 : rho0;
        const double xi = (x - xb) / t;
        if (xi <= -c0) return rho0;
        if (xi >= 0.5 * (G + 1) * w - c0) return rho3;
        const double u = 2 / (G + 1) * (c0 + xi), c = c0 - 0.5 * (G - 1) * u;
        return rho0 * std::pow(c / c0, 2 / (G - 1));
    }
};

struct ShockResult { double l1, pFront, pBack, ripple; };

ShockResult shockPiston(int nx, int order, const ShockPiston& ex) {
    const int ny = 4;
    const double L = 5.0, T = 1.6, xb = 2.0, xf = 2.5, h = L / nx;
    Grid g(nx, ny, 0, 0, Real(L), Real(ny * h));
    for (auto& q : g.q) q = toCons({Real(ex.rho0), 0, 0, Real(ex.p0)});
    const auto fill = [](Grid& gg) {
        fillTransmissiveLeft(gg); fillTransmissiveRight(gg);
        fillPeriodicY(gg);
    };
    Polygon p{{xb, -1}, {xf, -1}, {xf, 2}, {xb, 2}};
    double t = 0, pmin = 1e30, pmax = -1e30;
    cutcell::Geometry last;
    while (t < T - 1e-12) {
        Real dt = std::min(maxStableDt(g, Real(0.4)),
                           Real(0.5) * g.dx / Real(ex.w));
        if (t + double(dt) > T) dt = Real(T - t);
        const Body b{p, ex.w * double(dt), 0};
        const auto M = cutcell::buildMoving(g, {b}, double(dt));
        advance(g, M, dt, fill, order, /*limited=*/true);
        p = cutcell::translated(p, b.dx, 0);
        t += double(dt);
        last = M.g1;
        if (t > 0.3 * T) {
            const int ip = NG + int((xf + ex.w * t) / h) + 3;
            const double pp = double(toPrim(g.at(ip, NG + 1)).p);
            pmin = std::min(pmin, pp);
            pmax = std::max(pmax, pp);
        }
    }
    ShockResult r{0, 0, 0, (pmax - pmin) / (ex.p2 - ex.p0)};
    double sf = 0, nf = 0, sb = 0, nb = 0, vol = 0;
    const int j = NG + 1;
    const double face = xf + ex.w * T, shock = xf + ex.Ws * T;
    const double back = xb + ex.w * T;
    const double tail = xb + (0.5 * (G + 1) * ex.w - ex.c0) * T;
    for (int i = NG; i < NG + nx; ++i) {
        const double k = double(last.at(i, j).vol);
        if (k <= 1e-9) continue;
        const double x = double(g.xc(i));
        const Prim w = toPrim(g.at(i, j));
        r.l1 += k * std::fabs(double(w.rho) - ex.rho(x, T, xb, xf));
        vol += k;
        if (x > face + 0.25 * (shock - face) && x < shock - 0.25 * (shock - face)) {
            sf += double(w.p); nf += 1;
        }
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

    // ---- gate 1: free stream + conservation at 2nd order --------------------
    {
        const Polygon quad{{0.22, 0.20}, {0.47, 0.26}, {0.41, 0.49},
                           {0.18, 0.43}};
        const Polygon box{{0.125, 0.375}, {0.375, 0.375}, {0.375, 0.625},
                          {0.125, 0.625}};
        const double e1 = freeStream(quad, 0.30, 0.17, true);
        const double e2 = freeStream(box, 0.30, 0.0, true);
        const double e3 = freeStream(quad, 0.30, 0.17, false);
        std::printf("free stream moving with the body, 2nd order (150 steps)\n");
        std::printf("  oblique quad, limited   : max error %.3e\n", e1);
        std::printf("  aligned box,  limited   : max error %.3e\n", e2);
        std::printf("  oblique quad, unlimited : max error %.3e\n", e3);
        ok = ok && e1 < 1e-5 && e2 < 1e-5 && e3 < 1e-5;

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
        double m0 = 0, en0 = 0, work = 0, m1 = 0, en1 = 0;
        const int nsteps = 300;
        for (int n = 0; n < nsteps; ++n) {
            const Body b{p, wx * double(dt), wy * double(dt)};
            const auto M = cutcell::buildMoving(g, {b}, double(dt));
            if (n == 0) {
                m0 = cutTotalMass(g, M.g0);
                en0 = cutTotalEnergy(g, M.g0);
            }
            work += stepCutCellMovingO2(g, M, dt, fill);
            p = cutcell::translated(p, b.dx, b.dy);
            if (n == nsteps - 1) {
                m1 = cutTotalMass(g, M.g1);
                en1 = cutTotalEnergy(g, M.g1);
            }
        }
        const double dm = std::fabs(m1 - m0) / m0;
        const double de = std::fabs(en1 - en0 - work) / en0;
        std::printf("closed box, 2nd order, %d steps: mass drift %.3e, "
                    "energy - wall work imbalance %.3e\n", nsteps, dm, de);
        ok = ok && dm < 1e-6 && de < 1e-6;
    }

    // ---- gate 2: entropy blob crossed by a body moving with the flow --------
    {
        std::printf("entropy blob + oblique body moving with the flow, "
                    "L1(rho):\n%6s %12s %8s %12s %8s\n", "N", "1st order",
                    "order", "2nd order", "order");
        double p1 = 0, p2 = 0, o1 = 0, o2 = 0;
        for (int N : {32, 64, 128}) {
            const double e1 = blobError(N, 1), e2 = blobError(N, 2);
            if (p1 > 0) { o1 = std::log2(p1 / e1); o2 = std::log2(p2 / e2); }
            std::printf("%6d %12.4e %8.2f %12.4e %8.2f\n", N, e1, o1, e2, o2);
            p1 = e1; p2 = e2;
        }
        // measured 1.85 (2.0-2.2 with the body away from the blob: the wall
        // treatment — cell-centre states in cut cells, redistribution — is
        // 1st order locally) and an error 20x below the 1st-order scheme
        ok = ok && o2 > 1.75 && p2 < 0.1 * p1;
    }

    // ---- gate 3: smoothly withdrawn piston ----------------------------------
    {
        std::printf("smoothly withdrawn piston (exact simple wave), "
                    "L1(rho):\n%6s %12s %8s %12s %8s\n", "nx", "1st order",
                    "order", "2nd order", "order");
        double p1 = 0, p2 = 0, o1 = 0, o2 = 0;
        for (int nx : {100, 200, 400}) {
            const double e1 = smoothPistonError(nx, 1);
            const double e2 = smoothPistonError(nx, 2);
            if (p1 > 0) { o1 = std::log2(p1 / e1); o2 = std::log2(p2 / e2); }
            std::printf("%6d %12.4e %8.2f %12.4e %8.2f\n", nx, e1, o1, e2, o2);
            p1 = e1; p2 = e2;
        }
        // measured 1.87, error 25x below the 1st-order scheme
        ok = ok && o2 > 1.75 && p2 < 0.1 * p1;
    }

    // ---- gate 4: shock piston, limiter on -----------------------------------
    {
        const ShockPiston ex(0.25);
        const ShockResult r1 = shockPiston(400, 1, ex);
        const ShockResult r2 = shockPiston(400, 2, ex);
        const double ef = std::fabs(r2.pFront - ex.p2) / (ex.p2 - ex.p0);
        const double eb = std::fabs(r2.pBack - ex.p3) / (ex.p0 - ex.p3);
        std::printf("shock piston 0.25 c0, nx = 400: L1(rho) 1st order %.4e, "
                    "2nd order %.4e\n", r1.l1, r2.l1);
        std::printf("  2nd order plateaus (fraction of the jump): front %.3e, "
                    "back %.3e | wall ripple %.2f%%\n", ef, eb,
                    100 * r2.ripple);
        ok = ok && r2.l1 < 0.6 * r1.l1 && ef < 2e-3 && eb < 2e-3 &&
             r2.ripple < 0.01;
    }

    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
