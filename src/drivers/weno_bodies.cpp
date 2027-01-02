// WENO5 around moving cut-cell bodies (CPU reference: solver/CutCellMoving.hpp,
// CutCellSpecies.hpp, AmrML with cfg.weno + bodiesAt).
//
// On the moving cut-cell path `scheme = weno5` reconstructs the two states of
// a face with WENO5 when the six cells along its normal are whole fluid cells
// at t^n and t^{n+1}; every other face (next to a body, on a physical
// boundary) keeps the limited 2nd-order states. Balance, apertures, flux
// redistribution and the two-stage time integration are those of the
// 2nd-order scheme. Gates:
//   1. accuracy, single grid — an isentropic vortex carried by a uniform
//      flow, with an oblique body moving at the flow velocity next to it (the
//      wall moves with the fluid: the advected vortex is an exact solution).
//      L1 error of the density at least 5 times below the 2nd-order scheme's
//      at N = 64 and 128, and still falling at 2nd order or better;
//   2. free stream moving with the body, 3 subcycled levels: kept to
//      rounding (the WENO faces must not break the GCL nor the coarse-fine
//      coupling);
//   3. closed box, body moving through a pressure pulse, 3 subcycled levels:
//      composite mass conserved to rounding;
//   4. two gases — an interface carried with a box: species mass and mass
//      conserved, pressure and velocity uniform to rounding, on one level
//      (N = 128) and on 3 subcycled levels. The second run holds the
//      reflux of Gamma (AmrML::cutRefluxCorrGm_): the WENO profile of the
//      interface has tails (Y within 1.7e-4 of 0 and 1) that reach the edge
//      of the refined band, so the fine faces do not carry the Gamma of
//      the coarse face; with the energy refluxed and Gamma not, the
//      pressure was off by 7.8e-5 there (1.3e-6 now).
//
// Usage: ./weno_bodies

#include "amr/AmrML.hpp"
#include "core/Boundary.hpp"
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "physics/Euler.hpp"
#include "physics/TwoGas.hpp"
#include "solver/CutCellMoving.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace mm;
using cutcell::Body;
using cutcell::Polygon;

namespace {

const double G = double(GAMMA);
const int BC = 4;

// ---- gate 1: isentropic vortex, body riding with the flow ------------------
struct Vortex {
    double ux = 0.6, uy = 0.3, x0 = 0.35, y0 = 0.40, R = 0.07, beta = 1.0;
    Vortex() = default;
    Vortex(double u, double v) : ux(u), uy(v) {}
    Prim at(double x, double y, double t) const {
        const double dx = x - x0 - ux * t, dy = y - y0 - uy * t;
        const double e = std::exp(0.5 * (1 - (dx * dx + dy * dy) / (R * R)));
        const double T = 1 - (G - 1) * beta * beta / (2 * G) * e * e;
        const double rho = std::pow(T, 1 / (G - 1));
        return Prim{Real(rho), Real(ux - beta * e * dy / R),
                    Real(uy + beta * e * dx / R), Real(rho * T)};
    }
};
// (ux, uy): the speed of the flow and of the body; 0, 0 = a body at rest
// next to a vortex at rest, what a static body in one gas runs with
// scheme = weno5 (the runner sends it through this scheme)
double vortexError(int N, bool weno, double ux = 0.6, double uy = 0.3) {
    const Vortex V(ux, uy);
    const double tEnd = 0.5;
    Grid g(N, N, 0, 0, 1, 1);
    for (int j = 0; j < g.toty(); ++j)
        for (int i = 0; i < g.totx(); ++i)
            g.at(i, j) = toCons(V.at(g.xc(i), g.yc(j), 0));
    double tNow = 0;
    const auto fill = [&](Grid& gg) { // exact Dirichlet in the ghosts
        for (int j = 0; j < gg.toty(); ++j)
            for (int i = 0; i < gg.totx(); ++i)
                if (i < NG || i >= NG + gg.nx || j < NG || j >= NG + gg.ny)
                    gg.at(i, j) = toCons(V.at(gg.xc(i), gg.yc(j), tNow));
    };
    Polygon p{{0.10, 0.62}, {0.24, 0.65}, {0.21, 0.74}, {0.12, 0.76}};
    double t = 0;
    cutcell::Geometry last;
    while (t < tEnd - 1e-12) {
        Real dt = Real(0.4) * g.dx / Real(2.2 + std::hypot(V.ux, V.uy));
        if (t + double(dt) > tEnd) dt = Real(tEnd - t);
        const Body b{p, V.ux * double(dt), V.uy * double(dt)};
        const auto M = cutcell::buildMoving(g, {b}, double(dt));
        tNow = t;
        stepCutCellMovingO2(g, M, dt, fill, /*limited=*/true, weno);
        p = cutcell::translated(p, b.dx, b.dy);
        t += double(dt);
        last = M.g1;
    }
    double l1 = 0, area = 0;
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            const double k = double(last.at(i, j).vol);
            if (k <= 1e-9) continue;
            l1 += k * std::fabs(double(toPrim(g.at(i, j)).rho) -
                                double(V.at(g.xc(i), g.yc(j), tEnd).rho));
            area += k;
        }
    return l1 / area;
}

// ---- AMR helpers -------------------------------------------------------------
AmrConfig config(int levels, Real tag) {
    AmrConfig cfg;
    cfg.blockC = BC;
    cfg.maxLevels = levels;
    cfg.cutCell = true;
    cfg.cutCellO2 = true;
    cfg.weno = true;
    cfg.reflux = true;
    cfg.subcycle = true;
    cfg.regridEvery = 2;
    cfg.tagThreshold = tag;
    return cfg;
}
// f(grid, geo, phi, Gm, i, j) on the leaves holding fluid
template <class F>
void forLeaves(AmrML& amr, F f) {
    const int nf = amr.fineCells(), L = amr.numLevels();
    static const std::vector<Real> none;
    const bool sp = amr.species();
    for (int j = 0; j < amr.base.ny; ++j)
        for (int i = 0; i < amr.base.nx; ++i)
            if (L < 2 || !amr.covered(1, i / BC, j / BC))
                if (amr.baseGeo().at(NG + i, NG + j).vol > Real(1e-9))
                    f(amr.base, sp ? amr.basePhi() : none,
                      sp ? amr.baseGm() : none, NG + i, NG + j);
    for (int l = 1; l < L; ++l)
        for (const AmrML::Patch& p : amr.level(l).patches)
            for (int j = 0; j < nf; ++j)
                for (int i = 0; i < nf; ++i) {
                    const int gi = 2 * p.ci0 + i, gj = 2 * p.cj0 + j;
                    if (l < L - 1 && amr.covered(l + 1, gi / BC, gj / BC))
                        continue;
                    if (p.geo.at(NG + i, NG + j).vol > Real(1e-9))
                        f(p.grid, p.phi, p.Gmf, NG + i, NG + j);
                }
}
template <class Fl, class Fr>
void sides(Grid& g, unsigned s, Fl l, Fl r, Fr b, Fr t) {
    if (s & SideLeft) l(g);
    if (s & SideRight) r(g);
    if (s & SideBottom) b(g);
    if (s & SideTop) t(g);
}

// ---- gate 2: free stream -----------------------------------------------------
double freeStream(double wx, double wy, std::size_t& maxFine) {
    const int N = 32, levels = 3;
    const Polygon poly{{0.22, 0.20}, {0.47, 0.26}, {0.41, 0.49}, {0.24, 0.43}};
    AmrML amr(N, N, 0, 0, 1, 1, config(levels, Real(1e30)));
    amr.bodiesAt = [&](double t) {
        return std::vector<Polygon>{cutcell::translated(poly, wx * t, wy * t)};
    };
    amr.fillPhysicalGhosts = [](Grid& g, double) {
        fillTransmissiveLeft(g); fillTransmissiveRight(g);
        fillTransmissiveBottom(g); fillTransmissiveTop(g);
    };
    amr.fillPatchPhysical = [](Grid& g, double, unsigned s) {
        if (s & SideLeft) fillTransmissiveLeft(g);
        if (s & SideRight) fillTransmissiveRight(g);
        if (s & SideBottom) fillTransmissiveBottom(g);
        if (s & SideTop) fillTransmissiveTop(g);
    };
    amr.init([&](Real, Real) {
        return toCons({Real(1.4), Real(wx), Real(wy), Real(1)});
    });
    const Real dt = Real(0.4) * amr.base.dx / Real(1.0 + std::hypot(wx, wy));
    double t = 0, err = 0;
    maxFine = 0;
    for (int n = 0; n < 60; ++n) { // the body travels ~8 base cells
        amr.step(dt, t);
        t += double(dt);
        maxFine = std::max(maxFine, amr.patchCount(levels - 1));
        forLeaves(amr, [&](const Grid& g, const std::vector<Real>&,
                           const std::vector<Real>&, int i, int j) {
            const Prim w = toPrim(g.at(i, j));
            err = std::max({err, std::fabs(double(w.rho) - 1.4) / 1.4,
                            std::fabs(double(w.u) - wx),
                            std::fabs(double(w.v) - wy),
                            std::fabs(double(w.p) - 1.0)});
        });
    }
    return err;
}

// ---- gate 3: closed box -------------------------------------------------------
double closedBox(int& steps, std::size_t& maxFine) {
    const int N = 32, levels = 3;
    const Polygon poly{{0.22, 0.30}, {0.40, 0.26}, {0.47, 0.44}, {0.27, 0.52}};
    const double wx = 0.35, wy = 0.15;
    AmrML amr(N, N, 0, 0, 1, 1, config(levels, Real(0.02)));
    amr.bodiesAt = [&](double t) {
        return std::vector<Polygon>{cutcell::translated(poly, wx * t, wy * t)};
    };
    amr.fillPhysicalGhosts = [](Grid& g, double) {
        fillReflectiveLeft(g); fillReflectiveRight(g);
        fillReflectiveBottom(g); fillReflectiveTop(g);
    };
    amr.fillPatchPhysical = [](Grid& g, double, unsigned s) {
        if (s & SideLeft) fillReflectiveLeft(g);
        if (s & SideRight) fillReflectiveRight(g);
        if (s & SideBottom) fillReflectiveBottom(g);
        if (s & SideTop) fillReflectiveTop(g);
    };
    amr.init([&](Real x, Real y) {
        const double r2 = (double(x) - 0.7) * (double(x) - 0.7) +
                          (double(y) - 0.6) * (double(y) - 0.6);
        return toCons({Real(1.4), 0, 0, Real(1.0 + 0.5 * std::exp(-r2 / 0.005))});
    });
    const double m0 = amr.fluidIntegral(0);
    double t = 0, drift = 0;
    steps = 0;
    maxFine = 0;
    while (t < 0.8) {
        const Real dt = amr.maxStableDtAll(Real(0.4));
        amr.step(dt, t);
        t += double(dt);
        ++steps;
        drift = std::max(drift, std::fabs(amr.fluidIntegral(0) - m0) / m0);
        maxFine = std::max(maxFine, amr.patchCount(levels - 1));
    }
    return drift;
}

// ---- gate 4: two gases, interface carried with a box -----------------------
bool interfaceGate(int N, int levels, double tolP) {
    const double g1 = 1.4, g2 = 1.2, T = 0.5, wx = 0.4, wy = 0.25;
    AmrConfig cfg = config(levels, Real(0.05));
    cfg.species = true;
    cfg.subcycle = levels > 2;
    cfg.gamma1 = Real(g1);
    cfg.gamma2 = Real(g2);
    cfg.periodicX = cfg.periodicY = true;
    AmrML amr(N, N, 0, 0, 1, 1, cfg);
    amr.fillPhysicalGhosts = [](Grid& g, double) {
        fillPeriodicX(g);
        fillPeriodicY(g);
    };
    amr.fillPatchPhysical = [](Grid&, double, unsigned) {};
    const Polygon box{{0.372, 0.381}, {0.612, 0.381}, {0.612, 0.621},
                      {0.372, 0.621}};
    amr.bodiesAt = [&](double t) {
        return std::vector<Polygon>{cutcell::translated(box, wx * t, wy * t)};
    };
    const GasPair gas{Real(g1), Real(g2)};
    // gas 2 (light) in the slab 0.5 < x < 0.9: one face goes through the box
    const auto Yat = [](Real x, Real) {
        return x > Real(0.5) && x < Real(0.9) ? Real(1) : Real(0);
    };
    amr.init(
        [&](Real x, Real y) {
            const Real Y = Yat(x, y);
            return toConsG({Y > 0 ? Real(0.5) : Real(1), Real(wx), Real(wy), 1},
                           gas.Gamma(Y));
        },
        Yat);
    double t = 0, s0 = 0, m0 = 0, pErr = 0, uErr = 0, yLo = 0, yHi = 1;
    bool first = true;
    std::size_t patches = 0;
    while (t < T - 1e-12) {
        Real dt = amr.maxStableDtAll(Real(0.4));
        if (t + double(dt) > T) dt = Real(T - t);
        amr.step(dt, t);
        t += double(dt);
        if (first) {
            first = false;
            s0 = amr.totalSpeciesMass();
            m0 = amr.totalMass();
        }
        if (levels > 1)
            patches = std::max(patches, amr.patchCount(levels - 1));
        forLeaves(amr, [&](const Grid& g, const std::vector<Real>& phi,
                           const std::vector<Real>& Gm, int i, int j) {
            const Prim q = toPrimG(g.at(i, j), Gm[g.idx(i, j)]);
            const double Y = double(phi[g.idx(i, j)]) / double(q.rho);
            yLo = std::min(yLo, Y);
            yHi = std::max(yHi, Y);
            pErr = std::max(pErr, std::fabs(double(q.p) - 1));
            uErr = std::max({uErr, std::fabs(double(q.u) - wx),
                             std::fabs(double(q.v) - wy)});
        });
    }
    const double ds = std::fabs(amr.totalSpeciesMass() - s0) / s0;
    const double dm = std::fabs(amr.totalMass() - m0) / m0;
    std::printf("gate 4 — two gases, interface carried with a box, N = %d, "
                "%d level%s, t = %.1f: max |p - 1| %.2e, max |u - w| %.2e "
                "(gates %.0e), species mass drift %.2e, mass drift %.2e "
                "(gates 5e-6), Y in [%.1e, 1 + %.1e] over the run (gate "
                "0.1), up to %zu finest patches\n",
                N, levels, levels > 1 ? "s" : "", T, pErr, uErr, tolP, ds, dm,
                yLo, yHi - 1, patches);
    return pErr < tolP && uErr < tolP && ds < 5e-6 && dm < 5e-6 &&
           yLo > -0.1 && yHi < 1.1 && (levels == 1 || patches > 0);
}

} // namespace

int main() {
    bool ok = true;
    std::printf("WENO5 around moving cut-cell bodies (CPU)\n");
    {
        double e2[3], e5[3];
        int k = 0;
        for (int N : {32, 64, 128}) {
            e2[k] = vortexError(N, false);
            e5[k++] = vortexError(N, true);
        }
        const double o = std::log2(e5[1] / e5[2]);
        std::printf("gate 1 — vortex next to a body moving with the flow, "
                    "L1(rho) at N = 32, 64, 128: 2nd order %.3e %.3e %.3e | "
                    "WENO5 away from the body %.3e %.3e %.3e (%.1f and %.1f "
                    "times lower at 64 and 128, gate 5; order %.2f, gate "
                    "1.8)\n",
                    e2[0], e2[1], e2[2], e5[0], e5[1], e5[2], e2[1] / e5[1],
                    e2[2] / e5[2], o);
        ok = ok && e5[1] < e2[1] / 5 && e5[2] < e2[2] / 5 && o > 1.8;
    }
    {
        double e2[3], e5[3];
        int k = 0;
        for (int N : {32, 64, 128}) {
            e2[k] = vortexError(N, false, 0, 0);
            e5[k++] = vortexError(N, true, 0, 0);
        }
        const double o = std::log2(e5[1] / e5[2]);
        std::printf("gate 1b — vortex at rest next to a body at rest, "
                    "L1(rho) at N = 32, 64, 128: 2nd order %.3e %.3e %.3e | "
                    "WENO5 away from the body %.3e %.3e %.3e (%.1f and %.1f "
                    "times lower at 64 and 128, gate 5; order %.2f, gate "
                    "1.8)\n",
                    e2[0], e2[1], e2[2], e5[0], e5[1], e5[2], e2[1] / e5[1],
                    e2[2] / e5[2], o);
        ok = ok && e5[1] < e2[1] / 5 && e5[2] < e2[2] / 5 && o > 1.8;
    }
    {
        std::size_t nFine = 0;
        const double e1 = freeStream(0.5, 0.25, nFine);
        const double e2 = freeStream(-0.2, 0.6, nFine);
        std::printf("gate 2 — free stream moving with the body, 3 subcycled "
                    "levels: max error %.3e and %.3e (gate 1e-5, up to %zu "
                    "finest patches)\n", e1, e2, nFine);
        ok = ok && e1 < 1e-5 && e2 < 1e-5 && nFine > 0;
    }
    {
        int steps = 0;
        std::size_t hi = 0;
        const double d = closedBox(steps, hi);
        std::printf("gate 3 — closed box, body moving through a pressure "
                    "pulse, 3 subcycled levels: mass drift %.3e over %d "
                    "steps (gate 2e-7, up to %zu finest patches)\n", d, steps,
                    hi);
        ok = ok && d < 2e-7 && hi > 0;
    }
    ok = interfaceGate(128, 1, 2e-5) && ok;
    ok = interfaceGate(32, 3, 2e-5) && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
