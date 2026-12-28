// machmallow — gate of the TWO GASES with cut-cell bodies, fixed or moving
// (CPU reference, AmrML + solver/CutCellSpecies.hpp): the species mass
// phi = rho*Y and the advected Gamma of the two-gas model, carried by the
// moving cut-cell scheme, a body blowing a gas of its own composition.
//
// Gates:
//   1. two gases of the SAME gamma are the single gas: a moving box that
//      blows a supersonic jet, 3 subcycled levels — the two-gas path must
//      give the flow of the single-gas path, and, the jet being gas 2 in
//      gas 1, the species mass that came in is the mass that came in;
//   2. a uniform composition stays uniform (two different gammas, the jet of
//      the same composition as the gas around): Y and Gamma to rounding;
//   3. a piston in gas 2 (gamma = 5/3) whose shock goes through the
//      interface into gas 1 (gamma = 1.4), 2 levels: density against the
//      exact solution (piston plateau, then the Riemann problem of the
//      shock meeting the interface), pressure on the moving wall;
//   4. an interface carried with a body: two gases of different density and
//      gamma, at the same pressure, moving together with a box the interface
//      goes through, 3 subcycled levels. The pressure stays uniform to
//      rounding (no wiggle from the cut cells the interface sits in, covered
//      and uncovered as the box moves) and the species mass is conserved.
//      Y leaves [0, 1] a little in the small cells (the redistribution is
//      not monotone, for the density either): the excursion is bounded;
//   5. the same box blowing gas 2 in gas 1 (gamma 1.25 in 1.4), moving and
//      at rest (a fixed body goes through the same path): the species mass
//      grows by rho vn L t, the injected mass.
//
// Usage: ./body_species
#include "amr/AmrML.hpp"
#include "core/Boundary.hpp"
#include "geometry/CutCell.hpp"
#include "numerics/ExactRiemann.hpp"
#include "physics/TwoGas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace mm;
using cutcell::InjEdge;
using cutcell::Polygon;

namespace {

constexpr int N = 32, BC = 4;
constexpr double VN = 3.5, RHOE = 1.2, PE = 1.5; // what the box blows

InjEdge edgeOf(const Polygon& P, std::size_t k) {
    double area = 0, size = 0;
    for (std::size_t i = 0; i < P.size(); ++i) {
        const auto& a = P[i];
        const auto& b = P[(i + 1) % P.size()];
        area += a[0] * b[1] - b[0] * a[1];
        for (const auto& v : P)
            size = std::max({size, std::fabs(a[0] - v[0]), std::fabs(a[1] - v[1])});
    }
    const auto& a = P[k];
    const auto& b = P[(k + 1) % P.size()];
    const double ex = b[0] - a[0], ey = b[1] - a[1], l = std::hypot(ex, ey);
    const double s = area > 0 ? 1.0 : -1.0;
    InjEdge e{a[0], a[1], b[0], b[1], s * ey / l, -s * ex / l, size};
    e.body = 0;
    e.vert = int(k);
    return e;
}

AmrConfig config(int levels, bool species, double g1, double g2) {
    AmrConfig cfg;
    cfg.blockC = BC;
    cfg.maxLevels = levels;
    cfg.cutCell = true;
    cfg.cutCellO2 = true;
    cfg.reflux = true;
    cfg.subcycle = levels > 2;
    cfg.regridEvery = 2;
    cfg.tagThreshold = Real(0.05);
    cfg.species = species;
    cfg.gamma1 = Real(g1);
    cfg.gamma2 = Real(g2);
    return cfg;
}
void periodic(AmrML& amr) {
    amr.fillPhysicalGhosts = [](Grid& g, double) {
        fillPeriodicX(g);
        fillPeriodicY(g);
    };
    amr.fillPatchPhysical = [](Grid&, double, unsigned) {};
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
                    f(amr.base, amr.baseGeo(), sp ? amr.basePhi() : none,
                      sp ? amr.baseGm() : none, NG + i, NG + j);
    for (int l = 1; l < L; ++l)
        for (const AmrML::Patch& p : amr.level(l).patches)
            for (int j = 0; j < nf; ++j)
                for (int i = 0; i < nf; ++i) {
                    const int gi = 2 * p.ci0 + i, gj = 2 * p.cj0 + j;
                    if (l < L - 1 && amr.covered(l + 1, gi / BC, gj / BC))
                        continue;
                    if (p.geo.at(NG + i, NG + j).vol > Real(1e-9))
                        f(p.grid, p.geo, p.phi, p.Gmf, NG + i, NG + j);
                }
}

// ---- the box that moves and blows (gates 1, 2, 5) -------------------------
struct BoxRun {
    std::vector<Cons> base;     // base grid at the end (restricted)
    std::vector<Real> vol;      // its fluid fractions
    double dMass = 0, dSpecies = 0, T = 0;
    double yErr = 0, gErr = 0;  // max |Y - Y0|, |Gamma - Gamma(Y0)|
    double yMin = 0, yMax = 0;
    std::size_t patches = 0;
};
BoxRun boxRun(bool species, double g1, double g2, double Y0, double Yinj,
              double T, bool atRest = false) {
    const int levels = 3;
    AmrConfig cfg = config(levels, species, g1, g2);
    cfg.periodicX = cfg.periodicY = true;
    AmrML amr(N, N, 0, 0, 1, 1, cfg);
    periodic(amr);
    // crosses cells and patch seams; at rest: a fixed body, on the same path
    const double wx = atRest ? 0 : 0.31, wy = atRest ? 0 : 0.23;
    const Polygon box{{0.372, 0.381}, {0.612, 0.381}, {0.612, 0.621},
                      {0.372, 0.621}};
    amr.bodiesAt = [&](double t) {
        return std::vector<Polygon>{cutcell::translated(box, wx * t, wy * t)};
    };
    const InjEdge e = edgeOf(box, 0); // bottom edge, blowing downwards
    amr.injectEdges = {e};
    amr.injectState =
        Prim{Real(RHOE), Real(VN * e.nx), Real(VN * e.ny), Real(PE)};
    amr.injectY = Real(Yinj);
    const GasPair gas{Real(g1), Real(g2)};
    const Real G0 = species ? gas.Gamma(Real(Y0)) : Real(1 / (double(GAMMA) - 1));
    const auto ic = [&](Real, Real) { return toConsG({1, 0, 0, 1}, G0); };
    if (species) amr.init(ic, [&](Real, Real) { return Real(Y0); });
    else amr.init(ic);

    BoxRun r;
    r.T = T;
    double t = 0;
    bool first = true;
    double m0 = 0, s0 = 0;
    while (t < T - 1e-12) {
        Real dt = std::min(amr.maxStableDtAll(Real(0.4)),
                           Real(0.4 * double(amr.base.dx) / (VN + 2.5)));
        if (t + double(dt) > T) dt = Real(T - t);
        amr.step(dt, t);
        t += double(dt);
        if (first) { // (the geometry exists from the first step on)
            first = false;
            m0 = amr.totalMass() - RHOE * VN * 0.24 * t;
            if (species) s0 = amr.totalSpeciesMass() - Yinj * RHOE * VN * 0.24 * t;
        }
        r.patches = std::max(r.patches, amr.patchCount(levels - 1));
    }
    r.dMass = amr.totalMass() - m0;
    if (species) r.dSpecies = amr.totalSpeciesMass() - s0;
    r.base = amr.base.q;
    r.vol.resize(amr.base.q.size());
    for (std::size_t k = 0; k < r.vol.size(); ++k)
        r.vol[k] = amr.baseGeo().cell[k].vol;
    if (species) {
        r.yMin = 1e30;
        r.yMax = -1e30;
        forLeaves(amr, [&](const Grid& g, const cutcell::Geometry&,
                           const std::vector<Real>& phi,
                           const std::vector<Real>& Gm, int i, int j) {
            const std::size_t id = g.idx(i, j);
            const double Y = double(phi[id]) / double(g.q[id].rho);
            r.yErr = std::max(r.yErr, std::fabs(Y - Y0));
            r.gErr = std::max(r.gErr, std::fabs(double(Gm[id]) - double(G0)));
            r.yMin = std::min(r.yMin, Y);
            r.yMax = std::max(r.yMax, Y);
        });
    }
    return r;
}

// ---- gate 3: piston in gas 2 ----------------------------------------------
struct Piston { // exact plateau behind the shock a piston at speed w drives
    double p2, rho2, Ws;
    Piston(double w, double g, double rho0, double p0) {
        const double c0 = std::sqrt(g * p0 / rho0);
        double lo = 1, hi = 50;
        for (int it = 0; it < 200; ++it) {
            const double P = 0.5 * (lo + hi);
            const double u = c0 / g * (P - 1) *
                             std::sqrt((2 * g / (g + 1)) /
                                       (P + (g - 1) / (g + 1)));
            (u < w ? lo : hi) = P;
        }
        const double P = 0.5 * (lo + hi);
        p2 = P * p0;
        Ws = c0 * std::sqrt(1 + (g + 1) / (2 * g) * (P - 1));
        rho2 = rho0 * Ws / (Ws - w);
    }
};
struct PistonRun { double l1, p, yLo, yHi; int n; };
PistonRun pistonRun(int nx) {
    const double g1 = 1.4, g2 = 5.0 / 3.0, w = 0.6, T = 0.22;
    const double rhoA = 1.0, rhoB = 0.4, p0 = 1.0; // gas 2 | gas 1
    const int levels = 2, ny = BC;
    const double PL = 1.0, h = PL / nx, xb = 0.10, xf = 0.2013, xi = 0.45;
    AmrConfig cfg = config(levels, true, g1, g2);
    cfg.subcycle = true;
    cfg.tagThreshold = Real(0.02);
    cfg.periodicY = true;
    AmrML amr(nx, ny, 0, 0, Real(PL), Real(ny * h), cfg);
    const Polygon body{{xb, -1}, {xf, -1}, {xf, 2}, {xb, 2}};
    amr.bodiesAt = [&](double t) {
        return std::vector<Polygon>{cutcell::translated(body, w * t, 0)};
    };
    amr.fillPhysicalGhosts = [](Grid& g, double) {
        fillTransmissiveLeft(g); fillTransmissiveRight(g);
        fillPeriodicY(g);
    };
    amr.fillPatchPhysical = [](Grid& g, double, unsigned sides) {
        if (sides & SideLeft) fillTransmissiveLeft(g);
        if (sides & SideRight) fillTransmissiveRight(g);
    };
    const GasPair gas{Real(g1), Real(g2)};
    const auto Yat = [xi](Real x, Real) { return x < Real(xi) ? Real(1) : Real(0); };
    amr.init(
        [&](Real x, Real y) {
            const Real Y = Yat(x, y);
            return toConsG({Real(Y > 0 ? rhoA : rhoB), 0, 0, Real(p0)},
                           gas.Gamma(Y));
        },
        Yat);
    double t = 0;
    while (t < T - 1e-12) {
        Real dt = std::min(amr.maxStableDtAll(Real(0.4)),
                           Real(0.5) * amr.base.dx / Real(w));
        if (t + double(dt) > T) dt = Real(T - t);
        amr.step(dt, t);
        t += double(dt);
    }
    // exact: the plateau behind the piston shock, then, from the time t1 the
    // shock reaches the interface, the Riemann problem between that plateau
    // and the gas 1 at rest (the reflected wave has not reached the piston)
    const Piston ex(w, g2, rhoA, p0);
    const double t1 = (xi - xf) / ex.Ws;
    const exact::State L{ex.rho2, w, ex.p2, g2}, R{rhoB, 0, p0, g1};
    double l1 = 0, area = 0, sp = 0, yLo = 1e30, yHi = -1e30;
    int n = 0;
    const double xw = xf + w * T; // the piston face
    forLeaves(amr, [&](const Grid& g, const cutcell::Geometry& geo,
                       const std::vector<Real>& phi,
                       const std::vector<Real>& Gm, int i, int j) {
        const double x = double(g.xc(i));
        if (x < xw) return;
        const std::size_t id = g.idx(i, j);
        const double k = double(geo.at(i, j).vol) * double(g.dx) * double(g.dy);
        const double Y = double(phi[id]) / double(g.q[id].rho);
        yLo = std::min(yLo, Y);
        yHi = std::max(yHi, Y);
        l1 += k * std::fabs(double(g.q[id].rho) -
                            exact::sample(L, R, (x - xi) / (T - t1)).rho);
        area += k;
        if (x > xw + 0.015 && x < xw + 0.035) { // plateau, next to the wall
            sp += double(toPrimG(g.q[id], Gm[id]).p);
            ++n;
        }
    });
    return {l1 / area, sp / n, yLo, yHi, n};
}
bool pistonGate() {
    const Piston ex(0.6, 5.0 / 3.0, 1.0, 1.0), air(0.6, 1.4, 1.0, 1.0);
    const PistonRun a = pistonRun(200), b = pistonRun(400);
    const double ep = std::fabs(b.p - ex.p2) / ex.p2;
    std::printf("gate 3 — piston at 0.6 in gas 2 (gamma 5/3), its shock "
                "going through the interface into gas 1 (gamma 1.4), 2 "
                "levels: L1(rho) against the exact solution %.3e on 200, "
                "%.3e on 400 (gates 9e-3, ratio %.2f < 0.7), pressure on "
                "the piston %.5f (exact %.5f, error %.1e, gate 1e-3; air "
                "would give %.5f), Y in [%.1e, 1 + %.1e] (gate 1e-3)\n",
                a.l1, b.l1, b.l1 / a.l1, b.p, ex.p2, ep, air.p2,
                std::min(a.yLo, b.yLo), std::max(a.yHi, b.yHi) - 1);
    return a.n > 4 && b.n > 4 && a.l1 < 9e-3 && b.l1 < 0.7 * a.l1 &&
           ep < 1e-3 && std::min(a.yLo, b.yLo) > -1e-3 &&
           std::max(a.yHi, b.yHi) < 1 + 1e-3;
}

// ---- gate 4: interface carried with a body ---------------------------------
bool interfaceGate() {
    const int levels = 3;
    const double g1 = 1.4, g2 = 1.2, T = 0.5, wx = 0.4, wy = 0.25;
    AmrConfig cfg = config(levels, true, g1, g2);
    cfg.periodicX = cfg.periodicY = true;
    AmrML amr(N, N, 0, 0, 1, 1, cfg);
    periodic(amr);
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
        patches = std::max(patches, amr.patchCount(levels - 1));
        forLeaves(amr, [&](const Grid& g, const cutcell::Geometry&,
                           const std::vector<Real>& phi,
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
    std::printf("gate 4 — interface carried with a box, 3 subcycled levels, "
                "t = %.1f: max |p - 1| %.2e, max |u - w| %.2e (gates 2e-5), "
                "species mass drift %.2e, mass drift %.2e (gates 5e-6), Y in "
                "[%.1e, 1 + %.1e] over the run (gate 0.1), up to %zu finest "
                "patches\n",
                T, pErr, uErr, ds, dm, yLo, yHi - 1, patches);
    return pErr < 2e-5 && uErr < 2e-5 && ds < 5e-6 && dm < 5e-6 &&
           yLo > -0.1 && yHi < 1.1 && patches > 0;
}

} // namespace

int main() {
    bool ok = true;
    const double T = 0.08, in = RHOE * VN * 0.24 * T;

    // ---- 1. same gamma: the single gas ----
    {
        const BoxRun a = boxRun(false, 1.4, 1.4, 0, 0, T);
        const BoxRun b = boxRun(true, 1.4, 1.4, 0, 1, T);
        double d = 0;
        for (std::size_t k = 0; k < a.base.size(); ++k)
            if (a.vol[k] > Real(1e-9))
                d = std::max({d, std::fabs(double(a.base[k].rho - b.base[k].rho)),
                              std::fabs(double(a.base[k].mx - b.base[k].mx)),
                              std::fabs(double(a.base[k].my - b.base[k].my)),
                              std::fabs(double(a.base[k].E - b.base[k].E))});
        const double em = std::fabs(b.dMass - in) / in;
        const double es = std::fabs(b.dSpecies - b.dMass) / in;
        std::printf("gate 1 — two gases of the same gamma, moving box blowing "
                    "gas 2, 3 subcycled levels: max |dU| against the single "
                    "gas %.2e (gate 2e-3), mass in %.6f (rho vn L t = %.6f, "
                    "error %.1e, gate 2e-3), species mass in - mass in %.1e "
                    "(gate 1e-5), Y in [%.1e, 1 + %.1e] (gate 0.1), %zu "
                    "finest patches\n",
                    d, b.dMass, in, em, es, b.yMin, b.yMax - 1, b.patches);
        ok = ok && d < 2e-3 && em < 2e-3 && es < 1e-5 && b.yMin > -0.1 &&
             b.yMax < 1.1 && b.patches > 0;
    }
    // ---- 2. uniform composition ----
    {
        const BoxRun b = boxRun(true, 1.4, 1.2, 0.3, 0.3, T);
        std::printf("gate 2 — uniform composition (Y = 0.3, gammas 1.4 / "
                    "1.2), same box: max |Y - 0.3| %.2e, max |Gamma - "
                    "Gamma(0.3)| %.2e (gates 1e-5)\n", b.yErr, b.gErr);
        ok = ok && b.yErr < 1e-5 && b.gErr < 1e-5;
    }
    ok = pistonGate() && ok;
    ok = interfaceGate() && ok;
    // ---- 5. gas 2 blown in gas 1 ----
    {
        const BoxRun b = boxRun(true, 1.4, 1.25, 0, 1, T);
        const double em = std::fabs(b.dMass - in) / in;
        const double es = std::fabs(b.dSpecies - in) / in;
        std::printf("gate 5 — box blowing gas 2 (gamma 1.25) in gas 1: mass "
                    "in %.6f, species mass in %.6f (rho vn L t = %.6f): "
                    "errors %.1e / %.1e (gate 2e-3), Y in [%.1e, 1 + %.1e] "
                    "(gate 0.1)\n",
                    b.dMass, b.dSpecies, in, em, es, b.yMin, b.yMax - 1);
        ok = ok && em < 2e-3 && es < 2e-3 && b.yMin > -0.1 &&
             b.yMax < 1.1;
        const BoxRun c = boxRun(true, 1.4, 1.25, 0, 1, T, true);
        const double fm = std::fabs(c.dMass - in) / in;
        const double fs = std::fabs(c.dSpecies - in) / in;
        std::printf("         the same box at rest (a fixed body): errors "
                    "%.1e / %.1e (gate 2e-3), Y in [%.1e, 1 + %.1e] (gate "
                    "0.1)\n", fm, fs, c.yMin, c.yMax - 1);
        ok = ok && fm < 2e-3 && fs < 2e-3 && c.yMin > -0.1 && c.yMax < 1.1;
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
