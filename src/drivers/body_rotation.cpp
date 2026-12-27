// machmallow — gate of the ROTATING bodies (CPU reference, AmrML): a body
// that turns about its centre, at a prescribed angular velocity or under the
// torque of the fluid (cutcell::stepBodies / buildMoving, amr/BodyForce.hpp,
// cases/BodyDynamics.hpp).
//
// Gates:
//   1. a body spinning about an off-centre pivot in a closed gas keeps the
//      mass (1, 2 and 3 levels);
//   2. a rotation about a very far pivot is a translation: same solution as
//      the translating body (the averaged apertures of the rotating path
//      tend to the exact ones of the translation). At constant speed: the
//      rotating path follows the law of motion inside the step, the
//      translating one moves uniformly over it, and they part by 6e-5
//      during a smooth start;
//   3. a spinning body that blows: the mass enters at rho vn L, the jet
//      turns with the body;
//   4. torque: none on a closed body in a gas at rest (2nd order in the cell
//      size), and lever x thrust for a body that blows off its centre;
//   5. free body (x, y and rotation), blowing off its centre of mass: fluid
//      + body keep the mass, the momentum and the angular momentum, as long
//      as nothing has reached the boundary of the domain. The coupling is
//      explicit: the momentum gap must fall with the time step. The angular
//      momentum of the gas is taken at the cell centres, which the scheme
//      conserves to its truncation error only: that gap must fall with the
//      cell size. (About a fixed point: the dynamics keep the centre of mass
//      fixed in the body, so the budget counts the angular momentum of its
//      shift, the time integral of (first moment of the blown mass rate) x
//      v.)
//
// Usage: ./body_rotation
#include "amr/AmrML.hpp"
#include "amr/BodyForce.hpp"
#include "cases/BodyDynamics.hpp"
#include "core/Boundary.hpp"
#include "geometry/CutCell.hpp"
#include "physics/Euler.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace mm;
using cutcell::InjEdge;
using cutcell::Polygon;

namespace {

constexpr int BC = 4;
constexpr double VN = 3.5, RHOE = 1.2, PE = 1.5; // injected state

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

AmrConfig config(int levels) {
    AmrConfig cfg;
    cfg.blockC = BC;
    cfg.maxLevels = levels;
    cfg.cutCell = true;
    cfg.cutCellO2 = true;
    cfg.reflux = true;
    cfg.subcycle = levels > 2;
    cfg.regridEvery = 2;
    cfg.tagThreshold = Real(0.05);
    cfg.periodicX = true;
    cfg.periodicY = true;
    return cfg;
}
void wire(AmrML& amr) {
    amr.fillPhysicalGhosts = [](Grid& g, double) {
        fillPeriodicX(g);
        fillPeriodicY(g);
    };
    amr.fillPatchPhysical = [](Grid&, double, unsigned) {};
}

struct Totals { double mass = 0, px = 0, py = 0, lz = 0, edge = 0; };
// fluid mass and momentum over the leaf cells (fluid volumes)
Totals totals(const AmrML& amr) {
    Totals T;
    const int bC = amr.fineCells() / 2;
    const auto add = [&](const GridRef& g, const cutcell::Geometry& geo,
                         auto covered) {
        double m = 0, px = 0, py = 0, lz = 0;
        for (int j = NG; j < NG + g.ny; ++j)
            for (int i = NG; i < NG + g.nx; ++i) {
                if (covered(i - NG, j - NG)) continue;
                const double k = double(geo.at(i, j).vol);
                if (k <= 1e-9) continue;
                const Cons& u = g.at(i, j);
                m += k * double(u.rho);
                px += k * double(u.mx);
                py += k * double(u.my);
                const double x = double(g.xc(i)) - 0.5, y = double(g.yc(j)) - 0.5;
                lz += k * (x * double(u.my) - y * double(u.mx));
                // largest disturbance within 2 cells of the domain boundary
                if (std::min({x + 0.5, 0.5 - x, y + 0.5, 0.5 - y}) <
                    2.0 * double(g.dx)) {
                    const Prim w = toPrim(u);
                    T.edge = std::max({T.edge, std::fabs(double(w.p) - 1.0),
                                       std::fabs(double(w.rho) - 1.0)});
                }
            }
        const double V = double(g.dx) * double(g.dy);
        T.mass += m * V;
        T.px += px * V;
        T.py += py * V;
        T.lz += lz * V;
    };
    add(amr.coarseRef(), amr.baseGeo(), [&](int i, int j) {
        return amr.numLevels() > 1 && amr.covered(1, i / bC, j / bC);
    });
    for (int l = 1; l < amr.numLevels(); ++l)
        for (const auto& p : amr.level(l).patches) {
            const int ci0 = p.ci0, cj0 = p.cj0;
            add(amr.patchRef(l, p), p.geo, [&](int i, int j) {
                if (l >= amr.numLevels() - 1) return false;
                return amr.covered(l + 1, (2 * ci0 + i) / bC,
                                   (2 * cj0 + j) / bC);
            });
        }
    return T;
}

Real stepDt(const AmrML& amr, int levels) {
    const double h = double(amr.base.dx) / double(1 << (levels - 1));
    return Real(0.4 * h * (levels > 2 ? 2.0 : 1.0) * double(1 << (levels - 1)) /
                (VN + 2.5 + 1.0)) /
           Real(levels > 2 ? 2 : 1);
}


// quintic start (CaseDef::travel): velocity from 0 to 1 over [0, T]
double travel(double t, double T) {
    if (t >= T) return t - 0.5 * T;
    const double a = t / T, a4 = a * a * a * a;
    return T * (2.5 * a4 - 3 * a4 * a + a4 * a * a);
}
Polygon turned(const Polygon& P, double angle, double cx, double cy) {
    Polygon Q;
    const double c = std::cos(angle), s = std::sin(angle);
    for (const auto& v : P)
        Q.push_back({cx + c * (v[0] - cx) - s * (v[1] - cy),
                     cy + s * (v[0] - cx) + c * (v[1] - cy)});
    return Q;
}
Real stepOf(const AmrML& amr, int levels, double wall) {
    return Real(0.4 * double(amr.base.dx) / (VN + 2.5 + wall)) /
           Real(levels > 2 ? 1 : (1 << (levels - 1)));
}
double perimeter(const Polygon& P) {
    double per = 0;
    for (std::size_t k = 0; k < P.size(); ++k)
        per += std::hypot(P[(k + 1) % P.size()][0] - P[k][0],
                          P[(k + 1) % P.size()][1] - P[k][1]);
    return per;
}

// ---- gate 1 and 3 ---------------------------------------------------------
// bar 0.3 x 0.1 tilted by 0.3 rad, spinning at 4 rad per unit time about a
// point 0.04 off its centre (corners at up to 0.8), smooth start
bool spinning(bool blows) {
    const Polygon bar = turned({{0.35, 0.45}, {0.65, 0.45}, {0.65, 0.55},
                                {0.35, 0.55}}, 0.3, 0.5, 0.5);
    const double om = 4.0, T = 0.05, t2 = 0.12;
    bool ok = true;
    for (int levels : {1, 2, 3}) {
        BodyDynamics dyn;
        BodyDynamics::Body b;
        b.rest = bar;
        b.px = 0.53;
        b.py = 0.48;
        b.spinLaw = [=](double t) { return om * travel(t, T); };
        dyn.bodies.push_back(b);
        const int N = 32;
        AmrML amr(N, N, 0, 0, 1, 1, config(levels));
        wire(amr);
        amr.bodiesAt = [&](double t) { return dyn.at(t); };
        const InjEdge e = edgeOf(bar, 0);
        if (blows) {
            amr.injectEdges = {e};
            amr.injectState = Prim{Real(RHOE), Real(VN * e.nx),
                                   Real(VN * e.ny), Real(PE)};
        }
        amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
        const double m0 = amr.totalMass();
        double t = 0, m1 = 0, ta = 0;
        bool first = true;
        int steps = 0;
        const Real dt = stepOf(amr, levels, 1.0);
        while (t < t2 * (1 - 1e-9)) {
            if (first && t >= 0.03) { m1 = amr.totalMass(); ta = t; first = false; }
            amr.step(dt, t);
            t += double(dt);
            ++steps;
        }
        const double L = std::hypot(e.x1 - e.x0, e.y1 - e.y0);
        if (blows) {
            const double rate = (amr.totalMass() - m1) / (t - ta);
            const double err = std::fabs(rate / (RHOE * VN * L) - 1);
            std::printf("gate 3 — spinning bar that blows, %d level%s (%d "
                        "steps, angle %.3f): mass rate %.6f for %.6f -> "
                        "%.2e\n", levels, levels > 1 ? "s" : "", steps,
                        dyn.angle(0, t), rate, RHOE * VN * L, err);
            ok = ok && err < 1e-5;
        } else {
            const double err = std::fabs(amr.totalMass() / m0 - 1);
            std::printf("gate 1 — bar spinning about an off-centre pivot, "
                        "closed gas, %d level%s (%d steps, angle %.3f): mass "
                        "drift %.2e\n", levels, levels > 1 ? "s" : "", steps,
                        dyn.angle(0, t), err);
            ok = ok && err < 5e-6;
        }
    }
    return ok;
}

// ---- gate 2 ---------------------------------------------------------------
double leafGap(const AmrML& a, const AmrML& b, int levels, bool& same) {
    double worst = 0;
    const auto gap = [&](const Cons& u, const Cons& v) {
        worst = std::max({worst,
                          std::fabs(double(u.rho) - double(v.rho)) /
                              std::max(std::fabs(double(u.rho)), 1e-3),
                          std::fabs(double(u.E) - double(v.E)) /
                              std::max(std::fabs(double(u.E)), 1e-3)});
    };
    for (int j = NG; j < NG + a.base.ny; ++j)
        for (int i = NG; i < NG + a.base.nx; ++i)
            if (levels == 1 || !a.covered(1, (i - NG) / BC, (j - NG) / BC))
                gap(a.base.at(i, j), b.base.at(i, j));
    for (int l = 1; l < levels; ++l) {
        const auto& pa = a.level(l).patches;
        const auto& pb = b.level(l).patches;
        if (pa.size() != pb.size()) { same = false; continue; }
        for (std::size_t k = 0; k < pa.size(); ++k) {
            if (pa[k].ci0 != pb[k].ci0 || pa[k].cj0 != pb[k].cj0) same = false;
            const Grid& g = pa[k].grid;
            for (int j = NG; j < NG + g.ny; ++j)
                for (int i = NG; i < NG + g.nx; ++i)
                    gap(g.at(i, j), pb[k].grid.at(i, j));
        }
    }
    return worst;
}
bool farPivot() {
    const Polygon bar = turned({{0.35, 0.45}, {0.65, 0.45}, {0.65, 0.55},
                                {0.35, 0.55}}, 0.3, 0.5, 0.5);
    const double vx = 0.3, vy = 0.5, t2 = 0.1, R = 1e6;
    const double sp = std::hypot(vx, vy);
    bool ok = true;
    for (int levels : {1, 3}) {
        BodyDynamics dt_, dr;
        BodyDynamics::Body b;
        b.rest = bar;
        b.law = [=](double t) { return std::array<double, 2>{vx * t, vy * t}; };
        dt_.bodies.push_back(b);
        BodyDynamics::Body r;
        r.rest = bar;
        // z x (centre - pivot) = R * (direction of the velocity)
        r.px = 0.5 - R * vy / sp;
        r.py = 0.5 + R * vx / sp;
        r.spinLaw = [=](double t) { return sp / R * t; };
        dr.bodies.push_back(r);
        const int N = 32;
        AmrML at(N, N, 0, 0, 1, 1, config(levels));
        AmrML ar(N, N, 0, 0, 1, 1, config(levels));
        wire(at);
        wire(ar);
        at.bodiesAt = [&](double t) { return dt_.at(t); };
        ar.bodiesAt = [&](double t) { return dr.at(t); };
        const auto ic = [](Real, Real) { return toCons({1, 0, 0, 1}); };
        at.init(ic);
        ar.init(ic);
        double t = 0;
        int steps = 0;
        const Real dt = stepOf(at, levels, 1.0);
        while (t < t2 * (1 - 1e-9)) {
            at.step(dt, t);
            ar.step(dt, t);
            t += double(dt);
            ++steps;
        }
        bool same = true;
        const double g = leafGap(at, ar, levels, same);
        std::printf("gate 2 — rotation about a pivot 1e6 away against the "
                    "translation, %d level%s (%d steps, travel %.3f): "
                    "largest gap %.2e, same hierarchy: %s\n", levels,
                    levels > 1 ? "s" : "", steps, sp * t, g,
                    same ? "yes" : "NO");
        ok = ok && g < 1e-5 && same;
    }
    return ok;
}

// ---- gate 4 ---------------------------------------------------------------
bool torques() {
    Polygon P;
    const double c = std::cos(0.47), s = std::sin(0.47);
    for (const auto& v : {std::array<double, 2>{-0.13, -0.09},
                          std::array<double, 2>{0.13, -0.09},
                          std::array<double, 2>{0.13, 0.09},
                          std::array<double, 2>{-0.02, 0.15},
                          std::array<double, 2>{-0.13, 0.09}})
        P.push_back({0.5 + c * v[0] - s * v[1], 0.5 + s * v[0] + c * v[1]});
    const double per = perimeter(P);
    double e[2] = {0, 0};
    int n = 0;
    for (int N : {32, 64}) {
        AmrML amr(N, N, 0, 0, 1, 1, config(1));
        wire(amr);
        amr.momentFn = [&](double x0, double x1, double y0, double y1) {
            return cutcell::polygonMoments(P, x0, x1, y0, y1);
        };
        amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
        BodyMotion bm;
        bm.cx = 0.46;
        bm.cy = 0.53;
        const auto L = bodyLoads(amr, {P}, {bm}, {}, Prim{});
        e[n++] = std::fabs(L[0].tz) / (per * 0.15);
    }
    std::printf("gate 4 — torque on a closed body in a gas at rest (p = 1), "
                "/ (p perimeter size): %.2e on 32 cells, %.2e on 64 (ratio "
                "%.1f)\n", e[0], e[1], e[0] / e[1]);
    bool ok = e[1] < 2e-4 && e[1] < 0.5 * e[0];

    const Polygon box = {{0.375, 0.375}, {0.625, 0.375}, {0.625, 0.625},
                         {0.375, 0.625}};
    const InjEdge ed = edgeOf(box, 0);
    const double Lj = std::hypot(ed.x1 - ed.x0, ed.y1 - ed.y0);
    const Prim inj{Real(RHOE), Real(VN * ed.nx), Real(VN * ed.ny), Real(PE)};
    const double fy = (RHOE * VN * VN + PE - 1.0) * Lj;
    {
        const int N = 32;
        AmrML amr(N, N, 0, 0, 1, 1, config(2));
        wire(amr);
        amr.bodiesAt = [&](double) { return std::vector<Polygon>{box}; };
        amr.injectEdges = {ed};
        amr.injectState = inj;
        amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
        double t = 0;
        const Real dt = stepOf(amr, 2, 1.0);
        while (t < 0.04) {
            amr.step(dt, t);
            t += double(dt);
        }
        BodyMotion bm;
        bm.cx = 0.55; // the thrust acts at x = 0.5: lever -0.05
        bm.cy = 0.47;
        const auto L = bodyLoads(amr, {box}, {bm}, {ed}, inj);
        const double tz = -0.05 * fy;
        const double err = std::fabs(L[0].tz / tz - 1);
        std::printf("gate 4 — torque of a box blowing 0.05 off its centre: "
                    "%.6f for %.6f -> %.2e\n", L[0].tz, tz, err);
        ok = ok && err < 1e-5;
    }
    return ok;
}

// ---- gate 5 ---------------------------------------------------------------
struct Free {
    double eP = 0, eL = 0, eM = 0, om = 0, th = 0, v = 0, edge = 0;
    int steps = 0;
};
Free freeBody(int N, int levels, int refine) {
    const Polygon box = turned({{0.4, 0.4}, {0.6, 0.4}, {0.6, 0.6},
                                {0.4, 0.6}}, 0.4636476090008061, 0.5, 0.5);
    const InjEdge e = edgeOf(box, 0);
    const Prim inj{Real(RHOE), Real(VN * e.nx), Real(VN * e.ny), Real(PE)};
    BodyDynamics dyn;
    BodyDynamics::Body b;
    b.rest = box;
    b.free = true;
    b.mass = 0.5;
    b.spinFree = true;
    b.inertia = 0.004;  // radius of gyration 0.09
    b.px = 0.53;        // centre of mass off the axis of the jet
    b.py = 0.51;
    b.om = 1.0;
    dyn.bodies.push_back(b);
    AmrML amr(N, N, 0, 0, 1, 1, config(levels));
    wire(amr);
    amr.bodiesAt = [&](double t) { return dyn.at(t); };
    amr.injectEdges = {e};
    amr.injectState = inj;
    amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
    const Totals T0 = totals(amr);
    const auto bodyL = [&]() {
        const BodyDynamics::Body& B = dyn.bodies[0];
        const double x = B.px + B.ox - 0.5, y = B.py + B.oy - 0.5;
        return B.mass * (x * B.vy - y * B.vx) + B.inertia * B.om;
    };
    const double M0 = dyn.bodies[0].mass, L0 = bodyL();
    double t = 0;
    const Real dt = stepOf(amr, levels, 1.0) / Real(refine);
    Free r;
    double shift = 0; // angular momentum of the shift of the centre of mass
    while (t < 0.05 * (1 - 1e-9)) {
        amr.step(dt, t);
        t += double(dt);
        const std::vector<BodyLoad> Ld = dyn.loads(amr, t, {e}, inj);
        dyn.advance(t, Ld);
        shift += double(dt) * (Ld[0].sx * dyn.bodies[0].vy -
                               Ld[0].sy * dyn.bodies[0].vx);
        ++r.steps;
    }
    const Totals T1 = totals(amr);
    const BodyDynamics::Body& B = dyn.bodies[0];
    const double pb = B.mass * std::hypot(B.vx, B.vy);
    r.eP = std::hypot(T1.px - T0.px + B.mass * B.vx,
                      T1.py - T0.py + B.mass * B.vy) / pb;
    // scale of the angular momentum exchanged: lever of the centre of mass
    // (0.1 at most) x momentum of the body, and what the spin holds
    r.eL = std::fabs(T1.lz - T0.lz + bodyL() - L0 - shift) /
           (0.1 * pb + std::fabs(B.inertia * B.om));
    const double lost = M0 - B.mass;
    r.eM = std::fabs((T1.mass - T0.mass) - lost) / lost;
    r.om = B.om;
    r.th = B.th;
    r.v = std::hypot(B.vx, B.vy);
    r.edge = T1.edge;
    return r;
}

} // namespace

int main() {
    bool ok = spinning(false);
    ok = farPivot() && ok;
    ok = spinning(true) && ok;
    ok = torques() && ok;
    const Free coarse = freeBody(32, 2, 1);
    for (int levels : {2, 3}) {
        const Free a = freeBody(64, levels, 1), b = freeBody(64, levels, 2);
        std::printf("gate 5 — free body blowing off its centre of mass, 64 "
                    "cells, %d levels (%d steps): speed %.4f, spin %.3f -> "
                    "%.3f, angle %.4f | momentum off by %.2e, angular "
                    "momentum by %.2e, mass by %.2e | half the time step: "
                    "%.2e, %.2e, %.2e | disturbance at the boundary %.1e\n",
                    levels, a.steps, a.v, 1.0, a.om, a.th, a.eP, a.eL, a.eM,
                    b.eP, b.eL, b.eM, std::max(a.edge, b.edge));
        ok = ok && a.eP < 5e-3 && a.eL < 5e-3 && a.eM < 1e-5 &&
             b.eP < 0.7 * a.eP && std::max(a.edge, b.edge) < 1e-6 &&
             std::fabs(a.om - 1.0) > 0.3;
        if (levels == 2) {
            std::printf("gate 5 — angular momentum gap on 32 cells: %.2e "
                        "(ratio %.2f)\n", coarse.eL, coarse.eL / a.eL);
            ok = ok && a.eL < 0.75 * coarse.eL && coarse.edge < 1e-6;
        }
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
