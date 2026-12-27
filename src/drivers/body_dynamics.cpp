// machmallow — gate of the FREE bodies (CPU reference, AmrML): a body driven
// by the force of the fluid (wall pressure + thrust of what it blows) instead
// of a prescribed law. bodyLoads (amr/BodyForce.hpp) + BodyDynamics
// (cases/BodyDynamics.hpp).
//
// Gates:
//   1. no force on a closed body in a gas at rest (oblique polygon, AMR);
//   2. thrust of a body at rest blowing a supersonic jet through an edge,
//      against (rho vn^2 + p_e - p_a) L and the mass rate rho vn L — static
//      path and moving path (body at rest);
//   3. gravity alone on a very heavy body: v = g t, and a locked axis stays
//      at rest;
//   4. free body blowing its jet in a periodic domain, its mass decreasing
//      by what it blows: fluid + body keep the total momentum and the total
//      mass (the coupling is explicit, 1st order in time: the momentum gate
//      is a fraction of the momentum the body gained, and it must fall with
//      the time step);
//   5. a symmetric body that blows feels no lateral force wherever it sits
//      in the cells: box shifted by a fraction of a cell in x and y, static
//      and moving paths. The mass still enters at rho vn L (an outlet ON a
//      grid line whose side walls are not: the end of the piece used to be
//      blown twice), and the lateral force, a 1st-order error of the cells
//      at the lips of the outlet, falls with the cell size.
//
// Usage: ./body_dynamics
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

constexpr int N = 32, BC = 4;
constexpr double JET = 0.06; // gate 5: the jet has not reached the boundary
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

struct Totals { double mass = 0, px = 0, py = 0; };
// fluid mass and momentum over the leaf cells (fluid volumes)
Totals totals(const AmrML& amr) {
    Totals T;
    const int bC = amr.fineCells() / 2;
    const auto add = [&](const GridRef& g, const cutcell::Geometry& geo,
                         auto covered) {
        double m = 0, px = 0, py = 0;
        for (int j = NG; j < NG + g.ny; ++j)
            for (int i = NG; i < NG + g.nx; ++i) {
                if (covered(i - NG, j - NG)) continue;
                const double k = double(geo.at(i, j).vol);
                if (k <= 1e-9) continue;
                const Cons& u = g.at(i, j);
                m += k * double(u.rho);
                px += k * double(u.mx);
                py += k * double(u.my);
            }
        const double V = double(g.dx) * double(g.dy);
        T.mass += m * V;
        T.px += px * V;
        T.py += py * V;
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

// ---- gate 1 ---------------------------------------------------------------
bool restForce() {
    Polygon P;
    const double c = std::cos(0.47), s = std::sin(0.47);
    for (const auto& v : {std::array<double, 2>{-0.13, -0.09},
                          std::array<double, 2>{0.13, -0.09},
                          std::array<double, 2>{0.13, 0.09},
                          std::array<double, 2>{-0.02, 0.15},
                          std::array<double, 2>{-0.13, 0.09}})
        P.push_back({0.5 + c * v[0] - s * v[1], 0.5 + s * v[0] + c * v[1]});
    double per = 0;
    for (std::size_t k = 0; k < P.size(); ++k)
        per += std::hypot(P[(k + 1) % P.size()][0] - P[k][0],
                          P[(k + 1) % P.size()][1] - P[k][1]);
    double worst = 0;
    for (int levels : {1, 3}) {
        AmrML amr(N, N, 0, 0, 1, 1, config(levels));
        wire(amr);
        amr.momentFn = [&](double x0, double x1, double y0, double y1) {
            return cutcell::polygonMoments(P, x0, x1, y0, y1);
        };
        amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
        const auto L = bodyLoads(amr, {P}, {{0.0, 0.0}}, {}, Prim{});
        worst = std::max(worst, std::hypot(L[0].fx, L[0].fy) / per);
    }
    std::printf("gate 1 — closed body in a gas at rest (p = 1), 1 and 3 "
                "levels: |F| / (p perimeter) = %.2e\n", worst);
    return worst < 1e-6;
}

// ---- gate 2 ---------------------------------------------------------------
bool staticThrust(const Polygon& box) {
    const InjEdge e = edgeOf(box, 0);
    const double L = std::hypot(e.x1 - e.x0, e.y1 - e.y0);
    const Prim inj{Real(RHOE), Real(VN * e.nx), Real(VN * e.ny), Real(PE)};
    // thrust: momentum flux of the jet + its pressure, minus the ambient
    // pressure on the opposite face (the side faces cancel)
    const double fy = (RHOE * VN * VN + PE - 1.0) * L, md = RHOE * VN * L;
    double worst = 0;
    for (bool moving : {false, true}) {
        AmrML amr(N, N, 0, 0, 1, 1, config(2));
        wire(amr);
        if (moving)
            amr.bodiesAt = [&](double) { return std::vector<Polygon>{box}; };
        else
            amr.momentFn = [&](double x0, double x1, double y0, double y1) {
                return cutcell::polygonMoments(box, x0, x1, y0, y1);
            };
        amr.injectEdges = {e};
        amr.injectState = inj;
        amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
        double t = 0;
        const Real dt = stepDt(amr, 2);
        while (t < 0.04) { // the jet is established, no wave at the top yet
            amr.step(dt, t);
            t += double(dt);
        }
        const auto Ld = bodyLoads(amr, {box}, {{0.0, 0.0}}, {e}, inj);
        const double ef = std::hypot(Ld[0].fx, Ld[0].fy - fy) / fy;
        const double em = std::fabs(Ld[0].mdot / md - 1);
        std::printf("gate 2 — thrust of a body at rest, %s path: F = (%.6f, "
                    "%.6f) for (0, %.6f), mass rate %.6f for %.6f -> %.2e, "
                    "%.2e\n", moving ? "moving" : "static", Ld[0].fx, Ld[0].fy,
                    fy, Ld[0].mdot, md, ef, em);
        worst = std::max({worst, ef, em});
    }
    return worst < 1e-5;
}

// ---- gate 3 ---------------------------------------------------------------
bool gravity(const Polygon& box) {
    BodyDynamics dyn;
    dyn.gx = 0.3;
    dyn.gy = -2.0;
    BodyDynamics::Body b;
    b.rest = box;
    b.free = true;
    b.mass = 1e9;
    b.axisX = false;
    dyn.bodies.push_back(b);
    AmrML amr(N, N, 0, 0, 1, 1, config(2));
    wire(amr);
    amr.bodiesAt = [&](double t) { return dyn.at(t); };
    amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
    double t = 0;
    const Real dt = stepDt(amr, 2);
    for (int n = 0; n < 12; ++n) {
        amr.step(dt, t);
        t += double(dt);
        dyn.advance(t, dyn.loads(amr, t, {}, Prim{}));
    }
    const double ev = std::fabs(dyn.bodies[0].vy / (dyn.gy * t) - 1);
    // explicit: the body moved at v^n over each step
    const double y = 0.5 * dyn.gy * t * (t - double(dt));
    const double ey = std::fabs(dyn.bodies[0].oy / y - 1);
    std::printf("gate 3 — gravity on a very heavy body, x locked: v_y / (g "
                "t) - 1 = %.2e, y against the explicit law %.2e, v_x = %.1e\n",
                ev, ey, dyn.bodies[0].vx);
    return ev < 1e-6 && ey < 1e-6 && dyn.bodies[0].vx == 0 &&
           dyn.bodies[0].ox == 0;
}

// ---- gate 4 ---------------------------------------------------------------
struct Free { double eP = 0, eM = 0, v = 0, y = 0, lost = 0; int steps = 0; };
// `yOnly`: the body is free along y only (a symmetric body on grid lines)
Free freeBody(const Polygon& box, int levels, int refine, bool yOnly) {
    const InjEdge e = edgeOf(box, 0);
    const Prim inj{Real(RHOE), Real(VN * e.nx), Real(VN * e.ny), Real(PE)};
    BodyDynamics dyn;
    BodyDynamics::Body b;
    b.rest = box;
    b.free = true;
    b.mass = 0.5;
    b.axisX = !yOnly;
    dyn.bodies.push_back(b);
    AmrML amr(N, N, 0, 0, 1, 1, config(levels));
    wire(amr);
    amr.bodiesAt = [&](double t) { return dyn.at(t); };
    amr.injectEdges = {e};
    amr.injectState = inj;
    amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
    const Totals T0 = totals(amr);
    const double M0 = dyn.bodies[0].mass;
    double t = 0;
    const Real dt = stepDt(amr, levels) / Real(refine);
    Free r;
    while (t < 0.1 * (1 - 1e-9)) {
        amr.step(dt, t);
        t += double(dt);
        dyn.advance(t, dyn.loads(amr, t, {e}, inj));
        ++r.steps;
    }
    const Totals T1 = totals(amr);
    const BodyDynamics::Body& B = dyn.bodies[0];
    // (a locked axis is held by an outside force: budget on the free ones)
    const double pb = std::hypot(B.mass * B.vx, B.mass * B.vy);
    r.eP = std::hypot(yOnly ? 0.0 : T1.px - T0.px + B.mass * B.vx,
                      T1.py - T0.py + B.mass * B.vy) / pb;
    r.lost = M0 - B.mass;
    r.eM = std::fabs((T1.mass - T0.mass) - r.lost) / r.lost;
    r.v = std::hypot(B.vx, B.vy);
    r.y = std::hypot(B.ox, B.oy);
    return r;
}

// ---- gate 5 ---------------------------------------------------------------
struct Offset { double fx = 0, mass = 0; };
// box shifted by (ox, oy) cells; lateral force / thrust averaged over the
// second half of the run, relative gap of the mass rate
Offset offset(int n, double ox, double oy, bool moving) {
    const double h = 1.0 / n;
    Polygon box = {{0.375, 0.375}, {0.625, 0.375}, {0.625, 0.625},
                   {0.375, 0.625}};
    for (auto& v : box) { v[0] += ox * h; v[1] += oy * h; }
    const InjEdge e = edgeOf(box, 0);
    const Prim inj{Real(RHOE), Real(VN * e.nx), Real(VN * e.ny), Real(PE)};
    AmrML amr(n, n, 0, 0, 1, 1, config(1));
    wire(amr);
    if (moving)
        amr.bodiesAt = [&](double) { return std::vector<Polygon>{box}; };
    else
        amr.momentFn = [&](double x0, double x1, double y0, double y1) {
            return cutcell::polygonMoments(box, x0, x1, y0, y1);
        };
    amr.injectEdges = {e};
    amr.injectState = inj;
    amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });
    const double m0 = amr.totalMass();
    double t = 0, fx = 0, fy = 0;
    const Real dt = stepDt(amr, 1);
    while (t < JET) {
        amr.step(dt, t);
        t += double(dt);
        if (t > 0.5 * JET) {
            const auto L = bodyLoads(amr, {box}, {BodyMotion{}}, {e}, inj);
            fx += L[0].fx;
            fy += L[0].fy;
        }
    }
    return {fx / fy, (amr.totalMass() - m0) / t / (RHOE * VN * 0.25) - 1};
}
bool offsets() {
    double f32 = 0, m32 = 0, f64 = 0, m64 = 0;
    for (double oy : {0.0, 1e-3, 0.3})
        for (double ox : {1e-5, 0.1, 0.3, 0.9})
            for (bool moving : {false, true}) {
                if (!moving && oy != 0) continue; // same geometry
                const Offset r = offset(32, ox, oy, moving);
                f32 = std::max(f32, std::fabs(r.fx));
                m32 = std::max(m32, std::fabs(r.mass));
            }
    for (double oy : {0.0, 1e-3, 0.3}) {
        const Offset r = offset(64, 1e-5, oy, oy != 0);
        f64 = std::max(f64, std::fabs(r.fx));
        m64 = std::max(m64, std::fabs(r.mass));
    }
    std::printf("gate 5 — box that blows, shifted in its cells (x: 1e-5 to "
                "0.9, y: 0 to 0.3, static and moving paths): lateral force "
                "up to %.2e of the thrust on 32 cells, %.2e on 64 | mass "
                "rate off by %.1e, %.1e\n", f32, f64, m32, m64);
    return f32 < 4e-3 && f64 < 0.6 * f32 && m32 < 1e-5 && m64 < 1e-5;
}

} // namespace

int main() {
    const Polygon box = {{0.375, 0.375}, {0.625, 0.375}, {0.625, 0.625},
                         {0.375, 0.625}};
    bool ok = restForce();
    ok = staticThrust(box) && ok;
    ok = gravity(box) && ok;
    // A symmetric body on grid lines is left free along its axis only: free
    // sideways too, rounding decides which way it drifts. As soon as a side
    // wall leaves its grid line, the sliver cells it uncovers next to the
    // corner of the jet take a pressure polluted by the jet (their rate is
    // the average of the neighbourhood) and apply it on a whole cell face —
    // a kick of one cell face times the jet overpressure, along the drift.
    // The oblique body has no such symmetry: free in x and y.
    Polygon tilted;
    for (const auto& v : box) {
        const double c = 2 / std::sqrt(5.0), s = 1 / std::sqrt(5.0);
        const double x = v[0] - 0.5, y = v[1] - 0.5;
        tilted.push_back({0.5 + c * x - s * y, 0.5 + s * x + c * y});
    }
    struct Case { const char* name; const Polygon* P; bool yOnly; };
    for (const Case& c : {Case{"box, free along y", &box, true},
                          Case{"oblique body, free in x and y", &tilted, false}})
        for (int levels : {2, 3}) {
            const Free a = freeBody(*c.P, levels, 1, c.yOnly);
            const Free b = freeBody(*c.P, levels, 2, c.yOnly);
            std::printf("gate 4 — %s, blowing its jet, periodic domain, %d "
                        "levels (%d steps): speed %.4f, travel %.4f, mass "
                        "blown %.4f | total momentum off by %.2e of the "
                        "body's, total mass by %.2e of the mass blown | half "
                        "the time step: %.2e, %.2e\n", c.name, levels, a.steps,
                        a.v, a.y, a.lost, a.eP, a.eM, b.eP, b.eM);
            ok = ok && a.eP < 1e-2 && a.eM < 1e-5 && b.eP < 0.7 * a.eP &&
                 a.v > 0.3;
        }
    ok = offsets() && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
