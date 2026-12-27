// Injection through a face of a MOVING cut-cell body (CPU reference, AmrML).
//
// A body in prescribed translation blows a state given in ITS frame through
// one of its edges (cutcell::buildInjectionMoving + moving::inject): the
// nozzle of a rocket that lifts off. Gates, in a closed box (reflective
// walls), so that the fluid mass can only come through the edge:
//   1. geometry: the injecting vectors of the cells of a step add up to
//      (length of the edge) * normal, wherever the edge sits in the cells;
//   2. mass rate: rho un L of the injected state (un relative to the body,
//      supersonic), whatever the motion — away from the jet (the edge
//      uncovers cells), along the jet (it covers cells), sideways, oblique
//      body in oblique motion — on 2 levels and 3 subcycled levels;
//   3. a body at rest on the moving path blows the same mass as the static
//      path (cutcell_inject);
//   4. frame of the wall: the injected state is given in the frame of the
//      body and the flux brought back to the grid frame. In a gas that moves
//      with the body (the wall pressure is then the gas pressure on every
//      face), the correction summed over the injecting cells must be
//        - (0, p_gas L n, p_gas L w.n)        (the wall push taken back)
//        + L (rho vn, rho vn (vn n + w) + p n, (E_lab + p) vn + p w.n)
//      with E_lab the total energy of the injected gas at velocity vn n + w:
//      mass, both momentum components and energy, written independently of
//      the solver's formula.

#include "amr/AmrML.hpp"
#include "core/Boundary.hpp"
#include "geometry/CutCell.hpp"
#include "physics/Euler.hpp"
#include "solver/CutCellMoving.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace mm;
using cutcell::InjEdge;
using cutcell::Polygon;

namespace {

constexpr int N = 32, BC = 4;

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

Polygon moved(const Polygon& P, double ox, double oy) {
    Polygon Q = P;
    for (auto& v : Q) { v[0] += ox; v[1] += oy; }
    return Q;
}

// Displacement factor of a body brought to full speed over T with the C2
// quintic law of the case files (CaseDef::travel). A body started AT ONCE
// near Mach 1 is outside what the scheme holds (vacuum at its lee wall, cf.
// ROADMAP): the gates start it smoothly, as a case does with `ramp.N`.
double travel(double t) {
    const double T = 0.05;
    if (t >= T) return t - 0.5 * T;
    const double a = t / T;
    return T * (2.5 * a * a * a * a - 3 * a * a * a * a * a +
                a * a * a * a * a * a);
}

struct Result {
    double eGeo = 0, eMass = 0, mass = 0;
    std::size_t fine = 0;
    int steps = 0;
    std::vector<Cons> base; // base grid at the end
};

// Body P moving at (wx, wy); the gas, at rest in the frame moving at (gx, gy)
// (gy != 0: periodic in y). Injected state: rho 1.2, p 1.5, normal velocity
// vn relative to the body. moving = false: the static path (momentFn).
Result run(const Polygon& P, std::size_t edge, double wx, double wy, int levels,
           bool moving = true, double gy = 0, double tEnd = 0.08) {
    AmrConfig cfg;
    cfg.blockC = BC;
    cfg.maxLevels = levels;
    cfg.cutCell = true;
    cfg.cutCellO2 = true;
    cfg.reflux = true;
    cfg.subcycle = levels > 2;
    cfg.regridEvery = 2;
    cfg.tagThreshold = Real(0.05);
    cfg.periodicY = gy != 0 || (!moving && tEnd < 0);
    const bool perY = tEnd < 0;
    if (perY) { cfg.periodicY = true; tEnd = -tEnd; }
    AmrML amr(N, N, 0, 0, 1, 1, cfg);
    const double vn = 3.5;
    const InjEdge e = edgeOf(P, edge);
    const double L = std::hypot(e.x1 - e.x0, e.y1 - e.y0);
    if (moving)
        amr.bodiesAt = [&, wx, wy](double t) {
            return std::vector<Polygon>{
                moved(P, wx * travel(t), wy * travel(t))};
        };
    else
        amr.momentFn = [&](double x0, double x1, double y0, double y1) {
            return cutcell::polygonMoments(P, x0, x1, y0, y1);
        };
    amr.injectEdges = {e};
    amr.injectState = Prim{Real(1.2), Real(vn * e.nx), Real(vn * e.ny), Real(1.5)};
    const auto fill = [perY](Grid& g, unsigned s) {
        if (s & SideLeft) fillReflectiveLeft(g);
        if (s & SideRight) fillReflectiveRight(g);
        if (perY) return;
        if (s & SideBottom) fillReflectiveBottom(g);
        if (s & SideTop) fillReflectiveTop(g);
    };
    amr.fillPhysicalGhosts = [fill, perY](Grid& g, double) {
        fill(g, SideLeft | SideRight | SideBottom | SideTop);
        if (perY) fillPeriodicY(g);
    };
    amr.fillPatchPhysical = [fill](Grid& g, double, unsigned s) { fill(g, s); };
    amr.init([gy](Real, Real) { return toCons({1, 0, Real(gy), 1}); });

    Result r;
    const double wmax = std::hypot(wx, wy);
    double t = 0, m1 = 0, ta = 0;
    bool first = true;
    while (t < tEnd * (1 - 1e-9)) {
        Real dt = std::min(Real(0.4) * amr.base.dx / Real(vn + 2.5 + wmax),
                           Real(tEnd - t));
        if (first && t >= 0.03) { m1 = amr.totalMass(); ta = t; first = false; }
        amr.step(dt, t);
        t += double(dt);
        ++r.steps;
        if (levels > 1) r.fine = std::max(r.fine, amr.patchCount(levels - 1));
    }
    r.mass = amr.totalMass();
    r.eMass = std::fabs((r.mass - m1) / (t - ta) / (1.2 * vn * L) - 1);
    r.base = amr.base.q;

    // gate 1: one step of the base grid, the edge anywhere in its cells
    if (moving) {
        const Polygon P0 = moved(P, 0.013, 0.007);
        const double ddx = wx * 0.004, ddy = wy * 0.004;
        cutcell::Body b{P0, ddx, ddy};
        const cutcell::Lattice lat{0, 0, double(amr.base.dx), double(amr.base.dy)};
        const cutcell::MovingGeometry M =
            cutcell::buildMoving(amr.base, {b}, 0.004, lat, nullptr);
        InjEdge e0 = edgeOf(P0, edge);
        double sx = 0, sy = 0;
        for (const auto& c : cutcell::buildInjectionMoving(
                 amr.base, {e0}, {{ddx, ddy}}, M, lat)) {
            sx += double(c.ax);
            sy += double(c.ay);
        }
        r.eGeo = std::hypot(sx - L * e.nx, sy - L * e.ny);
    }
    return r;
}

} // namespace

int main() {
    bool ok = true;
    const Polygon box{{0.375, 0.375}, {0.625, 0.375}, {0.625, 0.625}, {0.375, 0.625}};
    Polygon tilted;
    for (const auto& v : box) {
        const double c = 2 / std::sqrt(5.0), s = 1 / std::sqrt(5.0);
        const double x = v[0] - 0.5, y = v[1] - 0.5;
        tilted.push_back({0.5 + c * x - s * y, 0.5 + s * x + c * y});
    }
    std::printf("injection through an edge of a MOVING cut-cell body, closed "
                "box\n");
    struct Case { const char* name; const Polygon* P; double wx, wy; };
    // edge 0 = bottom edge of the box, blowing downwards
    const Case cases[] = {
        {"moving away from the jet (lift-off)", &box, 0, 1.0},
        {"moving along the jet", &box, 0, -1.0},
        // (half the speed of the others: at Mach ~0.85 the wall cells in the
        // wake of the trailing face, next to the corner the jet leaves from,
        // are close to a vacuum and end at the floors, which are not
        // conservative)
        {"moving sideways", &box, 0.5, 0},
        // (half the speed of the others: started at once at Mach ~1, the
        // lee corner of this body digs to the density floor — with or
        // without injection, single grid included — and the floor is not
        // conservative)
        {"oblique body, oblique motion", &tilted, 0.35, 0.45}};
    for (const Case& c : cases)
        for (int levels : {2, 3}) {
            const Result r = run(*c.P, 0, c.wx, c.wy, levels);
            std::printf("  %-36s %d levels, %3d steps, %3zu finest patches: "
                        "sum of the injecting vectors %.2e | mass rate %.2e "
                        "(relative gap to the injected state)\n",
                        c.name, levels, r.steps, r.fine, r.eGeo, r.eMass);
            ok = ok && r.eGeo < 1e-6 && r.eMass < 1e-5 && r.fine > 0;
        }
    {
        const Result m = run(box, 0, 0, 0, 2, true);
        const Result s = run(box, 0, 0, 0, 2, false);
        double gap = 0;
        for (std::size_t k = 0; k < m.base.size(); ++k)
            gap = std::max(gap, std::fabs(double(m.base[k].rho) -
                                          double(s.base[k].rho)));
        std::printf("  body at rest, moving path against static path: mass "
                    "rate %.2e, mass gap %.2e, largest density gap %.2e\n",
                    m.eMass, std::fabs(m.mass - s.mass) / s.mass, gap);
        ok = ok && m.eMass < 1e-5 && std::fabs(m.mass - s.mass) / s.mass < 1e-6;
    }
    {
        const double wx = 0.3, wy = 0.8, dt = 0.004, vn = 3.5, pg = 1.0;
        Grid g(N, N, 0, 0, 1, 1);
        for (auto& q : g.q) q = toCons({1, Real(wx), Real(wy), Real(pg)});
        const Polygon P0 = moved(box, 0.013, 0.007);
        const cutcell::Lattice lat{0, 0, double(g.dx), double(g.dy)};
        const cutcell::MovingGeometry M = cutcell::buildMoving(
            g, {cutcell::Body{P0, wx * dt, wy * dt}}, dt, lat, nullptr);
        const InjEdge e = edgeOf(P0, 0);
        const double L = std::hypot(e.x1 - e.x0, e.y1 - e.y0);
        const auto cells = cutcell::buildInjectionMoving(
            g, {e}, {{wx * dt, wy * dt}}, M, lat);
        const Prim inj{Real(1.2), Real(vn * e.nx), Real(vn * e.ny), Real(1.5)};
        std::vector<Cons> dU(g.q.size(), Cons{0, 0, 0, 0});
        moving::inject(g, M, M.g0, nullptr, cells, inj, dU);
        double sm = 0, sx = 0, sy = 0, sE = 0;
        for (const Cons& d : dU) {
            sm += double(d.rho); sx += double(d.mx);
            sy += double(d.my); sE += double(d.E);
        }
        const double rho = 1.2, p = 1.5, wn = wx * e.nx + wy * e.ny;
        const double ux = vn * e.nx + wx, uy = vn * e.ny + wy;
        const double El = p / (double(GAMMA) - 1) + 0.5 * rho * (ux * ux + uy * uy);
        const double xm = L * rho * vn;
        const double xx = -pg * L * e.nx + L * (rho * vn * ux + p * e.nx);
        const double xy = -pg * L * e.ny + L * (rho * vn * uy + p * e.ny);
        const double xE = -pg * L * wn + L * ((El + p) * vn + p * wn);
        const double err = std::max({std::fabs(sm / xm - 1),
                                     std::fabs(sx - xx) / std::fabs(xy),
                                     std::fabs(sy / xy - 1),
                                     std::fabs(sE / xE - 1)});
        std::printf("  flux brought back to the grid frame, wall at (%.1f, "
                    "%.1f): mass %.6f (%.6f), momentum (%.6f, %.6f) ((%.6f, "
                    "%.6f)), energy %.6f (%.6f) -> largest gap %.2e\n",
                    wx, wy, sm, xm, sx, sy, xx, xy, sE, xE, err);
        ok = ok && err < 1e-5;
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
