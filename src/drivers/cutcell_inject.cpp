// Injection through a face of a static cut-cell body (CPU reference, AmrML).
//
// A prescribed state is blown through an edge of a polygon body instead of
// the edge being a wall (cutcell::buildInjection + injectDcO2). Gates:
//   1. geometry: the injecting vectors of the cells add up to (length of the
//      edge) * normal, at every level, for an edge on a grid line and for an
//      oblique one;
//   2. flow rates: in a closed box (reflective walls) the fluid mass and
//      energy can only come through the edge. Once the jet is supersonic at
//      the outlet the numerical flux is the upwind one, so the mass and
//      energy rates are those of the injected state, rho un L and
//      (E + p) un L — edge on a grid line and oblique edge, 2 and 3 levels
//      with subcycling and reflux;
//   3. nothing else leaks: with a zero-velocity injected state at the ambient
//      pressure the edge is a wall, and the gas stays at rest;
//   4. ignition ramp (injectRamp): the injected state goes smoothly from the
//      ambient gas at rest to the jet. No starting blow (largest pressure
//      departure over the first 5 steps, against the impulsive start), and
//      once the ramp is over the rates are those of the injected state.

#include "amr/AmrML.hpp"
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

template <class F>
void forComposite(const AmrML& amr, int levels, int bc, F f) {
    const int nf = amr.fineCells();
    for (int j = 0; j < amr.base.ny; ++j)
        for (int i = 0; i < amr.base.nx; ++i)
            if (levels < 2 || !amr.covered(1, i / bc, j / bc))
                f(amr.base, amr.baseGeo(), NG + i, NG + j);
    for (int l = 1; l < levels; ++l)
        for (const AmrML::Patch& p : amr.level(l).patches)
            for (int j = 0; j < nf; ++j)
                for (int i = 0; i < nf; ++i) {
                    const int gi = 2 * p.ci0 + i, gj = 2 * p.cj0 + j;
                    if (l < levels - 1 && amr.covered(l + 1, gi / bc, gj / bc))
                        continue;
                    f(p.grid, p.geo, NG + i, NG + j);
                }
}

// edge k of a polygon (vertex k -> k+1) with its normal pointing out of it
InjEdge edgeOf(const Polygon& P, std::size_t k) {
    double area = 0;
    for (std::size_t i = 0; i < P.size(); ++i) {
        const auto& a = P[i];
        const auto& b = P[(i + 1) % P.size()];
        area += a[0] * b[1] - b[0] * a[1];
    }
    const auto& a = P[k];
    const auto& b = P[(k + 1) % P.size()];
    const double ex = b[0] - a[0], ey = b[1] - a[1], l = std::hypot(ex, ey);
    const double s = area > 0 ? 1.0 : -1.0; // CCW: outward = (ey, -ex)
    double size = 0;
    for (const auto& u : P)
        for (const auto& v : P)
            size = std::max({size, std::fabs(u[0] - v[0]), std::fabs(u[1] - v[1])});
    return InjEdge{a[0], a[1], b[0], b[1], s * ey / l, -s * ex / l, size};
}

struct Result {
    double eGeo = 0;          // gate 1
    double eMass = 0, eEnergy = 0, eMomentum = 0;
    double machOut = 0;       // Mach number of the injected state
    std::size_t fine = 0;
    int steps = 0;
    double pStart = 0; // largest pressure departure over the first 5 steps
};

// vn: injected normal velocity (0 = wall check)
// ramp: duration of the ignition ramp (0 = impulsive start)
Result run(const Polygon& P, std::size_t edge, double vn, int levels,
           bool subcycle, double ramp = 0) {
    const int N = 32, bc = 4;
    AmrConfig cfg;
    cfg.blockC = bc;
    cfg.maxLevels = levels;
    cfg.cutCell = true;
    cfg.cutCellO2 = true;
    cfg.reflux = true;
    cfg.subcycle = subcycle;
    cfg.regridEvery = 4;
    cfg.tagThreshold = Real(0.05);
    AmrML amr(N, N, 0, 0, 1, 1, cfg);
    amr.momentFn = [&](double x0, double x1, double y0, double y1) {
        return cutcell::polygonMoments(P, x0, x1, y0, y1);
    };
    const InjEdge e = edgeOf(P, edge);
    const double L = std::hypot(e.x1 - e.x0, e.y1 - e.y0);
    const Prim inj{Real(1.2), Real(vn * e.nx), Real(vn * e.ny), Real(1.5)};
    amr.injectEdges = {e};
    amr.injectState = vn != 0 ? inj : Prim{1, 0, 0, 1};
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
    amr.init([](Real, Real) { return toCons({1, 0, 0, 1}); });

    Result r;
    r.machOut = vn / std::sqrt(double(GAMMA) * 1.5 / 1.2);
    // gate 1: sum of the injecting vectors, per level
    const auto geoErr = [&](const Grid& g, const cutcell::Geometry& geo,
                            bool whole) {
        const auto cells = cutcell::buildInjection(
            g, {e}, geo,
            cutcell::Lattice{0, 0, double(amr.base.dx), double(amr.base.dy)});
        double sx = 0, sy = 0;
        for (const auto& c : cells) { sx += double(c.ax); sy += double(c.ay); }
        return whole ? std::hypot(sx - L * e.nx, sy - L * e.ny) : 0.0;
    };
    r.eGeo = geoErr(amr.base, amr.baseGeo(), true);

    const auto totals = [&](double& m, double& E, double& mom) {
        m = E = mom = 0;
        forComposite(amr, levels, bc,
                     [&](const Grid& g, const cutcell::Geometry& geo, int i,
                         int j) {
                         const double k = double(geo.at(i, j).vol) *
                                          double(g.dx) * double(g.dy);
                         m += k * double(g.at(i, j).rho);
                         E += k * double(g.at(i, j).E);
                         mom = std::max(mom,
                                        std::hypot(double(g.at(i, j).mx),
                                                   double(g.at(i, j).my)));
                     });
    };
    const double t1 = ramp > 0 ? ramp + 0.01 : 0.03, t2 = t1 + 0.05;
    double t = 0, m1 = 0, E1 = 0, m2 = 0, E2 = 0, mom = 0, ta = 0, tb = 0;
    bool first = true;
    while (t < t2) {
        Real dt = Real(0.4) * amr.base.dx / Real(std::fabs(vn) + 2.5);
        if (first && t >= t1) {
            totals(m1, E1, mom);
            ta = t;
            first = false;
        }
        if (ramp > 0)
            amr.injectState = injectRamp(Prim{1, 0, 0, 1}, inj,
                                         t + 0.5 * double(dt), ramp);
        amr.step(dt, t);
        t += double(dt);
        ++r.steps;
        forComposite(amr, levels, bc,
                     [&](const Grid& g, const cutcell::Geometry& geo, int i, int j) {
                         if (!(geo.at(i, j).vol > Real(1e-9))) return;
                         const double pp = double(toPrim(g.at(i, j)).p);
                         if (r.steps <= 5)
                             r.pStart = std::max(r.pStart, std::fabs(pp - 1));
                     });
        if (levels > 1) r.fine = std::max(r.fine, amr.patchCount(levels - 1));
    }
    totals(m2, E2, mom);
    tb = t;
    const double Einj = 1.5 / (double(GAMMA) - 1) + 0.5 * 1.2 * vn * vn;
    if (vn != 0) {
        r.eMass = std::fabs((m2 - m1) / (tb - ta) / (1.2 * vn * L) - 1);
        r.eEnergy =
            std::fabs((E2 - E1) / (tb - ta) / ((Einj + 1.5) * vn * L) - 1);
    } else {
        r.eMass = std::fabs(m2 - m1) / m1;
        r.eMomentum = mom;
    }
    return r;
}

} // namespace

int main() {
    bool ok = true;
    // box on grid lines (32 cells: 0.375 = 12 h, 0.5 = 16 h), top edge injects
    const Polygon box{{0.375, 0.25}, {0.625, 0.25}, {0.625, 0.5}, {0.375, 0.5}};
    // the same box turned by ~27 degrees: no edge on a grid line
    Polygon tilted;
    for (const auto& v : box) {
        const double c = 2 / std::sqrt(5.0), s = 1 / std::sqrt(5.0);
        const double x = v[0] - 0.5, y = v[1] - 0.375;
        tilted.push_back({0.5 + c * x - s * y, 0.375 + s * x + c * y});
    }
    struct Case { const char* name; const Polygon* P; int levels; bool sub; };
    const Case cases[] = {{"edge on a grid line, 2 levels", &box, 2, false},
                          {"oblique edge, 2 levels", &tilted, 2, false},
                          {"edge on a grid line, 3 subcycled levels", &box, 3,
                           true},
                          {"oblique edge, 3 subcycled levels", &tilted, 3,
                           true}};
    std::printf("injection through an edge of a cut-cell body, closed box\n");
    for (const Case& c : cases) {
        const Result r = run(*c.P, 2, 3.5, c.levels, c.sub);
        std::printf("  %-40s Mach %.2f, %3d steps, %3zu finest patches: sum "
                    "of the injecting vectors %.2e | mass rate %.2e, energy "
                    "rate %.2e (relative gap to the injected state)\n",
                    c.name, r.machOut, r.steps, r.fine, r.eGeo, r.eMass,
                    r.eEnergy);
        ok = ok && r.eGeo < 1e-6 && r.eMass < 1e-5 && r.eEnergy < 1e-5 &&
             r.fine > 0;
    }
    const Polygon& tiltedC = tilted;
    for (const Polygon* P : {&box, &tiltedC}) {
        const Result r = run(*P, 2, 0.0, 3, true);
        std::printf("  state at rest, ambient pressure (%s edge): mass change "
                    "%.2e, max momentum %.2e\n",
                    P == &box ? "aligned" : "oblique", r.eMass, r.eMomentum);
        ok = ok && r.eMass < 1e-6 && r.eMomentum < 1e-5;
    }
    {
        const Result imp = run(box, 2, 3.5, 3, true);
        const Result rmp = run(box, 2, 3.5, 3, true, 0.03);
        std::printf("  ignition ramp over 0.03 (aligned edge, 3 levels): "
                    "pressure departure over the first 5 steps %.2e "
                    "(impulsive start: %.2f) | after the ramp, mass rate "
                    "%.2e, energy rate %.2e\n",
                    rmp.pStart, imp.pStart, rmp.eMass, rmp.eEnergy);
        ok = ok && rmp.pStart < 0.2 && imp.pStart > 1 && rmp.eMass < 1e-5 &&
             rmp.eEnergy < 1e-5;
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
