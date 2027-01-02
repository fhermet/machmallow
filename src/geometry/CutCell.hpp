// Cut-cell / embedded-boundary geometry (phase 1: moments only).
//
// For each Cartesian cell we compute the "EB moments" a cut-cell finite-volume
// scheme needs:
//   - vol   : fluid volume fraction Lambda in [0,1]  (1 = full fluid, 0 = solid)
//   - apXlo/apXhi/apYlo/apYhi : face apertures (fraction of each cell face open
//             to fluid) in [0,1]
//   - eb    : the embedded-boundary face (the solid/fluid interface segment),
//             its length (area in 2D), outward-into-fluid normal and centroid.
//
// The boundary is analytic (phase 1: circle and half-plane -> cylinder and
// wedge). Volume fraction and apertures are computed in closed form; the EB
// face area & normal are DERIVED from the divergence (Gauss) closure
//     A_EB n_EB = sum_faces alpha_f A_f n_f ,
// which makes the resulting finite-volume operator conservative by
// construction. All geometry math is done in double (fp32 solver reads Real).
#pragma once

#include "core/Boundary.hpp"
#include "core/Grid.hpp"
#include "core/Parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace mm {

struct EBFace {
    Real area = 0;          // length of the interface segment (2D "area")
    Real nx = 0, ny = 0;    // unit normal, pointing solid -> fluid
    Real cx = 0, cy = 0;    // centroid (placeholder in phase 1; used at 2nd order)
    WallHeat wall;          // thermal option of this wall ([solid] wall.N)
};

// The thresholds on the volume fraction of a cell, in ONE place. Every
// consumer (solvers, AMR classes, forces, time step, the counters of a
// Geometry, and TINY / WENO_FULL of shaders/cutcell.metal) reads these.
//  - kTiny: at or below, a cell holds no fluid ("covered"): frozen by the
//    scheme, out of the time step. roundMoments clips below it to 0. Also
//    the floor of an area or an aperture. kTinyD: the same for a double.
//  - a cell is full when its volume fraction is 1 (isFull), cut otherwise.
//  - kWenoFull: WENO5 only reconstructs across cells fuller than this
//    (1e-6 > fp32 epsilon: a cell the body barely touches stays 2nd order).
//  - kTagMargin: the refinement tags a cell as cut when its volume is
//    further than this from 0 and from 1, or changes by more than this
//    before the next regrid. Not the classes of the solver, and left so on
//    purpose: the cell along a wall ON A GRID LINE is cut for the solver
//    (roundMoments gives it a volume one ulp below 1) but not tagged, so
//    such a wall is not refined for itself, only where the flow asks for
//    it. Tagging it changes the hierarchy and the results of every case
//    with an aligned wall.
namespace cutcell {
constexpr double kTinyD = 1e-9;
constexpr Real kTiny = Real(1e-9);
constexpr Real kWenoFull = Real(1) - Real(1e-6);
constexpr Real kTagMargin = Real(1e-6);
} // namespace cutcell

struct CellMoments {
    Real vol = 1;                            // fluid volume fraction Lambda
    Real apXlo = 1, apXhi = 1;               // face apertures (fluid fraction)
    Real apYlo = 1, apYhi = 1;
    EBFace eb;                               // valid when 0 < vol < 1
};

namespace cutcell {
inline bool isCovered(const CellMoments& m) { return m.vol <= kTiny; }
inline bool isFull(const CellMoments& m) { return m.vol >= Real(1); }
} // namespace cutcell

namespace cutcell {

// ---- exact circle (solid = inside the disk) -----------------------------

// antiderivative of sqrt(r^2 - x^2)
inline double aint(double x, double r) {
    x = std::clamp(x, -r, r);
    return 0.5 * (x * std::sqrt(std::max(r * r - x * x, 0.0)) +
                  r * r * std::asin(x / r));
}

// area of the disk (radius r, centred at origin) intersected with the box
// [X0,X1] x [Y0,Y1] (box coords already relative to the disk centre).
inline double diskBoxArea(double r, double X0, double X1, double Y0,
                          double Y1) {
    const double xa = std::max(X0, -r), xb = std::min(X1, r);
    if (xb <= xa) return 0.0;
    // breakpoints wherever s = sqrt(r^2-x^2) crosses one of Y0, Y1, -Y0, -Y1,
    // i.e. wherever min(Y1,s) or max(Y0,-s) switches branch (or the overlap
    // appears/vanishes). Capturing all of them makes the per-piece midpoint
    // branch classification exact.
    std::vector<double> bp{xa, xb};
    for (double v : {std::fabs(Y0), std::fabs(Y1)})
        if (v > 0 && v < r) {
            const double xr = std::sqrt(std::max(r * r - v * v, 0.0));
            if (xr > xa && xr < xb) bp.push_back(xr);
            if (-xr > xa && -xr < xb) bp.push_back(-xr);
        }
    std::sort(bp.begin(), bp.end());
    double area = 0;
    for (std::size_t k = 0; k + 1 < bp.size(); ++k) {
        const double xl = bp[k], xr = bp[k + 1];
        if (xr <= xl) continue;
        const double xm = 0.5 * (xl + xr);
        const double s = std::sqrt(std::max(r * r - xm * xm, 0.0));
        const double up = std::min(Y1, s), lo = std::max(Y0, -s);
        if (up <= lo) continue;                 // chord clipped away here
        const bool upConst = (Y1 < s);          // upper = Y1 (const) vs s
        const bool loConst = (Y0 > -s);         // lower = Y0 (const) vs -s
        const double arc = aint(xr, r) - aint(xl, r);
        const double upInt = upConst ? Y1 * (xr - xl) : arc;
        const double loInt = loConst ? Y0 * (xr - xl) : -arc;
        area += upInt - loInt;
    }
    return area;
}

// fluid fraction of a cell edge: the edge spans t in [t0,t1] at fixed distance
// from the centre such that the disk covers |t - centre| < sqrt(disc).
inline double edgeFluidCircle(double disc, double t0, double t1,
                              double centre) {
    if (disc <= 0) return 1.0;                  // edge outside the disk
    const double h = std::sqrt(disc);
    const double cov = std::max(
        0.0, std::min(t1, centre + h) - std::max(t0, centre - h));
    return 1.0 - cov / (t1 - t0);
}

inline CellMoments circleMoments(double cx, double cy, double r, double x0,
                                 double x1, double y0, double y1) {
    CellMoments m;
    const double cellA = (x1 - x0) * (y1 - y0);
    const double diskA = diskBoxArea(r, x0 - cx, x1 - cx, y0 - cy, y1 - cy);
    m.vol = Real((cellA - diskA) / cellA);
    m.apXlo = Real(edgeFluidCircle(r * r - (x0 - cx) * (x0 - cx), y0, y1, cy));
    m.apXhi = Real(edgeFluidCircle(r * r - (x1 - cx) * (x1 - cx), y0, y1, cy));
    m.apYlo = Real(edgeFluidCircle(r * r - (y0 - cy) * (y0 - cy), x0, x1, cx));
    m.apYhi = Real(edgeFluidCircle(r * r - (y1 - cy) * (y1 - cy), x0, x1, cx));
    // EB centroid = midpoint of the arc's endpoints on the cell edges
    double sx = 0, sy = 0;
    int n = 0;
    const auto addH = [&](double Y, double xa, double xb) {
        const double d = r * r - (Y - cy) * (Y - cy);
        if (d > 0) {
            const double h = std::sqrt(d);
            for (double xx : {cx - h, cx + h})
                if (xx >= xa && xx <= xb) { sx += xx; sy += Y; ++n; }
        }
    };
    const auto addV = [&](double X, double ya, double yb) {
        const double d = r * r - (X - cx) * (X - cx);
        if (d > 0) {
            const double h = std::sqrt(d);
            for (double yy : {cy - h, cy + h})
                if (yy >= ya && yy <= yb) { sx += X; sy += yy; ++n; }
        }
    };
    addH(y0, x0, x1); addH(y1, x0, x1); addV(x0, y0, y1); addV(x1, y0, y1);
    m.eb.cx = Real(n ? sx / n : 0.5 * (x0 + x1));
    m.eb.cy = Real(n ? sy / n : 0.5 * (y0 + y1));
    return m;
}

// ---- exact half-plane (solid = a*x + b*y < c) ---------------------------

inline CellMoments halfplaneMoments(double a, double b, double c, double x0,
                                    double x1, double y0, double y1) {
    CellMoments m;
    const auto g = [&](double x, double y) { return a * x + b * y - c; };
    // Sutherland-Hodgman: keep the g >= 0 (fluid) part of the box polygon.
    const std::array<std::array<double, 2>, 4> box{
        {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}};
    std::vector<std::array<double, 2>> out;
    for (std::size_t i = 0; i < 4; ++i) {
        const auto P = box[i], Q = box[(i + 1) % 4];
        const double gp = g(P[0], P[1]), gq = g(Q[0], Q[1]);
        if (gp >= 0) out.push_back(P);
        if ((gp >= 0) != (gq >= 0)) {
            const double t = gp / (gp - gq);
            out.push_back({P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])});
        }
    }
    double area = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const auto P = out[i], Q = out[(i + 1) % out.size()];
        area += P[0] * Q[1] - Q[0] * P[1];
    }
    area = 0.5 * std::fabs(area);
    m.vol = Real(area / ((x1 - x0) * (y1 - y0)));
    // fluid fraction of an edge from value gA at one end to gB at the other
    const auto frac = [](double gA, double gB) {
        if (gA >= 0 && gB >= 0) return 1.0;
        if (gA < 0 && gB < 0) return 0.0;
        const double t = gA / (gA - gB);
        return gA >= 0 ? t : 1.0 - t;
    };
    m.apXlo = Real(frac(g(x0, y0), g(x0, y1)));
    m.apXhi = Real(frac(g(x1, y0), g(x1, y1)));
    m.apYlo = Real(frac(g(x0, y0), g(x1, y0)));
    m.apYhi = Real(frac(g(x0, y1), g(x1, y1)));
    // EB centroid = midpoint of the cut segment's endpoints on the cell edges
    double sx = 0, sy = 0;
    int n = 0;
    const std::array<std::array<double, 2>, 4> box2{
        {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}};
    for (int i = 0; i < 4; ++i) {
        const auto P = box2[i], Q = box2[(i + 1) % 4];
        const double gp = g(P[0], P[1]), gq = g(Q[0], Q[1]);
        if ((gp >= 0) != (gq >= 0)) {
            const double t = gp / (gp - gq);
            sx += P[0] + t * (Q[0] - P[0]);
            sy += P[1] + t * (Q[1] - P[1]);
            ++n;
        }
    }
    m.eb.cx = Real(n ? sx / n : 0.5 * (x0 + x1));
    m.eb.cy = Real(n ? sy / n : 0.5 * (y0 + y1));
    return m;
}

// ---- exact simple polygon (solid = inside) ------------------------------
//
// Vertices in any orientation; the polygon may be concave but must be simple
// (no self-intersection). This is the shape a rigid body keeps when it moves:
// translating/rotating the vertices is all a moving cut cell needs.
//
// Grid-aligned edges are the norm for polygons (a box, a train roof), so the
// degenerate "polygon edge lying exactly on a cell face" case is resolved
// here once, consistently for the two cells sharing the face:
//   - the face is CLOSED (aperture 0): the divergence closure then gives the
//     fluid cell a full-length EB face, i.e. an exact wall;
//   - the fluid cell, whose volume fraction is exactly 1, is nudged one ulp
//     below 1 so the solver treats it as a cut cell and applies the wall flux
//     (a volume error of 6e-8, at the fp32 floor).
using Polygon = std::vector<std::array<double, 2>>;

// |area| of polygon ∩ box (Sutherland-Hodgman against the 4 box half-planes;
// exact for a simple, possibly concave, subject polygon).
inline double polygonBoxArea(const Polygon& poly, double x0, double x1,
                             double y0, double y1) {
    // per-thread scratch: these run once per cell and per body, an
    // allocation each time would dominate the moving-geometry build
    static thread_local Polygon in, out;
    in = poly;
    // axis: 0 = x, 1 = y ; keep s*(coord - bound) >= 0
    const auto clip = [&](int axis, double bound, double s) {
        out.clear();
        const std::size_t n = in.size();
        for (std::size_t i = 0; i < n; ++i) {
            const auto P = in[i], Q = in[(i + 1) % n];
            const double gp = s * (P[axis] - bound), gq = s * (Q[axis] - bound);
            if (gp >= 0) out.push_back(P);
            if ((gp >= 0) != (gq >= 0)) {
                const double t = gp / (gp - gq);
                out.push_back(
                    {P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])});
            }
        }
        in.swap(out);
    };
    clip(0, x0, 1.0);
    if (!in.empty()) clip(0, x1, -1.0);
    if (!in.empty()) clip(1, y0, 1.0);
    if (!in.empty()) clip(1, y1, -1.0);
    // Shoelace from a corner of the box, not from the origin of the domain:
    // the products of absolute coordinates cancel to eps * x * y, which a
    // cell of 1/1280 at x, y ~ 2 sees as 1e-8 of its area — above the 1e-9
    // under which a cell is covered. A cell deep in the body then kept a
    // volume of rounding noise and stayed alive.
    double a = 0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        const auto P = in[i], Q = in[(i + 1) % in.size()];
        a += (P[0] - x0) * (Q[1] - y0) - (Q[0] - x0) * (P[1] - y0);
    }
    return 0.5 * std::fabs(a);
}

// Fluid fraction of the cell face lying on the line coord[axis] = c and
// spanning the other coordinate over [t0,t1]. Solid = closed polygon: a
// polygon edge collinear with the face closes it (see the header comment).
inline double edgeFluidPolygon(const Polygon& poly, int axis, double c,
                               double t0, double t1) {
    const int o = 1 - axis;
    const double eps = 1e-12 * (std::fabs(c) + (t1 - t0));
    static thread_local std::vector<double> cross;
    static thread_local std::vector<std::array<double, 2>> iv; // solid
    cross.clear();                              // intervals along the face
    iv.clear();
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto P = poly[i], Q = poly[(i + 1) % n];
        if (std::fabs(P[axis] - c) <= eps && std::fabs(Q[axis] - c) <= eps) {
            iv.push_back({std::min(P[o], Q[o]), std::max(P[o], Q[o])});
        } else if ((P[axis] > c) != (Q[axis] > c)) {
            const double t = (c - P[axis]) / (Q[axis] - P[axis]);
            cross.push_back(P[o] + t * (Q[o] - P[o]));
        }
    }
    std::sort(cross.begin(), cross.end());
    for (std::size_t k = 0; k + 1 < cross.size(); k += 2)
        iv.push_back({cross[k], cross[k + 1]});
    // measure of the union of the solid intervals, clipped to [t0,t1]
    std::sort(iv.begin(), iv.end());
    double cov = 0, hi = t0;
    for (const auto& s : iv) {
        const double a = std::max(s[0], hi), b = std::min(s[1], t1);
        if (b > a) { cov += b - a; hi = b; }
    }
    return std::clamp(1.0 - cov / (t1 - t0), 0.0, 1.0);
}

// One polygon against one cell, in double precision: fluid fractions of the
// volume and of the four faces (xlo, xhi, ylo, yhi), and the length-weighted
// sum of the polygon boundary inside the closed cell (EB centroid = s/len).
struct PolyCut {
    bool far = true;               // bounding boxes apart: full fluid
    double vol = 1, ap[4] = {1, 1, 1, 1};
    double sx = 0, sy = 0, sl = 0;
};

inline PolyCut polygonCut(const Polygon& polyIn, double x0, double x1,
                          double y0, double y1) {
    PolyCut c;
    if (polyIn.size() < 3) return c;
    double bx0 = polyIn[0][0], bx1 = bx0, by0 = polyIn[0][1], by1 = by0;
    for (const auto& P : polyIn) {
        bx0 = std::min(bx0, P[0]); bx1 = std::max(bx1, P[0]);
        by0 = std::min(by0, P[1]); by1 = std::max(by1, P[1]);
    }
    // snapping tolerance: ABSOLUTE (1e-9 of the body size), not relative to
    // the cell, so that every AMR level takes the same decision on a face
    // they share
    const double ex = 1e-9 * std::max(bx1 - bx0, by1 - by0), ey = ex;
    if (bx1 < x0 - ex || bx0 > x1 + ex || by1 < y0 - ey || by0 > y1 + ey)
        return c;                                   // far away: full fluid
    c.far = false;
    // Fast path (no allocation): no polygon edge comes near the cell, so the
    // cell is entirely inside or entirely outside — decided at its centre.
    // "Near" is the bounding box of the edge against the cell padded by the
    // snapping tolerance, which is exact for the grid-aligned edges of a box.
    {
        bool near = false;
        const std::size_t nv = polyIn.size();
        for (std::size_t i = 0; i < nv && !near; ++i) {
            const auto& P = polyIn[i];
            const auto& Q = polyIn[(i + 1) % nv];
            near = std::max(P[0], Q[0]) >= x0 - ex &&
                   std::min(P[0], Q[0]) <= x1 + ex &&
                   std::max(P[1], Q[1]) >= y0 - ey &&
                   std::min(P[1], Q[1]) <= y1 + ey;
        }
        if (!near) {
            const double px = 0.5 * (x0 + x1), py = 0.5 * (y0 + y1);
            bool in = false;                    // even-odd rule
            for (std::size_t i = 0, j = nv - 1; i < nv; j = i++) {
                const auto& A = polyIn[i];
                const auto& B = polyIn[j];
                if ((A[1] > py) != (B[1] > py) &&
                    px < A[0] + (py - A[1]) / (B[1] - A[1]) * (B[0] - A[0]))
                    in = !in;
            }
            if (in) {
                c.vol = 0;
                c.ap[0] = c.ap[1] = c.ap[2] = c.ap[3] = 0;
            }
            return c;
        }
    }
    // Snap the vertices lying within that tolerance of one of this cell's
    // face lines onto it: a polygon edge that close to a face IS on the face
    // (closed face, exact wall). Farther away it leaves a genuine thin fluid
    // layer, which the flux redistribution handles. Cells sharing a face get
    // the same face coordinate from build(), hence the same decision.
    static thread_local Polygon poly;
    poly = polyIn;
    for (auto& P : poly) {
        if (std::fabs(P[0] - x0) <= ex) P[0] = x0;
        else if (std::fabs(P[0] - x1) <= ex) P[0] = x1;
        if (std::fabs(P[1] - y0) <= ey) P[1] = y0;
        else if (std::fabs(P[1] - y1) <= ey) P[1] = y1;
    }
    const double cellA = (x1 - x0) * (y1 - y0);
    c.vol = std::clamp(
        1.0 - polygonBoxArea(poly, x0, x1, y0, y1) / cellA, 0.0, 1.0);
    c.ap[0] = edgeFluidPolygon(poly, 0, x0, y0, y1);
    c.ap[1] = edgeFluidPolygon(poly, 0, x1, y0, y1);
    c.ap[2] = edgeFluidPolygon(poly, 1, y0, x0, x1);
    c.ap[3] = edgeFluidPolygon(poly, 1, y1, x0, x1);
    // EB centroid: length-weighted midpoint of the polygon boundary inside
    // the (closed) cell — Liang-Barsky clip of every polygon edge.
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto P = poly[i], Q = poly[(i + 1) % n];
        const double dx = Q[0] - P[0], dy = Q[1] - P[1];
        double ta = 0, tb = 1;
        bool hit = true;
        const auto clipT = [&](double p, double q) {   // p*t <= q
            if (p == 0) { if (q < 0) hit = false; return; }
            const double r = q / p;
            if (p < 0) ta = std::max(ta, r);
            else tb = std::min(tb, r);
        };
        clipT(-dx, P[0] - x0); clipT(dx, x1 - P[0]);
        clipT(-dy, P[1] - y0); clipT(dy, y1 - P[1]);
        if (!hit || tb <= ta) continue;
        const double len = (tb - ta) * std::hypot(dx, dy);
        const double tm = 0.5 * (ta + tb);
        c.sx += len * (P[0] + tm * dx);
        c.sy += len * (P[1] + tm * dy);
        c.sl += len;
    }
    return c;
}

// The single rounding to Real of double-precision fractions, with the
// conventions of the solver: roundoff below `tiny` is a covered cell, and a
// full cell with a closed face (grid-aligned wall) stays a cut cell.
inline CellMoments roundMoments(double vol, const double ap[4], double cx,
                                double cy) {
    CellMoments m;
    if (vol < kTinyD) vol = 0;     // clip roundoff: a covered cell
    m.vol = Real(vol);
    m.apXlo = Real(ap[0]);
    m.apXhi = Real(ap[1]);
    m.apYlo = Real(ap[2]);
    m.apYhi = Real(ap[3]);
    if (m.vol <= Real(0)) {
        m.apXlo = m.apXhi = m.apYlo = m.apYhi = 0;   // fully covered
    } else if (m.vol >= Real(1) &&
               (m.apXlo < Real(1) || m.apXhi < Real(1) || m.apYlo < Real(1) ||
                m.apYhi < Real(1))) {
        m.vol = std::nextafter(Real(1), Real(0));    // grid-aligned wall
    }
    m.eb.cx = Real(cx);
    m.eb.cy = Real(cy);
    return m;
}

inline CellMoments polygonMoments(const Polygon& poly, double x0, double x1,
                                  double y0, double y1) {
    const PolyCut c = polygonCut(poly, x0, x1, y0, y1);
    if (c.far) return CellMoments{};
    return roundMoments(c.vol, c.ap, c.sl > 0 ? c.sx / c.sl : 0.5 * (x0 + x1),
                        c.sl > 0 ? c.sy / c.sl : 0.5 * (y0 + y1));
}

// Union of n polygons that do NOT overlap (they may touch): the covered
// fractions add up IN DOUBLE, and the result is rounded to Real once. Adding
// already-rounded fractions (unionMoments) leaves ~1e-8 of fluid in a cell
// two touching bodies cover together — harmless for a static geometry, but a
// moving junction then drags a wake of ghost cells whose volume is pure
// rounding noise. `polyAt(k)` returns polygon k. The EB centroid is weighted
// by each body's own closure area, as in unionMoments.
// `skip(k)`: polygons known to leave the cell full (bounding box apart).
template <class PolyAt, class Skip>
inline CellMoments polygonsMoments(std::size_t n, PolyAt polyAt, Skip skip,
                                   double x0, double x1, double y0,
                                   double y1) {
    double cv = 0, cl[4] = {0, 0, 0, 0};       // covered fractions
    double w = 0, wcx = 0, wcy = 0;            // closure-weighted centroid
    double cx1 = 0.5 * (x0 + x1), cy1 = 0.5 * (y0 + y1);   // first body's
    std::size_t hits = 0;
    PolyCut one;
    for (std::size_t k = 0; k < n; ++k) {
        if (skip(k)) continue;
        const PolyCut c = polygonCut(polyAt(k), x0, x1, y0, y1);
        if (c.far || (c.vol >= 1 && c.ap[0] >= 1 && c.ap[1] >= 1 &&
                      c.ap[2] >= 1 && c.ap[3] >= 1))
            continue;                          // this body leaves the cell full
        const double kx = c.sl > 0 ? c.sx / c.sl : 0.5 * (x0 + x1);
        const double ky = c.sl > 0 ? c.sy / c.sl : 0.5 * (y0 + y1);
        if (++hits == 1) { one = c; cx1 = kx; cy1 = ky; }
        cv += 1.0 - c.vol;
        for (int f = 0; f < 4; ++f) cl[f] += 1.0 - c.ap[f];
        const double wk = std::hypot((c.ap[1] - c.ap[0]) * (y1 - y0),
                                     (c.ap[3] - c.ap[2]) * (x1 - x0));
        w += wk;
        wcx += wk * kx;
        wcy += wk * ky;
    }
    if (hits == 0) return CellMoments{};
    if (hits == 1)                             // exactly polygonMoments
        return roundMoments(one.vol, one.ap, cx1, cy1);
    double ap[4];
    for (int f = 0; f < 4; ++f) {
        ap[f] = std::clamp(1.0 - cl[f], 0.0, 1.0);
        if (ap[f] < kTinyD) ap[f] = 0;           // two bodies closing the face
    }
    return roundMoments(std::clamp(1.0 - cv, 0.0, 1.0), ap,
                        w > 1e-30 ? wcx / w : cx1, w > 1e-30 ? wcy / w : cy1);
}

// ---- union of bodies ----------------------------------------------------
//
// Moments of the union of two solids that do NOT overlap (they may touch):
// covered volume and closed face fractions add up. The combined EB normal
// and area follow from the divergence closure on the summed apertures; the
// EB centroid is weighted by each body's own closure area. A cell cut by two
// distinct bodies gets a single effective EB face — keep bodies at least one
// cell apart where that matters.
inline CellMoments unionMoments(CellMoments a, CellMoments b, double dx,
                                double dy) {
    const auto full = [](const CellMoments& m) {
        return m.vol >= Real(1) && m.apXlo >= Real(1) && m.apXhi >= Real(1) &&
               m.apYlo >= Real(1) && m.apYhi >= Real(1);
    };
    if (full(b)) return a;
    if (full(a)) return b;
    const auto comb = [](Real u, Real v) {
        return Real(std::clamp(double(u) + double(v) - 1.0, 0.0, 1.0));
    };
    CellMoments m;
    m.vol = comb(a.vol, b.vol);
    m.apXlo = comb(a.apXlo, b.apXlo);
    m.apXhi = comb(a.apXhi, b.apXhi);
    m.apYlo = comb(a.apYlo, b.apYlo);
    m.apYhi = comb(a.apYhi, b.apYhi);
    const auto ebArea = [&](const CellMoments& c) {
        return std::hypot((double(c.apXhi) - double(c.apXlo)) * dy,
                          (double(c.apYhi) - double(c.apYlo)) * dx);
    };
    const double wa = ebArea(a), wb = ebArea(b), w = wa + wb;
    if (w > 1e-30) {
        m.eb.cx = Real((wa * double(a.eb.cx) + wb * double(b.eb.cx)) / w);
        m.eb.cy = Real((wa * double(a.eb.cy) + wb * double(b.eb.cy)) / w);
    } else {
        m.eb.cx = a.eb.cx;
        m.eb.cy = a.eb.cy;
    }
    if (m.vol <= Real(0)) m.apXlo = m.apXhi = m.apYlo = m.apYhi = 0;
    return m;
}

// ---- EB face from the divergence closure --------------------------------

// A_EB n_EB = sum_faces alpha_f A_f n_f  (n_EB points solid -> fluid).
inline void closeEB(CellMoments& m, double dx, double dy) {
    const double sx = (double(m.apXhi) - double(m.apXlo)) * dy;
    const double sy = (double(m.apYhi) - double(m.apYlo)) * dx;
    const double A = std::hypot(sx, sy);
    m.eb.area = Real(A);
    if (A > 1e-30) {
        m.eb.nx = Real(sx / A);
        m.eb.ny = Real(sy / A);
    }
}

// ---- grid build ---------------------------------------------------------

struct Geometry {
    int totx = 0, toty = 0;
    Real dx = 0, dy = 0;
    std::vector<CellMoments> cell;
    // (by isFull / isCovered: the classes the solver works with)
    std::size_t nFull = 0, nCovered = 0, nCut = 0;
    const CellMoments& at(int i, int j) const {
        return cell[std::size_t(j) * totx + i];
    }
};

// Reference lattice of the BASE grid (origin + spacing). Every grid of an AMR
// hierarchy derives its face coordinates from it as origin + I * spacing with
// I the GLOBAL face index of its level, in double. Two cells sharing a face —
// in the same grid, in sibling patches or across levels — then hand the very
// same number to momentFn, so they agree bit for bit on the face aperture.
// (Deriving faces from each cell's fp32 centre makes neighbours disagree by
// ~1e-7: harmless for a curved boundary, fatal for a polygon edge lying on a
// face, which one cell would see closed and the other open.)
struct Lattice {
    double x0 = 0, y0 = 0, dx = 0, dy = 0;
};

// momentFn(x0,x1,y0,y1) -> CellMoments (apertures + vol); EB filled by closure.
template <class F>
inline Geometry build(const Grid& g, F momentFn, const Lattice& base) {
    Geometry G;
    G.totx = g.totx();
    G.toty = g.toty();
    G.dx = g.dx;
    G.dy = g.dy;
    G.cell.resize(std::size_t(G.totx) * G.toty);
    // refinement ratio of this grid w.r.t. the base lattice, then the global
    // index of its first interior face
    const double rx = std::round(base.dx / double(g.dx));
    const double ry = std::round(base.dy / double(g.dy));
    const double dxl = base.dx / rx, dyl = base.dy / ry;
    const double I0 = std::round((double(g.x0) - base.x0) / dxl);
    const double J0 = std::round((double(g.y0) - base.y0) / dyl);
    std::vector<double> xf(std::size_t(G.totx) + 1), yf(std::size_t(G.toty) + 1);
    for (int i = 0; i <= G.totx; ++i)
        xf[std::size_t(i)] = base.x0 + (I0 + double(i - NG)) * dxl;
    for (int j = 0; j <= G.toty; ++j)
        yf[std::size_t(j)] = base.y0 + (J0 + double(j - NG)) * dyl;
    for (int j = 0; j < G.toty; ++j)
        for (int i = 0; i < G.totx; ++i) {
            CellMoments m = momentFn(xf[std::size_t(i)], xf[std::size_t(i) + 1],
                                     yf[std::size_t(j)], yf[std::size_t(j) + 1]);
            closeEB(m, g.dx, g.dy);
            ++(isFull(m) ? G.nFull : isCovered(m) ? G.nCovered : G.nCut);
            G.cell[std::size_t(j) * G.totx + i] = m;
        }
    return G;
}

// Single grid: the grid is its own lattice.
template <class F>
inline Geometry build(const Grid& g, F momentFn) {
    return build(g, momentFn,
                 Lattice{double(g.x0), double(g.y0), double(g.dx),
                         double(g.dy)});
}

// ---- injection through a piece of the embedded boundary ------------------
//
// A straight piece of a body's outline (an edge of a polygon, or part of one)
// through which a prescribed state is blown instead of being a wall. Per cell
// it is the vector a = (length of the piece inside the cell) * n, n the unit
// normal of the piece pointing solid -> fluid. The cell's own EB vector A*n
// (closure of the apertures) minus `a` is what stays a wall.
struct InjEdge {
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0; // the piece
    double nx = 0, ny = 0;                 // unit normal, solid -> fluid
    double size = 0;  // largest extent of the body (0: length of the piece)
    // Moving bodies: the piece is edge `vert` (vertex vert -> vert + 1) of
    // polygon `body` of the list the solver gets at each time, and follows
    // it; (x0, y0)-(x1, y1) is then its position at t = 0.
    int body = -1, vert = 0;
    // Rotation (cos, sin) of the body from the outline the injected state
    // refers to: the velocity of that state turns with the body.
    double cr = 1, sr = 0;
};
struct InjCell {
    int i = 0, j = 0;      // cell, ghost-inclusive indices
    Real ax = 0, ay = 0;   // injecting vector of the cell
    Real cr = 1, sr = 0;   // rotation of the injected velocity (InjEdge)
};

// Cells of grid `g` (interior) the pieces go through, on the same face lattice
// as build(): a piece belongs to the cut cell that holds it, i.e. the cell
// whose EB it is part of. A piece ON a cell face (within the snapping
// tolerance of polygonCut: 1e-9 of the body size) touches two cells: the
// geometry closed that face, the solid one has no fluid and the fluid one
// carries the EB. Farther from the face — an "aligned" outlet at a coordinate
// fp32 does not hit — the piece is inside a sliver cell, which carries the EB
// and receives the injection (the flux redistribution spreads it).
namespace injdetail {
// Adds weight * (length of each piece inside each interior cell) * n to
// (ax, ay), for the cells `accept(id, piece)` keeps; pieces shifted by (sx,
// sy).
template <class Accept>
inline void accumulate(const Grid& g, const std::vector<InjEdge>& edges,
                       const Lattice& base, double sx, double sy, double weight,
                       int totx, Accept&& accept, std::vector<double>& ax,
                       std::vector<double>& ay, std::vector<std::size_t>& hit,
                       std::vector<std::array<Real, 2>>* rot = nullptr) {
    const double rx = std::round(base.dx / double(g.dx));
    const double ry = std::round(base.dy / double(g.dy));
    const double dxl = base.dx / rx, dyl = base.dy / ry;
    const double I0 = std::round((double(g.x0) - base.x0) / dxl);
    const double J0 = std::round((double(g.y0) - base.y0) / dyl);
    const auto xf = [&](int i) { return base.x0 + (I0 + double(i - NG)) * dxl; };
    const auto yf = [&](int j) { return base.y0 + (J0 + double(j - NG)) * dyl; };
    for (const InjEdge& e : edges) {
        const double px = e.x0 + sx, py = e.y0 + sy;
        const double ex = e.x1 - e.x0, ey = e.y1 - e.y0;
        const double len = std::hypot(ex, ey);
        if (!(len > 0)) continue;
        const double tol = 1e-9 * (e.size > 0 ? e.size : len);
        const double bx0 = std::min(px, px + ex), bx1 = std::max(px, px + ex);
        const double by0 = std::min(py, py + ey), by1 = std::max(py, py + ey);
        const int i0 = std::max(NG, NG + int(std::floor((bx0 - xf(NG)) / dxl)) - 1);
        const int i1 = std::min(NG + g.nx - 1,
                                NG + int(std::floor((bx1 - xf(NG)) / dxl)) + 1);
        const int j0 = std::max(NG, NG + int(std::floor((by0 - yf(NG)) / dyl)) - 1);
        const int j1 = std::min(NG + g.ny - 1,
                                NG + int(std::floor((by1 - yf(NG)) / dyl)) + 1);
        for (int j = j0; j <= j1; ++j)
            for (int i = i0; i <= i1; ++i) {
                // Liang-Barsky: part [t0, t1] of the piece inside the cell
                double t0 = 0, t1 = 1;
                const auto clip = [&](double p, double q) {
                    if (p == 0) return q >= 0;
                    const double r = q / p;
                    if (p < 0) { if (r > t1) return false; t0 = std::max(t0, r); }
                    else { if (r < t0) return false; t1 = std::min(t1, r); }
                    return true;
                };
                if (!clip(-ex, px - (xf(i) - tol)) ||
                    !clip(ex, xf(i + 1) + tol - px) ||
                    !clip(-ey, py - (yf(j) - tol)) ||
                    !clip(ey, yf(j + 1) + tol - py))
                    continue;
                const double l = (t1 - t0) * len;
                if (!(l > 1e-5 * dxl)) continue; // (a corner grazing a cell)
                const std::size_t id = std::size_t(j) * totx + i;
                if (!accept(id, e)) continue;
                if (ax[id] == 0 && ay[id] == 0) hit.push_back(id);
                ax[id] += weight * l * e.nx;
                ay[id] += weight * l * e.ny;
                if (rot && (e.sr != 0 || e.cr != 1)) {
                    if (rot->empty())
                        rot->assign(ax.size(), {Real(1), Real(0)});
                    (*rot)[id] = {Real(e.cr), Real(e.sr)};
                }
            }
    }
}
inline std::vector<InjCell> collect(int totx, const std::vector<double>& ax,
                                    const std::vector<double>& ay,
                                    std::vector<std::size_t>& hit,
                                    const std::vector<std::array<Real, 2>>&
                                        rot = {}) {
    std::vector<InjCell> out;
    std::sort(hit.begin(), hit.end());
    for (std::size_t id : hit) {
        InjCell c{int(id % std::size_t(totx)), int(id / std::size_t(totx)),
                  Real(ax[id]), Real(ay[id])};
        if (!rot.empty()) { c.cr = rot[id][0]; c.sr = rot[id][1]; }
        out.push_back(c);
    }
    return out;
}
} // namespace injdetail

inline std::vector<InjCell> buildInjection(const Grid& g,
                                           const std::vector<InjEdge>& edges,
                                           const Geometry& geo,
                                           const Lattice& base) {
    if (edges.empty()) return {};
    std::vector<double> ax(geo.cell.size(), 0.0), ay(geo.cell.size(), 0.0);
    std::vector<std::size_t> hit;
    std::vector<std::array<Real, 2>> rot;
    injdetail::accumulate(
        g, edges, base, 0, 0, 1, geo.totx,
        [&](std::size_t id, const InjEdge& e) {
            // The cell must hold fluid and its wall (closure of its
            // apertures) must face the way of the piece. A piece ON a cell
            // face touches two cells: the one on the solid side has no
            // fluid — or, at the end of the piece, it is a sliver along the
            // NEXT wall of the body (alive, with a wall of its own, but not
            // this one): taking it too would blow the end of the piece twice.
            const CellMoments& m = geo.cell[id];
            if (!(m.vol > kTiny)) return false;
            const double sx = (double(m.apXhi) - double(m.apXlo)) * double(g.dy);
            const double sy = (double(m.apYhi) - double(m.apYlo)) * double(g.dx);
            return sx * e.nx + sy * e.ny > 1e-7 * double(g.dx);
        },
        ax, ay, hit, &rot);
    return injdetail::collect(geo.totx, ax, ay, hit, rot);
}

// ---- moving bodies (rigid motion: translation, and rotation) -------------
//
// Over a step [t, t+dt] a body translates by d = w*dt. The finite-volume
// balance of a cell is written on its fluid SPACE-TIME region, which needs:
//   - the fluid volume fractions at both ends, kappa^n and kappa^{n+1};
//   - the TIME-AVERAGED face apertures (space-time area of each face open to
//     fluid);
//   - the time-averaged EB vector, from the usual divergence closure applied
//     to the averaged apertures.
// With EXACT averages on the faces the body moves across, the discrete
// geometric conservation law holds identically:
//     (kappa^{n+1} - kappa^n) V = dt * w . S_EB ,   S_EB = -sum abar_f A_f n_f
// (space-time divergence theorem on the constant field (w,1): the EB surface
// is generated by the motion, hence tangent to it). A uniform flow moving with
// the body is then preserved to roundoff.

// |area| of polygon ∩ convex quadrilateral (Sutherland-Hodgman against the
// 4 edges; `q` in any orientation).
inline double polygonQuadArea(const Polygon& poly,
                              const std::array<std::array<double, 2>, 4>& q) {
    double orient = 0;
    for (int i = 0; i < 4; ++i) {
        const auto P = q[std::size_t(i)], Q = q[std::size_t((i + 1) % 4)];
        orient += P[0] * Q[1] - Q[0] * P[1];
    }
    const double sgn = orient >= 0 ? 1.0 : -1.0;
    static thread_local Polygon in, out;
    in = poly;
    for (int e = 0; e < 4 && !in.empty(); ++e) {
        const auto A = q[std::size_t(e)], B = q[std::size_t((e + 1) % 4)];
        const double ex = B[0] - A[0], ey = B[1] - A[1];
        const auto g = [&](const std::array<double, 2>& P) {
            return sgn * (ex * (P[1] - A[1]) - ey * (P[0] - A[0]));
        };
        out.clear();
        const std::size_t n = in.size();
        for (std::size_t i = 0; i < n; ++i) {
            const auto P = in[i], Q = in[(i + 1) % n];
            const double gp = g(P), gq = g(Q);
            if (gp >= 0) out.push_back(P);
            if ((gp >= 0) != (gq >= 0)) {
                const double t = gp / (gp - gq);
                out.push_back(
                    {P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])});
            }
        }
        in.swap(out);
    }
    double a = 0; // from a corner of the quadrilateral (cf. polygonBoxArea)
    const double ox = q[0][0], oy = q[0][1];
    for (std::size_t i = 0; i < in.size(); ++i) {
        const auto P = in[i], Q = in[(i + 1) % in.size()];
        a += (P[0] - ox) * (Q[1] - oy) - (Q[0] - ox) * (P[1] - oy);
    }
    return 0.5 * std::fabs(a);
}

inline Polygon translated(const Polygon& p, double sx, double sy) {
    Polygon q = p;
    for (auto& v : q) { v[0] += sx; v[1] += sy; }
    return q;
}

// A rigid body over ONE step: its polygon at t^n and its displacement to
// t^{n+1} (zero for a static body). The mean velocity of the step is d/dt.
struct Body {
    Polygon poly;
    double dx = 0, dy = 0;
    // Optional: the polygon at t^{n+1}, vertex for vertex. When several grids
    // must agree bit for bit on the end-of-step geometry (AMR levels reaching
    // the same time by different step sequences), pass the SAME polygon to
    // all of them instead of letting each one translate its own.
    Polygon end = {};
    // A body that also ROTATES over the step (stepBodies): the angle it
    // turns by, (dx, dy) being the displacement of its vertex 0, and its
    // poses at the fractions j / (2 kRotSub) of the step, j = 1 .. 2 kRotSub
    // - 1 (even j: ends of the kRotSub sub-intervals; odd j: their middles).
    double rot = 0;
    std::vector<Polygon> sub = {};
};
constexpr int kRotSub = 8;

// Rigid map between two poses of the same polygon: X_B = b + R (X_A - a).
struct Rigid {
    double c = 1, s = 0, ax = 0, ay = 0, bx = 0, by = 0;
    std::array<double, 2> operator()(double x, double y) const {
        const double rx = x - ax, ry = y - ay;
        return {bx + c * rx - s * ry, by + s * rx + c * ry};
    }
};
inline Rigid rigidMap(const Polygon& A, const Polygon& B) {
    Rigid r;
    if (A.empty() || A.size() != B.size()) return r;
    std::size_t far = 0;
    double best = 0;
    for (std::size_t i = 1; i < A.size(); ++i) {
        const double d = std::hypot(A[i][0] - A[0][0], A[i][1] - A[0][1]);
        if (d > best) { best = d; far = i; }
    }
    r.ax = A[0][0]; r.ay = A[0][1];
    r.bx = B[0][0]; r.by = B[0][1];
    if (far == 0) return r;
    const double ex = A[far][0] - A[0][0], ey = A[far][1] - A[0][1];
    const double fx = B[far][0] - B[0][0], fy = B[far][1] - B[0][1];
    const double c = ex * fx + ey * fy, s = ex * fy - ey * fx;
    const double n = std::hypot(c, s);
    if (n > 0) { r.c = c / n; r.s = s / n; }
    return r;
}

// Bodies over the step [t, t + dt], from their outlines as a function of time
// (`bodiesAt(t)`: one polygon per body, vertex for vertex at every time). A
// body whose outline turns (by more than 1e-11 rad: below, a translation to
// rounding) also gets its intermediate poses.
template <class BodiesAt>
inline std::vector<Body> stepBodies(BodiesAt&& bodiesAt, double t, double dt) {
    std::vector<Polygon> p0 = bodiesAt(t), p1 = bodiesAt(t + dt);
    if (p0.size() != p1.size())
        throw std::runtime_error("moving bodies: their number changed");
    std::vector<Body> bodies(p0.size());
    bool turns = false;
    for (std::size_t k = 0; k < p0.size(); ++k) {
        Body& b = bodies[k];
        b.dx = p1[k][0][0] - p0[k][0][0];
        b.dy = p1[k][0][1] - p0[k][0][1];
        const Rigid r = rigidMap(p0[k], p1[k]);
        const double a = std::atan2(r.s, r.c);
        if (std::fabs(a) > 1e-11) { b.rot = a; turns = true; }
        b.poly = std::move(p0[k]);
        b.end = std::move(p1[k]);
    }
    if (turns)
        for (int j = 1; j < 2 * kRotSub; ++j) {
            std::vector<Polygon> pj = bodiesAt(t + dt * j / (2.0 * kRotSub));
            for (std::size_t k = 0; k < bodies.size(); ++k)
                if (bodies[k].rot != 0) bodies[k].sub.push_back(std::move(pj[k]));
        }
    return bodies;
}

// Time-averaged fluid fraction of the face on the line coord[axis] = c,
// spanning the other coordinate over [t0,t1], while `b` translates.
// Normal displacement != 0: EXACT, as the area of the polygon inside the
// parallelogram the face sweeps in the body frame. Otherwise (face sliding
// along itself, not involved in the GCL): Simpson over the step.
inline double edgeFluidPolygonAvg(const Body& b, const Polygon& polyHalf,
                                  const Polygon& polyEnd, int axis, double c,
                                  double t0, double t1) {
    const double dn = axis == 0 ? b.dx : b.dy;      // normal to the face
    const double dt_ = axis == 0 ? b.dy : b.dx;     // along the face
    if (dn == 0) {
        if (dt_ == 0) return edgeFluidPolygon(b.poly, axis, c, t0, t1);
        return (edgeFluidPolygon(b.poly, axis, c, t0, t1) +
                4.0 * edgeFluidPolygon(polyHalf, axis, c, t0, t1) +
                edgeFluidPolygon(polyEnd, axis, c, t0, t1)) / 6.0;
    }
    std::array<std::array<double, 2>, 4> q;
    const auto pt = [&](double n, double t) {
        return axis == 0 ? std::array<double, 2>{n, t}
                         : std::array<double, 2>{t, n};
    };
    q[0] = pt(c, t0);
    q[1] = pt(c, t1);
    q[2] = pt(c - dn, t1 - dt_);
    q[3] = pt(c - dn, t0 - dt_);
    const double cov =
        polygonQuadArea(b.poly, q) / (std::fabs(dn) * (t1 - t0));
    return std::clamp(1.0 - cov, 0.0, 1.0);
}

// The same for a body that ROTATES (Body::sub). Over each of the kRotSub
// sub-intervals the body is frozen in its orientation of the middle and
// translates by the displacement, over the sub-interval, of the point of the
// body that sits at the centre of the face: the EXACT average of that motion
// (above). What is left out — the rotation about the face centre within a
// sub-interval — is antisymmetric about its middle: the error is in rot /
// kRotSub^2 where a corner goes by, and the translation is recovered
// exactly when rot -> 0.
struct RigidStep { std::vector<Rigid> toStart, toEnd; }; // per sub-interval
inline RigidStep rigidStep(const Body& b) {
    RigidStep R;
    for (int k = 0; k < kRotSub; ++k) {
        const Polygon& mid = b.sub[std::size_t(2 * k)];
        const Polygon& n0 = k == 0 ? b.poly : b.sub[std::size_t(2 * k - 1)];
        const Polygon& n1 =
            k == kRotSub - 1 ? b.end : b.sub[std::size_t(2 * k + 1)];
        R.toStart.push_back(rigidMap(mid, n0));
        R.toEnd.push_back(rigidMap(mid, n1));
    }
    return R;
}
inline double edgeFluidRigidAvg(const Body& b, const RigidStep& R, int axis,
                                double c, double t0, double t1) {
    const auto pt = [&](double n, double t) {
        return axis == 0 ? std::array<double, 2>{n, t}
                         : std::array<double, 2>{t, n};
    };
    const auto f = pt(c, 0.5 * (t0 + t1));
    const std::size_t ax = std::size_t(axis);
    double cov = 0;
    for (int k = 0; k < kRotSub; ++k) {
        const Polygon& P = b.sub[std::size_t(2 * k)];
        const auto s = R.toStart[std::size_t(k)](f[0], f[1]);
        const auto e = R.toEnd[std::size_t(k)](f[0], f[1]);
        const double mx = f[0] - s[0], my = f[1] - s[1]; // start -> middle
        const double px = e[0] - f[0], py = e[1] - f[1]; // middle -> end
        const double dn = (ax == 0 ? mx + px : my + py);
        if (std::fabs(dn) < 1e-4 * (t1 - t0)) { // the face slides on itself
            cov += 1.0 - edgeFluidPolygon(P, axis, c, t0, t1);
            continue;
        }
        std::array<std::array<double, 2>, 4> q;
        q[0] = pt(c, t0); q[0][0] += mx; q[0][1] += my;
        q[1] = pt(c, t1); q[1][0] += mx; q[1][1] += my;
        q[2] = pt(c, t1); q[2][0] -= px; q[2][1] -= py;
        q[3] = pt(c, t0); q[3][0] -= px; q[3][1] -= py;
        cov += std::clamp(polygonQuadArea(P, q) / (std::fabs(dn) * (t1 - t0)),
                          0.0, 1.0);
    }
    return std::clamp(1.0 - cov / kRotSub, 0.0, 1.0);
}

// Geometry of one step for a set of bodies.
struct MovingGeometry {
    Geometry g0, g1;   // cut-cell moments at t^n and t^{n+1}
    Geometry avg;      // time-averaged apertures + closure EB (vol unused)
    std::vector<Real> wx, wy;   // wall velocity seen by each cell
    // thermal option of the wall seen by each cell (empty: adiabatic walls)
    std::vector<WallHeat> wall;
    // Reuse from one step to the next (buildMoving `reuse`, commitMoving).
    // `rest`: g0 = g1 = avg = the geometry of the grid and no wall velocity,
    // everywhere — what a step leaves outside the cells the bodies reach.
    // [wi0, wi1] x [wj0, wj1]: the cells the last build wrote (empty when
    // wi0 > wi1); `inPlace`: that build started from the state at rest.
    bool rest = false, inPlace = false;
    int wi0 = 0, wi1 = -1, wj0 = 0, wj1 = -1;
};

// Injecting cells over a step during which the pieces `edges` (at t^n)
// translate by (dx, dy): the TIME AVERAGE of the per-cell injecting vector
// (16 midpoint samples of the displacement — the clipped length is piecewise
// linear in it), over the cells alive during the step. Their sum is
// (length) * n whatever the motion, so the injected mass does not depend on
// where the pieces sit in the cells.
// `disp[k]`: displacement over the step of the two ends of piece k. They
// differ when the body rotates: the piece is then followed along the chords
// of its ends, with the normal `edges[k]` carries (the one of mid-step:
// movingInjEdges) and its true length, so the sum stays (length) * n.
using InjDisp = std::array<double, 4>;
inline std::vector<InjCell> buildInjectionMoving(
    const Grid& g, const std::vector<InjEdge>& edges,
    const std::vector<InjDisp>& disp, const MovingGeometry& M,
    const Lattice& base) {
    if (edges.empty()) return {};
    std::vector<double> ax(M.g0.cell.size(), 0.0), ay(M.g0.cell.size(), 0.0);
    std::vector<std::size_t> hit;
    std::vector<std::array<Real, 2>> rot;
    const std::size_t tx = std::size_t(M.g0.totx);
    const auto live = [&](std::size_t id) {
        return M.g0.cell[id].vol > kTiny || M.g1.cell[id].vol > kTiny;
    };
    for (std::size_t e = 0; e < edges.size(); ++e) {
        const double dx = disp[e][0], dy = disp[e][1];
        const bool turns = disp[e][2] != dx || disp[e][3] != dy;
        const int ns = (dx == 0 && dy == 0 && !turns) ? 1 : 16;
        std::vector<InjEdge> one{edges[e]};
        const double len = std::hypot(edges[e].x1 - edges[e].x0,
                                      edges[e].y1 - edges[e].y0);
        for (int k = 0; k < ns; ++k) {
            const double s = (k + 0.5) / ns;
            double weight = 1.0 / ns;
            if (turns) { // both ends on their chords, true length
                InjEdge& m = one[0];
                m.x0 = edges[e].x0 + s * dx;
                m.y0 = edges[e].y0 + s * dy;
                m.x1 = edges[e].x1 + s * disp[e][2];
                m.y1 = edges[e].y1 + s * disp[e][3];
                const double l = std::hypot(m.x1 - m.x0, m.y1 - m.y0);
                if (l > 0) weight *= len / l;
            }
            injdetail::accumulate(
                g, one, base, turns ? 0.0 : s * dx, turns ? 0.0 : s * dy,
                weight, M.g0.totx,
                [&](std::size_t id, const InjEdge&) {
                    // alive, and its averaged wall (closure of the averaged
                    // apertures, as moving::rate) faces the way of the piece:
                    // a piece ON a cell face touches two cells, and the one
                    // inside the body may be alive too (a side wall sweeps
                    // it) — but its wall is not this piece
                    if (!live(id)) return false;
                    const auto apx = [&](std::size_t a) {
                        return live(a) && live(a + 1)
                                   ? double(M.avg.cell[a].apXhi) : 0.0;
                    };
                    const auto apy = [&](std::size_t a) {
                        return live(a) && live(a + tx)
                                   ? double(M.avg.cell[a].apYhi) : 0.0;
                    };
                    const double sx = (apx(id) - apx(id - 1)) * double(g.dy);
                    const double sy = (apy(id) - apy(id - tx)) * double(g.dx);
                    return sx * edges[e].nx + sy * edges[e].ny >
                           1e-7 * double(g.dx);
                },
                ax, ay, hit, &rot);
        }
    }
    return injdetail::collect(M.g0.totx, ax, ay, hit, rot);
}

// Injecting pieces of moving bodies at the start of a step: each piece of
// `edges` (InjEdge::body / vert) placed on its body, with the displacement of
// its two ends over the step. A body that has turned from the outline
// `edges` were given on: the piece gets its normal and the rotation of the
// injected velocity (InjEdge::cr, sr), those of mid-step.
inline void movingInjEdges(const std::vector<InjEdge>& edges,
                           const std::vector<Body>& bodies,
                           std::vector<InjEdge>& out,
                           std::vector<InjDisp>& disp) {
    out.clear();
    disp.clear();
    for (const InjEdge& e : edges) {
        if (e.body < 0 || std::size_t(e.body) >= bodies.size())
            throw std::runtime_error(
                "injection with moving bodies: each piece needs its body");
        const Body& b = bodies[std::size_t(e.body)];
        const auto& a = b.poly[std::size_t(e.vert) % b.poly.size()];
        const auto& c = b.poly[std::size_t(e.vert + 1) % b.poly.size()];
        InjEdge m = e;
        m.x0 = a[0]; m.y0 = a[1]; m.x1 = c[0]; m.y1 = c[1];
        InjDisp d{b.dx, b.dy, b.dx, b.dy};
        if (b.end.size() == b.poly.size() && b.rot != 0) {
            const auto& a1 = b.end[std::size_t(e.vert) % b.poly.size()];
            const auto& c1 = b.end[std::size_t(e.vert + 1) % b.poly.size()];
            d = {a1[0] - a[0], a1[1] - a[1], c1[0] - c[0], c1[1] - c[1]};
        }
        // orientation at mid-step against the outline of `e`
        const double rx = e.x1 - e.x0, ry = e.y1 - e.y0;
        const double mx = c[0] - a[0] + 0.5 * (d[2] - d[0]);
        const double my = c[1] - a[1] + 0.5 * (d[3] - d[1]);
        const double cr = rx * mx + ry * my, sr = rx * my - ry * mx;
        const double n = std::hypot(cr, sr);
        if (n > 0 && (std::fabs(sr) > 1e-12 * n || cr < 0)) {
            m.cr = cr / n;
            m.sr = sr / n;
            m.nx = m.cr * e.nx - m.sr * e.ny;
            m.ny = m.sr * e.nx + m.cr * e.ny;
        }
        out.push_back(m);
        disp.push_back(d);
    }
}

// Bounding box of a polygon, padded by its snapping tolerance (polygonCut):
// a cell outside it is left full by that polygon.
struct PolyBox {
    double x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    bool apart(double cx0, double cx1, double cy0, double cy1) const {
        return x1 < cx0 || x0 > cx1 || y1 < cy0 || y0 > cy1;
    }
    void add(const Polygon& P) {
        for (const auto& v : P) {
            x0 = std::min(x0, v[0]); x1 = std::max(x1, v[0]);
            y0 = std::min(y0, v[1]); y1 = std::max(y1, v[1]);
        }
    }
    void pad() {
        const double e = 1e-9 * std::max(x1 - x0, y1 - y0);
        x0 -= e; x1 += e; y0 -= e; y1 += e;
    }
    static PolyBox empty() { return PolyBox{1e300, -1e300, 1e300, -1e300}; }
    static PolyBox of(const Polygon& P) {
        PolyBox b = empty();
        b.add(P);
        b.pad();
        return b;
    }
};

// Union of the polygons `at(k)`, k < n, skipping those whose box does not
// reach the cell (they leave it full).
template <class PolyAt>
inline CellMoments polygonsMomentsBoxed(std::size_t n, PolyAt at,
                                        const std::vector<PolyBox>& box,
                                        double x0, double x1, double y0,
                                        double y1) {
    return polygonsMoments(
        n, at, [&](std::size_t k) { return box[k].apart(x0, x1, y0, y1); },
        x0, x1, y0, y1);
}

// build() with the rows in parallel: fn(id, x0, x1, y0, y1) -> CellMoments,
// id = storage index of the cell, must be safe to call concurrently.
template <class F>
inline Geometry buildRows(const Grid& g, F fn, const Lattice& base) {
    Geometry G;
    G.totx = g.totx();
    G.toty = g.toty();
    G.dx = g.dx;
    G.dy = g.dy;
    G.cell.resize(std::size_t(G.totx) * G.toty);
    const double rx = std::round(base.dx / double(g.dx));
    const double ry = std::round(base.dy / double(g.dy));
    const double dxl = base.dx / rx, dyl = base.dy / ry;
    const double I0 = std::round((double(g.x0) - base.x0) / dxl);
    const double J0 = std::round((double(g.y0) - base.y0) / dyl);
    std::vector<double> xf(std::size_t(G.totx) + 1), yf(std::size_t(G.toty) + 1);
    for (int i = 0; i <= G.totx; ++i)
        xf[std::size_t(i)] = base.x0 + (I0 + double(i - NG)) * dxl;
    for (int j = 0; j <= G.toty; ++j)
        yf[std::size_t(j)] = base.y0 + (J0 + double(j - NG)) * dyl;
    std::vector<std::array<std::size_t, 3>> count(std::size_t(G.toty),
                                                  {0, 0, 0});
    parallelFor(std::size_t(G.toty), [&](std::size_t j) {
        for (int i = 0; i < G.totx; ++i) {
            const std::size_t id = j * std::size_t(G.totx) + std::size_t(i);
            CellMoments m = fn(id, xf[std::size_t(i)], xf[std::size_t(i) + 1],
                               yf[j], yf[j + 1]);
            closeEB(m, g.dx, g.dy);
            ++count[j][isFull(m) ? 0 : isCovered(m) ? 1 : 2];
            G.cell[id] = m;
        }
    });
    for (const auto& c : count) {
        G.nFull += c[0];
        G.nCovered += c[1];
        G.nCut += c[2];
    }
    return G;
}

// buildRows restricted to the cells that the box `w` reaches (one cell of
// margin): the others are copied from `from`, a geometry of the same grid.
// For a step where the boundaries only move inside `w`. Small windows run
// serially (a parallel dispatch costs more than a patch's worth of cells).
// (`G` holds the geometry to start from; `win`: the cells written, i0, i1,
// j0, j1 — i0 > i1 when none.)
template <class F>
inline void buildRowsWindowInto(Geometry& G, const Grid& g, F fn,
                                const Lattice& base, const PolyBox& w,
                                int* win = nullptr) {
    if (win) { win[0] = 0; win[1] = -1; win[2] = 0; win[3] = -1; }
    const double rx = std::round(base.dx / double(g.dx));
    const double ry = std::round(base.dy / double(g.dy));
    const double dxl = base.dx / rx, dyl = base.dy / ry;
    const double I0 = std::round((double(g.x0) - base.x0) / dxl);
    const double J0 = std::round((double(g.y0) - base.y0) / dyl);
    const auto xf = [&](int i) { return base.x0 + (I0 + double(i - NG)) * dxl; };
    const auto yf = [&](int j) { return base.y0 + (J0 + double(j - NG)) * dyl; };
    if (!(w.x0 <= w.x1 && w.y0 <= w.y1)) return; // nothing moves
    const int i0 = std::max(0, int(std::floor((w.x0 - xf(0)) / dxl)) - 1);
    const int i1 = std::min(G.totx - 1, int(std::floor((w.x1 - xf(0)) / dxl)) + 1);
    const int j0 = std::max(0, int(std::floor((w.y0 - yf(0)) / dyl)) - 1);
    const int j1 = std::min(G.toty - 1, int(std::floor((w.y1 - yf(0)) / dyl)) + 1);
    if (i0 > i1 || j0 > j1) return;
    if (win) { win[0] = i0; win[1] = i1; win[2] = j0; win[3] = j1; }
    const auto kind = [](const CellMoments& m) {
        return isFull(m) ? 0 : isCovered(m) ? 1 : 2;
    };
    std::vector<std::array<long, 3>> count(std::size_t(j1 - j0 + 1), {0, 0, 0});
    const auto row = [&](std::size_t r) {
        const int j = j0 + int(r);
        for (int i = i0; i <= i1; ++i) {
            const std::size_t id = std::size_t(j) * std::size_t(G.totx) + std::size_t(i);
            CellMoments m = fn(id, xf(i), xf(i + 1), yf(j), yf(j + 1));
            closeEB(m, g.dx, g.dy);
            --count[r][kind(G.cell[id])];
            ++count[r][kind(m)];
            G.cell[id] = m;
        }
    };
    const std::size_t rows = std::size_t(j1 - j0 + 1);
    if (rows * std::size_t(i1 - i0 + 1) >= 4096)
        parallelFor(rows, [&](std::size_t r) { row(r); });
    else for (std::size_t r = 0; r < rows; ++r) row(r);
    for (const auto& c : count) {
        G.nFull += c[0];
        G.nCovered += c[1];
        G.nCut += c[2];
    }
}
template <class F>
inline Geometry buildRowsWindow(const Grid& g, F fn, const Lattice& base,
                                const Geometry& from, const PolyBox& w) {
    Geometry G = from;
    buildRowsWindowInto(G, g, fn, base, w);
    return G;
}

// Static moments of a union of polygons (the same expression buildMoving uses
// for g0 / g1, so both agree bit for bit for the same vertices).
// Thermal option of the wall seen by each cell of `g`, from that of each
// body (`walls`, in the order of the bodies): set(id, option) is called for
// the cells a body with an option cuts or covers — cutsBody(k, x0, x1, y0,
// y1), asked only inside reach[k]. Should two such bodies cut the same
// cell, the last one gives its option. Returns false, and does nothing,
// when no body has an option.
template <class Cuts, class Set>
inline bool wallsOfCells(const Grid& g, const Lattice& base,
                         const std::vector<WallHeat>* walls,
                         const std::vector<PolyBox>& reach, Cuts cutsBody,
                         Set set) {
    bool heated = false;
    if (walls != nullptr)
        for (const WallHeat& h : *walls) heated = heated || h.kind != 0;
    if (!heated) return false;
    buildRows(g, [&](std::size_t id, double x0, double x1, double y0,
                     double y1) {
        for (std::size_t k = 0; k < reach.size() && k < walls->size(); ++k)
            if ((*walls)[k].kind != 0 && !reach[k].apart(x0, x1, y0, y1) &&
                cutsBody(k, x0, x1, y0, y1))
                set(id, (*walls)[k]);
        return CellMoments{};
    }, base);
    return true;
}
inline bool cutsCell(const Polygon& poly, double x0, double x1, double y0,
                     double y1) {
    const CellMoments c = polygonMoments(poly, x0, x1, y0, y1);
    return c.vol < Real(1) || c.apXlo < Real(1) || c.apXhi < Real(1) ||
           c.apYlo < Real(1) || c.apYhi < Real(1);
}

// `walls` (optional): the thermal option of the wall of each polygon; the
// cells it cuts carry it in their moments (eb.wall).
inline Geometry buildPolygons(const Grid& g, const std::vector<Polygon>& polys,
                              const Lattice& base,
                              const std::vector<WallHeat>* walls = nullptr) {
    std::vector<PolyBox> box(polys.size());
    for (std::size_t k = 0; k < polys.size(); ++k) box[k] = PolyBox::of(polys[k]);
    const auto at = [&](std::size_t k) -> const Polygon& { return polys[k]; };
    Geometry G = buildRows(g, [&](std::size_t, double x0, double x1, double y0,
                                  double y1) {
        return polygonsMomentsBoxed(polys.size(), at, box, x0, x1, y0, y1);
    }, base);
    wallsOfCells(g, base, walls, box,
                 [&](std::size_t k, double x0, double x1, double y0,
                     double y1) { return cutsCell(polys[k], x0, x1, y0, y1); },
                 [&](std::size_t id, const WallHeat& h) {
                     G.cell[id].eb.wall = h;
                 });
    return G;
}

// `g0known`: the moments of this grid at t^n when the caller already holds
// them (the g1 of its previous step, or buildPolygons on the same vertices):
// they are copied instead of being rebuilt.
// `walls` (optional): the thermal option of the wall of each body, in the
// order of `bodies`. A cell takes that of the body that cuts it at the
// start, the middle or the end of the step (the last one with an option,
// should two bodies cut the same cell).
// `reuse` (optional, with `g0known`): the MovingGeometry of the previous step
// of this grid, brought back to rest by commitMoving — its g0 IS `g0known`.
// It is taken over and only the cells the bodies reach are written, instead
// of copying the whole grid three times (g0, g1, avg). Same result.
inline MovingGeometry buildMoving(const Grid& g, const std::vector<Body>& bodies,
                                  double dt, const Lattice& base,
                                  const Geometry* g0known = nullptr,
                                  const std::vector<WallHeat>* walls = nullptr,
                                  MovingGeometry* reuse = nullptr) {
    MovingGeometry M;
    const std::size_t nb = bodies.size();
    std::vector<Polygon> half(nb), end(nb);
    // box0 / box1: each body at t^n / t^{n+1}. swept: for the bodies that
    // actually move, the box of every edge over the step (both end positions:
    // the edge stays in their convex hull). A cell none of them reaches sees
    // no boundary during the step, so it keeps its t^n moments throughout.
    std::vector<PolyBox> box0(nb), box1(nb), swept;
    std::vector<char> moves(nb, 0);
    // rotating bodies (Body::rot): their maps over the sub-intervals, the
    // maps from the middle of the step to its ends (wall velocity), and the
    // largest speed of their vertices
    std::vector<RigidStep> rstep(nb);
    std::vector<Rigid> midToStart(nb), midToEnd(nb);
    double wRot = 0;
    for (std::size_t k = 0; k < nb; ++k) {
        const Body& b = bodies[k];
        const bool turns = b.rot != 0;
        if (turns && (b.end.size() != b.poly.size() ||
                      b.sub.size() != std::size_t(2 * kRotSub - 1)))
            throw std::runtime_error(
                "rotating body: its poses over the step are missing "
                "(cutcell::stepBodies)");
        half[k] = turns ? b.sub[std::size_t(kRotSub - 1)]
                        : translated(b.poly, 0.5 * b.dx, 0.5 * b.dy);
        end[k] = b.end.empty() ? translated(b.poly, b.dx, b.dy) : b.end;
        box0[k] = PolyBox::of(b.poly);
        box1[k] = PolyBox::of(end[k]);
        moves[k] = b.dx != 0 || b.dy != 0 || end[k] != b.poly;
        double pad = 0;
        if (turns) {
            rstep[k] = rigidStep(b);
            midToStart[k] = rigidMap(half[k], b.poly);
            midToEnd[k] = rigidMap(half[k], end[k]);
            double dmax = 0;
            for (std::size_t i = 0; i < b.poly.size(); ++i)
                dmax = std::max(dmax, std::hypot(end[k][i][0] - b.poly[i][0],
                                                 end[k][i][1] - b.poly[i][1]));
            wRot = std::max(wRot, dmax / dt);
            // a vertex leaves the chord of its path by less than that; the
            // boxes of the body must hold every pose
            pad = dmax * std::fabs(b.rot);
            for (const Polygon& q : b.sub) {
                box0[k].add(q);
                box1[k].add(q);
            }
            for (PolyBox* bx : {&box0[k], &box1[k]}) {
                bx->x0 -= pad; bx->x1 += pad; bx->y0 -= pad; bx->y1 += pad;
            }
        }
        if (moves[k]) {
            PolyBox all = PolyBox::empty();
            all.add(b.poly);
            all.add(end[k]);
            const double e =
                1e-9 * std::max(all.x1 - all.x0, all.y1 - all.y0) + pad;
            const std::size_t nv = b.poly.size();
            for (std::size_t i = 0; i < nv; ++i) {
                const std::size_t j = (i + 1) % nv;
                PolyBox s = PolyBox::empty();
                const auto grow = [&](const std::array<double, 2>& v) {
                    s.x0 = std::min(s.x0, v[0]); s.x1 = std::max(s.x1, v[0]);
                    s.y0 = std::min(s.y0, v[1]); s.y1 = std::max(s.y1, v[1]);
                };
                for (const auto& v :
                     {b.poly[i], b.poly[j], end[k][i], end[k][j]})
                    grow(v);
                for (const Polygon& q : b.sub) { grow(q[i]); grow(q[j]); }
                s.x0 -= e; s.x1 += e; s.y0 -= e; s.y1 += e;
                swept.push_back(s);
            }
        }
    }
    const auto still = [&](double x0, double x1, double y0, double y1) {
        for (const PolyBox& s : swept)
            if (!s.apart(x0, x1, y0, y1)) return false;
        return true;
    };
    const bool known = g0known && g0known->totx == g.totx() &&
                       g0known->toty == g.toty() &&
                       g0known->cell.size() == g.q.size();
    PolyBox win = PolyBox::empty(); // box of everything that moves
    for (const PolyBox& s : swept) {
        win.x0 = std::min(win.x0, s.x0); win.x1 = std::max(win.x1, s.x1);
        win.y0 = std::min(win.y0, s.y0); win.y1 = std::max(win.y1, s.y1);
    }
    // rows of g1 / avg: the whole grid, or only the window when g0 is the
    // known geometry of this grid (cells outside keep its moments)
    const auto sized = [&](const Geometry& G) {
        return G.totx == g.totx() && G.toty == g.toty() &&
               G.cell.size() == g.q.size();
    };
    const bool inPlace = known && reuse && reuse->rest && sized(reuse->g0) &&
                         sized(reuse->g1) && sized(reuse->avg) &&
                         reuse->wx.size() == g.q.size() &&
                         reuse->wy.size() == g.q.size();
    if (inPlace) M = std::move(*reuse);
    M.rest = false;
    M.inPlace = inPlace;
    int wnd[4] = {0, -1, 0, -1};
    const auto rowsInto = [&](Geometry& dst, auto fn) {
        if (inPlace) buildRowsWindowInto(dst, g, fn, base, win, wnd);
        else if (known) dst = buildRowsWindow(g, fn, base, M.g0, win);
        else dst = buildRows(g, fn, base);
    };
    if (inPlace) {
        // g0 is the geometry of the grid already
    } else if (known)
        M.g0 = *g0known;
    else
        M.g0 = buildRows(g, [&](std::size_t, double x0, double x1, double y0,
                                double y1) {
            return polygonsMomentsBoxed(
                nb,
                [&](std::size_t k) -> const Polygon& { return bodies[k].poly; },
                box0, x0, x1, y0, y1);
        }, base);
    rowsInto(M.g1, [&](std::size_t id, double x0, double x1, double y0,
                       double y1) {
        if (still(x0, x1, y0, y1)) return M.g0.cell[id];
        return polygonsMomentsBoxed(
            nb, [&](std::size_t k) -> const Polygon& { return end[k]; }, box1,
            x0, x1, y0, y1);
    });
    if (!inPlace) { // (at rest they are zero already)
        M.wx.assign(g.q.size(), Real(0));
        M.wy.assign(g.q.size(), Real(0));
    }
    rowsInto(M.avg, [&](std::size_t id, double x0, double x1, double y0,
                        double y1) {
        // nothing moves here: the averaged apertures are the static ones
        if (still(x0, x1, y0, y1)) return M.g0.cell[id];
        CellMoments m;                       // closed fractions add up
        double cl[4] = {0, 0, 0, 0}, wsum = 0, wxs = 0, wys = 0;
        bool turning = false;
        for (std::size_t k = 0; k < nb; ++k) {
            const Body& b = bodies[k];
            if (box0[k].apart(x0, x1, y0, y1) && box1[k].apart(x0, x1, y0, y1))
                continue;
            if (b.rot != 0) {
                const RigidStep& R = rstep[k];
                const double a[4] = {edgeFluidRigidAvg(b, R, 0, x0, y0, y1),
                                     edgeFluidRigidAvg(b, R, 0, x1, y0, y1),
                                     edgeFluidRigidAvg(b, R, 1, y0, x0, x1),
                                     edgeFluidRigidAvg(b, R, 1, y1, x0, x1)};
                for (int f = 0; f < 4; ++f) cl[f] += 1.0 - a[f];
                const double w = std::hypot((a[1] - a[0]) * (y1 - y0),
                                            (a[3] - a[2]) * (x1 - x0));
                // mean velocity over the step of the point of the body that
                // is at the cell centre at mid-step
                const double xm = 0.5 * (x0 + x1), ym = 0.5 * (y0 + y1);
                const auto ps = midToStart[k](xm, ym);
                const auto pe = midToEnd[k](xm, ym);
                wsum += w;
                wxs += w * (pe[0] - ps[0]) / dt;
                wys += w * (pe[1] - ps[1]) / dt;
                turning = turning || w > 0;
                continue;
            }
            const double a[4] = {
                edgeFluidPolygonAvg(b, half[k], end[k], 0, x0, y0, y1),
                edgeFluidPolygonAvg(b, half[k], end[k], 0, x1, y0, y1),
                edgeFluidPolygonAvg(b, half[k], end[k], 1, y0, x0, x1),
                edgeFluidPolygonAvg(b, half[k], end[k], 1, y1, x0, x1)};
            for (int f = 0; f < 4; ++f) cl[f] += 1.0 - a[f];
            // this body's share of the cell's EB (closure of its apertures)
            const double w = std::hypot((a[1] - a[0]) * (y1 - y0),
                                        (a[3] - a[2]) * (x1 - x0));
            wsum += w;
            wxs += w * b.dx / dt;
            wys += w * b.dy / dt;
        }
        m.apXlo = Real(std::clamp(1.0 - cl[0], 0.0, 1.0));
        m.apXhi = Real(std::clamp(1.0 - cl[1], 0.0, 1.0));
        m.apYlo = Real(std::clamp(1.0 - cl[2], 0.0, 1.0));
        m.apYhi = Real(std::clamp(1.0 - cl[3], 0.0, 1.0));
        if (wsum > 0) {
            double wx = wxs / wsum, wy = wys / wsum;
            if (turning) {
                // Geometric conservation law of the cell, which the averages
                // of a rotating body only meet approximately: the NORMAL
                // wall velocity is the one that sweeps the volume the cell
                // actually loses, (V^n - V^{n+1}) / dt = w . S (S: closure of
                // the averaged apertures). The work of the wall on a gas at
                // rest is then exactly p dV. The correction is bounded by the
                // speed of the body.
                const double sx =
                    (double(m.apXhi) - double(m.apXlo)) * (y1 - y0);
                const double sy =
                    (double(m.apYhi) - double(m.apYlo)) * (x1 - x0);
                const double s2 = sx * sx + sy * sy;
                const double h = std::min(x1 - x0, y1 - y0);
                if (s2 > 1e-6 * h * h) {
                    const double V = (x1 - x0) * (y1 - y0);
                    const double lost = (double(M.g0.cell[id].vol) -
                                         double(M.g1.cell[id].vol)) * V / dt;
                    double d = (lost - (wx * sx + wy * sy)) / s2;
                    const double lim = wRot / std::sqrt(s2);
                    d = std::clamp(d, -lim, lim);
                    wx += d * sx;
                    wy += d * sy;
                }
            }
            M.wx[id] = Real(wx);
            M.wy[id] = Real(wy);
        }
        return m;
    });
    // thermal options: per cell for the moving scheme (M.wall), and in the
    // moments of g0 / g1 for the grids that go through the scheme at rest
    std::vector<PolyBox> reach(nb, PolyBox::empty());
    for (std::size_t k = 0; k < nb; ++k) {
        reach[k].add(bodies[k].poly);
        reach[k].add(half[k]);
        reach[k].add(end[k]);
    }
    M.wall.assign(g.q.size(), WallHeat{});
    const bool heated = wallsOfCells(
        g, base, walls, reach,
        [&](std::size_t k, double x0, double x1, double y0, double y1) {
            return cutsCell(bodies[k].poly, x0, x1, y0, y1) ||
                   cutsCell(half[k], x0, x1, y0, y1) ||
                   cutsCell(end[k], x0, x1, y0, y1);
        },
        [&](std::size_t id, const WallHeat& h) {
            M.wall[id] = h;
            M.g0.cell[id].eb.wall = h;
            M.g1.cell[id].eb.wall = h;
        });
    if (!heated) M.wall.clear();
    M.wi0 = wnd[0]; M.wi1 = wnd[1]; M.wj0 = wnd[2]; M.wj1 = wnd[3];
    return M;
}

// End of a step of a grid that keeps its MovingGeometry (buildMoving
// `reuse`): `geo`, the geometry of the grid, becomes g1, and M goes back to
// rest on g1. After a build in place only the cells that build wrote are
// touched; otherwise (first step, or walls with a thermal option, whose
// marks are not confined to those cells) whole grids are copied.
inline void commitMoving(MovingGeometry& M, Geometry& geo) {
    const bool local = M.inPlace && M.wall.empty();
    if (local) {
        for (int j = M.wj0; j <= M.wj1; ++j)
            for (int i = M.wi0; i <= M.wi1; ++i) {
                const std::size_t id = std::size_t(j) * M.g1.totx + i;
                const CellMoments& m = M.g1.cell[id];
                geo.cell[id] = m;
                M.g0.cell[id] = m;
                M.avg.cell[id] = m;
                M.wx[id] = 0;
                M.wy[id] = 0;
            }
    } else {
        geo = M.g1;
        M.g0 = M.g1;
        M.avg = M.g1;
        M.wx.assign(M.g1.cell.size(), Real(0));
        M.wy.assign(M.g1.cell.size(), Real(0));
    }
    for (Geometry* G : {&geo, &M.g0, &M.avg}) {
        G->nFull = M.g1.nFull;
        G->nCovered = M.g1.nCovered;
        G->nCut = M.g1.nCut;
    }
    M.wall.clear();
    M.rest = true;
    M.inPlace = false;
    M.wi0 = M.wj0 = 0;
    M.wi1 = M.wj1 = -1;
}

inline MovingGeometry buildMoving(const Grid& g, const std::vector<Body>& bodies,
                                  double dt) {
    return buildMoving(g, bodies, dt,
                       Lattice{double(g.x0), double(g.y0), double(g.dx),
                               double(g.dy)});
}

} // namespace cutcell
} // namespace mm
