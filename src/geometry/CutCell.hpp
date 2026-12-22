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

#include "core/Grid.hpp"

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
};

struct CellMoments {
    Real vol = 1;                            // fluid volume fraction Lambda
    Real apXlo = 1, apXhi = 1;               // face apertures (fluid fraction)
    Real apYlo = 1, apYhi = 1;
    EBFace eb;                               // valid when 0 < vol < 1
};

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
    Polygon in = poly, out;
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
    double a = 0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        const auto P = in[i], Q = in[(i + 1) % in.size()];
        a += P[0] * Q[1] - Q[0] * P[1];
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
    std::vector<double> cross;
    std::vector<std::array<double, 2>> iv;      // solid intervals along the face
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

inline CellMoments polygonMoments(const Polygon& polyIn, double x0, double x1,
                                  double y0, double y1) {
    CellMoments m;
    if (polyIn.size() < 3) return m;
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
        return m;                                   // far away: full fluid
    // Snap the vertices lying within that tolerance of one of this cell's
    // face lines onto it: a polygon edge that close to a face IS on the face
    // (closed face, exact wall). Farther away it leaves a genuine thin fluid
    // layer, which the flux redistribution handles. Cells sharing a face get
    // the same face coordinate from build(), hence the same decision.
    Polygon poly = polyIn;
    for (auto& P : poly) {
        if (std::fabs(P[0] - x0) <= ex) P[0] = x0;
        else if (std::fabs(P[0] - x1) <= ex) P[0] = x1;
        if (std::fabs(P[1] - y0) <= ey) P[1] = y0;
        else if (std::fabs(P[1] - y1) <= ey) P[1] = y1;
    }
    const double cellA = (x1 - x0) * (y1 - y0);
    double vol = std::clamp(
        1.0 - polygonBoxArea(poly, x0, x1, y0, y1) / cellA, 0.0, 1.0);
    if (vol < 1e-9) vol = 0;       // clip roundoff / below the solver's `tiny`
    m.vol = Real(vol);
    m.apXlo = Real(edgeFluidPolygon(poly, 0, x0, y0, y1));
    m.apXhi = Real(edgeFluidPolygon(poly, 0, x1, y0, y1));
    m.apYlo = Real(edgeFluidPolygon(poly, 1, y0, x0, x1));
    m.apYhi = Real(edgeFluidPolygon(poly, 1, y1, x0, x1));
    if (m.vol <= Real(0)) {
        m.apXlo = m.apXhi = m.apYlo = m.apYhi = 0;   // fully covered
    } else if (m.vol >= Real(1) &&
               (m.apXlo < Real(1) || m.apXhi < Real(1) || m.apYlo < Real(1) ||
                m.apYhi < Real(1))) {
        m.vol = std::nextafter(Real(1), Real(0));    // grid-aligned wall
    }
    // EB centroid: length-weighted midpoint of the polygon boundary inside
    // the (closed) cell — Liang-Barsky clip of every polygon edge.
    double sx = 0, sy = 0, sl = 0;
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
        sx += len * (P[0] + tm * dx);
        sy += len * (P[1] + tm * dy);
        sl += len;
    }
    m.eb.cx = Real(sl > 0 ? sx / sl : 0.5 * (x0 + x1));
    m.eb.cy = Real(sl > 0 ? sy / sl : 0.5 * (y0 + y1));
    return m;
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
            if (m.vol > Real(1) - Real(1e-6))   // 1e-6 > fp32 epsilon
                ++G.nFull;
            else if (m.vol < Real(1e-6))
                ++G.nCovered;
            else
                ++G.nCut;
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

// ---- moving bodies (prescribed rigid translation) ------------------------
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
    Polygon in = poly, out;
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
    double a = 0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        const auto P = in[i], Q = in[(i + 1) % in.size()];
        a += P[0] * Q[1] - Q[0] * P[1];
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
};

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

// Geometry of one step for a set of bodies.
struct MovingGeometry {
    Geometry g0, g1;   // cut-cell moments at t^n and t^{n+1}
    Geometry avg;      // time-averaged apertures + closure EB (vol unused)
    std::vector<Real> wx, wy;   // wall velocity seen by each cell
};

// Static moments of a union of polygons (the same expression buildMoving uses
// for g0 / g1, so both agree bit for bit for the same vertices).
inline Geometry buildPolygons(const Grid& g, const std::vector<Polygon>& polys,
                              const Lattice& base) {
    const double dxg = double(g.dx), dyg = double(g.dy);
    return build(g, [&](double x0, double x1, double y0, double y1) {
        CellMoments m;
        for (const Polygon& P : polys)
            m = unionMoments(m, polygonMoments(P, x0, x1, y0, y1), dxg, dyg);
        return m;
    }, base);
}

inline MovingGeometry buildMoving(const Grid& g, const std::vector<Body>& bodies,
                                  double dt, const Lattice& base) {
    MovingGeometry M;
    const std::size_t nb = bodies.size();
    std::vector<Polygon> half(nb), end(nb);
    struct Box { double x0, x1, y0, y1; };
    std::vector<Box> box(nb);
    for (std::size_t k = 0; k < nb; ++k) {
        const Body& b = bodies[k];
        half[k] = translated(b.poly, 0.5 * b.dx, 0.5 * b.dy);
        end[k] = b.end.empty() ? translated(b.poly, b.dx, b.dy) : b.end;
        Box bb{1e300, -1e300, 1e300, -1e300};
        for (const Polygon* P : {&b.poly, static_cast<const Polygon*>(&end[k])})
            for (const auto& v : *P) {
                bb.x0 = std::min(bb.x0, v[0]); bb.x1 = std::max(bb.x1, v[0]);
                bb.y0 = std::min(bb.y0, v[1]); bb.y1 = std::max(bb.y1, v[1]);
            }
        box[k] = bb;
    }
    const double dxg = double(g.dx), dyg = double(g.dy);
    M.g0 = build(g, [&](double x0, double x1, double y0, double y1) {
        CellMoments m;
        for (const Body& b : bodies)
            m = unionMoments(m, polygonMoments(b.poly, x0, x1, y0, y1), dxg,
                             dyg);
        return m;
    }, base);
    M.g1 = build(g, [&](double x0, double x1, double y0, double y1) {
        CellMoments m;
        for (std::size_t k = 0; k < nb; ++k)
            m = unionMoments(m, polygonMoments(end[k], x0, x1, y0, y1), dxg,
                             dyg);
        return m;
    }, base);
    M.wx.assign(g.q.size(), Real(0));
    M.wy.assign(g.q.size(), Real(0));
    std::size_t cellIdx = 0;
    M.avg = build(g, [&](double x0, double x1, double y0, double y1) {
        CellMoments m;                       // closed fractions add up
        double cl[4] = {0, 0, 0, 0}, wsum = 0, wxs = 0, wys = 0;
        for (std::size_t k = 0; k < nb; ++k) {
            const Body& b = bodies[k];
            const Box& bb = box[k];
            if (bb.x1 < x0 || bb.x0 > x1 || bb.y1 < y0 || bb.y0 > y1) continue;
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
            M.wx[cellIdx] = Real(wxs / wsum);
            M.wy[cellIdx] = Real(wys / wsum);
        }
        ++cellIdx;                           // build() scans in storage order
        return m;
    }, base);
    return M;
}

inline MovingGeometry buildMoving(const Grid& g, const std::vector<Body>& bodies,
                                  double dt) {
    return buildMoving(g, bodies, dt,
                       Lattice{double(g.x0), double(g.y0), double(g.dx),
                               double(g.dy)});
}

} // namespace cutcell
} // namespace mm
