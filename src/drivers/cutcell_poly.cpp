// Moving cut cells, increment 1: polygon moments + union of bodies.
// A rigid moving body is a polygon whose vertices are translated/rotated each
// step, so everything downstream rests on these moments being exact at ANY
// sub-cell position. Gates:
//   1. exact area — the summed fluid volume equals the exact fluid area for an
//      oblique convex, a concave and a grid-aligned polygon, at every
//      resolution;
//   2. EB face — the closure perimeter is exact for the aligned box (walls on
//      cell faces) and converges for the oblique polygon; the summed EB
//      normal of a closed body vanishes;
//   3. consistency with the analytic half-plane moments, cell by cell;
//   4. union — three touching bodies (ramp + box + ramp) reproduce the single
//      trapezoid, and disjoint bodies add up;
//   5. sub-cell translation — a polygon swept across the grid in 200 arbitrary
//      shifts keeps its exact area, with all moments in [0,1];
//   6. solver sanity — a fluid at rest around an aligned box and an oblique
//      polygon stays at rest (the aligned wall receives its pressure flux);
//   7. fp32 robustness — on a grid whose spacing is not representable (1/80)
//      the box edges sit ~1e-8 off the cell faces: neighbouring cells still
//      agree on every face, and a Mach 0.25 flow past the box stays bounded;
//   8. AMR lattice — a refined patch with an fp32 origin sees the same faces
//      as its parent and as its sibling patches (bit-identical ghosts).

#include "core/Boundary.hpp"
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "physics/Euler.hpp"
#include "solver/CutCell2D.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace mm;
using cutcell::Polygon;

namespace {

double polyArea(const Polygon& p) {
    double a = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const auto P = p[i], Q = p[(i + 1) % p.size()];
        a += P[0] * Q[1] - Q[0] * P[1];
    }
    return 0.5 * std::fabs(a);
}
double polyPerim(const Polygon& p) {
    double s = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const auto P = p[i], Q = p[(i + 1) % p.size()];
        s += std::hypot(Q[0] - P[0], Q[1] - P[1]);
    }
    return s;
}
Polygon shifted(const Polygon& p, double sx, double sy) {
    Polygon q = p;
    for (auto& v : q) { v[0] += sx; v[1] += sy; }
    return q;
}

struct Stat {
    double solid = 0, perim = 0, nsx = 0, nsy = 0;
    bool bounded = true;
};

template <class F>
Stat scan(int N, F momentFn) {
    Grid g(N, N, 0, 0, 1, 1);
    const auto G = cutcell::build(g, momentFn);
    Stat s;
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            const auto& m = G.at(i, j);
            s.solid += (1.0 - double(m.vol)) * double(g.dx) * double(g.dy);
            s.perim += double(m.eb.area);
            s.nsx += double(m.eb.area) * double(m.eb.nx);
            s.nsy += double(m.eb.area) * double(m.eb.ny);
            for (Real v : {m.vol, m.apXlo, m.apXhi, m.apYlo, m.apYhi})
                if (!(v >= Real(0) && v <= Real(1))) s.bounded = false;
        }
    return s;
}

auto polyFn(const Polygon& p) {
    return [p](double x0, double x1, double y0, double y1) {
        return cutcell::polygonMoments(p, x0, x1, y0, y1);
    };
}

} // namespace

int main() {
    bool ok = true;

    // oblique convex quadrilateral, concave arrow, grid-aligned box
    const Polygon quad{{0.31, 0.22}, {0.77, 0.35}, {0.68, 0.74}, {0.24, 0.61}};
    const Polygon arrow{{0.2, 0.2}, {0.8, 0.5}, {0.2, 0.8}, {0.45, 0.5}};
    const Polygon box{{0.25, 0.375}, {0.75, 0.375}, {0.75, 0.625},
                      {0.25, 0.625}};

    // ---- gates 1 + 2: area, perimeter, closed-body normal ------------------
    std::printf("cut-cell polygon moments\n");
    std::printf("%-8s %6s %12s %12s %12s\n", "shape", "N", "area err",
                "perim err", "|sum A n|");
    struct Shape { const char* name; const Polygon* p; bool aligned; };
    const Shape shapes[] = {{"quad", &quad, false},
                            {"arrow", &arrow, false},
                            {"box", &box, true}};
    for (const Shape& sh : shapes) {
        double perrPrev = 1e30;
        for (int N : {32, 64, 128, 256}) {
            const Stat s = scan(N, polyFn(*sh.p));
            const double aerr = std::fabs(s.solid - polyArea(*sh.p));
            const double perr = std::fabs(s.perim - polyPerim(*sh.p));
            const double nsum = std::hypot(s.nsx, s.nsy);
            std::printf("%-8s %6d %12.3e %12.3e %12.3e\n", sh.name, N, aerr,
                        perr, nsum);
            ok = ok && aerr < 1e-5 && nsum < 1e-5 && s.bounded;
            if (sh.aligned) ok = ok && perr < 1e-5;   // walls on cell faces
            else ok = ok && perr < perrPrev;          // corners: O(dx)
            perrPrev = sh.aligned ? perrPrev : perr;
        }
        if (!sh.aligned) ok = ok && perrPrev < 2e-2;
    }

    // ---- gate 3: polygon vs analytic half-plane -----------------------------
    {
        // solid = {a x + b y < c} restricted to a large box around the domain
        const double a = 0.6, b = -0.8, c = -0.07;
        // two far points on the line, plus two far points on the solid side
        const double tx = -b, ty = a;                 // tangent
        const double px = a * c, py = b * c;          // point on the line
        const double L = 10;
        const Polygon hp{{px - L * tx, py - L * ty},
                         {px + L * tx, py + L * ty},
                         {px + L * tx - L * a, py + L * ty - L * b},
                         {px - L * tx - L * a, py - L * ty - L * b}};
        const int N = 96;
        Grid g(N, N, 0, 0, 1, 1);
        const auto G1 = cutcell::build(g, polyFn(hp));
        const auto G2 = cutcell::build(
            g, [&](double x0, double x1, double y0, double y1) {
                return cutcell::halfplaneMoments(a, b, c, x0, x1, y0, y1);
            });
        double emax = 0;
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                const auto& m1 = G1.at(i, j);
                const auto& m2 = G2.at(i, j);
                emax = std::max({emax, std::fabs(double(m1.vol - m2.vol)),
                                 std::fabs(double(m1.apXlo - m2.apXlo)),
                                 std::fabs(double(m1.apXhi - m2.apXhi)),
                                 std::fabs(double(m1.apYlo - m2.apYlo)),
                                 std::fabs(double(m1.apYhi - m2.apYhi)),
                                 std::fabs(double(m1.eb.area - m2.eb.area)),
                                 std::fabs(double(m1.eb.cx - m2.eb.cx)),
                                 std::fabs(double(m1.eb.cy - m2.eb.cy))});
            }
        std::printf("polygon vs half-plane moments : max diff %.3e\n", emax);
        ok = ok && emax < 1e-5;
    }

    // ---- gate 4: union of bodies -------------------------------------------
    {
        // a "train": ramp + box + ramp, touching, vs the single trapezoid
        const Polygon nose{{0.2, 0.3}, {0.3, 0.3}, {0.3, 0.42}};
        const Polygon body{{0.3, 0.3}, {0.7, 0.3}, {0.7, 0.42}, {0.3, 0.42}};
        const Polygon tail{{0.7, 0.3}, {0.8, 0.3}, {0.7, 0.42}};
        const Polygon trap{{0.2, 0.3}, {0.8, 0.3}, {0.7, 0.42}, {0.3, 0.42}};
        const int N = 100;                 // x = 0.3, 0.7 and y = 0.3 on faces
        Grid g(N, N, 0, 0, 1, 1);
        const double dx = g.dx, dy = g.dy;
        const auto uni = [&](double x0, double x1, double y0, double y1) {
            auto m = cutcell::polygonMoments(nose, x0, x1, y0, y1);
            m = cutcell::unionMoments(
                m, cutcell::polygonMoments(body, x0, x1, y0, y1), dx, dy);
            return cutcell::unionMoments(
                m, cutcell::polygonMoments(tail, x0, x1, y0, y1), dx, dy);
        };
        const auto G1 = cutcell::build(g, uni);
        const auto G2 = cutcell::build(g, polyFn(trap));
        double emax = 0;
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                const auto& m1 = G1.at(i, j);
                const auto& m2 = G2.at(i, j);
                emax = std::max({emax, std::fabs(double(m1.vol - m2.vol)),
                                 std::fabs(double(m1.eb.area - m2.eb.area)),
                                 std::fabs(double(m1.eb.area) *
                                           double(m1.eb.nx - m2.eb.nx)),
                                 std::fabs(double(m1.eb.area) *
                                           double(m1.eb.ny - m2.eb.ny))});
            }
        std::printf("union(ramp,box,ramp) vs trapezoid: max diff %.3e\n", emax);
        ok = ok && emax < 1e-5;

        // two disjoint bodies: areas add up
        const Polygon far{{0.1, 0.7}, {0.35, 0.72}, {0.22, 0.93}};
        const Stat s = scan(N, [&](double x0, double x1, double y0, double y1) {
            return cutcell::unionMoments(
                cutcell::polygonMoments(trap, x0, x1, y0, y1),
                cutcell::polygonMoments(far, x0, x1, y0, y1), dx, dy);
        });
        const double aerr =
            std::fabs(s.solid - polyArea(trap) - polyArea(far));
        std::printf("disjoint union area err          : %.3e\n", aerr);
        ok = ok && aerr < 1e-5 && s.bounded;
    }

    // ---- gate 5: sub-cell translation --------------------------------------
    {
        const int N = 64;
        const Polygon base{{0.10, 0.30}, {0.16, 0.42}, {0.34, 0.42},
                           {0.40, 0.30}};          // small trapezoid
        double worst = 0, pmin = 1e30, pmax = 0;
        bool bounded = true;
        for (int k = 0; k < 200; ++k) {
            // irrational-ish steps: every sub-cell offset gets visited,
            // including exact face alignments (k = 0)
            const Polygon p = shifted(base, 0.0023717 * k, 0.0011213 * k);
            const Stat s = scan(N, polyFn(p));
            worst = std::max(worst, std::fabs(s.solid - polyArea(base)));
            pmin = std::min(pmin, s.perim);
            pmax = std::max(pmax, s.perim);
            bounded = bounded && s.bounded;
        }
        std::printf("translation sweep (200 shifts)   : worst area err %.3e, "
                    "perimeter in [%.4f, %.4f] (exact %.4f)\n",
                    worst, pmin, pmax, polyPerim(base));
        ok = ok && worst < 1e-5 && bounded &&
             pmax < polyPerim(base) + 1e-5 &&       // closure never overshoots
             // a cell holding a vertex gets ONE effective EB face (the chord
             // of the corner): at most ~one cell width lost per vertex
             pmin > polyPerim(base) - double(base.size()) / N;
    }

    // ---- gate 6: fluid at rest stays at rest -------------------------------
    {
        const int N = 64;
        Grid g(N, N, 0, 0, 1, 1);
        const double dx = g.dx, dy = g.dy;
        const Polygon tri{{0.12, 0.70}, {0.40, 0.78}, {0.21, 0.93}};
        const auto geo =
            cutcell::build(g, [&](double x0, double x1, double y0, double y1) {
                return cutcell::unionMoments(
                    cutcell::polygonMoments(box, x0, x1, y0, y1),
                    cutcell::polygonMoments(tri, x0, x1, y0, y1), dx, dy);
            });
        for (auto& q : g.q) q = toCons({Real(1.4), 0, 0, Real(1)});
        const auto fill = [](Grid& gg) {
            fillReflectiveLeft(gg); fillReflectiveRight(gg);
            fillReflectiveBottom(gg); fillReflectiveTop(gg);
        };
        const Real dt = Real(0.4) * g.dx / Real(1.0);
        for (int n = 0; n < 100; ++n) stepCutCell(g, geo, dt, fill);
        double vmax = 0, dp = 0;
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                if (geo.at(i, j).vol <= Real(1e-9)) continue;
                const Prim w = toPrim(g.at(i, j));
                vmax = std::max(vmax, std::hypot(double(w.u), double(w.v)));
                dp = std::max(dp, std::fabs(double(w.p) - 1.0));
            }
        std::printf("fluid at rest, 100 steps         : max |u| %.3e, "
                    "max |p-1| %.3e\n", vmax, dp);
        ok = ok && vmax < 1e-5 && dp < 1e-5;
    }

    // ---- gate 7: aligned box on a NON-binary grid, with flow ---------------
    // dx = 1/80 is not representable in fp32: the box edges sit within ~1e-8
    // of cell faces without being exactly on them. Neighbouring cells must
    // still agree on which faces are closed (no face seen open by one cell
    // and closed by the other, no fluid layer below the solver's threshold),
    // and a Mach 0.25 flow past the box must stay bounded.
    {
        const int N = 80;
        Grid g(N, N, 0, 0, 1, 1);
        const Polygon b80{{0.3, 0.4}, {0.7, 0.4}, {0.7, 0.6}, {0.3, 0.6}};
        const auto geo = cutcell::build(g, polyFn(b80));
        int bad = 0;                    // inconsistent / degenerate cells
        double perim = 0;
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                const auto& m = geo.at(i, j);
                perim += double(m.eb.area);
                const bool fluid = m.vol > Real(1e-9);
                if (m.vol > Real(0) && m.vol <= Real(1e-9)) ++bad;  // sliver
                // a face open on the fluid side must lead to a fluid cell
                if (fluid && m.apXhi > Real(1e-9) &&
                    geo.at(i + 1, j).vol <= Real(1e-9)) ++bad;
                if (fluid && m.apYhi > Real(1e-9) &&
                    geo.at(i, j + 1).vol <= Real(1e-9)) ++bad;
                if (fluid && m.apXlo > Real(1e-9) &&
                    geo.at(i - 1, j).vol <= Real(1e-9)) ++bad;
                if (fluid && m.apYlo > Real(1e-9) &&
                    geo.at(i, j - 1).vol <= Real(1e-9)) ++bad;
                // both cells of a face must report the same aperture
                if (m.apXhi != geo.at(i + 1, j).apXlo && fluid &&
                    geo.at(i + 1, j).vol > Real(1e-9)) ++bad;
                if (m.apYhi != geo.at(i, j + 1).apYlo && fluid &&
                    geo.at(i, j + 1).vol > Real(1e-9)) ++bad;
            }
        for (auto& q : g.q) q = toCons({Real(1.4), Real(0.25), 0, Real(1)});
        const auto fill = [](Grid& gg) {
            fillTransmissiveLeft(gg); fillTransmissiveRight(gg);
            fillReflectiveBottom(gg); fillReflectiveTop(gg);
        };
        const Real dt = Real(0.3) * g.dx / Real(1.3);
        for (int n = 0; n < 200; ++n) stepCutCell(g, geo, dt, fill);
        double rmin = 1e30, rmax = 0;
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                if (geo.at(i, j).vol <= Real(1e-9)) continue;
                rmin = std::min(rmin, double(g.at(i, j).rho));
                rmax = std::max(rmax, double(g.at(i, j).rho));
            }
        std::printf("aligned box, N=80 (fp32 jitter)  : %d inconsistent "
                    "cells, perimeter err %.3e, rho in [%.4f, %.4f]\n",
                    bad, std::fabs(perim - 1.2), rmin, rmax);
        // stagnation of a Mach 0.25 flow: rho within ~+-25% of 1.4
        // (perimeter: at most ~one cell width lost per vertex, as in gate 5)
        ok = ok && bad == 0 &&
             std::fabs(perim - 1.2) < double(b80.size()) / N && rmin > 1.0 &&
             rmax < 1.8;
    }

    // ---- gate 8: AMR lattice — a fine patch agrees with its parent ---------
    // A 2x-refined patch whose origin is an fp32 number (as in the AMR
    // classes) must see the same faces as the base grid: each coarse volume
    // fraction is the mean of its 4 children, each coarse aperture the mean
    // of its 2 fine faces, and cells shared by two sibling patches get
    // bit-identical moments.
    {
        const int N = 80, B = 8;
        Grid base(N, N, 0, 0, 1, 1);
        const cutcell::Lattice lat{0.0, 0.0, double(base.dx), double(base.dy)};
        const Polygon body{{0.3, 0.4}, {0.5, 0.4}, {0.7, 0.5}, {0.5, 0.6},
                           {0.3, 0.6}};          // aligned box + oblique nose
        const auto fn = polyFn(body);
        const auto Gc = cutcell::build(base, fn, lat);
        double emax = 0;
        long mism = 0;
        for (int cj0 = 24; cj0 < 56; cj0 += B)
            for (int ci0 = 16; ci0 < 64; ci0 += B) {
                const auto patch = [&](int ci) {
                    return Grid(2 * B, 2 * B, base.x0 + Real(ci) * base.dx,
                                base.y0 + Real(cj0) * base.dy,
                                Real(B) * base.dx, Real(B) * base.dy);
                };
                const Grid pg = patch(ci0), pn = patch(ci0 + B);
                const auto Gf = cutcell::build(pg, fn, lat);
                const auto Gn = cutcell::build(pn, fn, lat);
                for (int j = 0; j < B; ++j)
                    for (int i = 0; i < B; ++i) {
                        const auto& c = Gc.at(NG + ci0 + i, NG + cj0 + j);
                        const auto f = [&](int a, int b) -> const CellMoments& {
                            return Gf.at(NG + 2 * i + a, NG + 2 * j + b);
                        };
                        const double v = 0.25 * (double(f(0, 0).vol) +
                                                 double(f(1, 0).vol) +
                                                 double(f(0, 1).vol) +
                                                 double(f(1, 1).vol));
                        const double axl = 0.5 * (double(f(0, 0).apXlo) +
                                                  double(f(0, 1).apXlo));
                        const double ayl = 0.5 * (double(f(0, 0).apYlo) +
                                                  double(f(1, 0).apYlo));
                        emax = std::max({emax, std::fabs(v - double(c.vol)),
                                         std::fabs(axl - double(c.apXlo)),
                                         std::fabs(ayl - double(c.apYlo))});
                    }
                // right ghost columns of this patch = left interior columns
                // of its sibling
                for (int j = 0; j < 2 * B; ++j)
                    for (int gcol = 0; gcol < NG; ++gcol) {
                        const auto& a = Gf.at(NG + 2 * B + gcol, NG + j);
                        const auto& b = Gn.at(NG + gcol, NG + j);
                        if (a.vol != b.vol || a.apXlo != b.apXlo ||
                            a.apXhi != b.apXhi || a.apYlo != b.apYlo ||
                            a.apYhi != b.apYhi) ++mism;
                    }
            }
        std::printf("AMR lattice: fine vs coarse moments max diff %.3e, "
                    "sibling ghost mismatches %ld\n", emax, mism);
        ok = ok && emax < 1e-5 && mism == 0;
    }

    // ---- moving geometry: windowed build == full build ---------------------
    // buildMoving recomputes only the cells the bodies sweep when it is given
    // the geometry at t^n, and copies the others. Bit for bit the same as
    // the full build, step after step (the t^{n+1} geometry of one step is
    // the known one of the next), with a body at rest next to the moving one.
    // Same for the build that REUSES the MovingGeometry of the previous step
    // (`reuse` + commitMoving: only the cells the bodies reach are written,
    // nothing is copied), without and with a thermal option on the walls.
    {
        const Grid g(96, 48, 0, 0, 2, 1);
        const cutcell::Lattice lat{0, 0, double(g.dx), double(g.dy)};
        const auto at = [](double x) {
            return std::vector<Polygon>{
                {{0.21 + x, 0.33}, {0.61 + x, 0.33}, {0.71 + x, 0.52},
                 {0.21 + x, 0.52}},                              // moving
                {{1.5, -1}, {3, -1}, {3, 0.41}, {1.5, 0.41}}};   // at rest
        };
        const auto same = [](const CellMoments& a, const CellMoments& b) {
            return std::memcmp(&a, &b, sizeof(CellMoments)) == 0;
        };
        cutcell::Geometry known;
        // [0]: adiabatic walls, [1]: moving body held at a temperature
        const std::vector<WallHeat> heat{{1, Real(1.3)}, {0, Real(0)}};
        cutcell::Geometry kept[2];
        cutcell::MovingGeometry chain[2];
        long diffR[2] = {0, 0}, inPlace[2] = {0, 0};
        long diff = 0, steps = 0;
        double x = 0;
        for (; x < 0.9; ++steps) {
            const double dx = 0.0037 + 0.001 * (steps % 3);
            std::vector<cutcell::Body> bodies(2);
            const auto p0 = at(x), p1 = at(x + dx);
            for (int k = 0; k < 2; ++k) {
                bodies[k].poly = p0[k];
                bodies[k].end = p1[k];
                bodies[k].dx = p1[k][0][0] - p0[k][0][0];
                bodies[k].dy = 0;
            }
            const cutcell::MovingGeometry full =
                cutcell::buildMoving(g, bodies, 0.01, lat);
            if (!known.cell.empty()) {
                const cutcell::MovingGeometry win =
                    cutcell::buildMoving(g, bodies, 0.01, lat, &known);
                for (std::size_t c = 0; c < full.g1.cell.size(); ++c)
                    if (!same(full.g0.cell[c], win.g0.cell[c]) ||
                        !same(full.g1.cell[c], win.g1.cell[c]) ||
                        !same(full.avg.cell[c], win.avg.cell[c]) ||
                        full.wx[c] != win.wx[c] || full.wy[c] != win.wy[c])
                        ++diff;
                if (full.g1.nFull != win.g1.nFull ||
                    full.g1.nCut != win.g1.nCut ||
                    full.g1.nCovered != win.g1.nCovered)
                    ++diff;
            }
            for (int h = 0; h < 2; ++h) {
                const std::vector<WallHeat>* w = h ? &heat : nullptr;
                const cutcell::MovingGeometry ref =
                    h ? cutcell::buildMoving(g, bodies, 0.01, lat,
                                             steps ? &kept[h] : nullptr, w)
                      : full;
                cutcell::MovingGeometry r = cutcell::buildMoving(
                    g, bodies, 0.01, lat, steps ? &kept[h] : nullptr, w,
                    &chain[h]);
                if (r.inPlace) ++inPlace[h];
                if (steps == 0) kept[h] = r.g0;
                for (std::size_t c = 0; c < ref.g1.cell.size(); ++c)
                    if (!same(ref.g0.cell[c], r.g0.cell[c]) ||
                        !same(ref.g1.cell[c], r.g1.cell[c]) ||
                        ref.avg.cell[c].apXhi != r.avg.cell[c].apXhi ||
                        ref.avg.cell[c].apYhi != r.avg.cell[c].apYhi ||
                        ref.wx[c] != r.wx[c] || ref.wy[c] != r.wy[c])
                        ++diffR[h];
                if (ref.wall.size() != r.wall.size() ||
                    (!ref.wall.empty() &&
                     std::memcmp(ref.wall.data(), r.wall.data(),
                                 ref.wall.size() * sizeof(WallHeat)) != 0))
                    ++diffR[h];
                if (ref.g1.nFull != r.g1.nFull || ref.g1.nCut != r.g1.nCut ||
                    ref.g1.nCovered != r.g1.nCovered)
                    ++diffR[h];
                cutcell::commitMoving(r, kept[h]);
                for (std::size_t c = 0; c < ref.g1.cell.size(); ++c)
                    if (!same(ref.g1.cell[c], kept[h].cell[c])) ++diffR[h];
                if (kept[h].nCut != ref.g1.nCut) ++diffR[h];
                chain[h] = std::move(r);
            }
            known = full.g1;
            x += dx;
        }
        std::printf("moving geometry, reused from step to step vs rebuilt: "
                    "%ld differences (%ld steps in place), with a thermal "
                    "option %ld (%ld in place)\n",
                    diffR[0], inPlace[0], diffR[1], inPlace[1]);
        ok = ok && diffR[0] == 0 && diffR[1] == 0 && inPlace[0] == steps - 1 &&
             inPlace[1] == steps - 1;
        std::printf("moving geometry, windowed vs full build over %ld steps: "
                    "%ld differences\n", steps, diff);
        ok = ok && diff == 0 && steps > 100;
    }

    // ---- cells of rounding noise, fine grid far from the origin ----------
    // The ogive of rocket_exhaust.ini on the cells of 5 levels (1/1280), at
    // its place and carried 100 units away with its grid. A cell the body
    // covers must have no volume at all: with a volume of rounding noise
    // above the 1e-9 of roundMoments it is alive, with no open face, and
    // the solver divides by it. Counted: cells with a volume and four
    // closed faces; and the largest change of a volume when body and grid
    // move together (the same cells, the same cuts).
    {
        const cutcell::Polygon nose = {
            {2.1200, 2.2000}, {2.1167, 2.2833}, {2.1067, 2.3667},
            {2.0900, 2.4500}, {2.0667, 2.5333}, {2.0367, 2.6167},
            {2.0000, 2.7000}, {1.9633, 2.6167}, {1.9333, 2.5333},
            {1.9100, 2.4500}, {1.8933, 2.3667}, {1.8833, 2.2833},
            {1.8800, 2.2000}};
        const double h = 1.0 / 1280.0;
        const int I0 = 2368, I1 = 2752, J0 = 2816, J1 = 3488; // the ogive
        long noise[2] = {0, 0}, cut = 0;
        double shift = 0;
        std::vector<Real> vol0;
        for (int k = 0; k < 2; ++k) {
            const double off = k ? 100.0 : 0.0;
            const cutcell::Polygon P = cutcell::translated(nose, off, off);
            std::size_t n = 0;
            for (int j = J0; j < J1; ++j)
                for (int i = I0; i < I1; ++i, ++n) {
                    const CellMoments m = cutcell::polygonMoments(
                        P, off + i * h, off + (i + 1) * h, off + j * h,
                        off + (j + 1) * h);
                    if (m.vol > 0 && m.apXlo <= 0 && m.apXhi <= 0 &&
                        m.apYlo <= 0 && m.apYhi <= 0)
                        ++noise[k];
                    if (k == 0) {
                        vol0.push_back(m.vol);
                        if (m.vol > 0 && m.vol < 1) ++cut;
                    } else {
                        shift = std::max(
                            shift, std::fabs(double(m.vol) - double(vol0[n])));
                    }
                }
        }
        std::printf("ogive on cells of 1/1280 (%ld cut cells): cells with a "
                    "volume and no open face %ld, carried 100 away %ld | "
                    "largest change of a volume when carried: %.2e\n",
                    cut, noise[0], noise[1], shift);
        ok = ok && cut > 500 && noise[0] == 0 && noise[1] == 0 && shift < 1e-7;
    }

    // ---- one set of thresholds: the counters follow the solver ------------
    // A box whose left wall leaves a sliver of fluid of 2e-7 of a cell in
    // one column, and whose right wall takes 2e-7 of the next column. The
    // solver works on both (a volume above kTiny, below 1); the counters of
    // the geometry, with thresholds of their own (1e-6), called the first
    // covered and the second full. Counted: cells the counters class
    // otherwise than isCovered / isFull, and what the former rule gave.
    {
        const int N = 64;
        const double h = 1.0 / N, s = 2e-7 * h;
        Grid g(N, N, 0, 0, 1, 1);
        const cutcell::Polygon box = {{0.25 + s, 0.25}, {0.75 + s, 0.25},
                                      {0.75 + s, 0.75}, {0.25 + s, 0.75}};
        const auto G = cutcell::build(
            g, [&](double x0, double x1, double y0, double y1) {
                return cutcell::polygonMoments(box, x0, x1, y0, y1);
            });
        std::size_t full = 0, covered = 0, cut = 0, sliver = 0, nearFull = 0;
        for (const CellMoments& m : G.cell) {
            ++(cutcell::isFull(m) ? full : cutcell::isCovered(m) ? covered : cut);
            if (m.vol > cutcell::kTiny && m.vol < Real(1e-6)) ++sliver;
            if (m.vol < Real(1) && m.vol > Real(1) - Real(1e-6)) ++nearFull;
        }
        const long gap = std::labs(long(G.nFull) - long(full)) +
                         std::labs(long(G.nCovered) - long(covered)) +
                         std::labs(long(G.nCut) - long(cut));
        std::printf("box with walls 2e-7 of a cell off the grid: %zu slivers "
                    "and %zu nearly full cells the solver works on (classed "
                    "covered and full by thresholds of 1e-6); counters "
                    "against the solver's classes: gap %ld (cut %zu)\n",
                    sliver, nearFull, gap, G.nCut);
        ok = ok && sliver >= 32 && nearFull >= 32 && gap == 0;
    }

    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
