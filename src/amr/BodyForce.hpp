#pragma once
// Force of the fluid on the cut-cell bodies, and the mass they blow.
//
// Evaluated on the state and the geometry of an AMR hierarchy at one instant
// (leaf cells only), with the wall fluxes of the scheme:
//   - a wall of the body: the exact slip-wall pressure p* of the cell state,
//     in the frame of the wall (ebMovingWallFlux);
//   - an injecting piece: the HLLC flux between the cell and the injected
//     state, in the frame of the body (injectDcO2 / moving::injectWith).
// The force on the body is the momentum flux that leaves the fluid through
// its surface, in the frame of the body:
//   F = - closed integral of (rho u_rel (u_rel . n) + p n) dA ,
// n pointing out of the body. That is the thrust of a rocket: with the mass
// of the body decreasing by what it blows, fluid + body conserve the total
// momentum (gate body_dynamics).
// The torque about the centre of the body (BodyMotion) is the moment of the
// same fluxes, each taken at its wall: the EB centroid of a cut cell, the
// middle of the closed side of a full one (2nd order in the cell size). The
// frame is the one of the wall where it is (v + omega x r), so the mass
// blown at r leaves with the velocity omega x r on top of the one of the
// centre, and the angular momentum r x (omega x r) per unit mass: `jx, jy`
// and `jz` are those rates, and for a body of mass M, inertia I:
//   M v' = F - j ,   (I omega)' = tz - jz      (gate body_rotation).
// The wall state is the cell average (no reconstruction to the EB centroid):
// 1st order at the wall.
//
// Generic over AmrML / AmrGpuMLCut (the state is read through GridRef: on the
// hybrid class, in the shared buffers, outside a GPU batch).
#include "core/Parallel.hpp"
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "solver/CutCellSpecies.hpp"
#include "solver/CutCell2D.hpp"
#include "solver/CutCellMoving.hpp"

#include <array>
#include <cmath>
#include <vector>

namespace mm {

struct BodyLoad {
    double fx = 0, fy = 0; // force of the fluid on the body
    double mdot = 0;       // mass rate blown through its injecting pieces
    double tz = 0;         // torque about the centre of the body
    // what the blown mass takes away per unit time because the body turns:
    double jx = 0, jy = 0; // momentum, relative to the centre of the body
    double jz = 0;         // angular momentum about that centre
    // first moment of the blown mass rate about the centre: the rate at
    // which the centre of mass of what is left would shift (x M). The
    // dynamics keep that centre fixed in the body (BodyDynamics).
    double sx = 0, sy = 0;
};
// Rigid motion of a body: velocity of its centre (cx, cy), angular velocity.
struct BodyMotion {
    double vx = 0, vy = 0, omega = 0, cx = 0, cy = 0;
};

namespace bodydetail {

// squared distance from (x, y) to the outline of P
inline double dist2(const cutcell::Polygon& P, double x, double y) {
    double best = 1e300;
    for (std::size_t k = 0; k < P.size(); ++k) {
        const auto& a = P[k];
        const auto& b = P[(k + 1) % P.size()];
        const double ex = b[0] - a[0], ey = b[1] - a[1];
        const double l2 = ex * ex + ey * ey;
        double s = l2 > 0 ? ((x - a[0]) * ex + (y - a[1]) * ey) / l2 : 0;
        s = std::min(1.0, std::max(0.0, s));
        const double px = a[0] + s * ex - x, py = a[1] + s * ey - y;
        best = std::min(best, px * px + py * py);
    }
    return best;
}

// What one wall cell gives its body. Collected grid by grid (in parallel),
// then summed in the order of the sequential sweep: the loads keep their
// bits whatever the number of threads.
struct WallTerm {
    std::size_t k;      // the body
    double fx, fy, md;  // force, injected mass rate
    double rx, ry, om;  // arm of the wall, rotation rate of the body
};
inline void addTerm(std::vector<BodyLoad>& out, const WallTerm& w) {
    out[w.k].fx += w.fx;
    out[w.k].fy += w.fy;
    out[w.k].mdot += w.md;
    out[w.k].tz += w.rx * w.fy - w.ry * w.fx;
    out[w.k].jx -= w.md * w.om * w.ry;
    out[w.k].jy += w.md * w.om * w.rx;
    out[w.k].jz += w.md * w.om * (w.rx * w.rx + w.ry * w.ry);
    out[w.k].sx += w.md * w.rx;
    out[w.k].sy += w.md * w.ry;
}

// One grid: `covered(i, j)` (interior indices) masks the cells a finer level
// refines. Its wall terms, in the order of the sweep (rows, then columns).
template <class Covered>
inline void addGrid(std::vector<WallTerm>& out, const GridRef& g,
                    const cutcell::Geometry& geo, Covered&& covered,
                    const std::vector<cutcell::Polygon>& bodies,
                    const std::vector<BodyMotion>& vel,
                    const std::vector<cutcell::InjEdge>& edges,
                    const Prim& inj, const cutcell::Lattice& lat,
                    const Real* Gm = nullptr, Real Ginj = 0, int gs = 1) {
    // (two gases: `Gm[gs * cell]` = Gamma of each cell, `Ginj` = the one of
    // what blows)
    const Real tiny = cutcell::kTiny;
    // injecting vector of the cells the pieces go through (none: skipped)
    std::vector<cutcell::InjCell> cells;
    if (!edges.empty()) {
        const double m = double(g.dx);
        const double x0 = double(g.x0) - m, y0 = double(g.y0) - m;
        const double x1 = double(g.x0) + g.nx * double(g.dx) + m;
        const double y1 = double(g.y0) + g.ny * double(g.dy) + m;
        bool near = false;
        for (const cutcell::InjEdge& e : edges)
            near = near || (std::max(e.x0, e.x1) >= x0 &&
                            std::min(e.x0, e.x1) <= x1 &&
                            std::max(e.y0, e.y1) >= y0 &&
                            std::min(e.y0, e.y1) <= y1);
        if (near) {
            Grid tmp(g.nx, g.ny, g.x0, g.y0, g.nx * g.dx, g.ny * g.dy);
            cells = cutcell::buildInjection(tmp, edges, geo, lat);
        }
    }
    // per cell, only if something blows: injecting vector, rotation of the
    // injected velocity
    std::vector<std::array<Real, 4>> a;
    if (!cells.empty()) {
        a.assign(geo.cell.size(), {Real(0), Real(0), Real(1), Real(0)});
        for (const cutcell::InjCell& c : cells)
            a[std::size_t(c.j) * geo.totx + c.i] = {c.ax, c.ay, c.cr, c.sr};
    }
    // a large grid (the base): its rows in parallel, gathered in order
    const bool par = std::size_t(g.nx) * g.ny >= 4096;
    std::vector<std::vector<WallTerm>> rows(par ? std::size_t(g.ny) : 1);
    const auto row = [&](std::size_t r) {
        const int j = NG + int(r);
        std::vector<WallTerm>& dst = rows[par ? r : 0];
        for (int i = NG; i < NG + g.nx; ++i) {
            const CellMoments& m = geo.at(i, j);
            if (m.vol <= tiny) continue;
            // wall vector of the cell (solid -> fluid): closure of its
            // apertures — also there for a full cell against a body face
            // that lies on a grid line
            // (a face towards a cell without fluid is closed, as in the
            // scheme: a body face within 1e-9 of a grid line leaves a sliver
            // the solver ignores)
            const auto open = [&](int a, int b, Real ap) {
                return geo.at(a, b).vol > tiny ? ap : Real(0);
            };
            Real sx = (open(i + 1, j, m.apXhi) - open(i - 1, j, m.apXlo)) * g.dy;
            Real sy = (open(i, j + 1, m.apYhi) - open(i, j - 1, m.apYlo)) * g.dx;
            const Real s0 = std::hypot(sx, sy);
            if (s0 <= Real(1e-5) * g.dx) continue;
            if (covered(i - NG, j - NG)) continue;
            // the body this wall belongs to: the nearest outline, seen from
            // half a cell behind the wall
            const double px = double(g.xc(i)) - 0.5 * double(g.dx) * sx / s0;
            const double py = double(g.yc(j)) - 0.5 * double(g.dy) * sy / s0;
            std::size_t k = 0;
            double best = 1e300;
            for (std::size_t b = 0; b < bodies.size(); ++b) {
                const double d = dist2(bodies[b], px, py);
                if (d < best) { best = d; k = b; }
            }
            // where the wall is: EB centroid of a cut cell, else the middle
            // of the closed side; velocity of the body there
            const bool cut = m.eb.area > tiny * g.dx;
            const BodyMotion& bm = vel[k];
            const double rx = (cut ? double(m.eb.cx) : px) - bm.cx;
            const double ry = (cut ? double(m.eb.cy) : py) - bm.cy;
            const Real wx = Real(bm.vx - bm.omega * ry);
            const Real wy = Real(bm.vy + bm.omega * rx);
            const Real Gc =
                Gm ? Gm[gs * (std::size_t(j) * geo.totx + i)] : Real(0);
            const Prim w = Gm ? toPrimG(g.at(i, j), Gc) : toPrim(g.at(i, j));
            double fx = 0, fy = 0, md = 0;
            if (!a.empty()) { // minus the injecting part
                const auto& ac = a[std::size_t(j) * geo.totx + i];
                const Real L = std::hypot(ac[0], ac[1]);
                if (L > tiny * g.dx) {
                    sx -= ac[0];
                    sy -= ac[1];
                    const Prim rel{w.rho, w.u - wx, w.v - wy, w.p};
                    const Prim ij{inj.rho, ac[2] * inj.u - ac[3] * inj.v,
                                  ac[3] * inj.u + ac[2] * inj.v, inj.p};
                    const Cons f =
                        Gm ? hllcFluxNG(rel, 1 + 1 / Gc, ij, 1 + 1 / Ginj,
                                        -ac[0] / L, -ac[1] / L)
                           : hllcFluxN(rel, ij, -ac[0] / L, -ac[1] / L);
                    fx += double(L) * double(f.mx);
                    fy += double(L) * double(f.my);
                    md -= double(L) * double(f.rho);
                }
            }
            const Real sl = std::hypot(sx, sy);
            if (sl > Real(1e-5) * g.dx) {
                const Cons f =
                    Gm ? ebMovingWallFluxG(w, -sx / sl, -sy / sl, wx, wy,
                                           1 + 1 / Gc)
                       : ebMovingWallFlux(w, -sx / sl, -sy / sl, wx, wy);
                fx += double(sl) * double(f.mx);
                fy += double(sl) * double(f.my);
            }
            dst.push_back(WallTerm{k, fx, fy, md, rx, ry, bm.omega});
        }
    };
    if (par)
        parallelFor(std::size_t(g.ny), [&](std::size_t r) { row(r); });
    else
        for (std::size_t r = 0; r < std::size_t(g.ny); ++r) row(r);
    for (const auto& v : rows) out.insert(out.end(), v.begin(), v.end());
}

} // namespace bodydetail

// Loads on `bodies` (their outlines NOW, in the order of AMR::bodiesAt),
// moving at `vel`; `edges`: the injecting pieces where they are NOW
// (cutcell::movingInjEdges), blowing `inj` (given in the frame of their
// body, for the outline the pieces were defined on).
template <class AMR>
std::vector<BodyLoad> bodyLoads(
    const AMR& amr, const std::vector<cutcell::Polygon>& bodies,
    const std::vector<BodyMotion>& vel,
    const std::vector<cutcell::InjEdge>& edges, const Prim& inj) {
    std::vector<BodyLoad> out(bodies.size());
    if (bodies.empty()) return out;
    const int bC = amr.fineCells() / 2;
    const GridRef b = amr.coarseRef();
    const cutcell::Lattice lat{double(b.x0), double(b.y0), double(b.dx),
                               double(b.dy)};
    // two gases: the pressure of each cell closes on its own Gamma
    const bool sp = amr.species();
    const Real Ginj = sp ? amr.injectGm() : Real(0);
    const int gs = amr.gmStride();
    // the grids in the order of the sequential sweep: base, then the patches
    // level by level; their terms in parallel, summed in that order
    struct Unit { int l; std::size_t k; };
    std::vector<Unit> units{{0, 0}};
    for (int l = 1; l < amr.numLevels(); ++l)
        for (std::size_t k = 0; k < amr.level(l).patches.size(); ++k)
            units.push_back({l, k});
    std::vector<std::vector<bodydetail::WallTerm>> terms(units.size());
    const auto one = [&](std::size_t u) {
        const int l = units[u].l;
        if (l == 0) {
            bodydetail::addGrid(
                terms[u], b, amr.baseGeo(),
                [&](int i, int j) {
                    return amr.numLevels() > 1 &&
                           amr.covered(1, i / bC, j / bC);
                },
                bodies, vel, edges, inj, lat, sp ? amr.gmBase() : nullptr,
                Ginj, gs);
            return;
        }
        const auto& p = amr.level(l).patches[units[u].k];
        const int ci0 = p.ci0, cj0 = p.cj0;
        bodydetail::addGrid(
            terms[u], amr.patchRef(l, p), p.geo,
            [&](int i, int j) {
                if (l >= amr.numLevels() - 1) return false;
                return amr.covered(l + 1, (2 * ci0 + i) / bC,
                                   (2 * cj0 + j) / bC);
            },
            bodies, vel, edges, inj, lat, sp ? amr.gmPatch(l, p) : nullptr,
            Ginj, gs);
    };
    one(0); // the base grid spreads its own rows
    if (units.size() > 1)
        parallelFor(units.size() - 1, [&](std::size_t u) { one(u + 1); });
    for (const auto& v : terms)
        for (const bodydetail::WallTerm& w : v) bodydetail::addTerm(out, w);
    return out;
}

} // namespace mm
