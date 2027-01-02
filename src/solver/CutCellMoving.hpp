// Moving cut cells — single grid, 1st and 2nd order (increments 2 and 3).
//
// One forward-Euler step from the cut-cell geometry at t^n to the one at
// t^{n+1} (cutcell::MovingGeometry), for bodies in prescribed rigid
// translation. The balance is written on the EXTENSIVE content of each cell,
//
//   kappa1 V U^{n+1} = kappa0 V U^n
//                      - dt [ sum_faces abar_f A_f F_f + A_EB F_EB ] ,
//
// with time-averaged apertures abar_f, the EB vector from their divergence
// closure, and the MOVING-wall flux F_EB = (0, p* n, p* w.n): no mass crosses
// the wall, it pushes with the wall pressure p* (exact Riemann solution for
// the normal velocity RELATIVE to the wall) and works at the rate p* w.n.
//
// Small cells — including the cells a body uncovers (kappa0 = 0) or covers
// (kappa1 = 0) during the step — go through the same hybrid flux
// redistribution as the static scheme (CutCell2D.hpp), written on the rate
//
//   D^c = ( M1 / (kappa1 V) - U_ref ) / dt ,   M1 = extensive content above,
//
// which reduces to dU/(kappa V) when nothing moves:
//   - uncovered cell : U_ref is extrapolated from its fluid neighbours;
//   - covered cell   : its whole remaining content M1 is handed over to its
//                      fluid neighbours (kappa1-weighted).
// Everything is conservative by construction; the only non-conservative
// operation left is the positivity floor.
#pragma once

#include "core/Boundary.hpp"     // SideLeft/Right/Bottom/Top
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "numerics/Hllc.hpp"
#include "physics/Euler.hpp"
#include "solver/Weno2D.hpp"
#include "solver/CutCell2D.hpp"   // floorState
#include "solver/Muscl2D.hpp"     // hllcFluxY

#include <cmath>
#include <vector>

namespace mm {

// Flux through an EB face moving at (wx,wy); (nox,noy) is the OUTWARD-from-
// fluid unit normal. Reduces to ebWallFlux for a wall at rest.
inline Cons ebMovingWallFlux(const Prim& w, Real nox, Real noy, Real wx,
                             Real wy) {
    const Real un = (w.u - wx) * nox + (w.v - wy) * noy;   // into the wall
    const Real ps = wallPressure(w, un);
    return Cons{0, ps * nox, ps * noy, ps * (wx * nox + wy * noy)};
}

// kappa-weighted totals over the interior (mass, total energy).
inline double cutTotalMass(const Grid& g, const cutcell::Geometry& geo) {
    double m = 0;
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i)
            m += double(geo.at(i, j).vol) * double(g.at(i, j).rho);
    return m * double(g.dx) * double(g.dy);
}
inline double cutTotalEnergy(const Grid& g, const cutcell::Geometry& geo) {
    double e = 0;
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i)
            e += double(geo.at(i, j).vol) * double(g.at(i, j).E);
    return e * double(g.dx) * double(g.dy);
}

namespace moving {

inline bool alive(const cutcell::MovingGeometry& M, int i, int j) {
    return M.g0.at(i, j).vol > cutcell::kTiny || M.g1.at(i, j).vol > cutcell::kTiny;
}

// Give a state to the interior cells that are alive during the step but hold
// no fluid in `geo` (uncovered cells at t^n, covered cells at t^{n+1}):
// kappa-weighted mean of the fluid neighbours (3x3, widened once if needed).
// Returns true if any cell was filled (ghosts must then be refreshed).
// With `grad` (2nd order) each neighbour contributes its LINEAR
// reconstruction at the centre of the cell being filled, instead of its mean.
// `which(i,j)` selects the candidate cells (the interior for a single grid;
// an AMR patch also fills the ghosts no sibling owns).
// Generic form: `G` is a Grid or a GridRef (GPU shared buffer), `gradAt(id)`
// returns the PrimGrad of a cell (used when `o2`).
template <class G, class GradAt, class Which>
inline bool extendWith(G& g, const cutcell::MovingGeometry& M,
                       const cutcell::Geometry& geo, bool o2, GradAt gradAt,
                       Which which) {
    const double tiny = cutcell::kTinyD;
    std::vector<std::pair<std::size_t, Cons>> fresh;
    for (int j = 0; j < g.toty(); ++j)
        for (int i = 0; i < g.totx(); ++i) {
            if (!which(i, j)) continue;
            if (double(geo.at(i, j).vol) > tiny || !alive(M, i, j)) continue;
            for (int r = 1; r <= 2; ++r) {
                double sw = 0;
                Cons acc{0, 0, 0, 0};
                for (int dj = -r; dj <= r; ++dj)
                    for (int di = -r; di <= r; ++di) {
                        const int a = i + di, b = j + dj;
                        if (a < 0 || a >= g.totx() || b < 0 || b >= g.toty())
                            continue;
                        const double kk = double(geo.at(a, b).vol);
                        if (kk <= tiny) continue;
                        sw += kk;
                        if (o2) {
                            const Prim w = reconstruct(
                                toPrim(g.at(a, b)), gradAt(g.idx(a, b)),
                                g.xc(i) - g.xc(a), g.yc(j) - g.yc(b));
                            // extrapolated state unusable: fall back on the
                            // neighbour's mean
                            acc = acc + Real(kk) * (w.rho > RHO_FLOOR &&
                                                            w.p > P_FLOOR
                                                        ? toCons(w)
                                                        : g.at(a, b));
                        } else {
                            acc = acc + Real(kk) * g.at(a, b);
                        }
                    }
                if (sw > 0) {
                    fresh.push_back({g.idx(i, j), Real(1.0 / sw) * acc});
                    break;
                }
            }
        }
    for (const auto& f : fresh) g.q[f.first] = f.second;
    return !fresh.empty();
}
template <class Which>
inline bool extend(Grid& g, const cutcell::MovingGeometry& M,
                   const cutcell::Geometry& geo,
                   const std::vector<PrimGrad>* grad, Which which) {
    return extendWith(g, M, geo, grad != nullptr,
                      [&](std::size_t id) { return (*grad)[id]; }, which);
}
inline bool extend(Grid& g, const cutcell::MovingGeometry& M,
                   const cutcell::Geometry& geo,
                   const std::vector<PrimGrad>* grad = nullptr) {
    return extend(g, M, geo, grad, [&](int i, int j) {
        return i >= NG && i < NG + g.nx && j >= NG && j < NG + g.ny;
    });
}

// Extensive rate of change dU (per cell, NOT divided by the volume) of the
// state `g` — face fluxes through the time-averaged apertures + moving-wall
// flux. `geo` is the geometry the state lives on (M.g0 for U^n, M.g1 for the
// predicted state): it drives the 2nd-order reconstruction (LSQ gradients
// over its fluid cells, wall state at its EB centroid). `work` accumulates
// the power given by the walls to the fluid. Ghosts must be filled.
// `grad` = LSQ gradients of `g` on `geo` (nullptr: 1st order); an AMR patch
// passes them with the ghosts filled from its siblings. `physSides`: grid
// edges that are physical boundaries (constant reconstruction there, as in
// cutCellDcO2, tight walls included: bits shifted by SideTightShift).
// Fx/Fy (optional) record the extensive face fluxes, indexed by
// the lower cell of each face, for the AMR flux registers.
// `mu` > 0 (needs the gradients): Navier-Stokes. Face fluxes get the Stokes +
// Fourier terms of cutCellDcO2 through the averaged apertures, and the wall
// is NO-SLIP: it drags the gas with the traction mu (u - w)_t / d_n and
// gives it the work of that traction, tau . w. It is adiabatic unless the
// geometry carries a thermal option for the cell (`M.wall`, cf.
// cutCellDcO2): heat k (T_probe - T_wall) / d_n taken from the gas, or the
// flux Q given to it. `power` counts the work of the wall, not that heat.
// WENO5 away from the bodies (`weno`): a face whose six cells along its
// normal are whole fluid cells at t^n and at t^{n+1} takes its two states
// from the WENO5 reconstruction of the primitive variables (the one of
// Weno2D.hpp) instead of the limited linear one. Every other face — next to
// a body, on a physical boundary — keeps the 2nd-order states. The balance,
// the apertures and the time integration are unchanged.
inline bool wenoFace(const cutcell::MovingGeometry& M, int i, int j, int di,
                     int dj) {
    const Real full = cutcell::kWenoFull;
    for (int k = -2; k <= 3; ++k) {
        const int ii = i + k * di, jj = j + k * dj;
        if (ii < 0 || ii >= M.g0.totx || jj < 0 || jj >= M.g0.toty)
            return false;
        if (M.g0.at(ii, jj).vol < full || M.g1.at(ii, jj).vol < full)
            return false;
    }
    return true;
}
template <class PrimAt>
inline void wenoStates(PrimAt&& primAt, int i, int j, int di, int dj, Prim& L,
                       Prim& R) {
    using wenodetail::weno5;
    Prim w[6];
    for (int k = 0; k < 6; ++k) w[k] = primAt(i + (k - 2) * di, j + (k - 2) * dj);
    Real* pl = &L.rho;
    Real* pr = &R.rho;
    for (int m = 0; m < NVARS; ++m) {
        const auto v = [&](int k) { return (&w[k].rho)[m]; };
        pl[m] = weno5(v(0), v(1), v(2), v(3), v(4));
        pr[m] = weno5(v(5), v(4), v(3), v(2), v(1));
    }
    L.rho = std::max(L.rho, RHO_FLOOR);
    L.p = std::max(L.p, P_FLOOR);
    R.rho = std::max(R.rho, RHO_FLOOR);
    R.p = std::max(R.p, P_FLOOR);
}

inline std::vector<Cons> rate(const Grid& g, const cutcell::MovingGeometry& M,
                              const cutcell::Geometry& geo,
                              const std::vector<PrimGrad>* gradIn,
                              unsigned physSides, std::vector<Cons>* Fx,
                              std::vector<Cons>* Fy, double& power,
                              Real mu = 0, bool weno = false) {
    const bool o2 = gradIn != nullptr;
    const auto primAt = [&](int i, int j) { return toPrim(g.at(i, j)); };
    const bool visc = mu > 0 && o2;
    const Real dx = g.dx, dy = g.dy, tiny = cutcell::kTiny;
    const Real hx = Real(0.5) * dx, hy = Real(0.5) * dy;
    const Real kT = visc ? heatConductivity(mu) : Real(0);
    const Real c23 = Real(2.0 / 3.0), c43 = Real(4.0 / 3.0);
    // averaged apertures, closed wherever a neighbour never holds fluid
    // during the step (keeps the closure consistent with the fluxes)
    const auto ax = [&](int i, int j) -> Real {      // face (i | i+1)
        if (!alive(M, i, j) || !alive(M, i + 1, j)) return 0;
        return M.avg.at(i, j).apXhi;
    };
    const auto ay = [&](int i, int j) -> Real {      // face (j | j+1)
        if (!alive(M, i, j) || !alive(M, i, j + 1)) return 0;
        return M.avg.at(i, j).apYhi;
    };
    const auto state = [&](int i, int j, Real ox, Real oy) {
        const Prim w = toPrim(g.at(i, j));
        return o2 ? reconstruct(w, (*gradIn)[g.idx(i, j)], ox, oy) : w;
    };
    if (Fx) Fx->assign(g.q.size(), Cons{0, 0, 0, 0});
    if (Fy) Fy->assign(g.q.size(), Cons{0, 0, 0, 0});

    std::vector<Cons> dU(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG - 1; i < NG + g.nx; ++i) {
            const Real a = ax(i, j);
            if (a <= tiny) continue;
            const bool wall = (i < NG && (physSides & SideLeft)) ||
                              (i + 1 >= NG + g.nx && (physSides & SideRight));
            const Real ox = wall ? Real(0) : hx;
            const unsigned tight = physSides >> SideTightShift;
            Prim wL, wR;
            if (weno && !wall && wenoFace(M, i, j, 1, 0)) {
                wenoStates(primAt, i, j, 1, 0, wL, wR);
            } else {
                wL = state(i, j, ox, 0);
                wR = state(i + 1, j, -ox, 0);
            }
            Cons f = (a * dy) *
                     (i < NG && (tight & SideLeft)
                          ? wallFluxX(wR, -wR.u)
                          : i + 1 >= NG + g.nx && (tight & SideRight)
                                ? wallFluxX(wL, wL.u)
                                : hllcFluxX(wL, wR));
            if (visc) { // Stokes + Fourier (as cutCellDcO2)
                const Prim a0 = toPrim(g.at(i, j)), a1 = toPrim(g.at(i + 1, j));
                const PrimGrad& ga = (*gradIn)[g.idx(i, j)];
                const PrimGrad& gb = (*gradIn)[g.idx(i + 1, j)];
                const Real ux = (a1.u - a0.u) / dx, vx = (a1.v - a0.v) / dx;
                const Real uy = Real(0.5) * (ga.dy.u + gb.dy.u);
                const Real vy = Real(0.5) * (ga.dy.v + gb.dy.v);
                const Real txx = mu * (c43 * ux - c23 * vy);
                const Real txy = mu * (uy + vx);
                const Real ub = Real(0.5) * (a0.u + a1.u);
                const Real vb = Real(0.5) * (a0.v + a1.v);
                const Real Tx = (a1.p / a1.rho - a0.p / a0.rho) / dx;
                f.mx -= (a * dy) * txx;
                f.my -= (a * dy) * txy;
                f.E -= (a * dy) * (ub * txx + vb * txy + kT * Tx);
            }
            if (Fx) (*Fx)[g.idx(i, j)] = f;
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            dU[g.idx(i + 1, j)] = dU[g.idx(i + 1, j)] + f;
        }
    for (int i = NG; i < NG + g.nx; ++i)
        for (int j = NG - 1; j < NG + g.ny; ++j) {
            const Real a = ay(i, j);
            if (a <= tiny) continue;
            const bool wall = (j < NG && (physSides & SideBottom)) ||
                              (j + 1 >= NG + g.ny && (physSides & SideTop));
            const Real oy = wall ? Real(0) : hy;
            const unsigned tight = physSides >> SideTightShift;
            Prim wB, wT;
            if (weno && !wall && wenoFace(M, i, j, 0, 1)) {
                wenoStates(primAt, i, j, 0, 1, wB, wT);
            } else {
                wB = state(i, j, 0, oy);
                wT = state(i, j + 1, 0, -oy);
            }
            Cons f = (a * dx) *
                     (j < NG && (tight & SideBottom)
                          ? wallFluxY(wT, -wT.v)
                          : j + 1 >= NG + g.ny && (tight & SideTop)
                                ? wallFluxY(wB, wB.v)
                                : hllcFluxY(wB, wT));
            if (visc) {
                const Prim a0 = toPrim(g.at(i, j)), a1 = toPrim(g.at(i, j + 1));
                const PrimGrad& ga = (*gradIn)[g.idx(i, j)];
                const PrimGrad& gb = (*gradIn)[g.idx(i, j + 1)];
                const Real uy = (a1.u - a0.u) / dy, vy = (a1.v - a0.v) / dy;
                const Real ux = Real(0.5) * (ga.dx.u + gb.dx.u);
                const Real vx = Real(0.5) * (ga.dx.v + gb.dx.v);
                const Real txy = mu * (uy + vx);
                const Real tyy = mu * (c43 * vy - c23 * ux);
                const Real ub = Real(0.5) * (a0.u + a1.u);
                const Real vb = Real(0.5) * (a0.v + a1.v);
                const Real Ty = (a1.p / a1.rho - a0.p / a0.rho) / dy;
                f.mx -= (a * dx) * txy;
                f.my -= (a * dx) * tyy;
                f.E -= (a * dx) * (ub * txy + vb * tyy + kT * Ty);
            }
            if (Fy) (*Fy)[g.idx(i, j)] = f;
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            dU[g.idx(i, j + 1)] = dU[g.idx(i, j + 1)] + f;
        }
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            if (!alive(M, i, j)) continue;
            // A_EB n_EB = sum abar_f A_f n_f (n_EB: solid -> fluid)
            const double sx =
                (double(ax(i, j)) - double(ax(i - 1, j))) * double(dy);
            const double sy =
                (double(ay(i, j)) - double(ay(i, j - 1))) * double(dx);
            const double A = std::hypot(sx, sy);
            if (A <= double(tiny) * double(dx)) continue;
            const Real nox = Real(-sx / A), noy = Real(-sy / A);
            // wall state: reconstructed to the EB centroid of `geo` when the
            // cell is cut there, cell value otherwise
            const CellMoments& m = geo.at(i, j);
            const bool cut = m.vol > tiny && m.eb.area > tiny * dx;
            const Prim w = cut ? state(i, j, m.eb.cx - g.xc(i),
                                       m.eb.cy - g.yc(j))
                               : toPrim(g.at(i, j));
            const Real wx = M.wx[g.idx(i, j)], wy = M.wy[g.idx(i, j)];
            Cons fw = ebMovingWallFlux(w, nox, noy, wx, wy);
            Real heat = 0; // heat flux from the gas to the wall
            if (visc) { // no-slip traction on the gas RELATIVE to the wall,
                        // velocity at the probe point (cf. wallProbeDistance)
                const Real ox = m.eb.cx - g.xc(i), oy = m.eb.cy - g.yc(j);
                const Real dn = cut ? wallProbeDistance(ox, oy, -nox, -noy, dx)
                                    : Real(0.5) * dx;
                const Prim wp = cut ? state(i, j, ox - dn * nox, oy - dn * noy)
                                    : w;
                const Real ru = wp.u - wx, rv = wp.v - wy;
                const Real rn = ru * nox + rv * noy;
                const Real tx = mu * (ru - rn * nox) / dn;
                const Real ty = mu * (rv - rn * noy) / dn;
                fw.mx += tx;                    // outward momentum flux
                fw.my += ty;
                fw.E += tx * wx + ty * wy;      // work of the traction
                if (!M.wall.empty()) {
                    const WallHeat& h = M.wall[g.idx(i, j)];
                    if (h.kind == 1)
                        heat = kT * (wp.p / wp.rho - h.value) / dn;
                    else if (h.kind == 2)
                        heat = -h.value;
                }
            }
            const Cons f = Real(A) * fw;
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            power -= double(f.E);
            dU[g.idx(i, j)].E -= Real(A) * heat; // heat leaving for the wall
        }
    return dU;
}

// Injection through pieces of a MOVING wall (cf. injectDcO2 for a wall at
// rest): correction of the extensive rate `dU` of moving::rate. For each
// injecting cell, the wall flux of its whole averaged EB is taken back, the
// wall that remains (EB vector - a) is put again with the same wall state,
// and the piece `a` gets the flux between the cell and the injected state.
// `inj` is given IN THE FRAME OF THE WALL (exhaust velocity relative to the
// body): the HLLC flux is computed in that frame, where the piece is at rest,
// then brought back to the grid frame (w = wall velocity, m = mass flux):
//   momentum  f' + w m ,   energy  f'_E + w . f'_mom + |w|^2 m / 2 .
// Mass enters at rho un |a| exactly once the outlet is supersonic in the
// frame of the wall. `state(i,j)`: Cons; `gradAt(i,j)`: PrimGrad of the cell
// (2nd order: wall state at the EB centroid of `geo`, as in rate).
template <class StateAt, class GradAt, class XC, class YC>
inline void injectWith(const cutcell::MovingGeometry& M,
                       const cutcell::Geometry& geo, Real dx, Real dy, bool o2,
                       StateAt&& state, GradAt&& gradAt, XC&& xc, YC&& yc,
                       const std::vector<cutcell::InjCell>& cells,
                       const Prim& inj, Cons* dU) {
    const Real tiny = cutcell::kTiny;
    const auto ax = [&](int i, int j) -> Real {
        if (!alive(M, i, j) || !alive(M, i + 1, j)) return 0;
        return M.avg.at(i, j).apXhi;
    };
    const auto ay = [&](int i, int j) -> Real {
        if (!alive(M, i, j) || !alive(M, i, j + 1)) return 0;
        return M.avg.at(i, j).apYhi;
    };
    for (const cutcell::InjCell& c : cells) {
        const int i = c.i, j = c.j;
        const Real L = std::hypot(c.ax, c.ay);
        if (!alive(M, i, j) || L <= tiny * dx) continue;
        const std::size_t id = std::size_t(j) * M.g0.totx + i;
        const Prim wc = toPrim(state(i, j));
        const Real wx = M.wx[id], wy = M.wy[id];
        const double sx = (double(ax(i, j)) - double(ax(i - 1, j))) * double(dy);
        const double sy = (double(ay(i, j)) - double(ay(i, j - 1))) * double(dx);
        const double A = std::hypot(sx, sy);
        Cons d{0, 0, 0, 0};
        if (A > double(tiny) * double(dx)) {
            const CellMoments& m = geo.at(i, j);
            const bool cut = m.vol > tiny && m.eb.area > tiny * dx;
            const Prim w = cut && o2 ? reconstruct(wc, gradAt(i, j),
                                                   m.eb.cx - xc(i),
                                                   m.eb.cy - yc(j))
                                     : wc;
            d = Real(A) * ebMovingWallFlux(w, Real(-sx / A), Real(-sy / A), wx, wy);
            const double rx = sx - double(c.ax), ry = sy - double(c.ay);
            const double rl = std::hypot(rx, ry);
            if (rl > 1e-5 * double(dx))
                d = d - Real(rl) * ebMovingWallFlux(w, Real(-rx / rl),
                                                    Real(-ry / rl), wx, wy);
        }
        // the piece, in the frame of the wall
        const Prim rel{wc.rho, wc.u - wx, wc.v - wy, wc.p};
        // (the injected velocity turns with the body: InjCell::cr, sr)
        const Prim ij = c.sr == 0 && c.cr == 1
                            ? inj
                            : Prim{inj.rho, c.cr * inj.u - c.sr * inj.v,
                                   c.sr * inj.u + c.cr * inj.v, inj.p};
        const Cons f = hllcFluxN(rel, ij, -c.ax / L, -c.ay / L);
        const Cons lab{f.rho, f.mx + wx * f.rho, f.my + wy * f.rho,
                       f.E + wx * f.mx + wy * f.my +
                           Real(0.5) * (wx * wx + wy * wy) * f.rho};
        dU[id] = dU[id] + d - L * lab;
    }
}
inline void inject(const Grid& g, const cutcell::MovingGeometry& M,
                   const cutcell::Geometry& geo,
                   const std::vector<PrimGrad>* grad,
                   const std::vector<cutcell::InjCell>& cells, const Prim& inj,
                   std::vector<Cons>& dU) {
    if (cells.empty()) return;
    injectWith(
        M, geo, g.dx, g.dy, grad != nullptr,
        [&](int i, int j) { return g.at(i, j); },
        [&](int i, int j) { return grad ? (*grad)[g.idx(i, j)] : PrimGrad{}; },
        [&](int i) { return g.xc(i); }, [&](int j) { return g.yc(j); }, cells,
        inj, dU.data());
}

// The update is split in three so an AMR level can run it as a COMPOSITE
// over its patches (exchange D^c ghosts between `conservative` and `hybrid`,
// scatter the ghost part of D / extra into the owning sibling before `apply`).
// `own(i,j)` tells which cells may take part in a redistribution: the
// interior, plus — for a patch — the ghosts a sibling owns. Whatever is not
// owned (physical or coarse-fine ghosts) is left out, so nothing leaks.

// Extensive content M1 = kappa0 V U^n + dt dU of every interior cell alive
// during the step. Cells with fluid at t^{n+1} get the conservative rate
// D^c = (M1/(kappa1 V) - U_ref)/dt; covered cells hand M1 over to their fluid
// neighbours through `extra` (a state increment, possibly in owned ghosts).
// Hand the extensive content M1 of the freshly covered cell (i,j) over to the
// owned cells around it that hold fluid at t^{n+1} (kappa1-weighted; 3x3,
// widened once if needed), as a state increment in `extra`. `G`: Grid/GridRef.
template <class G, class Own>
inline void handOver(const G& g, const cutcell::MovingGeometry& M, int i, int j,
                     const Cons& M1, Own own, Cons* extra) {
    const double tiny = cutcell::kTinyD, V = double(g.dx * g.dy);
    const auto k1 = [&](int a, int b) { return double(M.g1.at(a, b).vol); };
    const auto in = [&](int a, int b) {
        return a >= 0 && a < g.totx() && b >= 0 && b < g.toty();
    };
    for (int r = 1; r <= 2; ++r) {
        double sumk = 0;
        for (int dj = -r; dj <= r; ++dj)
            for (int di = -r; di <= r; ++di)
                if (in(i + di, j + dj) && own(i + di, j + dj) &&
                    k1(i + di, j + dj) > tiny)
                    sumk += k1(i + di, j + dj);
        if (sumk <= 0) continue;
        const Cons dq = Real(1.0 / (sumk * V)) * M1;
        for (int dj = -r; dj <= r; ++dj)
            for (int di = -r; di <= r; ++di)
                if (in(i + di, j + dj) && own(i + di, j + dj) &&
                    k1(i + di, j + dj) > tiny)
                    extra[g.idx(i + di, j + dj)] =
                        extra[g.idx(i + di, j + dj)] + dq;
        return;
    }
}

template <class Own>
inline void conservative(const Grid& g, const cutcell::MovingGeometry& M,
                         const std::vector<Cons>& dU, Real dt, Own own,
                         std::vector<Cons>& Dc, std::vector<Cons>& extra) {
    const Real V = g.dx * g.dy;
    const double tiny = cutcell::kTinyD;
    const auto k0 = [&](int i, int j) { return double(M.g0.at(i, j).vol); };
    const auto k1 = [&](int i, int j) { return double(M.g1.at(i, j).vol); };
    Dc.assign(g.q.size(), Cons{0, 0, 0, 0});
    extra.assign(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            if (!alive(M, i, j)) continue;
            const double k0e = k0(i, j) > tiny ? k0(i, j) : 0.0;
            if (k1(i, j) > tiny) {
                // (M1/(kappa1 V) - U)/dt written without the cancellation of
                // kappa V U against itself, which would cost eps*U per cell
                // and per step (fp32) even far from any body:
                //   D^c = dU/(kappa1 V) + (kappa0 - kappa1)/(kappa1 dt) U
                Dc[g.idx(i, j)] =
                    Real(1.0 / (k1(i, j) * double(V))) * dU[g.idx(i, j)] +
                    Real((k0e - k1(i, j)) / (k1(i, j) * double(dt))) *
                        g.at(i, j);
                continue;
            }
            Cons M1 = dt * dU[g.idx(i, j)];
            if (k0e > 0) M1 = M1 + Real(k0e * double(V)) * g.at(i, j);
            handOver(g, M, i, j, M1, own, extra.data()); // covered cell
        }
}

// Hybrid divergence + redistribution on the t^{n+1} geometry (D^c ghosts
// must hold the owning sibling's values). D may get entries in owned ghosts.
template <class Own>
inline void hybrid(const Grid& g, const cutcell::MovingGeometry& M,
                   const std::vector<Cons>& Dc, Own own,
                   std::vector<Cons>& D) {
    const double tiny = cutcell::kTinyD;
    const auto k1 = [&](int i, int j) { return double(M.g1.at(i, j).vol); };
    D.assign(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            const double kc = k1(i, j);
            if (kc <= tiny) continue;
            double sumk = 0;
            Cons wsum{0, 0, 0, 0};
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di) {
                    if (!own(i + di, j + dj)) continue;
                    const double kk = k1(i + di, j + dj);
                    if (kk > tiny) {
                        sumk += kk;
                        wsum = wsum + Real(kk) * Dc[g.idx(i + di, j + dj)];
                    }
                }
            const Cons Dnc = Real(1.0 / sumk) * wsum;
            D[g.idx(i, j)] = D[g.idx(i, j)] +
                             (Real(kc) * Dc[g.idx(i, j)] + Real(1 - kc) * Dnc);
            if (kc < 1.0 - tiny) {
                const Cons dD =
                    Real(kc * (1 - kc) / sumk) * (Dc[g.idx(i, j)] - Dnc);
                for (int dj = -1; dj <= 1; ++dj)
                    for (int di = -1; di <= 1; ++di)
                        if (own(i + di, j + dj) && k1(i + di, j + dj) > tiny)
                            D[g.idx(i + di, j + dj)] =
                                D[g.idx(i + di, j + dj)] + dD;
            }
        }
}

// out = U_ref + dt D + extra on the cells holding fluid at t^{n+1} (covered
// cells keep the state they have in `out`).
inline void apply(Grid& out, const Grid& ref, const cutcell::MovingGeometry& M,
                  const std::vector<Cons>& D, const std::vector<Cons>& extra,
                  Real dt) {
    for (int j = NG; j < NG + ref.ny; ++j)
        for (int i = NG; i < NG + ref.nx; ++i)
            if (M.g1.at(i, j).vol > cutcell::kTiny)
                out.at(i, j) = floorState(ref.at(i, j) +
                                          dt * D[ref.idx(i, j)] +
                                          extra[ref.idx(i, j)]);
}

// Single-grid update: only the interior takes part (exactly conservative).
inline void update(Grid& out, const Grid& ref, const cutcell::MovingGeometry& M,
                   const std::vector<Cons>& dU, Real dt) {
    const auto own = [&](int i, int j) {
        return i >= NG && i < NG + ref.nx && j >= NG && j < NG + ref.ny;
    };
    std::vector<Cons> Dc, extra, D;
    conservative(ref, M, dU, dt, own, Dc, extra);
    hybrid(ref, M, Dc, own, D);
    apply(out, ref, M, D, extra, dt);
}

} // namespace moving

// One 1st-order step (forward Euler, piecewise-constant states).
// `fill(Grid&)` applies the boundary conditions. Returns the work done BY the
// walls ON the fluid during the step (energy balance gate). On return the
// state lives on M.g1.
template <class Fill>
inline double stepCutCellMoving(Grid& g, const cutcell::MovingGeometry& M,
                                Real dt, Fill fill) {
    fill(g);
    if (moving::extend(g, M, M.g0)) fill(g);
    double power = 0;
    const unsigned all = SideLeft | SideRight | SideBottom | SideTop;
    const std::vector<Cons> dU =
        moving::rate(g, M, M.g0, nullptr, all, nullptr, nullptr, power);
    moving::update(g, g, M, dU, dt);
    return power * double(dt);
}

// One 2nd-order step: LSQ-reconstructed states (Barth-Jespersen limited
// unless `limited` = false) and a two-stage (Heun) time integration written
// on the extensive balance,
//
//   M1 = kappa0 V U^n + dt/2 [ dU(U^n ; geometry t^n)
//                              + dU(U*  ; geometry t^{n+1}) ] ,
//
// where U* is the 1st-order-in-time prediction at t^{n+1}. Both stages see
// the SAME time-averaged apertures, so the scheme stays conservative and the
// geometric conservation law is untouched; the redistribution is applied to
// the final balance (it is linear in the rate, as in the static RK2).
template <class Fill>
inline double stepCutCellMovingO2(Grid& g, const cutcell::MovingGeometry& M,
                                  Real dt, Fill fill, bool limited = true,
                                  bool weno = false) {
    const unsigned all = SideLeft | SideRight | SideBottom | SideTop;
    fill(g);
    std::vector<PrimGrad> gr = lsqGradients(g, M.g0, limited);
    if (moving::extend(g, M, M.g0, &gr)) {
        fill(g);
        gr = lsqGradients(g, M.g0, limited);
    }
    double p0 = 0, p1 = 0;
    std::vector<Cons> dU =
        moving::rate(g, M, M.g0, &gr, all, nullptr, nullptr, p0, 0, weno);
    Grid gs = g;                                  // predicted state U*
    moving::update(gs, g, M, dU, dt);
    fill(gs);
    gr = lsqGradients(gs, M.g1, limited);
    if (moving::extend(gs, M, M.g1, &gr)) {       // cells covered at t^{n+1}
        fill(gs);
        gr = lsqGradients(gs, M.g1, limited);
    }
    const std::vector<Cons> dU1 =
        moving::rate(gs, M, M.g1, &gr, all, nullptr, nullptr, p1, 0, weno);
    for (std::size_t k = 0; k < dU.size(); ++k)
        dU[k] = Real(0.5) * (dU[k] + dU1[k]);
    moving::update(g, g, M, dU, dt);
    return 0.5 * (p0 + p1) * double(dt);
}

} // namespace mm
