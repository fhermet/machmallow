// Moving cut cells — single grid, 1st order (increment 2).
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

#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "numerics/Hllc.hpp"
#include "physics/Euler.hpp"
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

// One step. `fill(Grid&)` applies the boundary conditions. Returns the work
// done BY the walls ON the fluid during the step (energy balance gate).
// On return the state lives on M.g1.
template <class Fill>
inline double stepCutCellMoving(Grid& g, const cutcell::MovingGeometry& M,
                                Real dt, Fill fill) {
    const Real dx = g.dx, dy = g.dy, V = dx * dy, tiny = Real(1e-9);
    const auto k0 = [&](int i, int j) { return double(M.g0.at(i, j).vol); };
    const auto k1 = [&](int i, int j) { return double(M.g1.at(i, j).vol); };
    const auto interior = [&](int i, int j) {
        return i >= NG && i < NG + g.nx && j >= NG && j < NG + g.ny;
    };
    const auto alive = [&](int i, int j) {
        return k0(i, j) > double(tiny) || k1(i, j) > double(tiny);
    };

    // 1. reference state of the cells being uncovered: kappa0-weighted mean
    //    of the fluid neighbours (3x3, widened once if needed)
    fill(g);
    {
        std::vector<std::pair<std::size_t, Cons>> fresh;
        for (int j = NG; j < NG + g.ny; ++j)
            for (int i = NG; i < NG + g.nx; ++i) {
                if (k0(i, j) > double(tiny) || k1(i, j) <= double(tiny))
                    continue;
                for (int r = 1; r <= 2; ++r) {
                    double sw = 0;
                    Cons acc{0, 0, 0, 0};
                    for (int dj = -r; dj <= r; ++dj)
                        for (int di = -r; di <= r; ++di) {
                            const int a = i + di, b = j + dj;
                            if (a < 0 || a >= g.totx() || b < 0 ||
                                b >= g.toty())
                                continue;
                            const double kk = k0(a, b);
                            if (kk > double(tiny)) {
                                sw += kk;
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
        if (!fresh.empty()) fill(g);
    }

    // 2. averaged apertures, closed wherever a neighbour never holds fluid
    //    during the step (keeps the closure consistent with the fluxes)
    const auto ax = [&](int i, int j) -> Real {      // face (i | i+1)
        if (!alive(i, j) || !alive(i + 1, j)) return 0;
        return M.avg.at(i, j).apXhi;
    };
    const auto ay = [&](int i, int j) -> Real {      // face (j | j+1)
        if (!alive(i, j) || !alive(i, j + 1)) return 0;
        return M.avg.at(i, j).apYhi;
    };

    // 3. extensive balance: face fluxes + moving-wall flux
    std::vector<Cons> dU(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG - 1; i < NG + g.nx; ++i) {
            const Real a = ax(i, j);
            if (a <= tiny) continue;
            const Cons f = (a * dy) *
                           hllcFluxX(toPrim(g.at(i, j)), toPrim(g.at(i + 1, j)));
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            dU[g.idx(i + 1, j)] = dU[g.idx(i + 1, j)] + f;
        }
    for (int i = NG; i < NG + g.nx; ++i)
        for (int j = NG - 1; j < NG + g.ny; ++j) {
            const Real a = ay(i, j);
            if (a <= tiny) continue;
            const Cons f = (a * dx) *
                           hllcFluxY(toPrim(g.at(i, j)), toPrim(g.at(i, j + 1)));
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            dU[g.idx(i, j + 1)] = dU[g.idx(i, j + 1)] + f;
        }
    double work = 0;
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            if (!alive(i, j)) continue;
            // A_EB n_EB = sum abar_f A_f n_f (n_EB: solid -> fluid)
            const double sx =
                (double(ax(i, j)) - double(ax(i - 1, j))) * double(dy);
            const double sy =
                (double(ay(i, j)) - double(ay(i, j - 1))) * double(dx);
            const double A = std::hypot(sx, sy);
            if (A <= double(tiny) * double(dx)) continue;
            const Real nox = Real(-sx / A), noy = Real(-sy / A);
            const Cons f = Real(A) *
                           ebMovingWallFlux(toPrim(g.at(i, j)), nox, noy,
                                            M.wx[g.idx(i, j)],
                                            M.wy[g.idx(i, j)]);
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            work -= double(dt) * double(f.E);
        }

    // 4. extensive content at t^{n+1}; conservative rate D^c; content of the
    //    covered cells handed over to their fluid neighbours
    std::vector<Cons> Dc(g.q.size(), Cons{0, 0, 0, 0});
    std::vector<Cons> extra(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            if (!alive(i, j)) continue;
            Cons M1 = dt * dU[g.idx(i, j)];
            if (k0(i, j) > double(tiny))
                M1 = M1 + Real(k0(i, j) * double(V)) * g.at(i, j);
            if (k1(i, j) > double(tiny)) {
                Dc[g.idx(i, j)] =
                    Real(1.0 / double(dt)) *
                    (Real(1.0 / (k1(i, j) * double(V))) * M1 - g.at(i, j));
                continue;
            }
            for (int r = 1; r <= 2; ++r) {           // covered: hand over M1
                double sumk = 0;
                for (int dj = -r; dj <= r; ++dj)
                    for (int di = -r; di <= r; ++di)
                        if (interior(i + di, j + dj) &&
                            k1(i + di, j + dj) > double(tiny))
                            sumk += k1(i + di, j + dj);
                if (sumk <= 0) continue;
                const Cons dq = Real(1.0 / (sumk * double(V))) * M1;
                for (int dj = -r; dj <= r; ++dj)
                    for (int di = -r; di <= r; ++di)
                        if (interior(i + di, j + dj) &&
                            k1(i + di, j + dj) > double(tiny))
                            extra[g.idx(i + di, j + dj)] =
                                extra[g.idx(i + di, j + dj)] + dq;
                break;
            }
        }

    // 5. hybrid divergence + redistribution on the t^{n+1} geometry. The
    //    neighbourhood is restricted to the interior: nothing is sent to
    //    ghost cells, so a single grid is exactly conservative.
    std::vector<Cons> D(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            const double kc = k1(i, j);
            if (kc <= double(tiny)) continue;
            double sumk = 0;
            Cons wsum{0, 0, 0, 0};
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di) {
                    if (!interior(i + di, j + dj)) continue;
                    const double kk = k1(i + di, j + dj);
                    if (kk > double(tiny)) {
                        sumk += kk;
                        wsum = wsum + Real(kk) * Dc[g.idx(i + di, j + dj)];
                    }
                }
            const Cons Dnc = Real(1.0 / sumk) * wsum;
            D[g.idx(i, j)] = D[g.idx(i, j)] +
                             (Real(kc) * Dc[g.idx(i, j)] + Real(1 - kc) * Dnc);
            if (kc < 1.0 - double(tiny)) {
                const Cons dD =
                    Real(kc * (1 - kc) / sumk) * (Dc[g.idx(i, j)] - Dnc);
                for (int dj = -1; dj <= 1; ++dj)
                    for (int di = -1; di <= 1; ++di)
                        if (interior(i + di, j + dj) &&
                            k1(i + di, j + dj) > double(tiny))
                            D[g.idx(i + di, j + dj)] =
                                D[g.idx(i + di, j + dj)] + dD;
            }
        }

    // 6. update (covered cells keep their last state, frozen)
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i)
            if (k1(i, j) > double(tiny))
                g.at(i, j) = floorState(g.at(i, j) + dt * D[g.idx(i, j)] +
                                        extra[g.idx(i, j)]);
    return work;
}

} // namespace mm
