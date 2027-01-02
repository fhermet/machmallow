// Cut-cell / embedded-boundary finite-volume solver.
//   phase 2: inviscid 1st-order Godunov + hybrid flux redistribution.
//   phase 3: 2nd order — least-squares primitive gradients (Barth-Jespersen
//            limited) reconstructed to the face centres and the embedded-
//            boundary centroid, advanced with SSP-RK2.
// step2D (the Cartesian solver) is left untouched.
#pragma once

#include "core/Boundary.hpp"    // SideLeft/Right/Bottom/Top
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "numerics/Hllc.hpp"
#include "physics/Euler.hpp"
#include "solver/Muscl2D.hpp"   // hllcFluxY, maxStableDt

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace mm {

// slip-wall flux through an EB face whose OUTWARD-from-fluid normal is
// (nox,noy) = -n_EB (n_EB points solid->fluid).
inline Cons ebWallFlux(const Prim& w, Real nox, Real noy) {
    const Real un = w.u * nox + w.v * noy;      // fluid velocity into the wall
    const Real ps = wallPressure(w, un);        // exact slip-wall pressure
    return Cons{0, ps * nox, ps * noy, 0};
}

// primitive gradient of a cell: dWdx / dWdy stored as Prim components.
struct PrimGrad {
    Prim dx{0, 0, 0, 0}, dy{0, 0, 0, 0};
};

// linear reconstruction of W at an offset (ox,oy) from the cell centre.
inline Prim reconstruct(const Prim& w, const PrimGrad& g, Real ox, Real oy) {
    return Prim{w.rho + g.dx.rho * ox + g.dy.rho * oy,
                w.u + g.dx.u * ox + g.dy.u * oy,
                w.v + g.dx.v * ox + g.dy.v * oy,
                w.p + g.dx.p * ox + g.dy.p * oy};
}

// No-slip wall shear: mu (u_P - u_wall)_t / d, with the velocity taken at a
// PROBE point P at distance d from the wall along its normal, inside the
// fluid, reconstructed from the cell. (ox, oy): EB centroid - cell centre;
// (nx, ny): unit wall normal pointing into the fluid. d is the distance of the
// cell centre to the wall when that is at least half a cell (the probe is then
// its foot, no extrapolation), half a cell otherwise: the probe then lies
// between this centre and the next one along the normal, the gradient
// interpolates. Taking the velocity AT the wall (d -> 0 in the reconstruction
// but not in the quotient) shifts the wall by up to half a cell: 1st order.
inline Real wallProbeDistance(Real ox, Real oy, Real nx, Real ny, Real dx) {
    return std::max(-(ox * nx + oy * ny), Real(0.5) * dx);
}

// least-squares gradients (fluid 3x3 neighbourhood), Barth-Jespersen limited.
// `limited=false` returns the raw LSQ gradients (for smooth order verification;
// the limiter clips smooth extrema down to ~1st order, the usual TVD 4/3 cap).
// `Gm` (two gases): Gamma = 1/(gamma-1) of each cell, the primitives are
// taken with it.
inline std::vector<PrimGrad> lsqGradients(const Grid& g,
                                          const cutcell::Geometry& geo,
                                          bool limited = true,
                                          const std::vector<Real>* Gm = nullptr) {
    const Real tiny = cutcell::kTiny;
    std::vector<PrimGrad> grad(g.q.size());
    const auto kap = [&](int i, int j) { return double(geo.at(i, j).vol); };
    const auto toPrim = [&](const Cons& q) {
        if (!Gm) return mm::toPrim(q);
        const Real G = (*Gm)[std::size_t(&q - g.q.data())];
        const Real rho = std::max(q.rho, RHO_FLOOR);
        const Real u = q.mx / rho, v = q.my / rho;
        const Real ke = Real(0.5) * rho * (u * u + v * v);
        return Prim{rho, u, v, std::max((q.E - ke) / G, P_FLOOR)};
    };
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            if (kap(i, j) <= double(tiny)) continue;
            const Prim wc = toPrim(g.at(i, j));
            double Sxx = 0, Sxy = 0, Syy = 0;
            double bx[4] = {0, 0, 0, 0}, by[4] = {0, 0, 0, 0};
            Prim wlo = wc, whi = wc;
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di) {
                    if ((di == 0 && dj == 0) || kap(i + di, j + dj) <= double(tiny))
                        continue;
                    const double dxk = double(g.xc(i + di)) - double(g.xc(i));
                    const double dyk = double(g.yc(j + dj)) - double(g.yc(j));
                    const double w = 1.0 / (dxk * dxk + dyk * dyk);
                    Sxx += w * dxk * dxk;
                    Sxy += w * dxk * dyk;
                    Syy += w * dyk * dyk;
                    const Prim wk = toPrim(g.at(i + di, j + dj));
                    const double dW[4] = {double(wk.rho) - double(wc.rho),
                                          double(wk.u) - double(wc.u),
                                          double(wk.v) - double(wc.v),
                                          double(wk.p) - double(wc.p)};
                    for (int c = 0; c < 4; ++c) {
                        bx[c] += w * dxk * dW[c];
                        by[c] += w * dyk * dW[c];
                    }
                    const Real* pk = &wk.rho;
                    Real* plo = &wlo.rho;
                    Real* phi = &whi.rho;
                    for (int c = 0; c < 4; ++c) {
                        plo[c] = std::min(plo[c], pk[c]);
                        phi[c] = std::max(phi[c], pk[c]);
                    }
                }
            const double det = Sxx * Syy - Sxy * Sxy;
            PrimGrad gr;
            if (det > 1e-30) {
                Real* gdx = &gr.dx.rho;
                Real* gdy = &gr.dy.rho;
                const Real* wcp = &wc.rho;
                const Real* wlop = &wlo.rho;
                const Real* whip = &whi.rho;
                for (int c = 0; c < 4; ++c) {
                    double gx = (Syy * bx[c] - Sxy * by[c]) / det;
                    double gy = (Sxx * by[c] - Sxy * bx[c]) / det;
                    // Barth-Jespersen limiter over the 3x3 neighbour offsets,
                    // with a tolerance of a few tens of ulp: an exact bound
                    // makes the limiter flip between 0 and 1 on rounding
                    // wherever a field is invariant along one direction (cell
                    // at its local extremum, lateral slope at the last bit),
                    // which then shows up as noise. Density and pressure:
                    // relative to the smaller bound, so the reconstruction
                    // stays positive next to a vacuum; velocities: relative
                    // to the signal speed.
                    //
                    // The tolerance also has a part proportional to the
                    // variation over the neighbourhood (2 %): a cell along an
                    // axis-aligned wall is a local extremum (no neighbour
                    // across the wall), so the least lateral slope beyond the
                    // tolerance cancels the whole gradient, its wall-normal
                    // part included, with a factor tol/|d|. With a tolerance
                    // of a few ulp that factor moves by several percent on
                    // rounding (CPU and GPU drift apart: 1e-3 in 8 steps) and
                    // a uniform row under a flat wall grows 4e-4 wiggles in
                    // two steps. That part is capped at 0.5 % of the scale of
                    // the first one, so the limiter stays strict next to a
                    // vacuum and across a strong shock (uncapped, the Mach 2
                    // cylinder gates fail; capped at 0.04 %, the drift comes
                    // back: 1.6e-2 over a run).
                    const double scale =
                        (c == 1 || c == 2)
                            ? std::fabs(double(wc.u)) + std::fabs(double(wc.v)) +
                                  double(soundSpeed(wc))
                            : std::min(double(whip[c]), double(wlop[c]));
                    const double tol =
                        2e-6 * scale +
                        0.02 * std::min(double(whip[c]) - double(wlop[c]),
                                        0.25 * scale);
                    //
                    // The limiter is applied DIRECTION BY DIRECTION: the x
                    // slope against the neighbours along x, the y slope
                    // against those along y (both ways when the cell has no
                    // fluid neighbour along that axis). One factor for the
                    // whole gradient, tested on the 8 offsets, let a lateral
                    // slope just beyond the tolerance scale the wall-normal
                    // slope by tol/|d|: an error of one ulp on d became
                    // (normal slope / tol) ulp on the face state, up to 50
                    // times, and more in a row of steps. A moving body made
                    // two runs one ulp apart drift by 6e-4 in 144 steps
                    // (CPU against GPU: 1e-3); direction by direction, 1e-6.
                    const auto lim1 = [&](double d) {
                        if (d > tol)
                            return std::min(1.0, (double(whip[c]) -
                                                  double(wcp[c]) + tol) / d);
                        if (d < -tol)
                            return std::min(1.0, (double(wlop[c]) -
                                                  double(wcp[c]) - tol) / d);
                        return 1.0;
                    };
                    double px = 1.0, py = 1.0;
                    if (limited) {
                        const bool xm = kap(i - 1, j) > double(tiny);
                        const bool xp = kap(i + 1, j) > double(tiny);
                        const bool ym = kap(i, j - 1) > double(tiny);
                        const bool yp = kap(i, j + 1) > double(tiny);
                        const double ex = gx * double(g.dx);
                        const double ey = gy * double(g.dy);
                        if (xp || !xm) px = std::min(px, lim1(ex));
                        if (xm || !xp) px = std::min(px, lim1(-ex));
                        if (yp || !ym) py = std::min(py, lim1(ey));
                        if (ym || !yp) py = std::min(py, lim1(-ey));
                        // then the diagonal neighbours, on the slopes
                        // already limited: one factor for both, which only
                        // acts where the two excursions add up (each one is
                        // then no larger than their sum: no amplification).
                        // Without it a state extended to a diagonal cell
                        // can leave the bounds by twice the variation
                        // (negative density at the corner of a jet).
                        double pd = 1.0;
                        for (int dj = -1; dj <= 1; dj += 2)
                            for (int di = -1; di <= 1; di += 2)
                                if (kap(i + di, j + dj) > double(tiny))
                                    pd = std::min(pd, lim1(px * ex * di +
                                                           py * ey * dj));
                        px *= pd;
                        py *= pd;
                    }
                    gdx[c] = Real(px * gx);
                    gdy[c] = Real(py * gy);
                }
            }
            grad[g.idx(i, j)] = gr;
        }
    return grad;
}

// FRD'd conservative divergence D (dU/dt) for the whole grid; ghosts must be
// filled by the caller. Uses 2nd-order reconstruction of the face / EB states.
inline std::vector<Cons> cutCellDiv(const Grid& g,
                                    const cutcell::Geometry& geo,
                                    bool limited = true, Real mu = 0) {
    const Real dx = g.dx, dy = g.dy, V = dx * dy;
    const Real tiny = cutcell::kTiny;
    const Real hx = Real(0.5) * dx, hy = Real(0.5) * dy;
    const auto grad = lsqGradients(g, geo, limited);
    const auto kap = [&](int i, int j) { return double(geo.at(i, j).vol); };
    const Real kT = mu > 0 ? heatConductivity(mu) : Real(0);
    const Real c23 = Real(2.0 / 3.0), c43 = Real(4.0 / 3.0);
    std::vector<Cons> dU(g.q.size(), Cons{0, 0, 0, 0});

    // x-faces (boundary faces use constant reconstruction so the ghost flux
    // stays symmetric — otherwise a nonzero-gradient interior cell against a
    // zero-gradient ghost would leak mass at the domain wall)
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG - 1; i < NG + g.nx; ++i) {
            const Real a = geo.at(i, j).apXhi;
            if (a <= tiny) continue;
            const Real ox = (i < NG || i + 1 >= NG + g.nx) ? Real(0) : hx;
            const Prim wL = reconstruct(toPrim(g.at(i, j)),
                                        grad[g.idx(i, j)], ox, 0);
            const Prim wR = reconstruct(toPrim(g.at(i + 1, j)),
                                        grad[g.idx(i + 1, j)], -ox, 0);
            Cons f = (a * dy) * hllcFluxX(wL, wR);
            if (mu > 0) {                          // viscous (Stokes + Fourier)
                const Prim a0 = toPrim(g.at(i, j)), a1 = toPrim(g.at(i + 1, j));
                const PrimGrad& ga = grad[g.idx(i, j)];
                const PrimGrad& gb = grad[g.idx(i + 1, j)];
                const Real ux = (a1.u - a0.u) / dx;          // normal: central
                const Real vx = (a1.v - a0.v) / dx;
                const Real uy = Real(0.5) * (ga.dy.u + gb.dy.u); // tangential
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
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            dU[g.idx(i + 1, j)] = dU[g.idx(i + 1, j)] + f;
        }
    // y-faces
    for (int i = NG; i < NG + g.nx; ++i)
        for (int j = NG - 1; j < NG + g.ny; ++j) {
            const Real a = geo.at(i, j).apYhi;
            if (a <= tiny) continue;
            const Real oy = (j < NG || j + 1 >= NG + g.ny) ? Real(0) : hy;
            const Prim wB = reconstruct(toPrim(g.at(i, j)),
                                        grad[g.idx(i, j)], 0, oy);
            const Prim wT = reconstruct(toPrim(g.at(i, j + 1)),
                                        grad[g.idx(i, j + 1)], 0, -oy);
            Cons f = (a * dx) * hllcFluxY(wB, wT);
            if (mu > 0) {
                const Prim a0 = toPrim(g.at(i, j)), a1 = toPrim(g.at(i, j + 1));
                const PrimGrad& ga = grad[g.idx(i, j)];
                const PrimGrad& gb = grad[g.idx(i, j + 1)];
                const Real uy = (a1.u - a0.u) / dy;          // normal: central
                const Real vy = (a1.v - a0.v) / dy;
                const Real ux = Real(0.5) * (ga.dx.u + gb.dx.u); // tangential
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
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            dU[g.idx(i, j + 1)] = dU[g.idx(i, j + 1)] + f;
        }
    // embedded-boundary (wall) flux, reconstructed to the EB centroid
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            const CellMoments& m = geo.at(i, j);
            if (m.vol <= tiny || m.vol >= Real(1) - tiny || m.eb.area <= tiny)
                continue;
            const Real ox = m.eb.cx - g.xc(i), oy = m.eb.cy - g.yc(j);
            const Prim w = reconstruct(toPrim(g.at(i, j)), grad[g.idx(i, j)],
                                       ox, oy);
            Cons feb = ebWallFlux(w, -m.eb.nx, -m.eb.ny);
            if (mu > 0) {
                // no-slip (u_wall = 0), adiabatic -> no heat / energy flux
                const Real dn = wallProbeDistance(ox, oy, m.eb.nx, m.eb.ny, dx);
                const Prim wp = reconstruct(toPrim(g.at(i, j)),
                                            grad[g.idx(i, j)],
                                            ox + dn * m.eb.nx,
                                            oy + dn * m.eb.ny);
                const Real un = wp.u * m.eb.nx + wp.v * m.eb.ny;
                feb.mx += mu * (wp.u - un * m.eb.nx) / dn; // outward flux
                feb.my += mu * (wp.v - un * m.eb.ny) / dn;
            }
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - m.eb.area * feb;
        }

    // conservative divergence D^c = dU/(kappa V)
    std::vector<Cons> Dc(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            const double k = kap(i, j);
            if (k > double(tiny))
                Dc[g.idx(i, j)] = Real(1.0 / (k * V)) * dU[g.idx(i, j)];
        }
    // hybrid divergence + mass redistribution over the 3x3 fluid neighbourhood
    std::vector<Cons> D(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            const double kc = kap(i, j);
            if (kc <= double(tiny)) continue;
            double sumk = 0;
            Cons wsum{0, 0, 0, 0};
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di) {
                    const double kk = kap(i + di, j + dj);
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
                        if (kap(i + di, j + dj) > double(tiny))
                            D[g.idx(i + di, j + dj)] =
                                D[g.idx(i + di, j + dj)] + dD;
            }
        }
    return D;
}

inline Cons floorState(const Cons& q);   // defined below

// Conservative cut-cell divergence D^c = dU/(kappa V) (1st order), RECORDING
// the aperture-weighted extensive face fluxes (Fx/Fy, indexed by the lower cell
// of each face) for AMR flux-register refluxing. Ghosts must be filled by the
// caller. Dc is returned on the interior (ghost entries are zero).
inline std::vector<Cons> cutCellDc(const Grid& g, const cutcell::Geometry& geo,
                                   std::vector<Cons>& Fx,
                                   std::vector<Cons>& Fy) {
    const Real dx = g.dx, dy = g.dy, V = dx * dy, tiny = cutcell::kTiny;
    const auto kap = [&](int i, int j) { return double(geo.at(i, j).vol); };
    Fx.assign(g.q.size(), Cons{0, 0, 0, 0});
    Fy.assign(g.q.size(), Cons{0, 0, 0, 0});
    std::vector<Cons> dU(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG - 1; i < NG + g.nx; ++i) {
            const Real a = geo.at(i, j).apXhi;
            if (a <= tiny) continue;
            const Cons f = (a * dy) *
                           hllcFluxX(toPrim(g.at(i, j)), toPrim(g.at(i + 1, j)));
            Fx[g.idx(i, j)] = f;
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            dU[g.idx(i + 1, j)] = dU[g.idx(i + 1, j)] + f;
        }
    for (int i = NG; i < NG + g.nx; ++i)
        for (int j = NG - 1; j < NG + g.ny; ++j) {
            const Real a = geo.at(i, j).apYhi;
            if (a <= tiny) continue;
            const Cons f = (a * dx) *
                           hllcFluxY(toPrim(g.at(i, j)), toPrim(g.at(i, j + 1)));
            Fy[g.idx(i, j)] = f;
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            dU[g.idx(i, j + 1)] = dU[g.idx(i, j + 1)] + f;
        }
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            const CellMoments& m = geo.at(i, j);
            if (m.vol <= tiny || m.vol >= Real(1) - tiny || m.eb.area <= tiny)
                continue;
            const Prim w = toPrim(g.at(i, j));
            dU[g.idx(i, j)] =
                dU[g.idx(i, j)] - m.eb.area * ebWallFlux(w, -m.eb.nx, -m.eb.ny);
        }
    std::vector<Cons> Dc(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i)
            if (kap(i, j) > double(tiny))
                Dc[g.idx(i, j)] = Real(1.0 / (kap(i, j) * V)) * dU[g.idx(i, j)];
    return Dc;
}

// 2nd-order conservative cut-cell divergence D^c: least-squares primitive
// gradients reconstructed to the face centres (constant at grid boundaries) and
// the EB centroid, RECORDING the aperture-weighted extensive fluxes (Fx/Fy) for
// AMR reflux. `grad` are the gradients from lsqGradients; ghosts filled by the
// caller. The hybrid divergence + cross-patch FRD is applied afterwards by
// cutCellHybridD (unchanged) — so this is the 2nd-order analogue of cutCellDc.
// `physSides` marks the grid edges that are PHYSICAL walls (constant
// reconstruction there, ox=0, to avoid a wall leak). Default = all four edges
// (single-grid behaviour). An AMR patch passes only its true domain-boundary
// sides, so its sibling seams / coarse-fine edges reconstruct at 2nd order
// (with gradient ghosts filled from siblings). Its bits shifted by
// SideTightShift mark the sides that are tight walls (wall flux: no mass, no
// energy through the face; the viscous flux still reads the ghost cells).
// Thermal option of the embedded wall of a cut cell (mu > 0), carried by its
// moments (`eb.wall`). Isothermal: the wall takes the heat
// k (T_probe - T_wall) / d_n from the gas, T_probe being the temperature at
// the probe point of the traction; imposed flux: it gives Q. Default:
// adiabatic.
inline std::vector<Cons> cutCellDcO2(const Grid& g,
                                     const cutcell::Geometry& geo,
                                     const std::vector<PrimGrad>& grad,
                                     std::vector<Cons>& Fx,
                                     std::vector<Cons>& Fy,
                                     unsigned physSides = SideLeft | SideRight |
                                                          SideBottom | SideTop,
                                     Real mu = 0) {
    const Real dx = g.dx, dy = g.dy, V = dx * dy, tiny = cutcell::kTiny;
    const Real hx = Real(0.5) * dx, hy = Real(0.5) * dy;
    const Real kT = mu > 0 ? heatConductivity(mu) : Real(0);
    const Real c23 = Real(2.0 / 3.0), c43 = Real(4.0 / 3.0);
    const auto kap = [&](int i, int j) { return double(geo.at(i, j).vol); };
    Fx.assign(g.q.size(), Cons{0, 0, 0, 0});
    Fy.assign(g.q.size(), Cons{0, 0, 0, 0});
    std::vector<Cons> dU(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG - 1; i < NG + g.nx; ++i) {
            const Real a = geo.at(i, j).apXhi;
            if (a <= tiny) continue;
            const bool wall = (i < NG && (physSides & SideLeft)) ||
                              (i + 1 >= NG + g.nx && (physSides & SideRight));
            const Real ox = wall ? Real(0) : hx;
            const Prim wL = reconstruct(toPrim(g.at(i, j)),
                                        grad[g.idx(i, j)], ox, 0);
            const Prim wR = reconstruct(toPrim(g.at(i + 1, j)),
                                        grad[g.idx(i + 1, j)], -ox, 0);
            const unsigned tight = physSides >> SideTightShift;
            Cons f = (a * dy) *
                     (i < NG && (tight & SideLeft)
                          ? wallFluxX(wR, -wR.u)
                          : i + 1 >= NG + g.nx && (tight & SideRight)
                                ? wallFluxX(wL, wL.u)
                                : hllcFluxX(wL, wR));
            if (mu > 0) { // Stokes + Fourier
                const Prim a0 = toPrim(g.at(i, j)), a1 = toPrim(g.at(i + 1, j));
                const PrimGrad& ga = grad[g.idx(i, j)];
                const PrimGrad& gb = grad[g.idx(i + 1, j)];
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
            Fx[g.idx(i, j)] = f;
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            dU[g.idx(i + 1, j)] = dU[g.idx(i + 1, j)] + f;
        }
    for (int i = NG; i < NG + g.nx; ++i)
        for (int j = NG - 1; j < NG + g.ny; ++j) {
            const Real a = geo.at(i, j).apYhi;
            if (a <= tiny) continue;
            const bool wall = (j < NG && (physSides & SideBottom)) ||
                              (j + 1 >= NG + g.ny && (physSides & SideTop));
            const Real oy = wall ? Real(0) : hy;
            const Prim wB = reconstruct(toPrim(g.at(i, j)),
                                        grad[g.idx(i, j)], 0, oy);
            const Prim wT = reconstruct(toPrim(g.at(i, j + 1)),
                                        grad[g.idx(i, j + 1)], 0, -oy);
            const unsigned tight = physSides >> SideTightShift;
            Cons f = (a * dx) *
                     (j < NG && (tight & SideBottom)
                          ? wallFluxY(wT, -wT.v)
                          : j + 1 >= NG + g.ny && (tight & SideTop)
                                ? wallFluxY(wB, wB.v)
                                : hllcFluxY(wB, wT));
            if (mu > 0) {
                const Prim a0 = toPrim(g.at(i, j)), a1 = toPrim(g.at(i, j + 1));
                const PrimGrad& ga = grad[g.idx(i, j)];
                const PrimGrad& gb = grad[g.idx(i, j + 1)];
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
            Fy[g.idx(i, j)] = f;
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - f;
            dU[g.idx(i, j + 1)] = dU[g.idx(i, j + 1)] + f;
        }
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            const CellMoments& m = geo.at(i, j);
            if (m.vol <= tiny || m.vol >= Real(1) - tiny || m.eb.area <= tiny)
                continue;
            const Real ox = m.eb.cx - g.xc(i), oy = m.eb.cy - g.yc(j);
            const Prim w = reconstruct(toPrim(g.at(i, j)), grad[g.idx(i, j)],
                                       ox, oy);
            Cons feb = ebWallFlux(w, -m.eb.nx, -m.eb.ny);
            if (mu > 0) { // no-slip EB traction (adiabatic)
                const Real dn = wallProbeDistance(ox, oy, m.eb.nx, m.eb.ny, dx);
                const Prim wp = reconstruct(toPrim(g.at(i, j)),
                                            grad[g.idx(i, j)],
                                            ox + dn * m.eb.nx,
                                            oy + dn * m.eb.ny);
                const Real un = wp.u * m.eb.nx + wp.v * m.eb.ny;
                feb.mx += mu * (wp.u - un * m.eb.nx) / dn;
                feb.my += mu * (wp.v - un * m.eb.ny) / dn;
                const WallHeat& h = m.eb.wall;
                if (h.kind == 1) // heat leaving the gas for the wall
                    feb.E += kT * (wp.p / wp.rho - h.value) / dn;
                else if (h.kind == 2)
                    feb.E -= h.value;
            }
            dU[g.idx(i, j)] = dU[g.idx(i, j)] - m.eb.area * feb;
        }
    std::vector<Cons> Dc(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i)
            if (kap(i, j) > double(tiny))
                Dc[g.idx(i, j)] = Real(1.0 / (kap(i, j) * V)) * dU[g.idx(i, j)];
    return Dc;
}

// HLLC flux along the unit direction (nx, ny), left state behind it.
inline Cons hllcFluxN(const Prim& L, const Prim& R, Real nx, Real ny) {
    const Prim l{L.rho, L.u * nx + L.v * ny, L.v * nx - L.u * ny, L.p};
    const Prim r{R.rho, R.u * nx + R.v * ny, R.v * nx - R.u * ny, R.p};
    const Cons f = hllcFluxX(l, r);
    return Cons{f.rho, f.mx * nx - f.my * ny, f.mx * ny + f.my * nx, f.E};
}

// Injection through pieces of the embedded boundary (cutcell::InjCell), as a
// correction of the conservative divergence D^c of cutCellDcO2 (apply it
// before the ghost exchange and the hybrid divergence). In each listed cell
// the wall term the divergence already holds (the whole EB, state
// reconstructed at its centroid) is taken back, the wall that remains (EB
// vector minus the injecting vector) is put again with the same state, and
// the injecting piece gets the HLLC flux between the cell and the injected
// state `inj` — the treatment of a domain `inflow` side: exact upwind flux
// when the jet is supersonic, a Riemann problem otherwise. `state(i, j)` is
// the conserved state, `gradAt(i, j)` its PrimGrad. The viscous wall traction
// is left on the whole EB.
// Ignition ramp of an injected state: primitive blend from `from` (t <= 0) to
// `to` (t >= T) with the C2 quintic 10a^3 - 15a^4 + 6a^5 (a = t/T) — the one
// of the moving-body start. T <= 0: `to` at once (impulsive start).
inline Prim injectRamp(const Prim& from, const Prim& to, double t, double T) {
    if (!(T > 0) || t >= T) return to;
    if (t <= 0) return from;
    const double a = t / T;
    const Real s = Real(a * a * a * (10 - 15 * a + 6 * a * a));
    return Prim{from.rho + s * (to.rho - from.rho), from.u + s * (to.u - from.u),
                from.v + s * (to.v - from.v), from.p + s * (to.p - from.p)};
}

template <class StateAt, class GradAt, class XC, class YC>
inline void injectDcO2(const cutcell::Geometry& geo, Real dx, Real dy,
                       StateAt&& state, GradAt&& gradAt, XC&& xc, YC&& yc,
                       const std::vector<cutcell::InjCell>& cells,
                       const Prim& inj, Cons* Dc) {
    const Real tiny = cutcell::kTiny, V = dx * dy;
    for (const cutcell::InjCell& c : cells) {
        const CellMoments& m = geo.at(c.i, c.j);
        const Real L = std::hypot(c.ax, c.ay);
        if (m.vol <= tiny || L <= tiny * dx) continue;
        const Prim wc = toPrim(state(c.i, c.j));
        Cons d{0, 0, 0, 0};
        if (m.vol < Real(1) - tiny && m.eb.area > tiny) {
            const Prim w = reconstruct(wc, gradAt(c.i, c.j),
                                       m.eb.cx - xc(c.i), m.eb.cy - yc(c.j));
            d = m.eb.area * ebWallFlux(w, -m.eb.nx, -m.eb.ny);
            const Real wx = m.eb.area * m.eb.nx - c.ax;
            const Real wy = m.eb.area * m.eb.ny - c.ay;
            const Real wl = std::hypot(wx, wy);
            if (wl > Real(1e-5) * dx)
                d = d - wl * ebWallFlux(w, -wx / wl, -wy / wl);
        }
        // flux leaving the cell through the piece (outward normal -a/L)
        d = d - L * hllcFluxN(wc, inj, -c.ax / L, -c.ay / L);
        const std::size_t id = std::size_t(c.j) * geo.totx + c.i;
        Dc[id] = Dc[id] + Real(1.0 / (double(m.vol) * V)) * d;
    }
}
// Grid overload (CPU classes).
inline void injectDcO2(const Grid& g, const cutcell::Geometry& geo,
                       const std::vector<PrimGrad>& grad,
                       const std::vector<cutcell::InjCell>& cells,
                       const Prim& inj, std::vector<Cons>& Dc) {
    if (cells.empty()) return;
    injectDcO2(geo, g.dx, g.dy,
               [&](int i, int j) { return g.at(i, j); },
               [&](int i, int j) { return grad[g.idx(i, j)]; },
               [&](int i) { return g.xc(i); }, [&](int j) { return g.yc(j); },
               cells, inj, Dc.data());
}

// Hybrid divergence D^hyb = kappa D^c + (1-kappa) D^nc plus flux
// redistribution over the 3x3 fluid neighbourhood. Dc must be supplied with
// its GHOSTS FILLED (from same-level neighbours) so cut cells touching a patch
// boundary see the neighbour's divergence. The returned D holds, in its GHOST
// cells, the redistribution destined for the neighbour that owns them — a
// composite caller must scatter those into the owning grid to stay
// conservative (a single-grid caller simply drops them, as before).
inline std::vector<Cons> cutCellHybridD(const Grid& g,
                                        const cutcell::Geometry& geo,
                                        const std::vector<Cons>& Dc) {
    const Real tiny = cutcell::kTiny;
    const auto kap = [&](int i, int j) { return double(geo.at(i, j).vol); };
    std::vector<Cons> D(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            const double kc = kap(i, j);
            if (kc <= double(tiny)) continue;
            double sumk = 0;
            Cons wsum{0, 0, 0, 0};
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di) {
                    const double kk = kap(i + di, j + dj);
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
                        if (kap(i + di, j + dj) > double(tiny))
                            D[g.idx(i + di, j + dj)] =
                                D[g.idx(i + di, j + dj)] + dD;
            }
        }
    return D;
}

// Positivity-floored forward-Euler update of the fluid cells from a divergence.
inline void applyCutUpdate(Grid& g, const cutcell::Geometry& geo,
                           const std::vector<Cons>& D, Real dt) {
    const Real tiny = cutcell::kTiny;
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i)
            if (double(geo.at(i, j).vol) > double(tiny))
                g.at(i, j) = floorState(g.at(i, j) + dt * D[g.idx(i, j)]);
}

// 1st-order forward-Euler cut-cell step that RECORDS the aperture-weighted
// extensive face fluxes (Fx/Fy) for AMR flux-register refluxing. FRD +
// positivity floor applied. Ghosts filled by the caller's `fill`. Single-grid
// convenience: the redistribution that lands in ghost cells is dropped (there
// is no neighbouring grid to receive it).
template <class Fill>
inline void cutCellStepFluxed(Grid& g, const cutcell::Geometry& geo, Real dt,
                              Fill fill, std::vector<Cons>& Fx,
                              std::vector<Cons>& Fy) {
    fill(g);
    const std::vector<Cons> Dc = cutCellDc(g, geo, Fx, Fy);
    const std::vector<Cons> D = cutCellHybridD(g, geo, Dc);
    applyCutUpdate(g, geo, D, dt);
}

// positivity-preserving state (resets near-vacuum / runaway slivers).
inline Cons floorState(const Cons& q) {
    Prim w = toPrim(q);
    const Real SPEED_CAP = Real(50);
    const bool bad = !(w.rho >= RHO_FLOOR) || !std::isfinite(double(w.p)) ||
                     !std::isfinite(double(w.u)) ||
                     !std::isfinite(double(w.v)) ||
                     std::hypot(w.u, w.v) > SPEED_CAP;
    if (bad) { w.rho = RHO_FLOOR; w.u = 0; w.v = 0; w.p = P_FLOOR; return toCons(w); }
    if (w.p < P_FLOOR) { w.p = P_FLOOR; return toCons(w); }
    return q;
}

// One SSP-RK2 cut-cell step. `fill(Grid&)` applies the boundary conditions;
// it is called before each stage (covered cells stay frozen).
template <class Fill>
inline void stepCutCell(Grid& g, const cutcell::Geometry& geo, Real dt,
                        Fill fill, bool limited = true, Real mu = 0) {
    const Real tiny = cutcell::kTiny;
    const auto kap = [&](int i, int j) { return double(geo.at(i, j).vol); };

    fill(g);
    const std::vector<Cons> D1 = cutCellDiv(g, geo, limited, mu);
    Grid g1 = g;                                   // stage-1 state (U1)
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i)
            if (kap(i, j) > double(tiny))
                g1.at(i, j) = floorState(g.at(i, j) + dt * D1[g.idx(i, j)]);

    fill(g1);
    const std::vector<Cons> D2 = cutCellDiv(g1, geo, limited, mu);
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i)
            if (kap(i, j) > double(tiny)) {
                const Cons un = g.at(i, j);
                const Cons u1 = g1.at(i, j);
                g.at(i, j) = floorState(Real(0.5) * un +
                                        Real(0.5) * (u1 + dt * D2[g.idx(i, j)]));
            }
}

} // namespace mm
