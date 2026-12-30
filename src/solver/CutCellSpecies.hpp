// Two gases with moving cut cells — the two-gas model of Muscl2DSpecies.hpp
// (phi = rho*Y conserved, EOS closed on an ADVECTED Gamma = 1/(gamma-1))
// written on the moving cut-cell balance of CutCellMoving.hpp, viscous terms
// included (mu > 0: cf. rateG).
//
//   phi   : a conserved quantity like the mass. Its face flux is the HLLC
//           mass flux times the upwinded face Y, nothing crosses a wall, an
//           injecting piece brings the composition of what it blows, and it
//           goes through the same extensive balance, redistribution and
//           hand-over of the covered cells as the mass. Where Y is uniform
//           (and what is blown has that Y) phi stays rho*Y to rounding.
//   Gamma : dGamma/dt + u . grad Gamma = 0, in flux-difference form with the
//           HLLC contact speeds s_f (Shyue / Johnsen & Colonius):
//             R = - sum_faces abar_f A_f s_f (Gamma_f - Gamma_cell) ,
//           Gamma_f upwinded by s_f. The wall brings nothing (its Gamma is
//           the one of the cell). It is carried as the balance of kappa
//           Gamma it is equivalent to,
//             kappa1 V Gamma^{n+1} = kappa0 V Gamma^n + dt [ R
//                                    + Gamma_cell A_EB w . n_out ] ,
//           the last term being Gamma times the volume the wall frees:
//           with the Gamma of the start of the step it cancels the change
//           of kappa (GCL) and R / (kappa1 V) is left; written this way the
//           two stages of the 2nd-order step see the same volume change as
//           the energy does, and a uniform pressure stays uniform in the
//           cells a wall sweeps while an interface sits in them. The rate
//           then goes through everything the energy goes through — the
//           hybrid redistribution of the small cells, the hand-over of what
//           is left in a covered cell — so that E = p Gamma + kinetic keeps
//           the same p (uniform Gamma: untouched).
//
// The scalar rates travel packed in a Cons, {phi, Gamma, 0, 0}, so the
// exchanges between the patches of a level are the ones of the state.
// 2nd order: Y and Gamma are reconstructed along the axes with the MC slope
// over the fluid cells of the stage (no slope next to a wall or a physical
// side); the state keeps its least-squares gradients, taken on the
// primitives of each cell's own Gamma.
#pragma once

#include "core/Boundary.hpp"
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "numerics/Limiter.hpp"
#include "physics/TwoGas.hpp"
#include "solver/CutCell2D.hpp"
#include "solver/CutCellMoving.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace mm {

inline Cons ebMovingWallFluxG(const Prim& w, Real nox, Real noy, Real wx,
                              Real wy, Real gam) {
    const Real un = (w.u - wx) * nox + (w.v - wy) * noy;
    const Real ps = wallPressureG(w, un, gam);
    return Cons{0, ps * nox, ps * noy, ps * (wx * nox + wy * noy)};
}
// HLLC along the unit direction (nx, ny), one gamma per side; `ss`: contact
// speed along it.
inline Cons hllcFluxNG(const Prim& L, Real gL, const Prim& R, Real gR, Real nx,
                       Real ny, Real* ss = nullptr) {
    const Prim l{L.rho, L.u * nx + L.v * ny, L.v * nx - L.u * ny, L.p};
    const Prim r{R.rho, R.u * nx + R.v * ny, R.v * nx - R.u * ny, R.p};
    const Cons f = hllcFluxXG(l, gL, r, gR, ss);
    return Cons{f.rho, f.mx * nx - f.my * ny, f.mx * ny + f.my * nx, f.E};
}
// floorState (CutCell2D.hpp) with the Gamma of the cell.
inline Cons floorStateG(const Cons& q, Real G) {
    Prim w = toPrimG(q, G);
    const Real SPEED_CAP = Real(50);
    const bool bad = !(q.rho >= RHO_FLOOR) || !std::isfinite(double(w.p)) ||
                     !std::isfinite(double(w.u)) ||
                     !std::isfinite(double(w.v)) ||
                     std::hypot(w.u, w.v) > SPEED_CAP;
    if (bad) return toConsG(Prim{RHO_FLOOR, 0, 0, P_FLOOR}, G);
    const Real ke = Real(0.5) * w.rho * (w.u * w.u + w.v * w.v);
    if ((q.E - ke) / G < P_FLOOR) { w.p = P_FLOOR; return toConsG(w, G); }
    return q;
}

namespace moving {

// Bounds kept on Gamma and on Y. The redistribution of the small cells is
// not monotone (it is not for the density either): next to an interface a
// small cell may end a little outside the two gases. Clipping it there would
// break what makes the pressure right — E and Gamma going through the same
// linear operations — and a clipped face value would feed the excursion
// instead of carrying it away. So the bounds are only a guard, half the gap
// between the two gases beyond each of them (Gamma kept positive).
struct ScalarBounds {
    Real Glo, Ghi, Ylo = Real(-0.5), Yhi = Real(1.5);
    explicit ScalarBounds(const GasPair& gas) {
        const Real a = std::min(gas.Gamma(0), gas.Gamma(1));
        const Real b = std::max(gas.Gamma(0), gas.Gamma(1));
        Glo = std::max(a - Real(0.5) * (b - a), Real(0.5) * a);
        Ghi = b + Real(0.5) * (b - a);
    }
};

// extend (CutCellMoving.hpp) for two gases: the cell gets the kappa-weighted
// mean of its fluid neighbours for the state and for Gamma (a uniform
// pressure at rest stays uniform: E = p Gamma), the mass-weighted mean for Y.
// `phiAt(id)` / `GmAt(id)`: references to the scalars of a cell, wherever
// they are stored (two arrays on the CPU, one packed buffer on the GPU).
template <class Gr, class GradAt, class Which, class PhiAt, class GmAt>
inline bool extendGWith(Gr& g, const cutcell::MovingGeometry& M,
                        const cutcell::Geometry& geo, bool o2, GradAt gradAt,
                        Which which, PhiAt phiAt, GmAt GmAt_) {
    const double tiny = 1e-9;
    struct Fresh { std::size_t id; Cons q; Real phi, G; };
    std::vector<Fresh> fresh;
    for (int j = 0; j < g.toty(); ++j)
        for (int i = 0; i < g.totx(); ++i) {
            if (!which(i, j)) continue;
            if (double(geo.at(i, j).vol) > tiny || !alive(M, i, j)) continue;
            for (int r = 1; r <= 2; ++r) {
                double sw = 0, sp = 0, sr = 0, sg = 0;
                Cons acc{0, 0, 0, 0};
                for (int dj = -r; dj <= r; ++dj)
                    for (int di = -r; di <= r; ++di) {
                        const int a = i + di, b = j + dj;
                        if (a < 0 || a >= g.totx() || b < 0 || b >= g.toty())
                            continue;
                        const double kk = double(geo.at(a, b).vol);
                        if (kk <= tiny) continue;
                        const std::size_t n = g.idx(a, b);
                        const Real Gn = GmAt_(n);
                        sw += kk;
                        sp += kk * double(phiAt(n));
                        sr += kk * double(g.q[n].rho);
                        sg += kk * double(Gn);
                        if (o2) {
                            const Prim w = reconstruct(
                                toPrimG(g.q[n], Gn), gradAt(n),
                                g.xc(i) - g.xc(a), g.yc(j) - g.yc(b));
                            acc = acc + Real(kk) * (w.rho > RHO_FLOOR &&
                                                            w.p > P_FLOOR
                                                        ? toConsG(w, Gn)
                                                        : g.q[n]);
                        } else {
                            acc = acc + Real(kk) * g.q[n];
                        }
                    }
                if (sw > 0) {
                    const Cons q = Real(1.0 / sw) * acc;
                    const double Y = sr > 0 ? sp / sr : 0.0;
                    fresh.push_back({g.idx(i, j), q, Real(double(q.rho) * Y),
                                     Real(sg / sw)});
                    break;
                }
            }
        }
    for (const Fresh& f : fresh) {
        g.q[f.id] = f.q;
        phiAt(f.id) = f.phi;
        GmAt_(f.id) = f.G;
    }
    return !fresh.empty();
}
template <class Which>
inline bool extendG(Grid& g, std::vector<Real>& phi, std::vector<Real>& Gm,
                    const cutcell::MovingGeometry& M,
                    const cutcell::Geometry& geo,
                    const std::vector<PrimGrad>* grad, Which which) {
    return extendGWith(
        g, M, geo, grad != nullptr,
        [&](std::size_t id) { return (*grad)[id]; }, which,
        [&](std::size_t id) -> Real& { return phi[id]; },
        [&](std::size_t id) -> Real& { return Gm[id]; });
}

// Face registers of Gamma for the coarse-fine coupling. Gamma is advected,
// not conserved: a face of contact flux s = aperture * length * contact
// speed and of upwinded face value Gf gives -s (Gf - Gamma) to its lower
// cell and +s (Gf - Gamma) to the upper one. `sgx/sgy` hold s Gf and
// `sx/sy` hold s, indexed by the lower cell as the fluxes are.
struct GammaFaces {
    std::vector<Real> sgx, sgy, sx, sy;
    void average(const GammaFaces& o) {
        const auto avg = [](std::vector<Real>& a, const std::vector<Real>& b) {
            for (std::size_t i = 0; i < a.size(); ++i)
                a[i] = Real(0.5) * (a[i] + b[i]);
        };
        avg(sgx, o.sgx); avg(sgy, o.sgy); avg(sx, o.sx); avg(sy, o.sy);
    }
};

// rate (CutCellMoving.hpp) for two gases, Euler. Returns the extensive rate
// of the state; `dS` gets the one of the scalars, {phi, Gamma (the advective
// sum R above), 0, 0}. Fpx/Fpy (optional): extensive species face fluxes,
// indexed by the lower cell, for the flux registers.
inline std::vector<Cons> rateG(const Grid& g, const std::vector<Real>& phi,
                               const std::vector<Real>& Gm, const GasPair& gas,
                               const cutcell::MovingGeometry& M,
                               const cutcell::Geometry& geo,
                               const std::vector<PrimGrad>* gradIn,
                               unsigned physSides, std::vector<Cons>* Fx,
                               std::vector<Cons>* Fy, std::vector<Real>* Fpx,
                               std::vector<Real>* Fpy, std::vector<Cons>& dS,
                               double& power, Real mu = 0,
                               const GasTransport* tr = nullptr,
                               bool weno = false,
                               GammaFaces* Fg = nullptr) {
    const bool o2 = gradIn != nullptr;
    // `tr`: the gases have their own viscosity, Prandtl number and gas
    // constant (cf. GasTransport and addViscousFluxes): T = p / (rho R(Y)),
    // viscosity and conductivity of a face = means of its two cells, those
    // of the cell at the wall.
    const auto Yc = [&](std::size_t id) {
        return GasTransport::Yof(phi[id], g.q[id].rho);
    };
    // mu > 0 (needs the gradients): the viscous terms of moving::rate, with
    // the pressure of each cell's own Gamma and the conductivity
    // mu (1 + Gamma) / Pr of the gas (mean Gamma of the two cells of a face,
    // Gamma of the cell at the wall); nothing for phi and Gamma
    const bool visc = mu > 0 && o2;
    const Real c23 = Real(2.0 / 3.0), c43 = Real(4.0 / 3.0);
    const Real dx = g.dx, dy = g.dy, tiny = Real(1e-9);
    const Real hx = Real(0.5) * dx, hy = Real(0.5) * dy;
    const ScalarBounds B(gas);
    const Real Gmin = B.Glo, Gmax = B.Ghi;
    const unsigned tight = physSides >> SideTightShift;
    const auto ax = [&](int i, int j) -> Real {
        if (!alive(M, i, j) || !alive(M, i + 1, j)) return 0;
        return M.avg.at(i, j).apXhi;
    };
    const auto ay = [&](int i, int j) -> Real {
        if (!alive(M, i, j) || !alive(M, i, j + 1)) return 0;
        return M.avg.at(i, j).apYhi;
    };
    const auto state = [&](int i, int j, Real ox, Real oy) {
        const std::size_t id = g.idx(i, j);
        const Prim w = toPrimG(g.q[id], Gm[id]);
        return o2 ? reconstruct(w, (*gradIn)[id], ox, oy) : w;
    };
    const auto Yof = [&](int i, int j) {
        const std::size_t id = g.idx(i, j);
        return std::clamp(phi[id] / std::max(g.q[id].rho, RHO_FLOOR), B.Ylo,
                          B.Yhi);
    };
    const auto Gof = [&](int i, int j) { return Gm[g.idx(i, j)]; };
    const auto fluid = [&](int i, int j) {
        return i >= 0 && i < g.totx() && j >= 0 && j < g.toty() &&
               geo.at(i, j).vol > tiny;
    };
    // MC slope of a scalar along (di, dj), over fluid cells only
    const auto slope = [&](auto&& val, int i, int j, int di, int dj) -> Real {
        if (!o2 || !fluid(i, j) || !fluid(i - di, j - dj) ||
            !fluid(i + di, j + dj))
            return 0;
        const Real c = val(i, j);
        return mcSlope(c - val(i - di, j - dj), val(i + di, j + dj) - c);
    };
    if (Fx) Fx->assign(g.q.size(), Cons{0, 0, 0, 0});
    if (Fy) Fy->assign(g.q.size(), Cons{0, 0, 0, 0});
    if (Fpx) Fpx->assign(g.q.size(), 0);
    if (Fpy) Fpy->assign(g.q.size(), 0);
    if (Fg) {
        Fg->sgx.assign(g.q.size(), 0); Fg->sgy.assign(g.q.size(), 0);
        Fg->sx.assign(g.q.size(), 0); Fg->sy.assign(g.q.size(), 0);
    }
    dS.assign(g.q.size(), Cons{0, 0, 0, 0});

    std::vector<Cons> dU(g.q.size(), Cons{0, 0, 0, 0});
    // one face between the cells (i,j) and (i+di,j+dj), aperture*length `al`
    // `tw`: the face lies on a tight wall of the domain, the ghost cell
    // being the lower one (-1) or the upper one (+1): wall pressure of the
    // interior state with its own gamma, nothing else (as moving::rate)
    const auto face = [&](int i, int j, int di, int dj, Real al, bool wall,
                          int tw, std::vector<Cons>* F,
                          std::vector<Real>* Fp) {
        const int i1 = i + di, j1 = j + dj;
        const std::size_t a = g.idx(i, j), b = g.idx(i1, j1);
        const Real o = wall ? Real(0) : (di ? hx : hy);
        const Real h = wall ? Real(0) : Real(0.5);
        // WENO5 away from the bodies (cf. moving::wenoFace): the two states,
        // Y and Gamma of the face from the six whole cells along its normal
        const bool w5 = weno && !wall && tw == 0 && wenoFace(M, i, j, di, dj);
        Real YL, YR, GL, GR;
        Prim wL5{}, wR5{};
        if (w5) {
            using wenodetail::weno5;
            wenoStates(
                [&](int ii, int jj) {
                    const std::size_t c = g.idx(ii, jj);
                    return toPrimG(g.q[c], Gm[c]);
                },
                i, j, di, dj, wL5, wR5);
            Real Yc[6], Gc[6];
            for (int k = 0; k < 6; ++k) {
                Yc[k] = Yof(i + (k - 2) * di, j + (k - 2) * dj);
                Gc[k] = Gof(i + (k - 2) * di, j + (k - 2) * dj);
            }
            YL = std::clamp(weno5(Yc[0], Yc[1], Yc[2], Yc[3], Yc[4]), B.Ylo,
                            B.Yhi);
            YR = std::clamp(weno5(Yc[5], Yc[4], Yc[3], Yc[2], Yc[1]), B.Ylo,
                            B.Yhi);
            GL = std::clamp(weno5(Gc[0], Gc[1], Gc[2], Gc[3], Gc[4]), Gmin,
                            Gmax);
            GR = std::clamp(weno5(Gc[5], Gc[4], Gc[3], Gc[2], Gc[1]), Gmin,
                            Gmax);
        } else {
            YL = Yof(i, j) + h * slope(Yof, i, j, di, dj);
            YR = Yof(i1, j1) - h * slope(Yof, i1, j1, di, dj);
            GL = std::clamp(Gm[a] + h * slope(Gof, i, j, di, dj), Gmin, Gmax);
            GR = std::clamp(Gm[b] - h * slope(Gof, i1, j1, di, dj), Gmin,
                            Gmax);
        }
        Real ss = 0;
        Cons f;
        if (w5) {
            f = al * (di ? hllcFluxXG(wL5, 1 + 1 / GL, wR5, 1 + 1 / GR, &ss)
                         : hllcFluxYG(wL5, 1 + 1 / GL, wR5, 1 + 1 / GR, &ss));
        } else if (tw != 0) {
            const Prim w = tw > 0 ? state(i, j, di ? o : 0, di ? 0 : o)
                                  : state(i1, j1, di ? -o : 0, di ? 0 : -o);
            const Real un = di ? w.u : w.v;
            const Real ps = al * wallPressureG(w, tw > 0 ? un : -un,
                                               1 + 1 / (tw > 0 ? GL : GR));
            f = di ? Cons{0, ps, 0, 0} : Cons{0, 0, ps, 0};
        } else {
            f = al * (di ? hllcFluxXG(state(i, j, o, 0), 1 + 1 / GL,
                                      state(i1, j1, -o, 0), 1 + 1 / GR, &ss)
                         : hllcFluxYG(state(i, j, 0, o), 1 + 1 / GL,
                                      state(i1, j1, 0, -o), 1 + 1 / GR, &ss));
        }
        const Real fp = f.rho * (f.rho > 0 ? YL : YR);
        const Real s = al * ss, Gf = ss > 0 ? GL : GR;
        if (visc) { // Stokes + Fourier (as moving::rate)
            const Prim a0 = toPrimG(g.q[a], Gm[a]), a1 = toPrimG(g.q[b], Gm[b]);
            const PrimGrad& ga = (*gradIn)[a];
            const PrimGrad& gb = (*gradIn)[b];
            const Real kT =
                tr ? Real(0.5) * (tr->k(Yc(a), Gm[a]) + tr->k(Yc(b), Gm[b]))
                   : heatConductivityG(mu, Real(0.5) * (Gm[a] + Gm[b]));
            const Real mf =
                tr ? Real(0.5) * (tr->mu(Yc(a)) + tr->mu(Yc(b))) : mu;
            const Real T0 = tr ? a0.p / (a0.rho * tr->R(Yc(a)))
                               : a0.p / a0.rho;
            const Real T1 = tr ? a1.p / (a1.rho * tr->R(Yc(b)))
                               : a1.p / a1.rho;
            const Real ub = Real(0.5) * (a0.u + a1.u);
            const Real vb = Real(0.5) * (a0.v + a1.v);
            if (di) {
                const Real ux = (a1.u - a0.u) / dx, vx = (a1.v - a0.v) / dx;
                const Real uy = Real(0.5) * (ga.dy.u + gb.dy.u);
                const Real vy = Real(0.5) * (ga.dy.v + gb.dy.v);
                const Real txx = mf * (c43 * ux - c23 * vy);
                const Real txy = mf * (uy + vx);
                const Real Tx = (T1 - T0) / dx;
                f.mx -= al * txx;
                f.my -= al * txy;
                f.E -= al * (ub * txx + vb * txy + kT * Tx);
            } else {
                const Real uy = (a1.u - a0.u) / dy, vy = (a1.v - a0.v) / dy;
                const Real ux = Real(0.5) * (ga.dx.u + gb.dx.u);
                const Real vx = Real(0.5) * (ga.dx.v + gb.dx.v);
                const Real txy = mf * (uy + vx);
                const Real tyy = mf * (c43 * vy - c23 * ux);
                const Real Ty = (T1 - T0) / dy;
                f.mx -= al * txy;
                f.my -= al * tyy;
                f.E -= al * (ub * txy + vb * tyy + kT * Ty);
            }
        }
        if (F) (*F)[a] = f;
        if (Fp) (*Fp)[a] = fp;
        if (Fg) {
            (di ? Fg->sgx : Fg->sgy)[a] = s * Gf;
            (di ? Fg->sx : Fg->sy)[a] = s;
        }
        dU[a] = dU[a] - f;
        dU[b] = dU[b] + f;
        dS[a].rho -= fp;
        dS[b].rho += fp;
        dS[a].mx -= s * (Gf - Gm[a]);
        dS[b].mx += s * (Gf - Gm[b]);
    };
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG - 1; i < NG + g.nx; ++i) {
            const Real a = ax(i, j);
            if (a <= tiny) continue;
            const bool wall = (i < NG && (physSides & SideLeft)) ||
                              (i + 1 >= NG + g.nx && (physSides & SideRight));
            const int tw = i < NG && (tight & SideLeft)
                               ? -1
                               : i + 1 >= NG + g.nx && (tight & SideRight);
            face(i, j, 1, 0, a * dy, wall, tw, Fx, Fpx);
        }
    for (int i = NG; i < NG + g.nx; ++i)
        for (int j = NG - 1; j < NG + g.ny; ++j) {
            const Real a = ay(i, j);
            if (a <= tiny) continue;
            const bool wall = (j < NG && (physSides & SideBottom)) ||
                              (j + 1 >= NG + g.ny && (physSides & SideTop));
            const int tw = j < NG && (tight & SideBottom)
                               ? -1
                               : j + 1 >= NG + g.ny && (tight & SideTop);
            face(i, j, 0, 1, a * dx, wall, tw, Fy, Fpy);
        }
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            if (!alive(M, i, j)) continue;
            const double sx =
                (double(ax(i, j)) - double(ax(i - 1, j))) * double(dy);
            const double sy =
                (double(ay(i, j)) - double(ay(i, j - 1))) * double(dx);
            const double A = std::hypot(sx, sy);
            if (A <= double(tiny) * double(dx)) continue;
            const Real nox = Real(-sx / A), noy = Real(-sy / A);
            const CellMoments& m = geo.at(i, j);
            const bool cut = m.vol > tiny && m.eb.area > tiny * dx;
            const std::size_t id = g.idx(i, j);
            const Prim w = cut ? state(i, j, m.eb.cx - g.xc(i),
                                       m.eb.cy - g.yc(j))
                               : toPrimG(g.q[id], Gm[id]);
            const Real wx = M.wx[id], wy = M.wy[id];
            Cons fw = ebMovingWallFluxG(w, nox, noy, wx, wy, 1 + 1 / Gm[id]);
            Real heat = 0; // heat flux from the gas to the wall
            if (visc) { // no-slip traction, its work, thermal option
                const Real ox = m.eb.cx - g.xc(i), oy = m.eb.cy - g.yc(j);
                const Real dn = cut ? wallProbeDistance(ox, oy, -nox, -noy, dx)
                                    : Real(0.5) * dx;
                const Prim wp = cut ? state(i, j, ox - dn * nox, oy - dn * noy)
                                    : w;
                const Real ru = wp.u - wx, rv = wp.v - wy;
                const Real rn = ru * nox + rv * noy;
                const Real Yw = tr ? Yc(id) : Real(0);
                const Real mw = tr ? tr->mu(Yw) : mu;
                const Real tx = mw * (ru - rn * nox) / dn;
                const Real ty = mw * (rv - rn * noy) / dn;
                fw.mx += tx;
                fw.my += ty;
                fw.E += tx * wx + ty * wy;
                if (!M.wall.empty()) {
                    const WallHeat& h = M.wall[id];
                    if (h.kind == 1)
                        heat = tr ? tr->k(Yw, Gm[id]) *
                                        (wp.p / (wp.rho * tr->R(Yw)) -
                                         h.value) / dn
                                  : heatConductivityG(mu, Gm[id]) *
                               (wp.p / wp.rho - h.value) / dn;
                    else if (h.kind == 2)
                        heat = -h.value;
                }
            }
            const Cons f = Real(A) * fw;
            dU[id] = dU[id] - f;
            power -= double(f.E);
            dU[id].E -= Real(A) * heat;
            // Gamma times the volume the wall frees (see the header)
            dS[id].mx += Gm[id] * Real(A) * (M.wx[id] * nox + M.wy[id] * noy);
        }
    return dU;
}

// inject (CutCellMoving.hpp) for two gases: `inj` (in the frame of the wall)
// is a gas of mass fraction `Yinj`. `state(i, j)`, `gradAt(i, j)`,
// `phiAt(id)`, `GmAt(id)`: the fields, wherever they are stored.
template <class StateAt, class GradAt, class XC, class YC, class PhiAt,
          class GmAt>
inline void injectGWith(const cutcell::MovingGeometry& M,
                        const cutcell::Geometry& geo, Real dx, Real dy,
                        bool o2, StateAt&& state, GradAt&& gradAt, XC&& xc,
                        YC&& yc, PhiAt&& phiAt, GmAt&& GmAt_,
                        const GasPair& gas,
                        const std::vector<cutcell::InjCell>& cells,
                        const Prim& inj, Real Yinj, Cons* dU, Cons* dS) {
    const Real tiny = Real(1e-9);
    const Real Ginj = gas.Gamma(Yinj);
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
        const Cons qc = state(i, j);
        const Real Gc = GmAt_(id), gc = 1 + 1 / Gc;
        const Prim wc = toPrimG(qc, Gc);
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
            d = Real(A) * ebMovingWallFluxG(w, Real(-sx / A), Real(-sy / A),
                                            wx, wy, gc);
            const double rx = sx - double(c.ax), ry = sy - double(c.ay);
            const double rl = std::hypot(rx, ry);
            if (rl > 1e-5 * double(dx))
                d = d - Real(rl) * ebMovingWallFluxG(w, Real(-rx / rl),
                                                     Real(-ry / rl), wx, wy,
                                                     gc);
        }
        const Prim rel{wc.rho, wc.u - wx, wc.v - wy, wc.p};
        const Prim ij = c.sr == 0 && c.cr == 1
                            ? inj
                            : Prim{inj.rho, c.cr * inj.u - c.sr * inj.v,
                                   c.sr * inj.u + c.cr * inj.v, inj.p};
        Real ss = 0;
        const Cons f = hllcFluxNG(rel, gc, ij, 1 + 1 / Ginj, -c.ax / L,
                                  -c.ay / L, &ss);
        const Cons lab{f.rho, f.mx + wx * f.rho, f.my + wy * f.rho,
                       f.E + wx * f.mx + wy * f.my +
                           Real(0.5) * (wx * wx + wy * wy) * f.rho};
        dU[id] = dU[id] + d - L * lab;
        const ScalarBounds B(gas);
        const Real Yc = std::clamp(phiAt(id) / std::max(qc.rho, RHO_FLOOR),
                                   B.Ylo, B.Yhi);
        dS[id].rho -= L * f.rho * (f.rho > 0 ? Yc : Yinj);
        dS[id].mx -= L * ss * ((ss > 0 ? Gc : Ginj) - Gc);
    }
}
inline void injectG(const Grid& g, const std::vector<Real>& phi,
                    const std::vector<Real>& Gm, const GasPair& gas,
                    const cutcell::MovingGeometry& M,
                    const cutcell::Geometry& geo,
                    const std::vector<PrimGrad>* grad,
                    const std::vector<cutcell::InjCell>& cells, const Prim& inj,
                    Real Yinj, std::vector<Cons>& dU, std::vector<Cons>& dS) {
    if (cells.empty()) return;
    injectGWith(
        M, geo, g.dx, g.dy, grad != nullptr,
        [&](int i, int j) { return g.at(i, j); },
        [&](int i, int j) { return grad ? (*grad)[g.idx(i, j)] : PrimGrad{}; },
        [&](int i) { return g.xc(i); }, [&](int j) { return g.yc(j); },
        [&](std::size_t id) { return phi[id]; },
        [&](std::size_t id) { return Gm[id]; }, gas, cells, inj, Yinj,
        dU.data(), dS.data());
}

// conservative (CutCellMoving.hpp) for the scalars, `phi` and `Gm` being
// those of the START of the step: both go through the formula of the state —
// for Gamma it gives back R / (kappa1 V) — and a covered cell hands its
// content of both over to its neighbours, as it does for the energy (what is
// left in it is what came in through its faces during the step: none if the
// gas around is uniform).
template <class Own>
inline void conservativeS(const Grid& g, const std::vector<Real>& phi,
                          const std::vector<Real>& Gm,
                          const cutcell::MovingGeometry& M,
                          const std::vector<Cons>& dS, Real dt, Own own,
                          std::vector<Cons>& Dc, std::vector<Cons>& extra) {
    const Real V = g.dx * g.dy;
    const double tiny = 1e-9;
    const auto k0 = [&](int i, int j) { return double(M.g0.at(i, j).vol); };
    const auto k1 = [&](int i, int j) { return double(M.g1.at(i, j).vol); };
    Dc.assign(g.q.size(), Cons{0, 0, 0, 0});
    extra.assign(g.q.size(), Cons{0, 0, 0, 0});
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            if (!alive(M, i, j)) continue;
            const std::size_t id = g.idx(i, j);
            const Cons S{phi[id], Gm[id], 0, 0};
            const double k0e = k0(i, j) > tiny ? k0(i, j) : 0.0;
            if (k1(i, j) > tiny) {
                Dc[id] = Real(1.0 / (k1(i, j) * double(V))) * dS[id] +
                         Real((k0e - k1(i, j)) / (k1(i, j) * double(dt))) * S;
                continue;
            }
            Cons M1 = dt * dS[id];
            if (k0e > 0) M1 = M1 + Real(k0e * double(V)) * S;
            handOver(g, M, i, j, M1, own, extra.data());
        }
}

// apply (CutCellMoving.hpp) for two gases, in place: the state, phi and
// Gamma of the cells holding fluid at t^{n+1}.
inline void applyG(Grid& g, std::vector<Real>& phi, std::vector<Real>& Gm,
                   const GasPair& gas, const cutcell::MovingGeometry& M,
                   const std::vector<Cons>& D, const std::vector<Cons>& extra,
                   const std::vector<Cons>& DS,
                   const std::vector<Cons>& extraS, Real dt) {
    const ScalarBounds B(gas);
    const Real Gmin = B.Glo, Gmax = B.Ghi;
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i)
            if (M.g1.at(i, j).vol > Real(1e-9)) {
                const std::size_t id = g.idx(i, j);
                Gm[id] = std::clamp(Gm[id] + dt * DS[id].mx + extraS[id].mx,
                                    Gmin, Gmax);
                phi[id] = phi[id] + dt * DS[id].rho + extraS[id].rho;
                g.q[id] =
                    floorStateG(g.q[id] + dt * D[id] + extra[id], Gm[id]);
            }
}

} // namespace moving
} // namespace mm
