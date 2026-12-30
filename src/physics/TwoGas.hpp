#pragma once

// Two-gas (binary mixture) model: a mass fraction Y of gas 2 is carried
// as the conservative field phi = rho*Y, and the EOS closes with the
// mixture Gamma = 1/(gamma-1) mass-weighted between the two gases:
//   Gamma(Y) = (1-Y)/(gamma1-1) + Y/(gamma2-1),  p = (E - ke)/Gamma.
// The species flux uses the HLLC mass flux upwinded by its sign, so Y
// stays exactly constant wherever it is uniform (Abgrall's consistency
// requirement) and species mass is conserved to the flux telescoping.

#include "core/Types.hpp"
#include "physics/Euler.hpp"

#include <algorithm>
#include <cmath>

namespace mm {

struct GasPair {
    Real gamma1 = Real(1.4);
    Real gamma2 = Real(1.4);

    Real Gamma(Real Y) const { // 1/(gamma_mix - 1)
        return (1 - Y) / (gamma1 - 1) + Y / (gamma2 - 1);
    }
    Real gammaOf(Real Y) const { return 1 + 1 / Gamma(Y); }
};

// Bounds of the advected Gamma of a cell: the range of the two gases,
// widened by half its width on each side (and never below half the smaller
// Gamma). The update of a cell must NOT clamp Gamma to the range of the two
// gases itself: a high-order profile overshoots it by a little (1e-4 with
// WENO5 at an interface), the clamp then cuts Gamma and not the energy, and
// p = (E - ke) / Gamma is off (2.0e-5 on an interface in a uniform flow,
// 7e-7 with these bounds). They only stop a runaway value.
struct GammaBounds {
    Real lo, hi;
    explicit GammaBounds(const GasPair& gas) {
        const Real a = std::min(gas.Gamma(0), gas.Gamma(1));
        const Real b = std::max(gas.Gamma(0), gas.Gamma(1));
        lo = std::max(a - Real(0.5) * (b - a), Real(0.5) * a);
        hi = b + Real(0.5) * (b - a);
    }
};

// Transport properties and gas constants of the two gases (`[species] mu1,
// mu2, pr1, pr2, r1, r2`). The temperature is T = p / (rho R) with the gas
// constant of the mixture, mass-weighted: R(Y) = (1 - Y) r1 + Y r2 (exact).
// The viscosity mu(Y) and mu / Pr are mass-weighted too (a simple mixing
// rule: exact in each gas, a model in between), and the conductivity is
// k = cp mu / Pr with cp = R (1 + Gamma), Gamma being the advected field of
// the cell: k_i = mu_i r_i gamma_i / ((gamma_i - 1) pr_i) in each gas.
// Not used (the schemes keep one mu, Pr = 0.72 and R = 1) unless a case
// gives one of the keys.
struct GasTransport {
    Real mu1 = 0, mu2 = 0;
    Real pr1 = PRANDTL, pr2 = PRANDTL;
    Real r1 = 1, r2 = 1;

    static Real Yof(Real phi, Real rho) {
        return std::clamp(phi / std::max(rho, RHO_FLOOR), Real(0), Real(1));
    }
    Real R(Real Y) const { return r1 + Y * (r2 - r1); }
    Real mu(Real Y) const { return mu1 + Y * (mu2 - mu1); }
    Real muPr(Real Y) const {
        return mu1 / pr1 + Y * (mu2 / pr2 - mu1 / pr1);
    }
    Real k(Real Y, Real G) const { return (1 + G) * R(Y) * muPr(Y); }
    // Diffusivity of the explicit time-step limit, times rho: the larger of
    // 4/3 mu and k / cv, cv = R Gamma (mu gamma / Pr in each gas).
    Real diffusivity(Real Y, Real G) const {
        return std::max(Real(4.0 / 3.0) * mu(Y), k(Y, G) / (R(Y) * G));
    }
    // a bound of it over every mixture of the two gases
    Real diffusivityMax(Real gamma1, Real gamma2) const {
        return std::max(Real(4.0 / 3.0) * std::max(mu1, mu2),
                        std::max(gamma1, gamma2) *
                            std::max(mu1 / pr1, mu2 / pr2));
    }
};

// EOS helpers with an explicit Gamma (per cell / per face).
inline Prim toPrimG(const Cons& q, Real G) {
    const Real rho = std::max(q.rho, RHO_FLOOR);
    const Real u = q.mx / rho, v = q.my / rho;
    const Real ke = Real(0.5) * rho * (u * u + v * v);
    const Real p = std::max((q.E - ke) / G, P_FLOOR);
    return {rho, u, v, p};
}
inline Cons toConsG(const Prim& w, Real G) {
    const Real ke = Real(0.5) * w.rho * (w.u * w.u + w.v * w.v);
    return {w.rho, w.rho * w.u, w.rho * w.v, w.p * G + ke};
}
inline Real soundSpeedG(const Prim& w, Real gamma) {
    return std::sqrt(gamma * w.p / w.rho);
}
// wallPressure (numerics/Hllc.hpp) for a gas of ratio `gam`.
inline Real wallPressureG(const Prim& W, Real un, Real gam) {
    const Real c = soundSpeedG(W, gam);
    const Real A = Real(2) / ((gam + 1) * W.rho);
    const Real B = (gam - 1) / (gam + 1) * W.p;
    const Real m = (gam - 1) / (2 * gam);
    const auto f = [&](Real p) {
        if (p > W.p) return (p - W.p) * std::sqrt(A / (p + B));
        return Real(2) * c / (gam - 1) * (std::pow(p / W.p, m) - 1);
    };
    const auto df = [&](Real p) {
        if (p > W.p) {
            const Real s = std::sqrt(A / (p + B));
            return s * (1 - Real(0.5) * (p - W.p) / (p + B));
        }
        return Real(1) / (W.rho * c) *
               std::pow(p / W.p, -(gam + 1) / (2 * gam));
    };
    Real p = std::max(P_FLOOR, W.p + un * W.rho * c);
    for (int it = 0; it < 30; ++it) {
        const Real step = (f(p) - un) / df(p);
        p = std::max(P_FLOOR, p - step);
        if (std::fabs(step) < Real(1e-6) * (p + P_FLOOR)) break;
    }
    return p;
}
inline Cons fluxXG(const Prim& w, Real G) {
    const Cons q = toConsG(w, G);
    return {q.mx, q.mx * w.u + w.p, q.my * w.u, (q.E + w.p) * w.u};
}
inline Cons fluxYG(const Prim& w, Real G) {
    const Cons q = toConsG(w, G);
    return {q.my, q.mx * w.v, q.my * w.v + w.p, (q.E + w.p) * w.v};
}

// HLLC with per-side gamma (the star-state algebra is gamma-free; only
// the sound speeds and the q-factor use each side's gamma).
inline Cons hllcFluxXG(const Prim& L, Real gL, const Prim& R, Real gR,
                       Real* ssOut = nullptr) {
    const Real cL = soundSpeedG(L, gL);
    const Real cR = soundSpeedG(R, gR);
    const Real GL = 1 / (gL - 1), GR = 1 / (gR - 1);

    const Real rhoBar = Real(0.5) * (L.rho + R.rho);
    const Real cBar = Real(0.5) * (cL + cR);
    const Real pPvrs =
        Real(0.5) * (L.p + R.p) - Real(0.5) * (R.u - L.u) * rhoBar * cBar;
    const Real pStar = std::max(Real(0), pPvrs);

    const auto qK = [](Real g, Real pK, Real pS) {
        if (pS <= pK) return Real(1);
        return std::sqrt(1 + (g + 1) / (2 * g) * (pS / pK - 1));
    };
    const Real SL = L.u - cL * qK(gL, L.p, pStar);
    const Real SR = R.u + cR * qK(gR, R.p, pStar);
    const Real Ss =
        (R.p - L.p + L.rho * L.u * (SL - L.u) - R.rho * R.u * (SR - R.u)) /
        (L.rho * (SL - L.u) - R.rho * (SR - R.u));
    if (ssOut != nullptr) *ssOut = Ss;

    const auto side = [&](const Prim& w, Real G, Real S) {
        const Cons q = toConsG(w, G);
        const Cons f = {q.mx, q.mx * w.u + w.p, q.my * w.u,
                        (q.E + w.p) * w.u};
        const Real coef = w.rho * (S - w.u) / (S - Ss);
        const Cons qs = {coef, coef * Ss, coef * w.v,
                         coef * (q.E / w.rho +
                                 (Ss - w.u) *
                                     (Ss + w.p / (w.rho * (S - w.u))))};
        return f + S * (qs - q);
    };
    if (SL >= 0) return fluxXG(L, GL);
    if (Ss >= 0) return side(L, GL, SL);
    if (SR >= 0) return side(R, GR, SR);
    return fluxXG(R, GR);
}

inline Cons hllcFluxYG(const Prim& L, Real gL, const Prim& R, Real gR,
                       Real* ssOut = nullptr) {
    const Prim Lr{L.rho, L.v, L.u, L.p};
    const Prim Rr{R.rho, R.v, R.u, R.p};
    const Cons f = hllcFluxXG(Lr, gL, Rr, gR, ssOut);
    return {f.rho, f.my, f.mx, f.E};
}

} // namespace mm
