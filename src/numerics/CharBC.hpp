#pragma once

// Boundary states built from the waves that cross the boundary: the common
// base of the open boundary conditions (outflow, far field) and the home of
// the two older state-dependent ones (stagnation inlet, imposed pressure).
//
// Everything is written in the frame of the boundary: `un` is the velocity
// along the OUTWARD normal (un > 0: the gas leaves), `ut` the tangential
// one. Each function takes the state of the interior cell next to the
// boundary and its gamma, and returns the state to put in the ghost cells.
// With that state in the ghosts the Riemann solver of the scheme finds,
// at the boundary face, a single wave of the incoming family: the face
// state is the boundary state.
//
// Open boundaries: the boundary is the interface of a Riemann problem
// between the interior and an exterior medium. Its two acoustic waves are
// taken as isentropic (two-rarefaction solution: exact for expansions and
// for a state equal on both sides, second order in the jump for
// compressions), which gives the pressure and the normal velocity between
// them; density, tangential velocity and gas come from the side the gas
// comes from. An outgoing simple wave leaves the incoming invariant at its
// exterior value: nothing is sent back.

#include "physics/Euler.hpp"

#include <algorithm>
#include <cmath>

namespace mm::charbc {

struct NState {
    Real rho, un, ut, p;
};

// What the boundary state is made of, for the scalars of a second gas:
// `fromExterior` says which side the gas at the boundary comes from.
// `interior`: the boundary state IS the interior one (supersonic outflow):
// the caller may copy the cell as it is.
struct Result {
    NState w;
    bool fromExterior = false;
    bool interior = false;
};

inline Real soundSpeed(const NState& w, Real gamma) {
    return std::sqrt(gamma * w.p / w.rho);
}

// Far field: exterior medium `we` (its gamma `ge`, used for its sound speed
// and for the isentrope of the gas that enters). The acoustic relations use
// the gamma of the interior gas: exact when both sides hold the same gas.
// Supersonic outflow: the interior state; supersonic inflow: the exterior.
inline Result farfield(const NState& wi, Real gi, const NState& we, Real ge) {
    const Real ci = soundSpeed(wi, gi), ce = soundSpeed(we, ge);
    if (wi.un >= ci) return {wi, false, true};
    if (we.un <= -ce) return {we, true};
    const Real z = (gi - 1) / (2 * gi);
    // p*/p_i, written so that equal states give exactly 1.
    const Real num = ci + ce + Real(0.5) * (gi - 1) * (wi.un - we.un);
    const Real den = ci + ce * std::pow(wi.p / we.p, z);
    const Real r = std::max(num / den, Real(1e-3)); // no vacuum
    const Real pr = std::pow(r, 1 / z);             // p*/p_i
    const Real pb = std::max(wi.p * pr, P_FLOOR);
    const Real un = wi.un - 2 * ci / (gi - 1) * (r - 1);
    if (un >= 0) // the gas leaves: interior entropy and shear
        return {{std::max(wi.rho * std::pow(pr, 1 / gi), RHO_FLOOR), un,
                 wi.ut, pb},
                false};
    return {{std::max(we.rho * std::pow(pb / we.p, 1 / ge), RHO_FLOOR), un,
             we.ut, pb},
            true};
}

// Non-reflecting outflow towards an ambient medium known by its pressure
// only: the far field above with an exterior at pressure `pAmb`, on the
// isentrope of the interior gas, moving at `unRef` along the normal (0: at
// rest). The gas at the boundary is always the interior one (also when it
// flows back in). Supersonic outflow: the interior state.
//
// Relaxation in time: with an exterior at rest, a stream that keeps leaving
// is pushed back (the pressure next to the side settles ~ rho c u / 2 above
// pAmb). The caller may instead let `unRef` follow the interior normal
// velocity slowly, d(unRef)/dt = (un_i - unRef) / tau: waves shorter than
// tau still see a fixed exterior and leave, while the pressure next to the
// side relaxes to pAmb in about 2 tau (the low-pass behaviour of the NSCBC
// outflow).
inline Result outflow(const NState& wi, Real gi, Real pAmb, Real unRef = 0) {
    const Real ci = soundSpeed(wi, gi);
    if (wi.un >= ci) return {wi, false, true};
    const Real z = (gi - 1) / (2 * gi);
    const Real ce = ci * std::pow(std::max(pAmb, P_FLOOR) / wi.p, z);
    // c_e (p_i / pAmb)^z = c_i: the denominator of farfield() is 2 c_i.
    const Real r = std::max(
        (ci + ce + Real(0.5) * (gi - 1) * (wi.un - unRef)) / (2 * ci),
        Real(1e-3));
    const Real pr = std::pow(r, 1 / z);
    return {{std::max(wi.rho * std::pow(pr, 1 / gi), RHO_FLOOR),
             wi.un - 2 * ci / (gi - 1) * (r - 1), wi.ut,
             std::max(wi.p * pr, P_FLOOR)},
            false};
}

// Subsonic inlets. The gas that enters is the exterior one (`we`: what is
// imposed is read from it, un < 0); the pressure is not imposed: it comes
// from the interior along the outgoing acoustic relation, taken as
// isentropic in the interior gas,
//   un_b + 2 c_b / (gamma - 1) = un_i + 2 c_i / (gamma - 1),
//   p_b = p_i (c_b / c_i)^(2 gamma / (gamma - 1)).
// Both impose the temperature T = p / rho of `we`, so the density of what
// enters follows the pressure. A state equal to `we` gives `we` back. They
// hold a velocity or a mass flux: an acoustic wave that reaches them is
// reflected (as by a piston).
namespace detail {
inline Real inletPressure(const NState& wi, Real gi, Real ci, Real un,
                          Real& cb) {
    cb = std::max(ci + Real(0.5) * (gi - 1) * (wi.un - un), Real(1e-3) * ci);
    return std::max(wi.p * std::pow(cb / ci, 2 * gi / (gi - 1)), P_FLOOR);
}
} // namespace detail

// Imposed velocity (normal and tangential) and temperature (`inlet`).
inline Result velocityInlet(const NState& wi, Real gi, const NState& we) {
    Real cb;
    const Real pb = detail::inletPressure(wi, gi, soundSpeed(wi, gi), we.un,
                                          cb);
    return {{std::max(pb * we.rho / we.p, RHO_FLOOR), we.un, we.ut, pb},
            true};
}

// Imposed mass flux rho un (that of `we`), tangential velocity and
// temperature (`massflow`): the normal velocity is the root of
// un + mdot T / p_b(un) = 0 (Newton from the velocity of `we`; the function
// is increasing and nearly linear, a few steps reach rounding).
inline Result massFlowInlet(const NState& wi, Real gi, const NState& we) {
    const Real ci = soundSpeed(wi, gi);
    const Real T = we.p / we.rho, mdot = -we.rho * we.un;
    Real un = we.un, cb, pb = detail::inletPressure(wi, gi, ci, un, cb);
    for (int k = 0; k < 6; ++k) {
        const Real f = un + mdot * T / pb;
        un -= f / (1 + mdot * T * gi / (pb * cb));
        pb = detail::inletPressure(wi, gi, ci, un, cb);
    }
    return {{std::max(pb / T, RHO_FLOOR), un, we.ut, pb}, true};
}

// Imposed static pressure (`backpressure`): subsonic, the interior state
// with the pressure replaced; supersonic, the interior state. Holds the
// pressure, hence reflects the acoustic waves (coefficient -1).
inline Result pressure(const NState& wi, Real gi, Real pOut) {
    if (std::fabs(wi.un) >= soundSpeed(wi, gi)) return {wi, false, true};
    NState w = wi;
    w.p = std::max(pOut, P_FLOOR);
    return {w, false};
}

// Stagnation inlet (`reservoir`): stagnation pressure and density (p0,
// rho0), static pressure taken from the interior, isentropic state, normal
// velocity M(p0/p) a directed inwards, capped below Mach 1.
inline Result stagnation(const NState& wi, Real gamma, Real p0, Real rho0) {
    const Real pi = std::min(wi.p, p0);
    const Real e = (gamma - 1) / gamma;
    const Real M2 = 2 / (gamma - 1) *
                    (std::pow(p0 / std::max(pi, P_FLOOR), e) - 1);
    const Real M = std::min(std::sqrt(std::max(M2, Real(0))), Real(0.999));
    const Real rho = rho0 * std::pow(pi / p0, 1 / gamma);
    const Real un = M * std::sqrt(gamma * pi / rho);
    return {{rho, -un, 0, pi}, true};
}

} // namespace mm::charbc
