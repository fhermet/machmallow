#pragma once

// Fully declarative case definition: domain, named primitive states,
// geometric regions (with optional moving shock fronts), profile
// modifiers and per-side boundary conditions — everything parsed from
// the INI case file, no per-case C++.
//
//   [domain]   x0/x1/y0/y1
//   [grid]     nx/ny
//   [state.X]  rho/u/v/p
//   [ic]       default = X
//              region.N  = halfplane a b c [speed s] : X
//                        | band x|y lo hi : X
//                        | rect x0 x1 y0 y1 : X
//                        | circle cx cy r : X
//                        | sinex x0 amp lambda : X
//              perturb.N = u|v|rho|p sin periods amp
//                        | u|v|rho|p erf x0 width amp
//   [bc]       x|y = periodic
//              left|right|bottom|top =
//                  transmissive | reflective | noslip | analytic |
//                  inflow X   (noslip = viscous wall, needs mu > 0;
//                  noslip [speed U] [T TW | flux Q]: moving / isothermal /
//                  heat-flux wall)
//                  [if x|y < val else <spec>]
//
// The key idea: `analytic` ghosts re-evaluate the (time-dependent)
// region stack at the ghost centers, so exact moving-shock BCs (DMR's
// top boundary) come for free from the same description as the IC.

#include "core/Boundary.hpp"
#include "physics/Reaction.hpp"
#include "physics/TwoGas.hpp"
#include "numerics/CharBC.hpp"
#include "core/Config.hpp"
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "cases/BodyDynamics.hpp"
#include "solver/CutCell2D.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm {

class CaseDef {
public:
    Real x0 = 0, y0 = 0, lx = 1, ly = 1;
    // The grid lines as the case file gives them, in double: the lattice
    // the cut-cell geometry is built on (origin, cell size). In fp32 the
    // line i is i * Real(dx), 1e-8 off where the case puts its walls.
    double x0d = 0, y0d = 0, lxd = 1, lyd = 1;
    cutcell::Lattice lattice() const {
        return cutcell::Lattice{x0d, y0d, lxd / nx, lyd / ny};
    }
    int nx = 64, ny = 64;
    bool periodicX = false, periodicY = false;
    Real gx = 0, gy = 0; // gravity ([physics] gravity = gx gy)
    Real mu = 0;         // dynamic viscosity (top-level `mu`)
    Real bodyGx_ = 0, bodyGy_ = 0; // [solid] body_gravity (free bodies)
    std::vector<WallHeat> bodyWalls_; // distinct [solid] wall.N options

    static CaseDef parse(const Config& cfg) {
        CaseDef c;
        c.x0 = Real(cfg.getReal("domain.x0", 0));
        c.y0 = Real(cfg.getReal("domain.y0", 0));
        c.lx = Real(cfg.getReal("domain.x1", 1)) - c.x0;
        c.ly = Real(cfg.getReal("domain.y1", 1)) - c.y0;
        c.x0d = cfg.getReal("domain.x0", 0);
        c.y0d = cfg.getReal("domain.y0", 0);
        c.lxd = cfg.getReal("domain.x1", 1) - c.x0d;
        c.lyd = cfg.getReal("domain.y1", 1) - c.y0d;
        if (c.lx <= 0 || c.ly <= 0)
            throw std::runtime_error("[domain] x1/y1 must exceed x0/y0");
        c.nx = cfg.getInt("grid.nx", 64);
        c.ny = cfg.getInt("grid.ny", 64);
        c.mu = Real(cfg.getReal("mu", 0));

        if (cfg.has("physics.gravity")) {
            const auto g = tokens_(cfg.requireString("physics.gravity"));
            if (g.size() != 2)
                throw std::runtime_error(
                    "[physics] gravity = <gx> <gy>");
            c.gx = num_(g[0]);
            c.gy = num_(g[1]);
        }

        // two-gas cases: a [species] section names the two gammas and
        // each state may declare `gas = 2` (default 1)
        if (cfg.has("species.gamma1") || cfg.has("species.gamma2")) {
            c.species_ = true;
            c.gas_.gamma1 = Real(cfg.getReal("species.gamma1", 1.4));
            c.gas_.gamma2 = Real(cfg.getReal("species.gamma2", 1.4));
            if (c.gas_.gamma1 <= 1 || c.gas_.gamma2 <= 1)
                throw std::runtime_error(
                    "[species] gammas must be > 1");
            // each gas may have its own viscosity (default: the top-level
            // mu), Prandtl number (0.72) and gas constant (1): T = p/(rho R)
            GasTransport& tr = c.transport_;
            tr.mu1 = Real(cfg.getReal("species.mu1", double(c.mu)));
            tr.mu2 = Real(cfg.getReal("species.mu2", double(c.mu)));
            tr.pr1 = Real(cfg.getReal("species.pr1", double(PRANDTL)));
            tr.pr2 = Real(cfg.getReal("species.pr2", double(PRANDTL)));
            tr.r1 = Real(cfg.getReal("species.r1", 1.0));
            tr.r2 = Real(cfg.getReal("species.r2", 1.0));
            for (const char* k : {"mu1", "mu2", "pr1", "pr2", "r1", "r2"})
                c.gasTransport_ = c.gasTransport_ ||
                                  cfg.has(std::string("species.") + k);
            if (tr.mu1 < 0 || tr.mu2 < 0 || tr.pr1 <= 0 || tr.pr2 <= 0 ||
                tr.r1 <= 0 || tr.r2 <= 0)
                throw std::runtime_error(
                    "[species] mu1, mu2 must be >= 0; pr1, pr2, r1, r2 > 0");
            if (c.gasTransport_ && (tr.mu1 > 0) != (tr.mu2 > 0))
                throw std::runtime_error(
                    "[species] mu1 and mu2: both zero (Euler) or both > 0");
            // the schemes switch the viscous terms on `mu > 0` and bound
            // the time step with it
            if (c.gasTransport_) c.mu = std::max(tr.mu1, tr.mu2);
        }

        // reacting flow: a [reaction] section (single-step Arrhenius)
        // makes the progress variable lambda ride on the species scalar
        // (single gas, gamma1 = gamma2); a state with `gas = 2` is the
        // burnt/ignited region (lambda = 1).
        if (cfg.has("reaction.q")) {
            c.species_ = true;
            c.react_ = true;
            const Real g = Real(cfg.getReal("reaction.gamma", 1.4));
            c.gas_ = GasPair{g, g};
            c.reaction_.A = Real(cfg.getReal("reaction.A", 0));
            c.reaction_.Ea = Real(cfg.getReal("reaction.Ea", 0));
            c.reaction_.q = Real(cfg.getReal("reaction.q", 0));
            c.reaction_.Tign = Real(cfg.getReal("reaction.Tign", 0));
            if (g <= 1) throw std::runtime_error(
                "[reaction] gamma must be > 1");
        }

        // named states: plain ones first, then derived (Rankine-Hugoniot
        // post-shock states referencing a plain state)
        std::vector<std::string> names;
        for (const std::string& key : cfg.sectionKeys("state")) {
            const std::string rest = key.substr(6); // after "state."
            const auto dot = rest.find('.');
            if (dot == std::string::npos) continue;
            const std::string name = rest.substr(0, dot);
            if (std::find(names.begin(), names.end(), name) ==
                names.end())
                names.push_back(name);
        }
        for (const std::string& name : names) {
            const int gasIdx =
                int(cfg.getInt("state." + name + ".gas", 1));
            if (gasIdx != 1 && gasIdx != 2)
                throw std::runtime_error("state '" + name +
                                         "': gas must be 1 or 2");
            if (gasIdx == 2 && !c.species_)
                throw std::runtime_error(
                    "state '" + name +
                    "': gas = 2 needs a [species] section");
            if (!cfg.has("state." + name + ".shock"))
                c.states_[name] = {
                    {Real(cfg.getReal("state." + name + ".rho", 1)),
                     Real(cfg.getReal("state." + name + ".u", 0)),
                     Real(cfg.getReal("state." + name + ".v", 0)),
                     Real(cfg.getReal("state." + name + ".p", 1))},
                    0, gasIdx};
        }
        for (const std::string& name : names)
            if (cfg.has("state." + name + ".shock")) {
                NamedState st = c.parseShockState_(
                    cfg.requireString("state." + name + ".shock"));
                if (cfg.has("state." + name + ".gas") &&
                    int(cfg.getInt("state." + name + ".gas", 1)) !=
                        st.gas)
                    throw std::runtime_error(
                        "state '" + name +
                        "': a shock state inherits its upstream gas");
                c.states_[name] = st;
            }
        for (const auto& [name, st] : c.states_)
            if (st.w.rho <= 0 || st.w.p <= 0)
                throw std::runtime_error("state '" + name +
                                         "': rho and p must be > 0");

        {
            const NamedState& d =
                c.lookupState_(cfg.requireString("ic.default"));
            c.def_ = d.w;
            c.defY_ = d.gas == 2 ? Real(1) : Real(0);
        }
        for (const std::string& key : numbered_(cfg, "ic.region."))
            c.regions_.push_back(c.parseRegion_(cfg.requireString(key)));
        for (const std::string& key : numbered_(cfg, "ic.perturb."))
            c.perturbs_.push_back(parsePerturb_(cfg.requireString(key)));

        // Immersed solids: static geometric regions flagged as solid
        // (same shape grammar as IC regions, but no state and no motion).
        // The solver masks these cells off and treats fluid/solid faces as
        // reflective walls (slip). See [solid] in CASE_FORMAT.md.
        // gravity on the free bodies (independent of [physics] gravity, which
        // acts on the gas)
        if (cfg.has("solid.body_gravity")) {
            const auto g = tokens_(cfg.requireString("solid.body_gravity"));
            if (g.size() != 2)
                throw std::runtime_error("[solid] body_gravity = <gx> <gy>");
            c.bodyGx_ = num_(g[0]);
            c.bodyGy_ = num_(g[1]);
        }
        for (const std::string& key : numbered_(cfg, "solid.region.")) {
            Region r = c.parseSolidRegion_(cfg.requireString(key));
            // Prescribed rigid translation of region N (cut cells only):
            //   velocity.N = u v     constant velocity
            //   ramp.N     = T       optional: smooth start from rest over
            //                        [0, T] (C2 quintic ramp), then (u, v)
            const std::string n = key.substr(std::string("solid.region.").size());
            if (cfg.has("solid.velocity." + n)) {
                const auto v = tokens_(cfg.requireString("solid.velocity." + n));
                if (v.size() != 2)
                    throw std::runtime_error(
                        "solid velocity." + n + ": expected 'u v'");
                r.vel[0] = num_(v[0]);
                r.vel[1] = num_(v[1]);
            }
            // Rotation of region N about its centre (cut cells only):
            //   spin.N   = omega    angular velocity (rad per unit time,
            //                       counter-clockwise), with the same ramp.N
            //   center.N = cx cy    centre of the rotation, and centre of
            //                       mass of a free body (default: the
            //                       centroid of the outline)
            //   inertia.N = I       FREE rotation: the torque of the fluid
            //                       turns the body (spin.N: initial angular
            //                       velocity). Without mass.N the centre
            //                       stays where velocity.N puts it.
            if (cfg.has("solid.spin." + n))
                r.spin = Real(cfg.getReal("solid.spin." + n, 0));
            if (cfg.has("solid.inertia." + n)) {
                r.inertia = Real(cfg.getReal("solid.inertia." + n, 0));
                if (!(r.inertia > 0))
                    throw std::runtime_error("solid inertia." + n +
                                             " must be > 0");
            }
            const bool turns = r.spin != 0 || r.inertia > 0;
            if (cfg.has("solid.center." + n)) {
                const auto v = tokens_(cfg.requireString("solid.center." + n));
                if (v.size() != 2)
                    throw std::runtime_error(
                        "solid center." + n + ": expected 'cx cy'");
                if (!turns)
                    throw std::runtime_error(
                        "solid center." + n + " without spin." + n +
                        " or inertia." + n);
                r.center[0] = num_(v[0]);
                r.center[1] = num_(v[1]);
                r.hasCenter = true;
            }
            if (turns && r.shape != Region::Shape::Rect &&
                r.shape != Region::Shape::Triangle &&
                r.shape != Region::Shape::Polygon)
                throw std::runtime_error(
                    "solid spin." + n + " / inertia." + n +
                    ": the region must be a rect, a triangle or a polygon");
            if (cfg.has("solid.ramp." + n)) {
                if (!cfg.has("solid.velocity." + n) && r.spin == 0)
                    throw std::runtime_error("solid ramp." + n +
                                             " without velocity." + n +
                                             " or spin." + n);
                r.ramp = Real(cfg.getReal("solid.ramp." + n, 0));
                if (r.ramp < 0)
                    throw std::runtime_error("solid ramp." + n +
                                             " must be >= 0");
            }
            if (r.inertia > 0 && r.ramp > 0)
                throw std::runtime_error(
                    "solid ramp." + n + ": not with inertia." + n +
                    " (spin." + n + " is the initial angular velocity)");
            // FREE body (cut cells only): region N moves under the force of
            // the fluid (wall pressure + thrust of what it blows) and the
            // body gravity, instead of following a prescribed law:
            //   mass.N = M [x|y]     its mass (per unit depth); optional
            //                        axis the motion is restricted to
            // velocity.N is then its INITIAL velocity (no ramp.N).
            if (cfg.has("solid.mass." + n)) {
                const auto v = tokens_(cfg.requireString("solid.mass." + n));
                if (v.empty() || v.size() > 2)
                    throw std::runtime_error("solid mass." + n +
                                             ": expected 'M [x|y]'");
                r.mass = num_(v[0]);
                if (!(r.mass > 0))
                    throw std::runtime_error("solid mass." + n +
                                             " must be > 0");
                if (v.size() == 2) {
                    if (v[1] == "x") r.axisY = false;
                    else if (v[1] == "y") r.axisX = false;
                    else
                        throw std::runtime_error(
                            "solid mass." + n + ": axis must be x or y");
                }
                if (r.ramp > 0)
                    throw std::runtime_error(
                        "solid ramp." + n + ": not with mass." + n +
                        " (velocity." + n + " is the initial velocity)");
                //   hold.N = 1   held on its pad: at rest until the force of
                //                the fluid lifts it against body_gravity
                r.hold = cfg.getBool("solid.hold." + n, false);
            } else if (cfg.has("solid.hold." + n)) {
                throw std::runtime_error("solid hold." + n +
                                         " without mass." + n);
            }
            // Thermal option of the wall of region N (viscous cases):
            //   wall.N = T TW      held at the temperature TW (T = p / rho)
            //   wall.N = flux Q    lets the heat flux Q into the gas
            // Without it the wall is adiabatic.
            if (cfg.has("solid.wall." + n)) {
                const auto v = tokens_(cfg.requireString("solid.wall." + n));
                const bool isT = v.size() == 2 && v[0] == "T";
                if (!isT && !(v.size() == 2 && v[0] == "flux"))
                    throw std::runtime_error(
                        "solid wall." + n + ": expected 'T TW' or 'flux Q'");
                r.wall.kind = isT ? 1 : 2;
                r.wall.value = Real(std::stod(v[1]));
                if (isT && r.wall.value <= 0)
                    throw std::runtime_error("solid wall." + n +
                                             ": the temperature must be > 0");
                if (c.mu <= 0)
                    throw std::runtime_error(
                        "solid wall." + n + " needs a viscous case (mu > 0)");
            }
            // Injection through edges of region N (static cut cells):
            //   inject.N = EDGE [EDGE ...] STATE
            // EDGE k (from 1) joins vertex k to vertex k+1 of the region (a
            // rect: 1 bottom, 2 right, 3 top, 4 left); STATE is blown
            // through them instead of them being a wall. With velocity.N the
            // edges follow the body and STATE is given in ITS frame (the
            // exhaust velocity relative to the nozzle).
            if (cfg.has("solid.inject." + n)) {
                const auto v = tokens_(cfg.requireString("solid.inject." + n));
                const cutcell::Polygon P = r.polygon();
                if (r.shape != Region::Shape::Rect &&
                    r.shape != Region::Shape::Triangle &&
                    r.shape != Region::Shape::Polygon)
                    throw std::runtime_error(
                        "solid inject." + n +
                        ": the region must be a rect, a triangle or a polygon");
                if (v.size() < 2)
                    throw std::runtime_error(
                        "solid inject." + n + ": expected 'EDGE [EDGE ...] STATE'");
                const NamedState& st = c.lookupState_(v.back());
                const bool hadInj = !c.injEdges_.empty();
                if (!c.injEdges_.empty() &&
                    std::memcmp(&st.w, &c.injState_, sizeof(Prim)) != 0)
                    throw std::runtime_error(
                        "solid inject." + n +
                        ": one injected state per case (for now)");
                c.injState_ = st.w;
                c.injY_ = st.gas == 2 ? Real(1) : Real(0); // gas blown
                // Ignition ramp: inject_ramp.N = T [FROM]. The injected
                // state goes smoothly from FROM (default: the [ic] default
                // state) to STATE over [0, T].
                double rampT = 0;
                Prim from = c.def_;
                if (cfg.has("solid.inject_ramp." + n)) {
                    const auto rv =
                        tokens_(cfg.requireString("solid.inject_ramp." + n));
                    if (rv.empty() || rv.size() > 2)
                        throw std::runtime_error(
                            "solid inject_ramp." + n + ": expected 'T [FROM]'");
                    rampT = double(num_(rv[0]));
                    if (!(rampT > 0))
                        throw std::runtime_error("solid inject_ramp." + n +
                                                 " must be > 0");
                    if (rv.size() == 2) from = c.lookupState_(rv[1]).w;
                }
                if (hadInj && (rampT != c.injRamp_ ||
                               std::memcmp(&from, &c.injFrom_, sizeof(Prim)) != 0))
                    throw std::runtime_error(
                        "solid inject_ramp." + n +
                        ": one injected state, one ramp per case (for now)");
                c.injRamp_ = rampT;
                c.injFrom_ = from;
                double area = 0;
                for (std::size_t i = 0; i < P.size(); ++i) {
                    const auto& a = P[i];
                    const auto& b = P[(i + 1) % P.size()];
                    area += a[0] * b[1] - b[0] * a[1];
                }
                const double sg = area > 0 ? 1.0 : -1.0;
                double bx0 = P[0][0], bx1 = bx0, by0 = P[0][1], by1 = by0;
                for (const auto& q : P) {
                    bx0 = std::min(bx0, q[0]); bx1 = std::max(bx1, q[0]);
                    by0 = std::min(by0, q[1]); by1 = std::max(by1, q[1]);
                }
                const double size = std::max(bx1 - bx0, by1 - by0);
                for (std::size_t k = 0; k + 1 < v.size(); ++k) {
                    const double e = double(num_(v[k]));
                    if (e != std::floor(e) || e < 1 || e > double(P.size()))
                        throw std::runtime_error(
                            "solid inject." + n + ": edge " + v[k] +
                            " is not one of the " + std::to_string(P.size()) +
                            " edges of the region");
                    const auto& a = P[std::size_t(e) - 1];
                    const auto& b = P[std::size_t(e) % P.size()];
                    const double ex = b[0] - a[0], ey = b[1] - a[1];
                    const double l = std::hypot(ex, ey);
                    // outward normal: (ey, -ex) for a counter-clockwise outline
                    // (body, vert): the piece follows its region when the
                    // solids move — bodiesAt lists the regions in this order
                    cutcell::InjEdge ie{a[0], a[1], b[0], b[1],
                                        sg * ey / l, -sg * ex / l, size};
                    ie.body = int(c.solids_.size());
                    ie.vert = int(e) - 1;
                    c.injEdges_.push_back(ie);
                }
            }
            else if (cfg.has("solid.inject_ramp." + n))
                throw std::runtime_error("solid inject_ramp." + n +
                                         " without inject." + n);
            if (r.wall.kind != 0) { // slot of its option (distinct ones)
                std::size_t k = 0;
                while (k < c.bodyWalls_.size() &&
                       (c.bodyWalls_[k].kind != r.wall.kind ||
                        c.bodyWalls_[k].value != r.wall.value))
                    ++k;
                if (k == c.bodyWalls_.size()) c.bodyWalls_.push_back(r.wall);
                r.wallSlot = int(k);
            }
            c.solids_.push_back(r);
        }

        c.periodicX = cfg.getString("bc.x", "") == "periodic";
        c.periodicY = cfg.getString("bc.y", "") == "periodic";
        const auto sideSpec = [&](const char* name, bool periodic) {
            if (periodic) return Side{};
            return c.parseSide_(
                cfg.getString(std::string("bc.") + name, "transmissive"));
        };
        c.sides_[0] = sideSpec("left", c.periodicX);
        c.sides_[1] = sideSpec("right", c.periodicX);
        c.sides_[2] = sideSpec("bottom", c.periodicY);
        c.sides_[3] = sideSpec("top", c.periodicY);
        // an inlet lets gas in: its state must enter through its side
        static const char* const sideName[4] = {"left", "right", "bottom",
                                                "top"};
        for (int d = 0; d < 4; ++d)
            for (int k = 0; k < (c.sides_[d].split ? 2 : 1); ++k) {
                const Spec& sp = k ? c.sides_[d].b : c.sides_[d].a;
                if (sp.type != Bc::Inlet && sp.type != Bc::MassFlow) continue;
                const Real un = ((d & 1) ? Real(1) : Real(-1)) *
                                (d < 2 ? sp.inflow.u : sp.inflow.v);
                if (!(un < 0))
                    throw std::runtime_error(
                        std::string("[bc] ") + sideName[d] +
                        ": the state of an inlet / massflow side must "
                        "enter the domain through it");
            }
        return c;
    }

    // Primitive state of the case description at (x, y, t).
    Prim prim(Real x, Real y, double t) const {
        Prim w = def_;
        for (const Region& r : regions_)
            if (r.inside(x, y, t)) w = r.st;
        for (const Perturb& pb : perturbs_)
            pb.apply(w, x, y, x0, lx, gy);
        return w;
    }
    Cons state(Real x, Real y, double t) const {
        if (!species_) return toCons(prim(x, y, t));
        return toConsG(prim(x, y, t), gas_.Gamma(massFraction(x, y, t)));
    }

    // Mass fraction of gas 2 at (x, y, t): the region logic of prim()
    // (perturbations do not touch the composition).
    Real massFraction(Real x, Real y, double t) const {
        Real Y = defY_;
        for (const Region& r : regions_)
            if (r.inside(x, y, t)) Y = r.Y;
        return Y;
    }
    bool species() const { return species_; }
    const GasPair& gases() const { return gas_; }
    bool hasGasTransport() const { return gasTransport_; }
    const GasTransport& transport() const { return transport_; }
    bool reacts() const { return react_; }
    const Reaction& reaction() const { return reaction_; }

    // Immersed solids: any declared [solid] region present?
    bool hasSolids() const { return !solids_.empty(); }

    // Cut-cell path: every [solid] region must have exact moments — circle,
    // half-plane, rect, triangle and polygon (the last three as polygons).
    // Returns false
    // otherwise (no solid, or a band / sinex region) — cut cells unavailable.
    bool cutCellSupported() const {
        if (solids_.empty()) return false;
        for (const Region& r : solids_)
            if (r.shape != Region::Shape::Circle &&
                r.shape != Region::Shape::HalfPlane &&
                r.shape != Region::Shape::Rect &&
                r.shape != Region::Shape::Triangle &&
                r.shape != Region::Shape::Polygon)
                return false;
        return true;
    }
    // ---- injection through body faces ([solid] inject.N, cut cells) --------
    bool hasInjection() const { return !injEdges_.empty(); }
    const std::vector<cutcell::InjEdge>& injectEdges() const {
        return injEdges_;
    }
    Prim injectState() const { return injState_; }
    // two gases: mass fraction of gas 2 in what is blown (`gas` of STATE)
    Real injectY() const { return injY_; }
    // the injected state at time t (inject_ramp.N: ignition ramp)
    Prim injectStateAt(double t) const {
        return injectRamp(injFrom_, injState_, t, injRamp_);
    }
    double injectRampTime() const { return injRamp_; }

    // ---- moving bodies (rigid translation and rotation, cut cells) --------
    // Any [solid] region that moves?
    // True if a body has a thermal wall option ([solid] wall.N).
    bool hasBodyWalls() const {
        for (const Region& r : solids_)
            if (r.wall.kind != 0) return true;
        return false;
    }
    bool hasMovingSolids() const {
        for (const Region& r : solids_)
            if (r.vel[0] != 0 || r.vel[1] != 0 || r.mass > 0 || r.spin != 0 ||
                r.inertia > 0)
                return true;
        return false;
    }
    // Any free body (mass.N / inertia.N: driven by the fluid)?
    bool hasFreeBodies() const {
        for (const Region& r : solids_)
            if (r.mass > 0 || r.inertia > 0) return true;
        return false;
    }
    // The bodies and their laws of motion, in the order of bodiesAt: the
    // prescribed ones follow velocity.N / ramp.N, the free ones start at
    // velocity.N.
    BodyDynamics bodyDynamics() const {
        BodyDynamics d;
        d.gx = double(bodyGx_);
        d.gy = double(bodyGy_);
        for (const Region& r : solids_) {
            BodyDynamics::Body b;
            b.rest = r.polygon();
            const double vx = double(r.vel[0]), vy = double(r.vel[1]);
            if (r.spin != 0 || r.inertia > 0) {
                const auto c = r.pivot();
                b.px = c[0];
                b.py = c[1];
                const double om = double(r.spin);
                if (r.inertia > 0) {
                    b.spinFree = true;
                    b.inertia = double(r.inertia);
                    b.om = om;
                } else {
                    const double T = double(r.ramp);
                    b.spinLaw = [om, T](double t) { return om * travel(t, T); };
                }
            }
            if (r.mass > 0) {
                b.free = true;
                b.mass = double(r.mass);
                b.axisX = r.axisX;
                b.axisY = r.axisY;
                b.held = r.hold;
                b.vx = vx;
                b.vy = vy;
            } else {
                const double T = double(r.ramp);
                b.law = [vx, vy, T](double t) {
                    const double s = travel(t, T);
                    return std::array<double, 2>{vx * s, vy * s};
                };
            }
            d.bodies.push_back(std::move(b));
        }
        return d;
    }
    // The moving path handles polygons only: every region (moving or not)
    // must be a rect, a triangle or a polygon.
    bool movingSupported() const {
        if (solids_.empty()) return false;
        for (const Region& r : solids_)
            if (r.shape != Region::Shape::Rect &&
                r.shape != Region::Shape::Triangle &&
                r.shape != Region::Shape::Polygon)
                return false;
        return true;
    }
    // Largest body speed (time-step limit: a wall must not cross a cell).
    double maxBodySpeed() const {
        double w = 0;
        for (const Region& r : solids_) {
            double rmax = 0;
            if (r.spin != 0) {
                const auto c = r.pivot();
                for (const auto& v : r.polygon())
                    rmax = std::max(rmax, std::hypot(v[0] - c[0], v[1] - c[1]));
            }
            w = std::max(w, std::hypot(double(r.vel[0]), double(r.vel[1])) +
                                std::fabs(double(r.spin)) * rmax);
        }
        return w;
    }
    // Displacement factor s(t) such that a region sits at x0 + vel * s(t):
    // t without ramp; with ramp T the velocity grows as the quintic
    // 10a^3 - 15a^4 + 6a^5 (a = t/T), so s = T (2.5a^4 - 3a^5 + a^6), then
    // s = t - T/2.
    static double travel(double t, double T) {
        if (T <= 0) return t;
        if (t >= T) return t - 0.5 * T;
        const double a = t / T, a4 = a * a * a * a;
        return T * (2.5 * a4 - 3 * a4 * a + a4 * a * a);
    }
    // One polygon per [solid] region at time t, in declaration order and
    // vertex for vertex (what AmrML / AmrGpuMLCut::bodiesAt expect).
    std::vector<cutcell::Polygon> bodiesAt(double t) const {
        std::vector<cutcell::Polygon> out;
        out.reserve(solids_.size());
        for (const Region& r : solids_) {
            const double s = travel(t, double(r.ramp));
            const double ox = double(r.vel[0]) * s, oy = double(r.vel[1]) * s;
            cutcell::Polygon P = r.polygon();
            if (r.spin == 0) {
                for (auto& v : P) { v[0] += ox; v[1] += oy; }
            } else { // as BodyDynamics::at
                const auto c = r.pivot();
                const double a = double(r.spin) * s;
                const double ca = std::cos(a), sa = std::sin(a);
                for (auto& v : P) {
                    const double rx = v[0] - c[0], ry = v[1] - c[1];
                    v[0] = c[0] + ox + ca * rx - sa * ry;
                    v[1] = c[1] + oy + sa * rx + ca * ry;
                }
            }
            out.push_back(std::move(P));
        }
        return out;
    }

    // Exact cut-cell moments of the cell [x0,x1]x[y0,y1] against the UNION of
    // the [solid] regions (which may touch but must not overlap). The wall of
    // a cut cell takes the thermal option of the region that cuts it (of the
    // last one with an option, should two bodies cut the same cell).
    CellMoments cutCellMoments(double x0, double x1, double y0,
                               double y1) const {
        CellMoments m;
        WallHeat wall;
        for (const Region& r : solids_) {
            CellMoments b;
            switch (r.shape) {
            case Region::Shape::Circle:
                b = cutcell::circleMoments(r.pd[0], r.pd[1], r.pd[2], x0, x1,
                                           y0, y1);
                break;
            case Region::Shape::HalfPlane:
                b = cutcell::halfplaneMoments(r.pd[0], r.pd[1], r.pd[2], x0,
                                              x1, y0, y1);
                break;
            case Region::Shape::Rect:
            case Region::Shape::Triangle:
            case Region::Shape::Polygon:
                b = cutcell::polygonMoments(r.polygon(), x0, x1, y0, y1);
                break;
            default: break;
            }
            if (r.wall.kind != 0 &&
                (b.vol < Real(1) || b.apXlo < Real(1) || b.apXhi < Real(1) ||
                 b.apYlo < Real(1) || b.apYhi < Real(1)))
                wall = r.wall;
            m = cutcell::unionMoments(m, b, x1 - x0, y1 - y0);
        }
        m.eb.wall = wall;
        return m;
    }
    // Solid mask value at (x, y) (static: no t): 0 outside the bodies, 1 in
    // a body with an adiabatic wall, MaskBodyWall + k in a body whose wall
    // has the thermal option k of bodyWalls().
    std::uint8_t solidAt(Real x, Real y) const {
        for (const Region& r : solids_)
            if (r.inside(x, y, 0))
                return r.wallSlot < 0 ? std::uint8_t(1)
                                      : std::uint8_t(MaskBodyWall + r.wallSlot);
        return 0;
    }
    // The thermal option of the wall of each body, in the order of bodiesAt
    // (empty when no body has one).
    std::vector<WallHeat> wallOfBodies() const {
        std::vector<WallHeat> out;
        if (!hasBodyWalls()) return out;
        for (const Region& r : solids_) out.push_back(r.wall);
        return out;
    }
    // The distinct thermal options of the walls of the bodies.
    const std::vector<WallHeat>& bodyWalls() const { return bodyWalls_; }

    template <class G>
    void fillGhosts(G& g, double t) const {
        if (periodicX) fillPeriodicX(g);
        if (periodicY) fillPeriodicY(g);
        fillGhostSides(g, t,
                       (periodicX ? 0u : (SideLeft | SideRight)) |
                           (periodicY ? 0u : (SideBottom | SideTop)));
    }

    template <class G>
    void fillGhostSides(G& g, double t, unsigned mask) const {
        if (mask & SideLeft) side_(g, t, 0);
        if (mask & SideRight) side_(g, t, 1);
        if (mask & SideBottom) side_(g, t, 2);
        if (mask & SideTop) side_(g, t, 3);
    }

    // Two gases: the ghosts of the sides whose state is built from the
    // waves (outflow, farfield, reservoir, backpressure), state AND scalars
    // together, with the Gamma of the interior cell. To call after
    // fillGhostSides and the transmissive fill of the scalars, which it
    // overrides on those sides and leaves alone on the others. `phiAt(i, j)`
    // and `gmAt(i, j)` give phi = rho Y and Gamma = 1/(gamma - 1) of a cell
    // of `g`, ghosts included, by reference.
    template <class G, class PhiAt, class GmAt>
    void fillGhostSidesSpecies(G& g, double t, unsigned mask, PhiAt&& phiAt,
                               GmAt&& gmAt) const {
        for (int d = 0; d < 4; ++d)
            if (mask & (1u << d)) {
                waveSide_(g, t, d, &phiAt, &gmAt);
                wallSide_(g, d, &phiAt, &gmAt);
            }
    }
    // Viscous walls (`noslip`, with or without options) of a two-gas case:
    // their ghosts need the Gamma of the gas, cf. wallSide_.
    bool hasNoSlipSides() const {
        for (int d = 0; d < 4; ++d) {
            if (d < 2 ? periodicX : periodicY) continue;
            if (sides_[d].a.type == Bc::NoSlip ||
                (sides_[d].split && sides_[d].b.type == Bc::NoSlip))
                return true;
        }
        return false;
    }
    // ---- relaxed outflow sides (`outflow P relax T`) -----------------------
    // Their memory: the normal velocity of the exterior medium, one value
    // per base cell along each side, which follows the interior slowly
    // (numerics/CharBC.hpp). It is the only state of a case that is not in
    // the grids: the runner advances it after each base step and saves it
    // in the checkpoints.
    bool hasRelaxSides() const {
        for (int d = 0; d < 4; ++d) {
            if (d < 2 ? periodicX : periodicY) continue;
            if (sides_[d].a.relax > 0 ||
                (sides_[d].split && sides_[d].b.relax > 0))
                return true;
        }
        return false;
    }
    // After a base step of `dt`: `base` is the base grid (restricted from
    // the finer levels).
    template <class G>
    void relaxOpenSides(const G& base, double dt) const {
        for (int d = 0; d < 4; ++d) {
            const Side& sd = sides_[d];
            if (!(sd.a.relax > 0) && !(sd.split && sd.b.relax > 0)) continue;
            const bool xS = d < 2;
            const int n = xS ? base.ny : base.nx;
            std::vector<Real>& m = unRef_[d];
            if (int(m.size()) != n) m.assign(std::size_t(n), Real(0));
            const Real sg = (d & 1) ? Real(1) : Real(-1);
            for (int k = 0; k < n; ++k) {
                const int i = xS ? (d == 0 ? NG : NG + base.nx - 1) : NG + k;
                const int j = xS ? NG + k : (d == 2 ? NG : NG + base.ny - 1);
                const Real coord = xS ? base.yc(j) : base.xc(i);
                const Spec& sp = (sd.split && coord >= sd.splitAt) ? sd.b
                                                                   : sd.a;
                if (!(sp.relax > 0)) continue;
                const Cons& q = base.at(i, j);
                const Real un =
                    sg * (xS ? q.mx : q.my) / std::max(q.rho, RHO_FLOOR);
                m[std::size_t(k)] +=
                    Real(1 - std::exp(-dt / double(sp.relax))) *
                    (un - m[std::size_t(k)]);
            }
        }
    }
    // The memory as one vector (4 sides, each: its size then its values),
    // for the checkpoints.
    std::vector<double> openSideState() const {
        std::vector<double> s;
        for (int d = 0; d < 4; ++d) {
            s.push_back(double(unRef_[d].size()));
            for (const Real v : unRef_[d]) s.push_back(double(v));
        }
        return s;
    }
    void setOpenSideState(const std::vector<double>& s) const {
        std::size_t k = 0;
        for (int d = 0; d < 4; ++d) {
            if (k >= s.size()) {
                unRef_[d].clear();
                continue;
            }
            const std::size_t n = std::size_t(s[k++]);
            if (k + n > s.size())
                throw std::runtime_error(
                    "checkpoint: malformed open-side memory");
            unRef_[d].resize(n);
            for (std::size_t q = 0; q < n; ++q) unRef_[d][q] = Real(s[k++]);
        }
    }

    // Tight walls: the viscous walls with options (`noslip speed / T /
    // flux`). Their ghost cells are not the mirror of the interior (other
    // tangential velocity, other density), so the Riemann flux of the wall
    // face is not exactly that of a wall; the AMR classes give these faces
    // the wall flux instead (their `wallAt` hook) and keep the ghost cells
    // for the viscous flux only.
    // wallAt: true where (x, y) lies beyond such a side of the domain.
    bool wallAt(Real x, Real y) const {
        const auto heated = [&](int d, Real coord) {
            const Side& sd = sides_[d];
            const Spec& sp = (sd.split && coord >= sd.splitAt) ? sd.b : sd.a;
            return sp.type == Bc::NoSlip && !sp.wallPlain();
        };
        return (!periodicX && ((x < x0 && heated(0, y)) ||
                               (x > x0 + lx && heated(1, y)))) ||
               (!periodicY && ((y < y0 && heated(2, x)) ||
                               (y > y0 + ly && heated(3, x))));
    }
    // The same per side (mm::Side bits), for the cut-cell classes: a side
    // that is such a wall over its whole length. A side with two conditions
    // of which one only is such a wall is left out.
    unsigned tightSides() const {
        unsigned m = 0;
        for (int d = 0; d < 4; ++d) {
            if (d < 2 ? periodicX : periodicY) continue;
            bool all = true;
            for (int k = 0; k < (sides_[d].split ? 2 : 1); ++k) {
                const Spec& sp = k ? sides_[d].b : sides_[d].a;
                all = all && sp.type == Bc::NoSlip && !sp.wallPlain();
            }
            if (all) m |= 1u << d;
        }
        return m;
    }
    // True if a side has two conditions of which one only is such a wall.
    bool hasPartTightSide() const {
        for (int d = 0; d < 4; ++d) {
            if ((d < 2 ? periodicX : periodicY) || !sides_[d].split) continue;
            const bool a = sides_[d].a.type == Bc::NoSlip &&
                           !sides_[d].a.wallPlain();
            const bool b = sides_[d].b.type == Bc::NoSlip &&
                           !sides_[d].b.wallPlain();
            if (a != b) return true;
        }
        return false;
    }
    bool hasTightWalls() const {
        for (int d = 0; d < 4; ++d) {
            if (d < 2 ? periodicX : periodicY) continue;
            for (int k = 0; k < (sides_[d].split ? 2 : 1); ++k) {
                const Spec& sp = k ? sides_[d].b : sides_[d].a;
                if (sp.type == Bc::NoSlip && !sp.wallPlain()) return true;
            }
        }
        return false;
    }

    // True if a side is built from the waves (cf. fillGhostSidesSpecies).
    bool hasWaveSides() const {
        for (int d = 0; d < 4; ++d) {
            if (d < 2 ? periodicX : periodicY) continue;
            if (wave_(sides_[d].a.type) ||
                (sides_[d].split && wave_(sides_[d].b.type)))
                return true;
        }
        return false;
    }

    // True if every ghost cell written by fillGhosts / fillGhostSides is the
    // copy of a cell up to component signs, whatever the state, or a value
    // independent of the grid content (cf. AmrGpuMLCut::ghostsCopyOrData).
    bool ghostsCopyOrData() const {
        for (int d = 0; d < 4; ++d) {
            if (d < 2 ? periodicX : periodicY) continue;
            for (int k = 0; k < (sides_[d].split ? 2 : 1); ++k) {
                const Spec& sp = k ? sides_[d].b : sides_[d].a;
                switch (sp.type) {
                case Bc::Transmissive:
                case Bc::Analytic:
                case Bc::Inflow:
                    break;
                case Bc::NoSlip: // moving / heated: built from the state
                    if (!sp.wallPlain()) return false;
                    break;
                case Bc::Reflective: // hydrostatic extrapolation under gravity
                    if ((d < 2 ? gx : gy) != 0) return false;
                    break;
                default: // built from the waves: depend on the state
                    return false;
                }
            }
        }
        return true;
    }

    // For the preflight printer: name, primitive state, shock speed
    // (0 unless RH-derived), plus the fastest signal speed of the case.
    struct StateInfo {
        std::string name;
        Prim w;
        Real shockSpeed;
    };
    std::vector<StateInfo> listStates() const {
        std::vector<StateInfo> out;
        for (const auto& [name, st] : states_)
            out.push_back({name, st.w, st.shockSpeed});
        return out;
    }
    Real maxSignalSpeed() const {
        Real s = 0;
        for (const auto& [name, st] : states_)
            s = std::max(s, std::max(std::fabs(st.w.u),
                                     std::fabs(st.w.v)) +
                                soundSpeedG(st.w, gammaOf_(st.gas)));
        return s;
    }

private:
    enum class Bc {
        Transmissive, Reflective, NoSlip, Analytic, Inflow, BackPressure,
        Reservoir, Outflow, Farfield, Inlet, MassFlow
    };
    // Sides whose ghost state comes from numerics/CharBC.hpp.
    static bool wave_(Bc b) {
        return b == Bc::BackPressure || b == Bc::Reservoir ||
               b == Bc::Outflow || b == Bc::Farfield || b == Bc::Inlet ||
               b == Bc::MassFlow;
    }
    struct Spec {
        Bc type = Bc::Transmissive;
        Prim inflow{};
        Real inflowG = 1 / (GAMMA - 1); // EOS closure of the inflow gas
        Real inflowY = 0;               // its mass fraction of gas 2
        Real pAmb = 0;                  // outflow: ambient pressure
        Real relax = 0;                 // outflow: relaxation time (0: none)
        // noslip: tangential velocity of the wall (along +y on left/right,
        // +x on bottom/top), and its thermal condition: 0 adiabatic,
        // 1 temperature wallT = p/rho imposed, 2 heat flux wallQ let in
        Real wallU = 0, wallT = 0, wallQ = 0;
        int wallHeat = 0;
        bool wallPlain() const { return wallU == 0 && wallHeat == 0; }
        // backpressure : schedule (t0,p0, t1,p1, ...) linéaire par morceaux,
        // maintenu avant t0 / après le dernier (plateaux = pauses de régime)
        std::vector<Real> bp;
    };
    static Real schedEval_(const std::vector<Real>& s, Real t) {
        const int n = int(s.size()) / 2;
        if (n == 0) return P_FLOOR;
        if (t <= s[0]) return s[1];
        for (int k = 0; k < n - 1; ++k)
            if (t <= s[2 * k + 2]) {
                const Real t0 = s[2 * k], p0 = s[2 * k + 1];
                const Real t1 = s[2 * k + 2], p1 = s[2 * k + 3];
                const Real f = t1 > t0 ? (t - t0) / (t1 - t0) : Real(1);
                return p0 + f * (p1 - p0);
            }
        return s[2 * (n - 1) + 1];
    }
    struct Side {
        Spec a;
        bool split = false;
        Real splitAt = 0; // on x for bottom/top, on y for left/right
        Spec b;
    };

    struct Region {
        enum class Shape {
            HalfPlane, BandX, BandY, Rect, Circle, SineX, Triangle, Polygon
        } shape;
        Real p[6] = {0, 0, 0, 0, 0, 0};
        // [solid]: the same numbers as the case file gives them, in double.
        // The cut-cell geometry takes these: rounded to fp32, a wall put on
        // a grid line is 1e-8 off it (cf. CaseDef::lattice).
        double pd[6] = {0, 0, 0, 0, 0, 0};
        cutcell::Polygon poly;    // Shape::Polygon: its vertices, in order
        Real speed = 0, norm = 1; // half-plane front motion
        Real vel[2] = {0, 0};     // [solid] prescribed translation velocity
        Real ramp = 0;            // [solid] smooth-start duration (0 = none)
        Real mass = 0;            // [solid] free body: its mass (0: prescribed)
        bool axisX = true, axisY = true; // [solid] free body: its freedoms
        bool hold = false;        // [solid] free body: held until lift-off
        Real spin = 0;            // [solid] angular velocity (prescribed, or
                                  // initial with inertia)
        Real inertia = 0;         // [solid] free rotation: moment of inertia
        Real center[2] = {0, 0};  // [solid] centre of rotation / of mass
        bool hasCenter = false;   // (else: centroid of the outline)
        Prim st{};
        Real Y = 0; // mass fraction of gas 2 (two-gas cases)
        WallHeat wall; // [solid] wall.N: thermal option of its wall
        int wallSlot = -1; // its slot in bodyWalls_ (-1: adiabatic)

        // Centre of rotation: center.N, else the centroid of the outline.
        std::array<double, 2> pivot() const {
            if (hasCenter) return {double(center[0]), double(center[1])};
            const cutcell::Polygon P = polygon();
            double a = 0, cx = 0, cy = 0;
            for (std::size_t i = 0; i < P.size(); ++i) {
                const auto& p = P[i];
                const auto& q = P[(i + 1) % P.size()];
                const double w = p[0] * q[1] - q[0] * p[1];
                a += w;
                cx += (p[0] + q[0]) * w;
                cy += (p[1] + q[1]) * w;
            }
            if (a == 0) return {0, 0};
            return {cx / (3 * a), cy / (3 * a)};
        }
        // The region as a polygon (rect, triangle, polygon only).
        cutcell::Polygon polygon() const {
            if (shape == Shape::Rect)
                return {{pd[0], pd[2]}, {pd[1], pd[2]}, {pd[1], pd[3]},
                        {pd[0], pd[3]}};
            if (shape == Shape::Triangle)
                return {{pd[0], pd[1]}, {pd[2], pd[3]}, {pd[4], pd[5]}};
            return poly;
        }

        bool inside(Real x, Real y, double t) const {
            switch (shape) {
            case Shape::Polygon: { // crossing number (any orientation)
                bool in = false;
                const std::size_t n = poly.size();
                for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
                    const double xi = poly[i][0], yi = poly[i][1];
                    const double xj = poly[j][0], yj = poly[j][1];
                    if ((yi > double(y)) != (yj > double(y)) &&
                        double(x) <
                            xi + (xj - xi) * (double(y) - yi) / (yj - yi))
                        in = !in;
                }
                return in;
            }
            case Shape::HalfPlane:
                return p[0] * x + p[1] * y <
                       p[2] + speed * norm * Real(t);
            case Shape::BandX: return x > p[0] && x < p[1];
            case Shape::BandY: return y > p[0] && y < p[1];
            case Shape::Rect:
                return x > p[0] && x < p[1] && y > p[2] && y < p[3];
            case Shape::Triangle: {
                // point-in-triangle (sommets (p0,p1),(p2,p3),(p4,p5)) :
                // les trois produits vectoriels de bord ont le même signe.
                const auto cross = [](Real ax, Real ay, Real bx, Real by,
                                      Real px, Real py) {
                    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
                };
                const Real d1 = cross(p[0], p[1], p[2], p[3], x, y);
                const Real d2 = cross(p[2], p[3], p[4], p[5], x, y);
                const Real d3 = cross(p[4], p[5], p[0], p[1], x, y);
                const bool neg = d1 < 0 || d2 < 0 || d3 < 0;
                const bool pos = d1 > 0 || d2 > 0 || d3 > 0;
                return !(neg && pos);
            }
            case Shape::SineX: // x < x0 + amp*cos(2*pi*y/lambda)
                return x < p[0] +
                               p[1] * std::cos(Real(2 * M_PI) * y / p[2]);
            default: {
                const Real dx = x - p[0], dy = y - p[1];
                return dx * dx + dy * dy < p[2] * p[2];
            }
            }
        }
    };

    struct Perturb {
        Prim::Var var = Prim::Var::Rho;
        // Sin: a=periods, b=amp | Erf: a=x0, b=width, c=amp
        // SinG (sin x gaussian in y): a=periods, b=amp, c=yc, d=sigma
        // Hydro (hydrostatic pressure): a=yref -> p += rho*gy*(y-yref)
        enum class Kind { Sin, Erf, SinG, Hydro } kind;
        Real a = 0, b = 0, c = 0, d = 0;

        void apply(Prim& w, Real x, Real y, Real x0, Real lx,
                   Real gy) const {
            switch (kind) {
            case Kind::Sin:
                w.add(var, b * Real(std::sin(2 * M_PI * double(a) *
                                             double((x - x0) / lx))));
                break;
            case Kind::Erf:
                w.add(var, c * Real(std::erf(double((x - a) / b))));
                break;
            case Kind::SinG: {
                const Real e = (y - c) / d;
                w.add(var,
                      b *
                          Real(std::sin(2 * M_PI * double(a) *
                                        double((x - x0) / lx))) *
                          Real(std::exp(-double(e) * e)));
                break;
            }
            case Kind::Hydro:
                w.p += w.rho * gy * (y - a);
                break;
            }
        }
    };

    // ---- parsing helpers --------------------------------------------------
    static std::vector<std::string> numbered_(const Config& cfg,
                                              const std::string& prefix) {
        std::vector<std::pair<int, std::string>> found;
        // probe indices 1..99 (sparse numbering allowed)
        for (int i = 1; i < 100; ++i) {
            const std::string key = prefix + std::to_string(i);
            if (cfg.has(key)) found.push_back({i, key});
        }
        std::sort(found.begin(), found.end());
        std::vector<std::string> out;
        for (auto& [i, k] : found) out.push_back(k);
        return out;
    }

    static std::vector<std::string> tokens_(const std::string& s) {
        std::istringstream in(s);
        std::vector<std::string> out;
        std::string tok;
        while (in >> tok) out.push_back(tok);
        return out;
    }
    static double numD_(const std::string& s) {
        char* end = nullptr;
        const double x = std::strtod(s.c_str(), &end);
        if (end == s.c_str() || *end != '\0')
            throw std::runtime_error("case file: not a number: " + s);
        return x;
    }
    static Real num_(const std::string& s) { return Real(numD_(s)); }

    struct NamedState {
        Prim w{};
        Real shockSpeed = 0; // lab-frame front speed (RH-derived states)
        int gas = 1;         // 1 or 2 (two-gas cases)
    };

    const NamedState& lookupState_(const std::string& name) const {
        const auto it = states_.find(name);
        if (it == states_.end())
            throw std::runtime_error("unknown state '" + name +
                                     "' (add a [state." + name +
                                     "] section)");
        return it->second;
    }

    // "shock = <upstream> mach <Ms> [+x|-x|+y|-y]": Rankine-Hugoniot
    // post-shock state for a shock moving at Mach Ms (relative to the
    // upstream gas) in the given direction. Stores the lab-frame shock
    // speed for `speed auto` fronts.
    NamedState parseShockState_(const std::string& spec) const {
        const auto toks = tokens_(spec);
        if (toks.size() < 3 || toks.size() > 4 || toks[1] != "mach")
            throw std::runtime_error(
                "shock state: expected '<state> mach <Ms> [+x|-x|+y|-y]'"
                ": " +
                spec);
        const NamedState& up = lookupState_(toks[0]);
        const Real Ms = num_(toks[2]);
        if (Ms <= 1)
            throw std::runtime_error("shock state: Ms must be > 1");
        const std::string dir =
            toks.size() == 4 ? toks[3] : std::string("+x");
        const Real sgn = (dir == "-x" || dir == "-y") ? Real(-1) : Real(1);
        const bool alongX = dir == "+x" || dir == "-x";
        if (!alongX && dir != "+y" && dir != "-y")
            throw std::runtime_error("shock state: bad direction " + dir);

        const Real ga = gammaOf_(up.gas);
        const Real c1 = soundSpeedG(up.w, ga);
        const Real M2 = Ms * Ms;
        NamedState s;
        s.w = up.w;
        s.gas = up.gas; // the shock runs in the upstream gas
        s.w.rho = up.w.rho * (ga + 1) * M2 / ((ga - 1) * M2 + 2);
        s.w.p = up.w.p * (1 + 2 * ga / (ga + 1) * (M2 - 1));
        const Real du = sgn * 2 * c1 / (ga + 1) * (Ms - 1 / Ms);
        const Real u1 = alongX ? up.w.u : up.w.v;
        if (alongX) s.w.u += du;
        else s.w.v += du;
        s.shockSpeed = u1 + sgn * Ms * c1; // lab frame
        return s;
    }

    Region parseRegion_(const std::string& spec) const {
        const auto toks = tokens_(spec);
        const auto colon = std::find(toks.begin(), toks.end(), ":");
        if (colon == toks.end() || colon + 1 == toks.end())
            throw std::runtime_error("region needs ': stateName' — " +
                                     spec);
        Region r;
        const NamedState& ns = lookupState_(*(colon + 1));
        r.st = ns.w;
        r.Y = ns.gas == 2 ? Real(1) : Real(0);
        const std::size_t n = std::size_t(colon - toks.begin());
        const auto need = [&](std::size_t want, const char* what) {
            if (n != want)
                throw std::runtime_error(std::string("malformed ") +
                                         what + " region: " + spec);
        };
        if (toks[0] == "halfplane") {
            if (n != 4 && n != 6)
                throw std::runtime_error("malformed halfplane: " + spec);
            r.shape = Region::Shape::HalfPlane;
            r.p[0] = num_(toks[1]);
            r.p[1] = num_(toks[2]);
            r.p[2] = num_(toks[3]);
            r.norm = std::sqrt(r.p[0] * r.p[0] + r.p[1] * r.p[1]);
            if (n == 6) {
                if (toks[4] != "speed")
                    throw std::runtime_error("expected 'speed': " + spec);
                if (toks[5] == "auto") {
                    // RH-derived state: front advances along the
                    // half-plane's own normal at the lab-frame shock
                    // speed.
                    if (ns.shockSpeed == 0)
                        throw std::runtime_error(
                            "speed auto needs a 'shock =' derived "
                            "state: " +
                            spec);
                    r.speed = std::fabs(ns.shockSpeed);
                } else {
                    r.speed = num_(toks[5]);
                }
            }
        } else if (toks[0] == "band") {
            need(4, "band");
            r.shape = toks[1] == "x" ? Region::Shape::BandX
                                     : Region::Shape::BandY;
            r.p[0] = num_(toks[2]);
            r.p[1] = num_(toks[3]);
        } else if (toks[0] == "rect") {
            need(5, "rect");
            r.shape = Region::Shape::Rect;
            for (int k = 0; k < 4; ++k) r.p[k] = num_(toks[1 + k]);
        } else if (toks[0] == "circle") {
            need(4, "circle");
            r.shape = Region::Shape::Circle;
            for (int k = 0; k < 3; ++k) r.p[k] = num_(toks[1 + k]);
        } else if (toks[0] == "sinex") {
            // sinex x0 amp lambda : X — everything left of the
            // cosine-perturbed interface x(y) = x0 + amp*cos(2 pi y/lambda)
            need(4, "sinex");
            r.shape = Region::Shape::SineX;
            for (int k = 0; k < 3; ++k) r.p[k] = num_(toks[1 + k]);
            if (r.p[2] == 0)
                throw std::runtime_error("sinex: lambda must be != 0");
        } else {
            throw std::runtime_error("unknown region shape: " + toks[0]);
        }
        return r;
    }

    // Solid region: the IC shape grammar without a state or motion —
    // "rect x0 x1 y0 y1 | circle cx cy r | halfplane a b c | band x|y lo hi
    //  | sinex x0 amp lambda | triangle x1 y1 x2 y2 x3 y3 | polygon x1 y1 ...
    //  xn yn". Reuses Region::inside (speed stays 0).
    Region parseSolidRegion_(const std::string& spec) const {
        const auto toks = tokens_(spec);
        const std::size_t n = toks.size();
        const auto need = [&](std::size_t want, const char* what) {
            if (n != want)
                throw std::runtime_error(std::string("malformed solid ") +
                                         what + " region: " + spec);
        };
        Region r;
        if (toks.empty()) throw std::runtime_error("empty solid region");
        if (toks[0] == "halfplane") {
            need(4, "halfplane");
            r.shape = Region::Shape::HalfPlane;
            r.p[0] = num_(toks[1]);
            r.p[1] = num_(toks[2]);
            r.p[2] = num_(toks[3]);
            r.norm = std::sqrt(r.p[0] * r.p[0] + r.p[1] * r.p[1]);
        } else if (toks[0] == "band") {
            need(4, "band");
            r.shape = toks[1] == "x" ? Region::Shape::BandX
                                     : Region::Shape::BandY;
            r.p[0] = num_(toks[2]);
            r.p[1] = num_(toks[3]);
        } else if (toks[0] == "rect") {
            need(5, "rect");
            r.shape = Region::Shape::Rect;
            for (int k = 0; k < 4; ++k) r.p[k] = num_(toks[1 + k]);
        } else if (toks[0] == "circle") {
            need(4, "circle");
            r.shape = Region::Shape::Circle;
            for (int k = 0; k < 3; ++k) r.p[k] = num_(toks[1 + k]);
        } else if (toks[0] == "sinex") {
            need(4, "sinex");
            r.shape = Region::Shape::SineX;
            for (int k = 0; k < 3; ++k) r.p[k] = num_(toks[1 + k]);
            if (r.p[2] == 0)
                throw std::runtime_error("solid sinex: lambda must be != 0");
        } else if (toks[0] == "triangle") {
            // triangle x1 y1 x2 y2 x3 y3 (sommets, ordre quelconque)
            need(7, "triangle");
            r.shape = Region::Shape::Triangle;
            for (int k = 0; k < 6; ++k) r.p[k] = num_(toks[1 + k]);
        } else if (toks[0] == "polygon") {
            // polygon x1 y1 x2 y2 ... xn yn: the vertices in order around
            // the body (either way), not closed; it may be concave but its
            // edges must not cross.
            if (n < 7 || n % 2 == 0)
                throw std::runtime_error(
                    "malformed solid polygon region (expected: polygon x1 "
                    "y1 x2 y2 x3 y3 ..., at least 3 vertices): " + spec);
            r.shape = Region::Shape::Polygon;
            for (std::size_t k = 1; k + 1 < n; k += 2)
                r.poly.push_back({numD_(toks[k]), numD_(toks[k + 1])});
            checkPolygon_(r.poly, spec);
        } else {
            throw std::runtime_error("unknown solid region shape: " +
                                     toks[0]);
        }
        // the numbers of the shape in double, for the cut-cell geometry
        if (r.shape == Region::Shape::Rect ||
            r.shape == Region::Shape::Circle ||
            r.shape == Region::Shape::HalfPlane ||
            r.shape == Region::Shape::Triangle)
            for (std::size_t k = 1; k < n && k <= 6; ++k)
                r.pd[k - 1] = numD_(toks[k]);
        return r;
    }

    // A polygon the cut cells can take: no repeated vertex, a non-zero area,
    // no two edges crossing or touching (other than neighbours at their
    // common vertex).
    static void checkPolygon_(const cutcell::Polygon& P,
                              const std::string& spec) {
        const std::size_t n = P.size();
        const auto bad = [&](const char* why) {
            throw std::runtime_error(std::string("solid polygon: ") + why +
                                     ": " + spec);
        };
        double area = 0, size = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& a = P[i];
            const auto& b = P[(i + 1) % n];
            if (a[0] == b[0] && a[1] == b[1]) bad("repeated vertex");
            area += a[0] * b[1] - b[0] * a[1];
            size = std::max(size, std::hypot(b[0] - a[0], b[1] - a[1]));
        }
        if (std::fabs(area) <= 1e-12 * size * size) bad("zero area");
        const auto orient = [](const std::array<double, 2>& a,
                               const std::array<double, 2>& b,
                               const std::array<double, 2>& c) {
            const double v =
                (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            return v > 0 ? 1 : v < 0 ? -1 : 0;
        };
        const auto onSeg = [](const std::array<double, 2>& a,
                              const std::array<double, 2>& b,
                              const std::array<double, 2>& c) {
            return c[0] >= std::min(a[0], b[0]) &&
                   c[0] <= std::max(a[0], b[0]) &&
                   c[1] >= std::min(a[1], b[1]) && c[1] <= std::max(a[1], b[1]);
        };
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = i + 1; j < n; ++j) {
                const bool neighbours = j == i + 1 || (i == 0 && j == n - 1);
                const auto &a = P[i], &b = P[(i + 1) % n];
                const auto &c = P[j], &d = P[(j + 1) % n];
                const int o1 = orient(a, b, c), o2 = orient(a, b, d);
                const int o3 = orient(c, d, a), o4 = orient(c, d, b);
                if (neighbours) { // share one vertex: must not fold back
                    const auto& far1 = j == i + 1 ? a : b;
                    const auto& far2 = j == i + 1 ? d : c;
                    const auto& mid = j == i + 1 ? b : a;
                    if (orient(far1, mid, far2) == 0 &&
                        (far1[0] - mid[0]) * (far2[0] - mid[0]) +
                                (far1[1] - mid[1]) * (far2[1] - mid[1]) > 0)
                        bad("an edge folds back on the previous one");
                    continue;
                }
                const bool cross =
                    (o1 != o2 && o3 != o4) ||
                    (o1 == 0 && onSeg(a, b, c)) || (o2 == 0 && onSeg(a, b, d)) ||
                    (o3 == 0 && onSeg(c, d, a)) || (o4 == 0 && onSeg(c, d, b));
                if (cross) bad("edges cross or touch");
            }
    }

    static Perturb parsePerturb_(const std::string& spec) {
        const auto toks = tokens_(spec);
        Perturb pb;
        const auto var = [&](const std::string& v) {
            if (v == "rho") return Prim::Var::Rho;
            if (v == "u") return Prim::Var::U;
            if (v == "v") return Prim::Var::V;
            if (v == "p") return Prim::Var::P;
            throw std::runtime_error("unknown perturb variable: " + v);
        };
        if (toks.size() == 4 && toks[1] == "sin") {
            pb.var = var(toks[0]);
            pb.kind = Perturb::Kind::Sin;
            pb.a = num_(toks[2]); // periods over the domain width
            pb.b = num_(toks[3]); // amplitude
            pb.c = 0;
        } else if (toks.size() == 6 && toks[1] == "sing") {
            pb.var = var(toks[0]);
            pb.kind = Perturb::Kind::SinG;
            pb.a = num_(toks[2]); // periods
            pb.b = num_(toks[3]); // amplitude
            pb.c = num_(toks[4]); // y center of the gaussian envelope
            pb.d = num_(toks[5]); // sigma
        } else if (toks.size() == 3 && toks[1] == "hydro") {
            if (toks[0] != "p")
                throw std::runtime_error(
                    "hydro perturb applies to p only");
            pb.var = Prim::Var::P;
            pb.kind = Perturb::Kind::Hydro;
            pb.a = num_(toks[2]); // reference height (p unchanged there)
        } else if (toks.size() == 5 && toks[1] == "erf") {
            pb.var = var(toks[0]);
            pb.kind = Perturb::Kind::Erf;
            pb.a = num_(toks[2]); // x0
            pb.b = num_(toks[3]); // width
            pb.c = num_(toks[4]); // amplitude
        } else {
            throw std::runtime_error("malformed perturb: " + spec);
        }
        return pb;
    }

    Spec parseSpec_(const std::vector<std::string>& toks, std::size_t i,
                    std::size_t end) const {
        Spec s;
        if (i >= end)
            throw std::runtime_error("empty boundary spec");
        const std::string& t = toks[i];
        if (t == "transmissive") s.type = Bc::Transmissive;
        else if (t == "reflective") s.type = Bc::Reflective;
        else if (t == "noslip") {
            // noslip [speed U] [T TW | flux Q]
            s.type = Bc::NoSlip;
            if ((end - i) % 2 == 0)
                throw std::runtime_error(
                    "noslip [speed U] [T TW | flux Q]");
            for (std::size_t k = i + 1; k < end; k += 2) {
                const std::string& o = toks[k];
                const Real v = num_(toks[k + 1]);
                if (o == "speed") s.wallU = v;
                else if ((o == "T" || o == "flux") && s.wallHeat == 0) {
                    s.wallHeat = o == "T" ? 1 : 2;
                    (o == "T" ? s.wallT : s.wallQ) = v;
                    if (o == "T" && !(v > 0))
                        throw std::runtime_error(
                            "noslip T: the temperature must be > 0");
                    if (o == "flux" && !(mu > 0))
                        throw std::runtime_error(
                            "noslip flux needs mu > 0 (the conductivity "
                            "comes from it)");
                } else
                    throw std::runtime_error(
                        "noslip: unknown or repeated option '" + o +
                        "' (speed U, then T TW or flux Q)");
            }
        }
        else if (t == "analytic") s.type = Bc::Analytic;
        else if (t == "inflow") {
            s.type = Bc::Inflow;
            if (i + 1 >= end)
                throw std::runtime_error("inflow needs a state name");
            const NamedState& ns = lookupState_(toks[i + 1]);
            s.inflow = ns.w;
            s.inflowG = 1 / (gammaOf_(ns.gas) - 1);
        } else if (t == "farfield") {
            // farfield NAME: open boundary on a medium in the state NAME
            // (entering or leaving flow, decided cell by cell by the waves).
            s.type = Bc::Farfield;
            if (i + 1 >= end)
                throw std::runtime_error("farfield needs a state name");
            const NamedState& ns = lookupState_(toks[i + 1]);
            s.inflow = ns.w;
            s.inflowG = 1 / (gammaOf_(ns.gas) - 1);
            s.inflowY = ns.gas == 2 ? Real(1) : Real(0);
        } else if (t == "inlet" || t == "massflow") {
            // inlet NAME: subsonic inlet, velocity and temperature of NAME
            // imposed; massflow NAME: its mass flux rho u and temperature.
            // The pressure comes from the interior.
            s.type = t == "inlet" ? Bc::Inlet : Bc::MassFlow;
            if (i + 2 != end)
                throw std::runtime_error(t + " needs a state name");
            const NamedState& ns = lookupState_(toks[i + 1]);
            s.inflow = ns.w;
            s.inflowG = 1 / (gammaOf_(ns.gas) - 1);
            s.inflowY = ns.gas == 2 ? Real(1) : Real(0);
        } else if (t == "outflow") {
            // outflow P: non-reflecting outflow towards an ambient medium
            // at rest at the pressure P.
            // `outflow P relax T`: the exterior follows the stream that
            // leaves, with the time constant T (cf. relaxOpenSides).
            s.type = Bc::Outflow;
            const bool rl = i + 4 == end && toks[i + 2] == "relax";
            if (i + 2 != end && !rl)
                throw std::runtime_error(
                    "outflow needs the ambient pressure: outflow P [relax "
                    "T]");
            s.pAmb = num_(toks[i + 1]);
            if (!(s.pAmb > 0))
                throw std::runtime_error(
                    "outflow: the ambient pressure must be > 0");
            if (rl) {
                s.relax = num_(toks[i + 3]);
                if (!(s.relax > 0))
                    throw std::runtime_error(
                        "outflow: the relaxation time must be > 0");
            }
        } else if (t == "reservoir") {
            // reservoir NOM : entrée subsonique à conditions d'arrêt
            // (NOM donne rho0, p0 ; la vitesse est déduite de la pression
            // intérieure -> non-réfléchissant, alimentation stable).
            s.type = Bc::Reservoir;
            if (i + 1 >= end)
                throw std::runtime_error("reservoir needs a state name");
            const NamedState& ns = lookupState_(toks[i + 1]);
            s.inflow = ns.w; // rho = rho0, p = p0 (état d'arrêt)
            s.inflowG = 1 / (gammaOf_(ns.gas) - 1);
            s.inflowY = ns.gas == 2 ? Real(1) : Real(0);
        } else if (t == "backpressure") {
            // backpressure t0 p0 t1 p1 ... : pression statique de sortie,
            // schedule linéaire par morceaux (plateaux = pauses de régime).
            // Sortie subsonique : on impose p(t) ; supersonique : transmissif.
            s.type = Bc::BackPressure;
            const std::size_t navail = end - (i + 1);
            if (navail < 4 || navail % 2 != 0)
                throw std::runtime_error(
                    "backpressure needs (t p) pairs: t0 p0 t1 p1 ...");
            for (std::size_t k = i + 1; k < end; ++k)
                s.bp.push_back(num_(toks[k]));
        } else
            throw std::runtime_error("unknown boundary type: " + t);
        return s;
    }

    Side parseSide_(const std::string& spec) const {
        const auto toks = tokens_(spec);
        Side side;
        const auto ifPos = std::find(toks.begin(), toks.end(), "if");
        if (ifPos == toks.end()) {
            side.a = parseSpec_(toks, 0, toks.size());
            return side;
        }
        // "<specA> if x|y < val else <specB>"
        const std::size_t i = std::size_t(ifPos - toks.begin());
        if (i + 4 > toks.size() || toks[i + 2] != "<")
            throw std::runtime_error("malformed split BC (expected 'if "
                                     "x < val else ...'): " +
                                     spec);
        const auto elsePos = std::find(toks.begin(), toks.end(), "else");
        if (elsePos == toks.end())
            throw std::runtime_error("split BC needs 'else': " + spec);
        side.a = parseSpec_(toks, 0, i);
        side.split = true;
        side.splitAt = num_(toks[i + 3]);
        side.b = parseSpec_(toks, std::size_t(elsePos - toks.begin()) + 1,
                            toks.size());
        return side;
    }

    // ---- ghost filling -----------------------------------------------------
    // dir: 0 left, 1 right, 2 bottom, 3 top. Column-/row-local types let
    // split sides pick the spec per ghost column.
    template <class G>
    void side_(G& g, double t, int dir) const {
        const Side& sd = sides_[dir];
        const bool xSide = dir < 2;
        const int n1 = xSide ? g.toty() : g.totx(); // sweep direction

        for (int s = 0; s < n1; ++s) {
            const Real coord = xSide ? g.yc(s) : g.xc(s);
            const Spec& sp =
                (sd.split && coord < sd.splitAt) ? sd.a
                : sd.split                       ? sd.b
                                                 : sd.a;
            for (int k = 0; k < NG; ++k) {
                int i, j, mi, mj; // ghost cell and mirror interior cell
                if (dir == 0) {
                    i = NG - 1 - k; j = s; mi = NG + k; mj = s;
                } else if (dir == 1) {
                    i = NG + g.nx + k; j = s;
                    mi = NG + g.nx - 1 - k; mj = s;
                } else if (dir == 2) {
                    i = s; j = NG - 1 - k; mi = s; mj = NG + k;
                } else {
                    i = s; j = NG + g.ny + k;
                    mi = s; mj = NG + g.ny - 1 - k;
                }
                switch (sp.type) {
                case Bc::Transmissive: {
                    // zero-gradient: copy nearest interior
                    const int ci = xSide ? (dir == 0 ? NG : NG + g.nx - 1)
                                         : mi;
                    const int cj = xSide ? mj
                                         : (dir == 2 ? NG : NG + g.ny - 1);
                    g.at(i, j) = g.at(ci, cj);
                    break;
                }
                case Bc::Reflective: {
                    Cons c = g.at(mi, mj);
                    if (xSide) c.mx = -c.mx;
                    else c.my = -c.my;
                    // Under gravity a mirrored pressure flips the
                    // hydrostatic gradient at the wall and pumps energy
                    // (boundary rows flip-flop until blow-up):
                    // extrapolate p hydrostatically instead.
                    const Real gn = xSide ? gx : gy;
                    if (gn != 0) {
                        Prim w = toPrim(c);
                        const Real dpos = xSide ? g.xc(i) - g.xc(mi)
                                                : g.yc(j) - g.yc(mj);
                        w.p = std::max(w.p + w.rho * gn * dpos, P_FLOOR);
                        c = toCons(w);
                    }
                    g.at(i, j) = c;
                    break;
                }
                case Bc::NoSlip: {
                    // viscous wall: mirror but flip BOTH momentum
                    // components -> zero wall velocity (adiabatic).
                    Cons c = g.at(mi, mj);
                    c.mx = -c.mx;
                    c.my = -c.my;
                    if (!sp.wallPlain()) {
                        // moving and/or heated wall: the ghost is such
                        // that the mean with its mirror cell is the wall
                        // value (velocity, temperature), or that their
                        // difference carries the heat flux; same pressure.
                        Prim w = toPrim(g.at(mi, mj));
                        w.u = (xSide ? Real(0) : 2 * sp.wallU) - w.u;
                        w.v = (xSide ? 2 * sp.wallU : Real(0)) - w.v;
                        if (sp.wallHeat) {
                            const Real Ti = w.p / w.rho;
                            const Real d = (2 * k + 1) * (xSide ? g.dx : g.dy);
                            const Real Tg =
                                sp.wallHeat == 1
                                    ? 2 * sp.wallT - Ti
                                    : Ti + sp.wallQ * d * (GAMMA - 1) *
                                               PRANDTL / (mu * GAMMA);
                            // a ghost temperature stays a temperature
                            w.rho = w.p / std::max(Tg, Real(0.2) * Ti);
                        }
                        c = toCons(w);
                    }
                    g.at(i, j) = c;
                    break;
                }
                case Bc::Analytic:
                    g.at(i, j) = state(g.xc(i), g.yc(j), t);
                    break;
                case Bc::Inflow:
                    g.at(i, j) = toConsG(sp.inflow, sp.inflowG);
                    break;
                case Bc::Reservoir:    // entrée à conditions d'arrêt
                case Bc::BackPressure: // pression de sortie imposée
                case Bc::Outflow:      // sortie non réfléchissante
                case Bc::Inlet:        // entrée à vitesse imposée
                case Bc::MassFlow:     // entrée à débit imposé
                case Bc::Farfield: {   // champ lointain
                    // état de bord par les ondes (numerics/CharBC.hpp),
                    // à partir de la maille intérieure la plus proche
                    const int ci = xSide ? (dir == 0 ? NG : NG + g.nx - 1)
                                         : mi;
                    const int cj = xSide ? mj
                                         : (dir == 2 ? NG : NG + g.ny - 1);
                    const Wave wv =
                        waveState_(sp, dir, t, toPrim(g.at(ci, cj)), GAMMA,
                                   unRefAt_(sp, dir, coord));
                    if (wv.copy) g.at(i, j) = g.at(ci, cj);
                    else g.at(i, j) = toCons(wv.w);
                    break;
                }
                }
            }
        }
    }

    // Ghost state of a wave-based spec on side `dir`, from the primitive
    // state `wi` of the interior cell and its gamma. `ext`: the gas at the
    // boundary is the exterior one; `copy`: the state is the interior one
    // (supersonic outflow), to copy as it is.
    struct Wave {
        Prim w;
        bool ext, copy;
    };
    Wave waveState_(const Spec& sp, int dir, double t, const Prim& wi,
                    Real gi, Real unRef) const {
        const bool xS = dir < 2;
        const Real sg = (dir & 1) ? Real(1) : Real(-1); // outward normal
        const auto toN = [&](const Prim& w) {
            return charbc::NState{w.rho, sg * (xS ? w.u : w.v),
                                  xS ? w.v : w.u, w.p};
        };
        const charbc::NState n = toN(wi);
        charbc::Result r;
        switch (sp.type) {
        case Bc::Outflow:
            r = charbc::outflow(n, gi, sp.pAmb, unRef);
            break;
        case Bc::Farfield:
            r = charbc::farfield(n, gi, toN(sp.inflow),
                                 1 + 1 / sp.inflowG);
            break;
        case Bc::Inlet:
            r = charbc::velocityInlet(n, gi, toN(sp.inflow));
            break;
        case Bc::MassFlow:
            r = charbc::massFlowInlet(n, gi, toN(sp.inflow));
            break;
        case Bc::BackPressure:
            r = charbc::pressure(n, gi, schedEval_(sp.bp, Real(t)));
            break;
        default: // Reservoir
            r = charbc::stagnation(n, gi, sp.inflow.p, sp.inflow.rho);
            break;
        }
        Prim w{r.w.rho, 0, 0, r.w.p};
        (xS ? w.u : w.v) = sg * r.w.un;
        (xS ? w.v : w.u) = r.w.ut;
        return {w, r.fromExterior, r.interior};
    }

    // Relaxed outflow: velocity of the exterior medium at the coordinate
    // `coord` along side `dir` (0 before the first base step).
    Real unRefAt_(const Spec& sp, int dir, Real coord) const {
        const std::vector<Real>& m = unRef_[dir];
        if (!(sp.relax > 0) || m.empty()) return 0;
        const bool xS = dir < 2;
        const Real h = xS ? ly / Real(ny) : lx / Real(nx);
        const int k = int(std::floor((coord - (xS ? y0 : x0)) / h));
        return m[std::size_t(std::clamp(k, 0, int(m.size()) - 1))];
    }

    // Two gases: wave-based ghosts of side `dir`, state and scalars (cf.
    // fillGhostSidesSpecies). Same cells and same nearest interior cell as
    // side_.
    // Two gases, viscous wall: the ghost cell is the image of its mirror
    // cell IN THE SAME GAS (Gamma and mass fraction of the mirror cell, not
    // the transmissive copy of the scalars), so that its temperature
    // p / rho, read with its own Gamma, is the one the wall asks for: the
    // mirror's (adiabatic), 2 TW - T (isothermal) or T + Q d / k with the
    // conductivity mu (1 + Gamma) / Pr of that gas. As side_, case NoSlip.
    template <class G, class PhiAt, class GmAt>
    void wallSide_(G& g, int dir, PhiAt* phiAt, GmAt* gmAt) const {
        const Side& sd = sides_[dir];
        if (sd.a.type != Bc::NoSlip && !(sd.split && sd.b.type == Bc::NoSlip))
            return;
        const bool xSide = dir < 2;
        const int n1 = xSide ? g.toty() : g.totx();
        for (int s = 0; s < n1; ++s) {
            const Real coord = xSide ? g.yc(s) : g.xc(s);
            const Spec& sp =
                (sd.split && coord < sd.splitAt) ? sd.a
                : sd.split                       ? sd.b
                                                 : sd.a;
            if (sp.type != Bc::NoSlip) continue;
            for (int k = 0; k < NG; ++k) {
                int i, j, mi, mj;
                if (dir == 0) {
                    i = NG - 1 - k; j = s; mi = NG + k; mj = s;
                } else if (dir == 1) {
                    i = NG + g.nx + k; j = s;
                    mi = NG + g.nx - 1 - k; mj = s;
                } else if (dir == 2) {
                    i = s; j = NG - 1 - k; mi = s; mj = NG + k;
                } else {
                    i = s; j = NG + g.ny + k;
                    mi = s; mj = NG + g.ny - 1 - k;
                }
                const Cons qm = g.at(mi, mj);
                const Real Gi = (*gmAt)(mi, mj);
                const Real Y = (*phiAt)(mi, mj) / std::max(qm.rho, RHO_FLOOR);
                Prim w = toPrimG(qm, Gi);
                w.u = (xSide ? Real(0) : 2 * sp.wallU) - w.u;
                w.v = (xSide ? 2 * sp.wallU : Real(0)) - w.v;
                if (sp.wallHeat) {
                    // (gases with their own properties: T = p / (rho R)
                    // and the conductivity of the gas of the cell)
                    const Real Yc = std::clamp(Y, Real(0), Real(1));
                    const Real Rg = gasTransport_ ? transport_.R(Yc) : Real(1);
                    const Real Ti = w.p / (w.rho * Rg);
                    const Real d = (2 * k + 1) * (xSide ? g.dx : g.dy);
                    const Real kg = gasTransport_ ? transport_.k(Yc, Gi)
                                                  : heatConductivityG(mu, Gi);
                    const Real Tg = sp.wallHeat == 1
                                        ? 2 * sp.wallT - Ti
                                        : Ti + sp.wallQ * d / kg;
                    w.rho = w.p / (Rg * std::max(Tg, Real(0.2) * Ti));
                }
                g.at(i, j) = toConsG(w, Gi);
                (*phiAt)(i, j) = w.rho * Y;
                (*gmAt)(i, j) = Gi;
            }
        }
    }
    template <class G, class PhiAt, class GmAt>
    void waveSide_(G& g, double t, int dir, PhiAt* phiAt, GmAt* gmAt) const {
        const Side& sd = sides_[dir];
        if (!wave_(sd.a.type) && !(sd.split && wave_(sd.b.type))) return;
        const bool xSide = dir < 2;
        const int n1 = xSide ? g.toty() : g.totx();
        for (int s = 0; s < n1; ++s) {
            const Real coord = xSide ? g.yc(s) : g.xc(s);
            const Spec& sp =
                (sd.split && coord < sd.splitAt) ? sd.a
                : sd.split                       ? sd.b
                                                 : sd.a;
            if (!wave_(sp.type)) continue;
            const int ci = xSide ? (dir == 0 ? NG : NG + g.nx - 1) : s;
            const int cj = xSide ? s : (dir == 2 ? NG : NG + g.ny - 1);
            const Cons qi = g.at(ci, cj);
            const Real Gi = (*gmAt)(ci, cj);
            const Real phi = (*phiAt)(ci, cj);
            const Wave wv = waveState_(sp, dir, t, toPrimG(qi, Gi),
                                       1 + 1 / Gi, unRefAt_(sp, dir, coord));
            Cons qb = qi;
            Real phib = phi, Gb = Gi;
            if (!wv.copy) {
                if (wv.ext) Gb = sp.inflowG;
                const Real Y = wv.ext ? sp.inflowY
                                      : phi / std::max(qi.rho, RHO_FLOOR);
                qb = toConsG(wv.w, Gb);
                phib = wv.w.rho * Y;
            }
            for (int k = 0; k < NG; ++k) {
                const int i = xSide ? (dir == 0 ? NG - 1 - k
                                                : NG + g.nx + k)
                                    : s;
                const int j = xSide ? s
                                    : (dir == 2 ? NG - 1 - k
                                                : NG + g.ny + k);
                g.at(i, j) = qb;
                (*phiAt)(i, j) = phib;
                (*gmAt)(i, j) = Gb;
            }
        }
    }

    Real gammaOf_(int gasIdx) const {
        if (!species_) return GAMMA;
        return gasIdx == 2 ? gas_.gamma2 : gas_.gamma1;
    }

    bool species_ = false;
    bool react_ = false;
    GasPair gas_;
    GasTransport transport_;    // [species] mu1, mu2, pr1, pr2, r1, r2
    bool gasTransport_ = false; // one of those keys is given
    Reaction reaction_;
    Real defY_ = 0;
    std::map<std::string, NamedState> states_;
    Prim def_{};
    std::vector<Region> regions_;
    std::vector<Region> solids_; // immersed solid regions ([solid])
    std::vector<cutcell::InjEdge> injEdges_; // [solid] inject.N
    Prim injState_{};
    Real injY_ = 0;
    double injRamp_ = 0; // [solid] inject_ramp.N: duration (0 = impulsive)
    Prim injFrom_{};     //                        start state
    std::vector<Perturb> perturbs_;
    Side sides_[4];
    mutable std::vector<Real> unRef_[4]; // memory of the relaxed outflows
};

} // namespace mm
