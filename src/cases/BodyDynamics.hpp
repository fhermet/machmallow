#pragma once
// Rigid bodies in translation and rotation: prescribed motion, or FREE
// bodies driven by the force and the torque of the fluid (bodyLoads: wall
// pressure + thrust of what they blow) and a gravity. A body turns about its
// centre (`px, py` at rest: its centre of mass), which carries the
// translation.
//
// Explicit coupling, once per base step [t^n, t^{n+1}]:
//   - during the step a free body moves at its velocity v^n: its outline is
//     x^n + v^n (t - t^n), a function of time the AMR classes can ask for at
//     any instant of the step (substeps, tagging horizon);
//   - after the step, the force F^{n+1} of the new state gives
//       v^{n+1} = v^n + dt ((F^{n+1} - j) / M + g) ,
//     and the body loses the mass it blew, M -= mdot dt (j: the momentum
//     that mass takes away when the body turns, zero otherwise).
//   - the rotation of a body free to turn goes the same way, on its angular
//     momentum: (I omega)^{n+1} = I omega^n + dt (tz - jz), jz being what the
//     blown mass takes away; the inertia of a body that loses mass follows
//     its mass (constant radius of gyration).
// The centre of mass is FIXED in the body, whatever it blows and where: the
// shift of the centre of mass of what is left (BodyLoad::sx, sy) is left
// out, and with it the angular momentum (shift rate) x (M v) about a fixed
// point — the dynamics do not depend on the frame.
// A body `held` stays at rest (and still loses mass) until that acceleration
// first points against the gravity.
// 1st order in time for the coupling.
#include "amr/BodyForce.hpp"
#include "geometry/CutCell.hpp"

#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace mm {

class BodyDynamics {
public:
    struct Body {
        cutcell::Polygon rest;      // outline at t = 0
        bool free = false;
        bool axisX = true, axisY = true; // degrees of freedom of a free body
        // held on its pad: at rest until the force of the fluid lifts it
        // against the gravity (a rocket waiting for its thrust to build up)
        bool held = false;
        double mass = 0;
        double ox = 0, oy = 0;      // free: offset at tn
        double vx = 0, vy = 0;      // free: velocity over the current step
        // prescribed: offset at time t
        std::function<std::array<double, 2>(double)> law;
        // rotation about the centre (px, py) (position at rest)
        double px = 0, py = 0;
        bool spinFree = false;      // driven by the torque of the fluid
        double inertia = 0;
        double th = 0, om = 0;      // free to turn: angle at tn, angular
                                    // velocity over the current step
        std::function<double(double)> spinLaw; // prescribed: angle at time t
    };
    std::vector<Body> bodies;
    double gx = 0, gy = 0; // gravity on the free bodies
    double tn = 0;         // start of the current step
    double accel = 0;      // largest acceleration of the last update
    double alpha = 0;      // largest angular acceleration of the last update

    bool anyFree() const {
        for (const Body& b : bodies)
            if (b.free || b.spinFree) return true;
        return false;
    }
    double angle(std::size_t k, double t) const {
        const Body& b = bodies[k];
        if (b.spinFree) return b.th + b.om * (t - tn);
        return b.spinLaw ? b.spinLaw(t) : 0.0;
    }
    double spin(std::size_t k, double t) const {
        const Body& b = bodies[k];
        if (b.spinFree) return b.om;
        if (!b.spinLaw) return 0.0;
        const double h = 1e-6;
        return (b.spinLaw(t + h) - b.spinLaw(t - h)) / (2 * h);
    }
    // farthest vertex from the centre
    double radius(std::size_t k) const {
        double r = 0;
        for (const auto& v : bodies[k].rest)
            r = std::max(r, std::hypot(v[0] - bodies[k].px, v[1] - bodies[k].py));
        return r;
    }
    std::array<double, 2> offset(std::size_t k, double t) const {
        const Body& b = bodies[k];
        if (b.free) return {b.ox + b.vx * (t - tn), b.oy + b.vy * (t - tn)};
        return b.law ? b.law(t) : std::array<double, 2>{0, 0};
    }
    std::array<double, 2> velocity(std::size_t k, double t) const {
        const Body& b = bodies[k];
        if (b.free) return {b.vx, b.vy};
        const double h = 1e-6;
        const auto p = offset(k, t + h), m = offset(k, t - h);
        return {(p[0] - m[0]) / (2 * h), (p[1] - m[1]) / (2 * h)};
    }
    // outlines at time t, in order (what AmrML / AmrGpuMLCut::bodiesAt expect)
    std::vector<cutcell::Polygon> at(double t) const {
        std::vector<cutcell::Polygon> out;
        out.reserve(bodies.size());
        for (std::size_t k = 0; k < bodies.size(); ++k) {
            const auto o = offset(k, t);
            const double a = angle(k, t);
            cutcell::Polygon P = bodies[k].rest;
            if (a == 0) { // translation: as it always was, bit for bit
                for (auto& v : P) { v[0] += o[0]; v[1] += o[1]; }
            } else {
                const double c = std::cos(a), s = std::sin(a);
                const double px = bodies[k].px, py = bodies[k].py;
                for (auto& v : P) {
                    const double rx = v[0] - px, ry = v[1] - py;
                    v[0] = px + o[0] + c * rx - s * ry;
                    v[1] = py + o[1] + s * rx + c * ry;
                }
            }
            out.push_back(std::move(P));
        }
        return out;
    }
    // rigid motion of each body at time t (BodyForce)
    std::vector<BodyMotion> motions(double t) const {
        std::vector<BodyMotion> m(bodies.size());
        for (std::size_t k = 0; k < bodies.size(); ++k) {
            const auto v = velocity(k, t), o = offset(k, t);
            m[k] = {v[0], v[1], spin(k, t), bodies[k].px + o[0],
                    bodies[k].py + o[1]};
        }
        return m;
    }
    // largest wall speed over the step [t, t + dt] and the next one
    // (time-step limit): the free bodies with the acceleration of their last
    // update
    double maxSpeed(double t, double dt) const {
        double w = 0;
        for (std::size_t k = 0; k < bodies.size(); ++k) {
            const auto v = velocity(k, t + 0.5 * dt);
            const double r = radius(k);
            w = std::max(w, std::hypot(v[0], v[1]) +
                                (bodies[k].free ? accel * dt : 0.0) +
                                r * (std::fabs(spin(k, t + 0.5 * dt)) +
                                     (bodies[k].spinFree ? alpha * dt : 0.0)));
        }
        return w;
    }

    // Loads of the state of `amr` at time t (the injecting `edges` are given
    // at rest, with their body: cf. CaseDef::injectEdges).
    template <class AMR>
    std::vector<BodyLoad> loads(const AMR& amr, double t,
                                const std::vector<cutcell::InjEdge>& edges,
                                const Prim& inj) const {
        const std::vector<cutcell::Polygon> now = at(t);
        std::vector<cutcell::Body> bs(now.size());
        for (std::size_t k = 0; k < now.size(); ++k) bs[k].poly = now[k];
        std::vector<cutcell::InjEdge> e;
        std::vector<cutcell::InjDisp> d;
        if (!edges.empty()) cutcell::movingInjEdges(edges, bs, e, d);
        return bodyLoads(amr, now, motions(t), e, inj);
    }

    // Checkpoint: what `advance` changes, in a fixed order (io/Checkpoint).
    static constexpr int kStatePerBody = 10;
    std::vector<double> state() const {
        std::vector<double> s{tn, accel, alpha};
        for (const Body& b : bodies)
            for (double v : {b.ox, b.oy, b.vx, b.vy, b.mass, b.th, b.om,
                             b.inertia, b.held ? 1.0 : 0.0,
                             b.free ? 1.0 : 0.0})
                s.push_back(v);
        return s;
    }
    void setState(const std::vector<double>& s) {
        if (s.size() != 3 + kStatePerBody * bodies.size())
            throw std::runtime_error(
                "checkpoint: its bodies are not those of the current case");
        tn = s[0];
        accel = s[1];
        alpha = s[2];
        for (std::size_t k = 0; k < bodies.size(); ++k) {
            const double* v = &s[3 + kStatePerBody * k];
            Body& b = bodies[k];
            if ((v[9] != 0) != b.free)
                throw std::runtime_error(
                    "checkpoint: its bodies are not those of the current "
                    "case");
            b.ox = v[0]; b.oy = v[1]; b.vx = v[2]; b.vy = v[3];
            b.mass = v[4]; b.th = v[5]; b.om = v[6]; b.inertia = v[7];
            b.held = v[8] != 0;
        }
    }

    // End of the step [tn, t1]: the free bodies take the loads `L` of the
    // state at t1.
    void advance(double t1, const std::vector<BodyLoad>& L) {
        const double dt = t1 - tn;
        accel = 0;
        alpha = 0;
        for (std::size_t k = 0; k < bodies.size(); ++k) {
            Body& b = bodies[k];
            if (!b.free && !b.spinFree) continue;
            double ax = 0, ay = 0;
            if (b.free) {
                b.ox += b.vx * dt; // = offset(k, t1), bit for bit
                b.oy += b.vy * dt;
                ax = b.axisX ? (L[k].fx - L[k].jx) / b.mass + gx : 0.0;
                ay = b.axisY ? (L[k].fy - L[k].jy) / b.mass + gy : 0.0;
                if (b.held) {
                    // lift-off (no gravity: nothing to hold against)
                    if (ax * gx + ay * gy < 0 || (gx == 0 && gy == 0))
                        b.held = false;
                    else ax = ay = 0;
                }
                b.vx += dt * ax;
                b.vy += dt * ay;
                accel = std::max(accel, std::hypot(ax, ay));
            }
            const double m0 = b.mass;
            if (b.free) {
                b.mass -= L[k].mdot * dt;
                if (!(b.mass > 0))
                    throw std::runtime_error(
                        "free body: it has blown its whole mass");
            }
            if (b.spinFree) {
                b.th += b.om * dt; // = angle(k, t1), bit for bit
                const double om0 = b.om;
                double am = b.inertia * b.om; // angular momentum
                if (!b.held) am += dt * (L[k].tz - L[k].jz);
                if (b.free) b.inertia *= b.mass / m0;
                b.om = am / b.inertia;
                alpha = std::max(alpha, std::fabs(b.om - om0) / dt);
            }
        }
        tn = t1;
    }
};

} // namespace mm
