// Moving cut cells, increment 5: Metal port (AmrGpuMLCut::bodiesAt), checked
// against the CPU oracle AmrML run in lock-step (same dt, same hierarchy).
// The CPU keeps the geometry, the ghosts, the extension of uncovered cells and
// the hand-over of covered ones; the GPU does gradients, fluxes, the extensive
// rate, D^c, the gathered redistribution and the update (cutcell.metal mv_*).
// Gates, each on the GPU run and on the CPU/GPU gap:
//   1. free stream moving with the body, 3 subcycled levels, 2nd order;
//   2. closed box, body moving through a pressure pulse, 3 subcycled levels
//      with flow tagging: composite mass conservation;
//   3. entropy blob + body moving with the flow (exact solution), 2 levels,
//      1st and 2nd order;
//   4. shock piston on 2 levels: plateaus against the exact solution;
//   5. viscous (increment 7): Rayleigh layer on a no-slip wall sliding and
//      advancing into the gas, 2 levels (cf. cutcell_moving_viscous);
//   6. WENO5 away from the bodies (cfg.weno, cf. weno_bodies): gates 2 and 3
//      again, the kernels against moving::wenoFace / wenoStates.

#include "amr/AmrGpuMLCut.hpp"
#include "amr/AmrML.hpp"
#include "backend/metal/MetalContext.hpp"
#include "core/Boundary.hpp"
#include "geometry/CutCell.hpp"
#include "physics/Euler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace mm;
using cutcell::Polygon;

namespace {

const double G = double(GAMMA);
const int BC = 4;
bool WENO = false; // gate 6: the runs that follow use cfg.weno

AmrConfig config(int levels, bool o2, Real tag) {
    AmrConfig cfg;
    cfg.blockC = BC;
    cfg.maxLevels = levels;
    cfg.cutCell = true;
    cfg.cutCellO2 = o2;
    cfg.weno = WENO;
    cfg.reflux = true;
    cfg.subcycle = true;
    cfg.regridEvery = 2;
    cfg.tagThreshold = tag;
    cfg.mu = 0;
    return cfg;
}

// f(grid, geo, i, j) on every cell of the composite (finest available data)
template <class AMR, class F>
void forComposite(const AMR& amr, int levels, F f) {
    const int nf = amr.fineCells();
    const GridRef b = amr.coarseRef();
    for (int j = 0; j < b.ny; ++j)
        for (int i = 0; i < b.nx; ++i)
            if (levels < 2 || !amr.covered(1, i / BC, j / BC))
                f(b, amr.baseGeo(), NG + i, NG + j);
    for (int l = 1; l < levels; ++l)
        for (const auto& p : amr.level(l).patches) {
            const GridRef g = amr.patchRef(l, p);
            for (int j = 0; j < nf; ++j)
                for (int i = 0; i < nf; ++i) {
                    const int gi = 2 * p.ci0 + i, gj = 2 * p.cj0 + j;
                    if (l < levels - 1 && amr.covered(l + 1, gi / BC, gj / BC))
                        continue;
                    f(g, p.geo, NG + i, NG + j);
                }
        }
}

template <class AMR>
double fluidMass(const AMR& amr, int levels) {
    double m = 0;
    forComposite(amr, levels,
                 [&](const GridRef& g, const cutcell::Geometry& geo, int i,
                     int j) {
                     m += double(geo.at(i, j).vol) * double(g.dx) *
                          double(g.dy) * double(g.at(i, j).rho);
                 });
    return m;
}

// Same hierarchy on both sides, and the largest gap between the two base
// grids over the cells holding fluid (relative to O(1) states).
template <class CPU, class GPU>
double gap(const CPU& cpu, const GPU& gpu, int levels, bool& sameMesh) {
    for (int l = 1; l < levels; ++l)
        if (cpu.patchCount(l) != gpu.patchCount(l)) sameMesh = false;
    const GridRef a = cpu.coarseRef(), b = gpu.coarseRef();
    double d = 0;
    for (int j = NG; j < NG + a.ny; ++j)
        for (int i = NG; i < NG + a.nx; ++i) {
            if (gpu.baseGeo().at(i, j).vol <= Real(1e-9)) continue;
            const Cons& x = a.at(i, j);
            const Cons& y = b.at(i, j);
            d = std::max({d, std::fabs(double(x.rho - y.rho)),
                          std::fabs(double(x.mx - y.mx)),
                          std::fabs(double(x.my - y.my)),
                          std::fabs(double(x.E - y.E)) / 2.5});
        }
    return d;
}

void reflective(auto& g) {
    fillReflectiveLeft(g); fillReflectiveRight(g);
    fillReflectiveBottom(g); fillReflectiveTop(g);
}
void transmissive(auto& g) {
    fillTransmissiveLeft(g); fillTransmissiveRight(g);
    fillTransmissiveBottom(g); fillTransmissiveTop(g);
}
void reflectiveSides(auto& g, unsigned s) {
    if (s & SideLeft) fillReflectiveLeft(g);
    if (s & SideRight) fillReflectiveRight(g);
    if (s & SideBottom) fillReflectiveBottom(g);
    if (s & SideTop) fillReflectiveTop(g);
}
void transmissiveSides(auto& g, unsigned s) {
    if (s & SideLeft) fillTransmissiveLeft(g);
    if (s & SideRight) fillTransmissiveRight(g);
    if (s & SideBottom) fillTransmissiveBottom(g);
    if (s & SideTop) fillTransmissiveTop(g);
}

// ---- 1. free stream ---------------------------------------------------------
bool freeStream(MetalContext& ctx) {
    const int N = 32, levels = 3;
    const double wx = 0.5, wy = 0.25;
    const Polygon poly{{0.22, 0.20}, {0.47, 0.26}, {0.41, 0.49}, {0.24, 0.43}};
    const auto bodies = [&](double t) {
        return std::vector<Polygon>{cutcell::translated(poly, wx * t, wy * t)};
    };
    const auto ic = [&](Real, Real) {
        return toCons({Real(1.4), Real(wx), Real(wy), Real(1)});
    };
    const auto wire = [&](auto& amr) {
        amr.bodiesAt = bodies;
        amr.fillPhysicalGhosts = [](auto& g, double) { transmissive(g); };
        amr.fillPatchPhysical = [](auto& g, double, unsigned s) {
            transmissiveSides(g, s);
        };
        amr.init(ic);
    };
    AmrML cpu(N, N, 0, 0, 1, 1, config(levels, true, Real(1e30)));
    AmrGpuMLCut gpu(ctx, N, N, 0, 0, 1, 1, config(levels, true, Real(1e30)));
    wire(cpu);
    wire(gpu);
    gpu.ghostsCopyOrData = true; // ghosts between stages on the GPU
    const Real dt = Real(0.4) * Real(1.0 / N) / Real(1.0 + std::hypot(wx, wy));
    double t = 0, err = 0;
    std::size_t nFine = 0;
    for (int n = 0; n < 60; ++n) {
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
        nFine = std::max(nFine, gpu.patchCount(levels - 1));
        forComposite(gpu, levels,
                     [&](const GridRef& g, const cutcell::Geometry& geo, int i,
                         int j) {
                         if (geo.at(i, j).vol <= Real(1e-9)) return;
                         const Prim w = toPrim(g.at(i, j));
                         err = std::max(
                             {err, std::fabs(double(w.rho) - 1.4) / 1.4,
                              std::fabs(double(w.u) - wx),
                              std::fabs(double(w.v) - wy),
                              std::fabs(double(w.p) - 1.0)});
                     });
    }
    bool same = true;
    const double d = gap(cpu, gpu, levels, same);
    std::printf("free stream, 3 subcycled levels, 2nd order: GPU max error "
                "%.3e | CPU/GPU gap %.3e (up to %zu finest patches)\n", err, d,
                nFine);
    return err < 1e-5 && d < 1e-5 && same && nFine > 0;
}

// ---- 2. closed box ------------------------------------------------------------
bool closedBox(MetalContext& ctx) {
    const int N = 32, levels = 3;
    const Polygon poly{{0.22, 0.30}, {0.40, 0.26}, {0.47, 0.44}, {0.27, 0.52}};
    const double wx = 0.35, wy = 0.15;
    const auto wire = [&](auto& amr) {
        amr.bodiesAt = [&](double t) {
            return std::vector<Polygon>{
                cutcell::translated(poly, wx * t, wy * t)};
        };
        amr.fillPhysicalGhosts = [](auto& g, double) { reflective(g); };
        amr.fillPatchPhysical = [](auto& g, double, unsigned s) {
            reflectiveSides(g, s);
        };
        amr.init([&](Real x, Real y) {
            const double r2 = (double(x) - 0.7) * (double(x) - 0.7) +
                              (double(y) - 0.6) * (double(y) - 0.6);
            return toCons(
                {Real(1.4), 0, 0, Real(1.0 + 0.5 * std::exp(-r2 / 0.005))});
        });
    };
    AmrML cpu(N, N, 0, 0, 1, 1, config(levels, true, Real(0.02)));
    AmrGpuMLCut gpu(ctx, N, N, 0, 0, 1, 1, config(levels, true, Real(0.02)));
    wire(cpu);
    wire(gpu);
    gpu.ghostsCopyOrData = true; // ghosts between stages on the GPU
    const double m0 = fluidMass(gpu, levels);
    double t = 0, drift = 0, dmax = 0;
    int steps = 0;
    bool same = true;
    std::size_t lo = std::size_t(-1), hi = 0;
    while (t < 0.8) {
        const Real dt = cpu.maxStableDtAll(Real(0.4));
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
        ++steps;
        drift = std::max(drift, std::fabs(fluidMass(gpu, levels) - m0) / m0);
        if (steps <= 40) dmax = std::max(dmax, gap(cpu, gpu, levels, same));
        lo = std::min(lo, gpu.patchCount(levels - 1));
        hi = std::max(hi, gpu.patchCount(levels - 1));
    }
    std::printf("%sclosed box, 3 subcycled levels, flow tagging: GPU mass drift "
                "%.3e over %d steps (finest patches %zu..%zu) | CPU/GPU gap "
                "over the first 40 steps %.3e, same hierarchy: %s\n",
                WENO ? "WENO5, " : "", drift, steps, lo, hi, dmax,
                same ? "yes" : "no");
    // mass: fp32 floor of ~100 steps on 3 levels. The gap is checked while the
    // two runs still share their hierarchy (rounding eventually flips a tag).
    return drift < 2e-7 && dmax < 1e-4 && same && hi > lo;
}

// ---- 3. entropy blob ----------------------------------------------------------
struct Blob {
    double ux = 0.6, uy = 0.3, A = 0.2, sig = 0.07, tEnd = 0.3;
    double bx0 = 0.36, by0 = 0.33;
    Polygon poly{{0.22, 0.20}, {0.40, 0.24}, {0.36, 0.33}, {0.25, 0.37}};
    Prim exact(double x, double y, double t) const {
        const double cx = bx0 + ux * t, cy = by0 + uy * t;
        const double r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
        return Prim{Real(1 + A * std::exp(-r2 / (2 * sig * sig))), Real(ux),
                    Real(uy), Real(1)};
    }
    void fillOutside(auto& g, double t) const {
        for (int j = 0; j < g.toty(); ++j)
            for (int i = 0; i < g.totx(); ++i) {
                const double x = double(g.xc(i)), y = double(g.yc(j));
                if (x < 0 || x > 1 || y < 0 || y > 1)
                    g.at(i, j) = toCons(exact(x, y, t));
            }
    }
};

template <class AMR>
double blobL1(const AMR& amr, const Blob& B, int levels) {
    double l1 = 0, area = 0;
    forComposite(amr, levels,
                 [&](const GridRef& g, const cutcell::Geometry& geo, int i,
                     int j) {
                     const double k = double(geo.at(i, j).vol) *
                                      double(g.dx) * double(g.dy);
                     if (k <= 0) return;
                     l1 += k * std::fabs(
                                   double(toPrim(g.at(i, j)).rho) -
                                   double(B.exact(g.xc(i), g.yc(j), B.tEnd)
                                              .rho));
                     area += k;
                 });
    return l1 / area;
}

bool blob(MetalContext& ctx, bool o2) {
    const Blob B;
    const int N = 32, levels = 2;
    const auto wire = [&](auto& amr) {
        amr.bodiesAt = [&](double t) {
            return std::vector<Polygon>{
                cutcell::translated(B.poly, B.ux * t, B.uy * t)};
        };
        amr.fillPhysicalGhosts = [&](auto& g, double t) {
            B.fillOutside(g, t);
        };
        amr.fillPatchPhysical = [&](auto& g, double t, unsigned) {
            B.fillOutside(g, t);
        };
        amr.init([&](Real x, Real y) { return toCons(B.exact(x, y, 0)); });
    };
    AmrML cpu(N, N, 0, 0, 1, 1, config(levels, o2, Real(0.02)));
    AmrGpuMLCut gpu(ctx, N, N, 0, 0, 1, 1, config(levels, o2, Real(0.02)));
    wire(cpu);
    wire(gpu);
    gpu.ghostsCopyOrData = true; // ghosts between stages on the GPU
    double t = 0;
    while (t < B.tEnd - 1e-12) {
        Real dt = Real(2) * Real(0.4) * Real(0.5 / N) /
                  Real(1.0 + std::hypot(B.ux, B.uy));
        if (t + double(dt) > B.tEnd) dt = Real(B.tEnd - t);
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
    }
    bool same = true;
    const double d = gap(cpu, gpu, levels, same);
    const double eC = blobL1(cpu, B, levels), eG = blobL1(gpu, B, levels);
    std::printf("%sblob + body moving with the flow, 2 levels, order %d: "
                "L1(rho) CPU %.4e, GPU %.4e | CPU/GPU gap %.3e, same "
                "hierarchy: %s\n",
                WENO ? "WENO5, " : "", o2 ? 2 : 1, eC, eG, d,
                same ? "yes" : "no");
    return std::fabs(eG - eC) < 0.02 * eC && d < 1e-4 && same;
}

// ---- 3b. pools that grow with the patches --------------------------------------
// The pool of a level starts with cfg.poolChunk slots and grows when it runs
// out. The blob on 3 levels, with pools that grow at every patch or so
// (chunk 1) and with pools that hold the whole domain from the start (the
// former layout): the same states bit for bit, and far fewer slots held.
// amr.max_patches below the need stops the run with a message.
bool pools(MetalContext& ctx) {
    const Blob B;
    const int N = 32, levels = 3;
    const auto wire = [&](auto& amr) {
        amr.bodiesAt = [&](double t) {
            return std::vector<Polygon>{
                cutcell::translated(B.poly, B.ux * t, B.uy * t)};
        };
        amr.fillPhysicalGhosts = [&](auto& g, double t) {
            B.fillOutside(g, t);
        };
        amr.fillPatchPhysical = [&](auto& g, double t, unsigned) {
            B.fillOutside(g, t);
        };
        amr.ghostsCopyOrData = true;
        amr.init([&](Real x, Real y) { return toCons(B.exact(x, y, 0)); });
    };
    AmrConfig small = config(levels, true, Real(0.02));
    AmrConfig whole = small;
    small.poolChunk = 1;
    whole.poolChunk = 1 << 30;
    AmrGpuMLCut a(ctx, N, N, 0, 0, 1, 1, small);
    AmrGpuMLCut b(ctx, N, N, 0, 0, 1, 1, whole);
    const std::size_t held0 = a.slotsHeld();
    wire(a);
    wire(b);
    double t = 0;
    while (t < B.tEnd - 1e-12) {
        Real dt = Real(2) * Real(0.4) * Real(0.5 / N) /
                  Real(1.0 + std::hypot(B.ux, B.uy));
        if (t + double(dt) > B.tEnd) dt = Real(B.tEnd - t);
        a.step(dt, t);
        b.step(dt, t);
        t += double(dt);
    }
    bool same = true;
    const double d = gap(a, b, levels, same);
    const std::size_t peak = a.slotsPeak();
    const std::size_t ha = a.slotsHeld(), hb = b.slotsHeld();
    AmrConfig tight = config(levels, true, Real(0.02));
    tight.maxPatches = int(peak / 2);
    bool stopped = false;
    try {
        AmrGpuMLCut c(ctx, N, N, 0, 0, 1, 1, tight);
        wire(c);
    } catch (const std::runtime_error& e) {
        stopped = std::string(e.what()).find("amr.max_patches") !=
                  std::string::npos;
    }
    std::printf("pools that grow, blob on 3 levels: gap with the pools of "
                "the whole domain %.3e, same hierarchy: %s | slots held %zu "
                "at start, %zu at the end for a peak of %zu in use (whole "
                "domain: %zu) | max_patches = %d stops the run: %s\n",
                d, same ? "yes" : "no", held0, ha, peak, hb, tight.maxPatches,
                stopped ? "yes" : "no");
    return d == 0.0 && same && a.slotsUsed() == b.slotsUsed() &&
           peak == b.slotsPeak() && ha > held0 &&
           ha <= peak + peak / 8 + std::size_t(levels) && ha < hb && stopped;
}

// ---- 3c. the cells a body covers do not bound the time step -------------------
// The viscous blob on 2 levels, CPU and GPU. After a few steps, every cell
// the body covers (base grid and patches) is given the floor of density and
// a velocity of 1e3: nothing of the fluid has changed, and the stable step
// must not either. Counted before the fix, such a cell brought the viscous
// limit mu / rho to zero (the 5-level run that stood still).
template <class AMR>
long poisonCovered(AMR& amr, int levels) {
    long n = 0;
    const Cons bad = toCons(Prim{Real(1e-10), Real(1e3), Real(1e3), Real(1e-10)});
    const auto paint = [&](const GridRef& g, const cutcell::Geometry& geo) {
        for (int j = NG; j < NG + g.ny; ++j)
            for (int i = NG; i < NG + g.nx; ++i)
                if (geo.at(i, j).vol <= Real(0)) {
                    g.q[g.idx(i, j)] = bad;
                    ++n;
                }
    };
    paint(amr.coarseRef(), amr.baseGeo());
    for (int l = 1; l < levels; ++l)
        for (const auto& p : amr.level(l).patches)
            paint(amr.patchRef(l, p), p.geo);
    return n;
}
bool dtCovered(MetalContext& ctx) {
    const Blob B;
    const int N = 32, levels = 2;
    AmrConfig cfg = config(levels, true, Real(0.02));
    cfg.mu = Real(1e-3);
    const auto wire = [&](auto& amr) {
        amr.bodiesAt = [&](double t) {
            return std::vector<Polygon>{
                cutcell::translated(B.poly, B.ux * t, B.uy * t)};
        };
        amr.fillPhysicalGhosts = [&](auto& g, double t) {
            B.fillOutside(g, t);
        };
        amr.fillPatchPhysical = [&](auto& g, double t, unsigned) {
            B.fillOutside(g, t);
        };
        amr.init([&](Real x, Real y) { return toCons(B.exact(x, y, 0)); });
    };
    AmrML cpu(N, N, 0, 0, 1, 1, cfg);
    AmrGpuMLCut gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    wire(cpu);
    wire(gpu);
    double t = 0;
    for (int n = 0; n < 4; ++n) {
        const Real dt = cpu.maxStableDtAll(Real(0.4));
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
    }
    const Real c0 = cpu.maxStableDtAll(Real(0.4));
    const Real g0 = gpu.maxStableDtAll(Real(0.4));
    const long nc = poisonCovered(cpu, levels), ng = poisonCovered(gpu, levels);
    const Real c1 = cpu.maxStableDtAll(Real(0.4));
    const Real g1 = gpu.maxStableDtAll(Real(0.4));
    std::printf("covered cells at the floor of density, viscous blob on 2 "
                "levels: stable dt CPU %.6e -> %.6e (%ld cells), GPU %.6e -> "
                "%.6e (%ld cells)\n",
                double(c0), double(c1), nc, double(g0), double(g1), ng);
    return nc > 50 && ng == nc && c1 == c0 && g1 == g0 &&
           std::fabs(double(g0) - double(c0)) < 1e-5 * double(c0);
}

// ---- 3d. the hierarchy of init is the one of the flow (cf. ml_amr, gate 4) ----
// The viscous blob on 4 levels: the patches after init, against those a
// regrid gives once a short step has filled the ghosts; and the same
// numbers of patches as the CPU class, level by level.
bool initHierarchy(MetalContext& ctx) {
    const Blob B;
    const int N = 32, levels = 4;
    AmrConfig cfg = config(levels, true, Real(0.02));
    const auto wire = [&](auto& amr) {
        amr.bodiesAt = [&](double t) {
            return std::vector<Polygon>{
                cutcell::translated(B.poly, B.ux * t, B.uy * t)};
        };
        amr.fillPhysicalGhosts = [&](auto& g, double t) {
            B.fillOutside(g, t);
        };
        amr.fillPatchPhysical = [&](auto& g, double t, unsigned) {
            B.fillOutside(g, t);
        };
        amr.init([&](Real x, Real y) { return toCons(B.exact(x, y, 0)); });
    };
    AmrML cpu(N, N, 0, 0, 1, 1, cfg);
    AmrGpuMLCut gpu(ctx, N, N, 0, 0, 1, 1, cfg);
    wire(cpu);
    wire(gpu);
    std::size_t n0 = 0, n1 = 0;
    bool same = true;
    for (int l = 1; l < levels; ++l) {
        n0 += gpu.patchCount(l);
        same = same && gpu.patchCount(l) == cpu.patchCount(l);
    }
    gpu.step(Real(0.01) * gpu.maxStableDtAll(Real(0.4)), 0);
    gpu.regrid();
    for (int l = 1; l < levels; ++l) n1 += gpu.patchCount(l);
    std::printf("init on 4 levels, moving blob: patches after init %zu, "
                "after a step and a regrid %zu (ratio %.2f, gate < 1.1), "
                "same as the CPU class: %s\n",
                n0, n1, double(n0) / double(n1), same ? "yes" : "NO");
    return n1 > 0 && double(n0) < 1.1 * double(n1) && same;
}

// ---- 4. shock piston ----------------------------------------------------------
bool piston(MetalContext& ctx) {
    const double w = 0.25, c0 = 1.0, p0 = 1.0, rho0 = 1.4;
    double lo = 1, hi = 50; // exact shock: w(P) by bisection
    for (int it = 0; it < 200; ++it) {
        const double P = 0.5 * (lo + hi);
        const double u = c0 / G * (P - 1) *
                         std::sqrt((2 * G / (G + 1)) / (P + (G - 1) / (G + 1)));
        (u < w ? lo : hi) = P;
    }
    const double p2 = 0.5 * (lo + hi) * p0;
    const double Ws = c0 * std::sqrt(1 + (G + 1) / (2 * G) * (p2 / p0 - 1));
    const double c3 = c0 - 0.5 * (G - 1) * w;
    const double p3 = p0 * std::pow(c3 / c0, 2 * G / (G - 1));

    const int nx = 200, ny = BC, levels = 2;
    const double L = 5.0, xb = 2.0, xf = 2.5, h = L / nx;
    const double T = std::min(1.6, 0.9 * 2.5 / Ws);
    const Polygon poly{{xb, -1}, {xf, -1}, {xf, 2}, {xb, 2}};
    AmrConfig cfg = config(levels, true, Real(0.02));
    cfg.periodicY = true;
    const auto wire = [&](auto& amr) {
        amr.bodiesAt = [&](double t) {
            return std::vector<Polygon>{cutcell::translated(poly, w * t, 0)};
        };
        amr.fillPhysicalGhosts = [](auto& g, double) {
            fillTransmissiveLeft(g); fillTransmissiveRight(g);
            fillPeriodicY(g);
        };
        amr.fillPatchPhysical = [](auto& g, double, unsigned s) {
            transmissiveSides(g, s);
        };
        amr.init([&](Real, Real) {
            return toCons({Real(rho0), 0, 0, Real(p0)});
        });
    };
    AmrML cpu(nx, ny, 0, 0, Real(L), Real(ny * h), cfg);
    AmrGpuMLCut gpu(ctx, nx, ny, 0, 0, Real(L), Real(ny * h), cfg);
    wire(cpu);
    wire(gpu);
    gpu.ghostsCopyOrData = true; // ghosts between stages on the GPU
    double t = 0;
    while (t < T - 1e-12) {
        Real dt = std::min(cpu.maxStableDtAll(Real(0.4)),
                           Real(0.5) * Real(h) / Real(w));
        if (t + double(dt) > T) dt = Real(T - t);
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
    }
    double sf = 0, nf = 0, sb = 0, nb = 0;
    forComposite(gpu, levels,
                 [&](const GridRef& g, const cutcell::Geometry& geo, int i,
                     int j) {
                     const double k = double(geo.at(i, j).vol);
                     if (k <= 0) return;
                     const double x = double(g.xc(i));
                     const double p = double(toPrim(g.at(i, j)).p);
                     const double face = xf + w * T, shock = xf + Ws * T;
                     if (x > face + 0.25 * (shock - face) &&
                         x < shock - 0.25 * (shock - face)) {
                         sf += k * p; nf += k;
                     }
                     const double back = xb + w * T;
                     const double tail = xb + (0.5 * (G + 1) * w - c0) * T;
                     if (x > tail + 0.25 * (back - tail) &&
                         x < back - 0.25 * (back - tail)) {
                         sb += k * p; nb += k;
                     }
                 });
    const double eF = std::fabs(sf / nf - p2) / (p2 - p0);
    const double eB = std::fabs(sb / nb - p3) / (p0 - p3);
    bool same = true;
    const double d = gap(cpu, gpu, levels, same);
    std::printf("shock piston 0.25 c0, 2 levels: GPU plateaus (fraction of the "
                "jump) front %.3e, back %.3e | CPU/GPU gap %.3e\n", eF, eB, d);
    // gap: a shock captured over 2-3 cells amplifies rounding differences
    // (measured 7e-4; the static lock-step gates allow 1e-2)
    return eF < 2e-3 && eB < 2e-3 && d < 1e-4;
}

// ---- 5. viscous: Rayleigh layer on a moving no-slip wall ------------------------
bool rayleigh(MetalContext& ctx) {
    const double rho = 1.4, nu = 5e-3, W = 0.05, vn = 0.1, t0 = 0.25, t1 = 1.0;
    const double yw0 = 0.2037;
    const int N = 32, levels = 2;
    const auto exact = [&](double y, double t) {
        const double eta =
            std::max(y - yw0 - vn * (t - t0), 0.0) / (2 * std::sqrt(nu * t));
        return Prim{Real(rho), Real(W * std::erfc(eta)), Real(vn), Real(1)};
    };
    const auto fillY = [&](auto& g, double t) {
        for (int j = 0; j < g.toty(); ++j) {
            if (j >= NG && j < NG + g.ny) continue;
            for (int i = 0; i < g.totx(); ++i)
                g.at(i, j) = toCons(exact(double(g.yc(j)), t));
        }
    };
    AmrConfig cfg = config(levels, true, Real(1e30));
    cfg.periodicX = true;
    cfg.mu = Real(rho * nu);
    const auto wire = [&](auto& amr) {
        amr.bodiesAt = [&](double s) {       // rigid slab, wider than the box
            const double x = W * s, yw = yw0 + vn * s;
            return std::vector<Polygon>{
                {{-5 + x, yw - 1}, {5 + x, yw - 1}, {5 + x, yw}, {-5 + x, yw}}};
        };
        amr.fillPhysicalGhosts = [&](auto& g, double s) {
            fillPeriodicX(g);
            fillY(g, t0 + s);
        };
        amr.fillPatchPhysical = [&](auto& g, double s, unsigned sd) {
            if (sd & (SideBottom | SideTop)) fillY(g, t0 + s);
        };
        amr.init([&](Real, Real y) { return toCons(exact(double(y), t0)); });
    };
    AmrML cpu(N / 4, N, 0, 0, Real(0.25), 1, cfg);
    AmrGpuMLCut gpu(ctx, N / 4, N, 0, 0, Real(0.25), 1, cfg);
    wire(cpu);
    wire(gpu);
    gpu.ghostsCopyOrData = true; // ghosts between stages on the GPU
    const Real dtC = cpu.maxStableDtAll(Real(0.4));
    const Real dtG = gpu.maxStableDtAll(Real(0.4));
    const int n = int(std::ceil((t1 - t0) / double(dtC)));
    const Real dt = Real((t1 - t0) / n);
    double s = 0, dEarly = 0;
    bool same = true;
    for (int k = 0; k < n; ++k) {
        cpu.step(dt, s);
        gpu.step(dt, s);
        s += double(dt);
        if (k < 3) dEarly = std::max(dEarly, gap(cpu, gpu, levels, same));
    }
    const auto l1 = [&](const auto& amr) {
        double e = 0, area = 0;
        forComposite(amr, levels,
                     [&](const GridRef& g, const cutcell::Geometry& geo, int i,
                         int j) {
                         const double k = double(geo.at(i, j).vol) *
                                          double(g.dx) * double(g.dy);
                         if (k <= 0) return;
                         e += k * std::fabs(double(toPrim(g.at(i, j)).u) -
                                            double(exact(double(g.yc(j)),
                                                         t0 + s).u)) / W;
                         area += k;
                     });
        return e / area;
    };
    const double d = gap(cpu, gpu, levels, same);
    const double eC = l1(cpu), eG = l1(gpu);
    std::printf("viscous: Rayleigh layer on a wall sliding + advancing, 2 "
                "levels: L1(u)/W CPU %.4e, GPU %.4e | CPU/GPU gap %.3e over "
                "the first 3 steps, %.3e at the end | stable dt CPU %.4e, "
                "GPU %.4e\n", eC, eG, dEarly, d, double(dtC), double(dtG));
    // lock-step over the whole run
    return dEarly < 1e-5 && std::fabs(eG - eC) < 0.01 * eC && d < 1e-5 &&
           same && std::fabs(double(dtG - dtC)) < 1e-3 * double(dtC);
}

} // namespace

int main() {
    MetalContext ctx;
    bool ok = true;
    ok = freeStream(ctx) && ok;
    ok = closedBox(ctx) && ok;
    ok = blob(ctx, false) && ok;
    ok = blob(ctx, true) && ok;
    ok = pools(ctx) && ok;
    ok = dtCovered(ctx) && ok;
    ok = initHierarchy(ctx) && ok;
    ok = piston(ctx) && ok;
    ok = rayleigh(ctx) && ok;
    WENO = true;
    ok = closedBox(ctx) && ok;
    ok = blob(ctx, true) && ok;
    WENO = false;
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
