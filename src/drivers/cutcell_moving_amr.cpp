// Moving cut cells, increment 4: the moving scheme inside AmrML (CPU).
// Every level rebuilds its geometry over each of its own (sub)steps, the
// redistribution is exchanged between sibling patches, the EB band follows
// the body (with a look-ahead to the next regrid), and reflux / restriction
// use the fluid fraction of the current geometry. Gates:
//   1. one level: AmrML reproduces the single-grid stepCutCellMovingO2;
//   2. free stream moving with the body on 3 subcycled levels, the body
//      crossing patch seams and the hierarchy being rebuilt as it goes;
//   3. closed box, body moving through a pressure pulse, 3 subcycled levels
//      with flow tagging: composite mass conservation;
//   4. accuracy: entropy blob + body moving with the flow (exact solution).
//      2 levels on a coarse base must do as well as the uniform fine grid,
//      and clearly better than the uniform coarse one;
//   5. shock piston on 2 levels: plateaus against the exact solution and an
//      L1 error close to the uniform fine grid's.

#include "amr/AmrML.hpp"
#include "core/Boundary.hpp"
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "physics/Euler.hpp"
#include "solver/CutCellMoving.hpp"
#include "solver/Muscl2D.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace mm;
using cutcell::Body;
using cutcell::Polygon;

namespace {

const double G = double(GAMMA);

// f(grid, geo, i, j) on every cell of the composite (finest available data)
template <class F>
void forComposite(const AmrML& amr, int levels, int bc, F f) {
    const int nf = amr.fineCells();
    for (int j = 0; j < amr.base.ny; ++j)
        for (int i = 0; i < amr.base.nx; ++i)
            if (levels < 2 || !amr.covered(1, i / bc, j / bc))
                f(amr.base, amr.baseGeo(), NG + i, NG + j);
    for (int l = 1; l < levels; ++l)
        for (const AmrML::Patch& p : amr.level(l).patches)
            for (int j = 0; j < nf; ++j)
                for (int i = 0; i < nf; ++i) {
                    const int gi = 2 * p.ci0 + i, gj = 2 * p.cj0 + j;
                    if (l < levels - 1 && amr.covered(l + 1, gi / bc, gj / bc))
                        continue;
                    f(p.grid, p.geo, NG + i, NG + j);
                }
}

AmrConfig config(int bc, int levels, int regridEvery, Real tag) {
    AmrConfig cfg;
    cfg.blockC = bc;
    cfg.maxLevels = levels;
    cfg.cutCell = true;
    cfg.cutCellO2 = true;
    cfg.reflux = true;
    cfg.subcycle = true;
    cfg.regridEvery = regridEvery;
    cfg.tagThreshold = tag;
    cfg.mu = 0;
    return cfg;
}

// Physical boundaries of the edge patches are filled at the fine level
// (project invariant): prolongated coarse ghosts would let mass through a wall.
void reflectiveSides(Grid& g, double, unsigned sides) {
    if (sides & SideLeft) fillReflectiveLeft(g);
    if (sides & SideRight) fillReflectiveRight(g);
    if (sides & SideBottom) fillReflectiveBottom(g);
    if (sides & SideTop) fillReflectiveTop(g);
}
void transmissiveSides(Grid& g, double, unsigned sides) {
    if (sides & SideLeft) fillTransmissiveLeft(g);
    if (sides & SideRight) fillTransmissiveRight(g);
    if (sides & SideBottom) fillTransmissiveBottom(g);
    if (sides & SideTop) fillTransmissiveTop(g);
}

// ---- entropy blob carried by a uniform flow, body moving with it -----------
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
    std::vector<Polygon> bodies(double t) const {
        return {cutcell::translated(poly, ux * t, uy * t)};
    }
    void fillOutside(Grid& g, double t) const {   // exact Dirichlet ghosts
        for (int j = 0; j < g.toty(); ++j)
            for (int i = 0; i < g.totx(); ++i) {
                const double x = double(g.xc(i)), y = double(g.yc(j));
                if (x < 0 || x > 1 || y < 0 || y > 1)
                    g.at(i, j) = toCons(exact(x, y, t));
            }
    }
};

// uniform single grid (limited 2nd order); returns the L1(rho) error
double blobSingle(const Blob& B, int N, Grid* out = nullptr) {
    Grid g(N, N, 0, 0, 1, 1);
    for (int j = 0; j < g.toty(); ++j)
        for (int i = 0; i < g.totx(); ++i)
            g.at(i, j) = toCons(B.exact(g.xc(i), g.yc(j), 0));
    double t = 0, tNow = 0;
    const auto fill = [&](Grid& gg) { B.fillOutside(gg, tNow); };
    cutcell::Geometry last;
    while (t < B.tEnd - 1e-12) {
        Real dt = Real(0.4) * g.dx / Real(1.0 + std::hypot(B.ux, B.uy));
        if (t + double(dt) > B.tEnd) dt = Real(B.tEnd - t);
        const double t1 = t + double(dt);
        Body b{B.bodies(t)[0], B.ux * double(dt), B.uy * double(dt),
               B.bodies(t1)[0]};
        const auto M = cutcell::buildMoving(g, {b}, double(dt));
        tNow = t;
        stepCutCellMovingO2(g, M, dt, fill, /*limited=*/true);
        t = t1;
        last = M.g1;
    }
    double l1 = 0, area = 0;
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            const double k = double(last.at(i, j).vol);
            if (k <= 1e-9) continue;
            l1 += k * std::fabs(double(toPrim(g.at(i, j)).rho) -
                                double(B.exact(g.xc(i), g.yc(j), B.tEnd).rho));
            area += k;
        }
    if (out) *out = g;
    return l1 / area;
}

struct BlobAmr {
    double l1 = 0;
    std::size_t cells = 0;
    Grid base{4, 4, 0, 0, 1, 1};
    bool refined = false;
};

BlobAmr blobAmr(const Blob& B, int N, int levels, int bc) {
    AmrML amr(N, N, 0, 0, 1, 1, config(bc, levels, 2, Real(0.02)));
    amr.bodiesAt = [&](double t) { return B.bodies(t); };
    amr.fillPhysicalGhosts = [&](Grid& g, double t) { B.fillOutside(g, t); };
    amr.fillPatchPhysical = [&](Grid& g, double t, unsigned) {
        B.fillOutside(g, t);
    };
    amr.init([&](Real x, Real y) { return toCons(B.exact(x, y, 0)); });
    const Real dxf = amr.base.dx / Real(1 << (levels - 1));
    double t = 0;
    while (t < B.tEnd - 1e-12) {
        // same fine step as the uniform grid of the finest resolution
        Real dt = Real(1 << (levels - 1)) * Real(0.4) * dxf /
                  Real(1.0 + std::hypot(B.ux, B.uy));
        if (t + double(dt) > B.tEnd) dt = Real(B.tEnd - t);
        amr.step(dt, t);
        t += double(dt);
    }
    BlobAmr r;
    double l1 = 0, area = 0;
    forComposite(amr, levels, bc,
                 [&](const Grid& g, const cutcell::Geometry& geo, int i,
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
    r.l1 = l1 / area;
    r.cells = amr.cellCount();
    r.base = amr.base;
    r.refined = levels < 2 || amr.patchCount(levels - 1) > 0;
    return r;
}

// ---- gate 2: free stream -----------------------------------------------------
double freeStreamAmr(double wx, double wy, std::size_t& maxFine) {
    const int N = 32, levels = 3, bc = 4;
    const Polygon poly{{0.22, 0.20}, {0.47, 0.26}, {0.41, 0.49}, {0.24, 0.43}};
    AmrML amr(N, N, 0, 0, 1, 1, config(bc, levels, 2, Real(1e30)));
    amr.bodiesAt = [&](double t) {
        return std::vector<Polygon>{cutcell::translated(poly, wx * t, wy * t)};
    };
    amr.fillPhysicalGhosts = [](Grid& g, double) {
        fillTransmissiveLeft(g); fillTransmissiveRight(g);
        fillTransmissiveBottom(g); fillTransmissiveTop(g);
    };
    amr.fillPatchPhysical = transmissiveSides;
    amr.init([&](Real, Real) {
        return toCons({Real(1.4), Real(wx), Real(wy), Real(1)});
    });
    const Real dt = Real(0.4) * amr.base.dx / Real(1.0 + std::hypot(wx, wy));
    double t = 0, err = 0;
    maxFine = 0;
    for (int n = 0; n < 60; ++n) {       // the body travels ~8 base cells
        amr.step(dt, t);
        t += double(dt);
        maxFine = std::max(maxFine, amr.patchCount(levels - 1));
        forComposite(amr, levels, bc,
                     [&](const Grid& g, const cutcell::Geometry& geo, int i,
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
    return err;
}

// ---- gate 3: closed box -------------------------------------------------------
double closedBoxDrift(int& steps, std::size_t& minFine, std::size_t& maxFine) {
    const int N = 32, levels = 3, bc = 4;
    const Polygon poly{{0.22, 0.30}, {0.40, 0.26}, {0.47, 0.44}, {0.27, 0.52}};
    const double wx = 0.35, wy = 0.15;
    AmrML amr(N, N, 0, 0, 1, 1, config(bc, levels, 2, Real(0.02)));
    amr.bodiesAt = [&](double t) {
        return std::vector<Polygon>{cutcell::translated(poly, wx * t, wy * t)};
    };
    amr.fillPhysicalGhosts = [](Grid& g, double) {
        fillReflectiveLeft(g); fillReflectiveRight(g);
        fillReflectiveBottom(g); fillReflectiveTop(g);
    };
    amr.fillPatchPhysical = reflectiveSides;
    amr.init([&](Real x, Real y) {
        const double r2 = (double(x) - 0.7) * (double(x) - 0.7) +
                          (double(y) - 0.6) * (double(y) - 0.6);
        return toCons({Real(1.4), 0, 0, Real(1.0 + 0.5 * std::exp(-r2 / 0.005))});
    });
    const double m0 = amr.fluidIntegral(0);
    double t = 0, drift = 0;
    steps = 0;
    minFine = std::size_t(-1);
    maxFine = 0;
    while (t < 0.8) {
        const Real dt = amr.maxStableDtAll(Real(0.4));
        amr.step(dt, t);
        t += double(dt);
        ++steps;
        drift = std::max(drift, std::fabs(amr.fluidIntegral(0) - m0) / m0);
        minFine = std::min(minFine, amr.patchCount(levels - 1));
        maxFine = std::max(maxFine, amr.patchCount(levels - 1));
    }
    return drift;
}

// ---- gate 5: shock piston ----------------------------------------------------
struct Piston {
    double w, rho0 = 1.4, p0 = 1.0, c0 = 1.0;
    double p2, rho2, Ws, p3, rho3, c3;
    explicit Piston(double w_) : w(w_) {
        double lo = 1, hi = 50;
        for (int it = 0; it < 200; ++it) {
            const double P = 0.5 * (lo + hi);
            const double u = c0 / G * (P - 1) *
                             std::sqrt((2 * G / (G + 1)) /
                                       (P + (G - 1) / (G + 1)));
            (u < w ? lo : hi) = P;
        }
        const double P = 0.5 * (lo + hi);
        p2 = P * p0;
        Ws = c0 * std::sqrt(1 + (G + 1) / (2 * G) * (P - 1));
        rho2 = rho0 * Ws / (Ws - w);
        c3 = c0 - 0.5 * (G - 1) * w;
        p3 = p0 * std::pow(c3 / c0, 2 * G / (G - 1));
        rho3 = rho0 * std::pow(c3 / c0, 2 / (G - 1));
    }
    Prim at(double x, double t, double xb, double xf) const {
        if (x > xf + w * t) {
            if (x < xf + Ws * t) return {Real(rho2), Real(w), 0, Real(p2)};
            return {Real(rho0), 0, 0, Real(p0)};
        }
        const double xi = (x - xb) / t;
        if (xi <= -c0) return {Real(rho0), 0, 0, Real(p0)};
        const double xiTail = 0.5 * (G + 1) * w - c0;
        if (xi >= xiTail) return {Real(rho3), Real(w), 0, Real(p3)};
        const double u = 2 / (G + 1) * (c0 + xi), c = c0 - 0.5 * (G - 1) * u;
        return {Real(rho0 * std::pow(c / c0, 2 / (G - 1))), Real(u), 0,
                Real(p0 * std::pow(c / c0, 2 * G / (G - 1)))};
    }
};

struct PistonResult {
    double l1 = 0, pFront = 0, pBack = 0;
    std::size_t cells = 0;
};

const double PL = 5.0, PXB = 2.0, PXF = 2.5;

// accumulate the L1 error and the plateau means from one cell
struct PistonStats {
    const Piston& ex;
    double T;
    double l1 = 0, vol = 0, sf = 0, nf = 0, sb = 0, nb = 0;
    void add(const Grid& g, const cutcell::Geometry& geo, int i, int j) {
        const double k = double(geo.at(i, j).vol) * double(g.dx) * double(g.dy);
        if (k <= 0) return;
        const double x = double(g.xc(i));
        const Prim w = toPrim(g.at(i, j));
        l1 += k * std::fabs(double(w.rho) - double(ex.at(x, T, PXB, PXF).rho));
        vol += k;
        const double face = PXF + ex.w * T, shock = PXF + ex.Ws * T;
        if (x > face + 0.25 * (shock - face) &&
            x < shock - 0.25 * (shock - face)) {
            sf += k * double(w.p); nf += k;
        }
        const double back = PXB + ex.w * T;
        const double tail = PXB + (0.5 * (G + 1) * ex.w - ex.c0) * T;
        if (x > tail + 0.25 * (back - tail) && x < back - 0.25 * (back - tail)) {
            sb += k * double(w.p); nb += k;
        }
    }
    PistonResult result() const {
        PistonResult r;
        r.l1 = l1 / vol;
        r.pFront = sf / nf;
        r.pBack = sb / nb;
        return r;
    }
};

PistonResult pistonSingle(int nx, const Piston& ex, double T) {
    const int ny = 4;
    const double h = PL / nx;
    Grid g(nx, ny, 0, 0, Real(PL), Real(ny * h));
    for (auto& q : g.q) q = toCons({Real(ex.rho0), 0, 0, Real(ex.p0)});
    const auto fill = [](Grid& gg) {
        fillTransmissiveLeft(gg); fillTransmissiveRight(gg);
        fillPeriodicY(gg);
    };
    const Polygon p0{{PXB, -1}, {PXF, -1}, {PXF, 2}, {PXB, 2}};
    double t = 0;
    cutcell::Geometry last;
    while (t < T - 1e-12) {
        Real dt = std::min(maxStableDt(g, Real(0.4)),
                           Real(0.5) * g.dx / Real(ex.w));
        if (t + double(dt) > T) dt = Real(T - t);
        const double t1 = t + double(dt);
        Body b{cutcell::translated(p0, ex.w * t, 0), ex.w * double(dt), 0,
               cutcell::translated(p0, ex.w * t1, 0)};
        const auto M = cutcell::buildMoving(g, {b}, double(dt));
        stepCutCellMovingO2(g, M, dt, fill, true);
        t = t1;
        last = M.g1;
    }
    PistonStats st{ex, T};
    for (int i = NG; i < NG + nx; ++i) st.add(g, last, i, NG + 1);
    PistonResult r = st.result();
    r.cells = std::size_t(nx) * ny;
    return r;
}

PistonResult pistonAmr(int nx, const Piston& ex, double T) {
    const int bc = 4, levels = 2, ny = bc;
    const double h = PL / nx;
    AmrConfig cfg = config(bc, levels, 2, Real(0.02));
    cfg.periodicY = true;
    AmrML amr(nx, ny, 0, 0, Real(PL), Real(ny * h), cfg);
    const Polygon p0{{PXB, -1}, {PXF, -1}, {PXF, 2}, {PXB, 2}};
    amr.bodiesAt = [&](double t) {
        return std::vector<Polygon>{cutcell::translated(p0, ex.w * t, 0)};
    };
    amr.fillPhysicalGhosts = [](Grid& g, double) {
        fillTransmissiveLeft(g); fillTransmissiveRight(g);
        fillPeriodicY(g);
    };
    amr.fillPatchPhysical = transmissiveSides;   // left / right only
    amr.init([&](Real, Real) {
        return toCons({Real(ex.rho0), 0, 0, Real(ex.p0)});
    });
    double t = 0;
    std::size_t cells = 0;                       // fine cells, at most
    while (t < T - 1e-12) {
        Real dt = std::min(amr.maxStableDtAll(Real(0.4)),
                           Real(0.5) * amr.base.dx / Real(ex.w));
        if (t + double(dt) > T) dt = Real(T - t);
        amr.step(dt, t);
        t += double(dt);
        cells = std::max(cells, amr.cellCount() - std::size_t(nx) * ny);
    }
    PistonStats st{ex, T};
    forComposite(amr, levels, bc,
                 [&](const Grid& g, const cutcell::Geometry& geo, int i,
                     int j) { st.add(g, geo, i, j); });
    PistonResult r = st.result();
    r.cells = cells;
    return r;
}

} // namespace

int main() {
    bool ok = true;
    const Blob B;

    // ---- 1. one level = the single-grid solver ----
    {
        const int N = 64;
        Grid ref(4, 4, 0, 0, 1, 1);
        const double eS = blobSingle(B, N, &ref);
        const BlobAmr a = blobAmr(B, N, 1, 4);
        double diff = 0;
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                const Cons& x = a.base.at(i, j);
                const Cons& y = ref.at(i, j);
                diff = std::max({diff, std::fabs(double(x.rho - y.rho)),
                                 std::fabs(double(x.mx - y.mx)),
                                 std::fabs(double(x.my - y.my)),
                                 std::fabs(double(x.E - y.E))});
            }
        std::printf("one level vs single grid (blob, N = %d): max |dU| = %.3e"
                    " (L1 errors %.4e / %.4e)\n", N, diff, a.l1, eS);
        // same scheme, same step sequence: only rounding may differ
        ok = ok && diff < 1e-5;
    }

    // ---- 2. free stream on 3 levels ----
    {
        std::size_t nFine = 0;
        const double e1 = freeStreamAmr(0.5, 0.25, nFine);
        std::printf("free stream, 3 subcycled levels, body at (0.5, 0.25): "
                    "max error %.3e (up to %zu finest patches)\n", e1, nFine);
        const double e2 = freeStreamAmr(-0.2, 0.6, nFine);
        std::printf("free stream, 3 subcycled levels, body at (-0.2, 0.6): "
                    "max error %.3e (up to %zu finest patches)\n", e2, nFine);
        ok = ok && e1 < 1e-5 && e2 < 1e-5 && nFine > 0;
    }

    // ---- 3. closed box ----
    {
        int steps = 0;
        std::size_t lo = 0, hi = 0;
        const double d = closedBoxDrift(steps, lo, hi);
        std::printf("closed box, 3 subcycled levels, flow tagging: mass drift "
                    "%.3e over %d steps (finest patches %zu..%zu)\n", d, steps,
                    lo, hi);
        // measured 1.3e-8: the fp32 rounding floor of ~100 steps on 3 levels
        ok = ok && d < 2e-7 && hi > lo;
    }

    // ---- 4. accuracy on the blob ----
    {
        const double e32 = blobSingle(B, 32), e64 = blobSingle(B, 64);
        const BlobAmr a = blobAmr(B, 32, 2, 4);
        std::printf("blob + body moving with the flow, L1(rho): uniform 32 "
                    "%.4e | uniform 64 %.4e | AMR 32 + 1 level %.4e "
                    "(%zu cells vs %d)\n", e32, e64, a.l1, a.cells, 64 * 64);
        ok = ok && a.refined && a.l1 < 1.15 * e64 && a.l1 < 0.5 * e32;
    }

    // ---- 5. shock piston ----
    {
        const Piston ex(0.25);
        const double T = std::min(1.6, 0.9 * 2.5 / ex.Ws);
        const PistonResult c = pistonSingle(200, ex, T);
        const PistonResult f = pistonSingle(400, ex, T);
        const PistonResult a = pistonAmr(200, ex, T);
        const double eF = std::fabs(a.pFront - ex.p2) / (ex.p2 - ex.p0);
        const double eB = std::fabs(a.pBack - ex.p3) / (ex.p0 - ex.p3);
        std::printf("shock piston 0.25 c0, L1(rho): uniform 200 %.4e | uniform "
                    "400 %.4e | AMR 200 + 1 level %.4e (%zu fine cells vs %zu)\n",
                    c.l1, f.l1, a.l1, a.cells, f.cells);
        std::printf("  AMR plateaus (fraction of the jump): front %.3e, back "
                    "%.3e\n", eF, eB);
        ok = ok && eF < 2e-3 && eB < 2e-3 && a.l1 < 1.15 * f.l1 &&
             a.cells < f.cells;
    }

    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
