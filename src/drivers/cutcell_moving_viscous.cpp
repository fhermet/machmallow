// Moving cut cells, increment 7: viscous flow, moving NO-SLIP wall (AmrML).
// The wall drags the gas with the traction mu (u - w)_t / d_n and gives it
// the work of that traction. Exact solution: Rayleigh's problem (Stokes'
// first problem) — a plane wall sliding at W in a gas at rest diffuses
// u = W erfc(eta), eta = (y - y_wall) / (2 sqrt(nu t)) — run at Mach 0.05,
// from t0 > 0 (smooth start), on a wall that does not sit on a grid line:
//   1. free stream moving with a body, mu > 0: preserved;
//   2. wall sliding along itself: convergence to the exact profile;
//   3. the same wall also ADVANCING into / RETREATING from the gas, which
//      moves with it (the exact solution is the same profile, convected):
//      cells are covered / uncovered inside the boundary layer;
//   4. the wall at rest (gas sliding past it): the moving path gives the
//      static no-slip scheme back;
//   5. work of the traction: in a closed channel the sliding wall is the only
//      source of momentum and of energy, so dE = w_wall * dPx exactly — also
//      in a frame boosted along the wall, where that work is 7 times larger;
//   6. two AMR levels on the advancing wall.
// 2nd order in every case: the wall shear takes the velocity at a probe
// point inside the fluid (solver/CutCell2D.hpp, wallProbeDistance).

#include "amr/AmrML.hpp"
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

const int BC = 4;
const double RHO = 1.4, P0 = 1.0;           // c0 = 1
const double NU = 5e-3, MU = RHO * NU;
const double W = 0.05;                      // wall speed along itself
const double T0 = 0.25, T1 = 1.0;           // layer 2 sqrt(nu t): 0.07 -> 0.14

AmrConfig config(int levels, Real tag) {
    AmrConfig cfg;
    cfg.blockC = BC;
    cfg.maxLevels = levels;
    cfg.cutCell = true;
    cfg.cutCellO2 = true;
    cfg.reflux = true;
    cfg.subcycle = true;
    cfg.regridEvery = 2;
    cfg.tagThreshold = tag;
    cfg.mu = Real(MU);
    return cfg;
}

template <class F>
void forComposite(const AmrML& amr, int levels, F f) {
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

// Rayleigh layer on a wall at y = yw0 + vn (t - T0), sliding at ub + W in a
// gas moving at (ub, vn).
struct Rayleigh {
    double yw0 = 0.2037, vn = 0, ub = 0;
    bool wallFrame = false;   // frame of the wall: body at rest, gas at -W
    bool closedTop = false;   // slip wall on top instead of the exact state
    bool staticPath = false;  // (wallFrame) static cut cells, no bodiesAt
    double wall(double t) const { return yw0 + vn * (t - T0); }
    Prim exact(double y, double t) const {
        const double eta = std::max(y - wall(t), 0.0) / (2 * std::sqrt(NU * t));
        return Prim{Real(RHO),
                    Real(ub + W * std::erfc(eta) - (wallFrame ? W : 0.0)),
                    Real(vn), Real(P0)};
    }
    void fillY(Grid& g, double t) const {         // exact state above / below
        if (closedTop) fillReflectiveTop(g);
        for (int j = 0; j < (closedTop ? NG : g.toty()); ++j) {
            if (j >= NG && j < NG + g.ny) continue;
            for (int i = 0; i < g.totx(); ++i)
                g.at(i, j) = toCons(exact(double(g.yc(j)), t));
        }
    }
};

struct Result {
    double l1 = 0;                 // L1 error on u, in units of W
    std::size_t cells = 0;
    std::vector<Cons> base;        // base grid, interior (uniform runs)
    double dE = 0, dPx = 0;        // change of the fluid totals over the run
    double E0 = 0;                 // initial total energy
};

Result run(const Rayleigh& R, int N, int levels) {
    AmrConfig cfg = config(levels, Real(1e30));
    cfg.periodicX = true;
    AmrML amr(N / 4, N, 0, 0, Real(0.25), 1, cfg);
    // sim time s = t - T0
    // rigid translation of a slab 1 thick, far wider than the domain
    const auto slab = [&](double s) {
        const double x = R.wallFrame ? 0.0 : (R.ub + W) * s;
        const double yw = R.wall(T0 + s);
        return Polygon{
            {-5 + x, yw - 1}, {5 + x, yw - 1}, {5 + x, yw}, {-5 + x, yw}};
    };
    if (R.staticPath)
        amr.momentFn = [&](double x0, double x1, double y0, double y1) {
            return cutcell::polygonMoments(slab(0), x0, x1, y0, y1);
        };
    else
        amr.bodiesAt = [&](double s) {
            return std::vector<Polygon>{slab(s)};
        };
    amr.fillPhysicalGhosts = [&](Grid& g, double s) {
        fillPeriodicX(g);
        R.fillY(g, T0 + s);
    };
    amr.fillPatchPhysical = [&](Grid& g, double s, unsigned sd) {
        if (sd & (SideBottom | SideTop)) R.fillY(g, T0 + s);
    };
    amr.init([&](Real, Real y) { return toCons(R.exact(double(y), T0)); });
    // fixed step: the stable one of the initial state (convective + viscous
    // + thermal diffusion limits), the flow only slows down afterwards
    const double span = T1 - T0;
    const int n = int(std::ceil(span / double(amr.maxStableDtAll(Real(0.4)))));
    const Real dt = Real(span / n);
    Result r;
    r.E0 = amr.fluidIntegral(3);
    r.dE = -r.E0;
    r.dPx = -amr.fluidIntegral(1);
    double s = 0;
    for (int k = 0; k < n; ++k) {
        amr.step(dt, s);
        s += double(dt);
    }
    r.dE += amr.fluidIntegral(3);
    r.dPx += amr.fluidIntegral(1);
    double area = 0;
    forComposite(amr, levels,
                 [&](const GridRef& g, const cutcell::Geometry& geo, int i,
                     int j) {
                     const double k = double(geo.at(i, j).vol) * double(g.dx) *
                                      double(g.dy);
                     if (k <= 0) return;
                     r.l1 += k * std::fabs(double(toPrim(g.at(i, j)).u) -
                                           double(R.exact(double(g.yc(j)),
                                                          T0 + s).u)) / W;
                     area += k;
                     ++r.cells;
                 });
    r.l1 /= area;
    const GridRef b = amr.coarseRef();
    for (int j = NG; j < NG + b.ny; ++j)
        for (int i = NG; i < NG + b.nx; ++i)
            r.base.push_back(amr.baseGeo().at(i, j).vol > Real(1e-9)
                                 ? b.at(i, j) : Cons{0, 0, 0, 0});
    return r;
}

// ---- 1. free stream -----------------------------------------------------------
bool freeStream() {
    const int N = 32, levels = 2;
    const double wx = 0.3, wy = 0.2;
    const Polygon poly{{0.22, 0.20}, {0.47, 0.26}, {0.41, 0.49}, {0.24, 0.43}};
    AmrML amr(N, N, 0, 0, 1, 1, config(levels, Real(1e30)));
    amr.bodiesAt = [&](double t) {
        return std::vector<Polygon>{cutcell::translated(poly, wx * t, wy * t)};
    };
    const auto tr = [](Grid& g, unsigned s) {
        if (s & SideLeft) fillTransmissiveLeft(g);
        if (s & SideRight) fillTransmissiveRight(g);
        if (s & SideBottom) fillTransmissiveBottom(g);
        if (s & SideTop) fillTransmissiveTop(g);
    };
    amr.fillPhysicalGhosts = [&](Grid& g, double) {
        tr(g, SideLeft | SideRight | SideBottom | SideTop);
    };
    amr.fillPatchPhysical = [&](Grid& g, double, unsigned s) { tr(g, s); };
    amr.init([&](Real, Real) {
        return toCons({Real(RHO), Real(wx), Real(wy), Real(P0)});
    });
    const Real dt = Real(0.4 / N / (1.0 + std::hypot(wx, wy)));
    double t = 0, err = 0;
    for (int n = 0; n < 40; ++n) {
        amr.step(dt, t);
        t += double(dt);
        forComposite(amr, levels,
                     [&](const GridRef& g, const cutcell::Geometry& geo, int i,
                         int j) {
                         if (geo.at(i, j).vol <= Real(1e-9)) return;
                         const Prim w = toPrim(g.at(i, j));
                         err = std::max({err,
                                         std::fabs(double(w.rho) - RHO) / RHO,
                                         std::fabs(double(w.u) - wx),
                                         std::fabs(double(w.v) - wy),
                                         std::fabs(double(w.p) - P0)});
                     });
    }
    std::printf("free stream moving with the body, mu = %.1e, 2 levels: max "
                "error %.3e\n", MU, err);
    return err < 1e-5;
}

} // namespace

int main() {
    bool ok = freeStream();

    // 2-3. convergence to the exact profile
    struct Case { const char* name; Rayleigh R; };
    Rayleigh slide, adv, ret;
    adv.vn = 0.1;
    ret.vn = -0.1;
    ret.yw0 = 0.2787;
    const Case cases[] = {{"sliding", slide},
                          {"sliding + advancing", adv},
                          {"sliding + retreating", ret}};
    std::printf("Rayleigh layer on a no-slip wall at W = %.2f c0, nu = %.0e, "
                "t = %.2f -> %.2f; L1 error on u / W:\n", W, NU, T0, T1);
    double eAdv32 = 0, eAdv64 = 0;
    for (const Case& c : cases) {
        const double e32 = run(c.R, 32, 1).l1, e64 = run(c.R, 64, 1).l1;
        const double e128 = run(c.R, 128, 1).l1;
        const double o1 = std::log2(e32 / e64), o2 = std::log2(e64 / e128);
        std::printf("  %-22s N = 32: %.3e | 64: %.3e (order %.2f) | 128: "
                    "%.3e (order %.2f)\n", c.name, e32, e64, o1, e128, o2);
        // 2nd order, wall moving or not (probe-point wall shear)
        ok = ok && e128 < 2.5e-4 && o2 > 1.7;
        if (c.R.vn > 0) { eAdv32 = e32; eAdv64 = e64; }
    }

    // 4. wall at rest: moving path == static path
    {
        Rayleigh mv = slide, st = slide;
        mv.wallFrame = st.wallFrame = true;
        st.staticPath = true;
        const Result a = run(mv, 64, 1), b = run(st, 64, 1);
        double d = 0;
        for (std::size_t k = 0; k < a.base.size(); ++k)
            d = std::max({d, std::fabs(double(a.base[k].rho - b.base[k].rho)),
                          std::fabs(double(a.base[k].mx - b.base[k].mx)),
                          std::fabs(double(a.base[k].my - b.base[k].my)),
                          std::fabs(double(a.base[k].E - b.base[k].E))});
        std::printf("wall at rest, gas sliding past (N = 64): moving path vs "
                    "static no-slip scheme, max |dU| = %.3e (L1 %.3e / "
                    "%.3e)\n", d, a.l1, b.l1);
        // (not bit for bit: the two paths order their sums differently)
        ok = ok && d < 1e-5 && std::fabs(a.l1 - b.l1) < 1e-2 * b.l1;
        // the flow is invariant along the wall and must stay so: largest
        // variation of the x-momentum along a row (periodic base-grid
        // ghosts, limiter insensitive to rounding)
        const int nx = 64 / 4;
        double var[2] = {0, 0};
        for (int k = 0; k < 2; ++k) {
            const std::vector<Cons>& q = k ? b.base : a.base;
            for (std::size_t r = 0; r + nx <= q.size(); r += nx) {
                Real lo = q[r].mx, hi = lo;
                for (int i = 1; i < nx; ++i) {
                    lo = std::min(lo, q[r + i].mx);
                    hi = std::max(hi, q[r + i].mx);
                }
                var[k] = std::max(var[k], double(hi - lo) / (RHO * W));
            }
        }
        std::printf("  variation along the wall, in units of W: moving path "
                    "%.2e, static path %.2e\n", var[0], var[1]);
        ok = ok && var[0] < 1e-5 && var[1] < 1e-5;
    }

    // 5. dE = w_wall dPx in a closed channel, lab frame and boosted frame
    for (const double ub : {0.0, 0.3}) {
        Rayleigh c = slide;
        c.closedTop = true;
        c.ub = ub;
        const Result r = run(c, 64, 1);
        const double work = (ub + W) * r.dPx;
        // the gap is the fp32 rounding of the total energy over the run
        const double e = std::fabs(r.dE - work) / r.E0;
        std::printf("closed channel, wall at %.2f c0 (N = 64): dE = %.6e, "
                    "w dPx = %.6e (gap %.1e of the total energy)\n", ub + W,
                    r.dE, work, e);
        ok = ok && e < 1e-6 && work > 1e-5;
    }

    // 6. AMR: base 32 + 1 level against uniform 64
    {
        const Result r = run(adv, 32, 2);
        std::printf("advancing wall, base 32 + 1 level: L1 %.3e (uniform 32: "
                    "%.3e, 64: %.3e), %zu cells vs %d\n", r.l1, eAdv32,
                    eAdv64, r.cells, 64 * 16);
        // only the cells along the wall are refined, the rest of the layer
        // stays on the base grid: between the two uniform errors
        ok = ok && r.l1 < 0.65 * eAdv32 && r.cells < 64 * 16;
    }
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
