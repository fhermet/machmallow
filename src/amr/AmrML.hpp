#pragma once

// Multi-level block-structured AMR (CPU reference), arbitrary depth.
// Level 0 is one uniform grid; a patch at level l >= 1 refines one block
// of blockC level-(l-1) cells into 2*blockC cells (ratio 2), so every
// patch has the same shape regardless of depth.
//
// Time integration is the recursive Berger-Colella scheme:
//   advanceTree(l, dt): save level-l state, step level l, back the
//   level-l fluxes out of the uncovered cells at every (l, l+1)
//   interface, then advance level l+1 twice with dt/2 (ghosts
//   theta-blended in time from level l), applying its fine fluxes after
//   each substep, and finally restrict l+1 onto l.
// With cfg.subcycle = false the child advances once with the full dt.
//
// Proper nesting is enforced at regrid time: a wanted level-(l+1) block
// forces the level-l blocks covering its region grown by one level-l
// cell, so a fine patch never touches a level skip.

#include "amr/TreeState.hpp"
#include "core/Boundary.hpp"
#include "core/Grid.hpp"
#include "numerics/Limiter.hpp"
#include "solver/CutCellMoving.hpp"
#include "solver/Muscl2D.hpp"
#include "solver/CutCellSpecies.hpp"
#include "solver/Muscl2DSpecies.hpp"
#include "solver/Weno2D.hpp"

#include "amr/Amr2.hpp" // AmrConfig

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace mm {

class AmrML {
public:
    struct MovingScratch { // per-grid work arrays of the moving cut path
        cutcell::MovingGeometry M;
        std::vector<Cons> dU, extra, ref;
        std::vector<cutcell::InjCell> inj; // injecting cells of the step
        std::vector<std::uint8_t> own; // interior + sibling-owned ghosts
        // two gases: scalar rates {phi, Gamma, 0, 0}, start of the step
        std::vector<Cons> dS, extraS;
        std::vector<Real> refPhi, refGm;
    };

    struct Patch {
        int bi, bj;   // block coordinates (in level l-1 cells / blockC)
        int ci0, cj0; // block origin in level-(l-1) cells
        Grid grid;    // own-level data: 2*blockC square + ghosts
        std::vector<Cons> Fx, Fy; // fluxes of this patch's last step
                                  // (RK-weighted sums in WENO mode)
        std::vector<Cons> old;    // own state at parent-substep start
        std::vector<Cons> nw;     // own state at the end of its step, before
                                  // any reflux touches it (ghost interpolation)
        std::vector<Cons> rk0;    // RK step start state (WENO mode)
        std::vector<std::uint8_t> solid; // immersed mask (empty = none)
        cutcell::Geometry geo; // cut-cell moments (empty unless cfg.cutCell)
        std::vector<cutcell::InjCell> inj; // injecting cells (cf. injectEdges)
        std::vector<Cons> cutDc, cutD; // cut-cell divergences (scratch)
        std::vector<PrimGrad> cutGrad; // LSQ gradients (2nd-order cut, scratch)
        MovingScratch mv;              // moving cut cells (scratch)
        // two-gas fields (allocated only when cfg.species)
        std::vector<Real> phi, Gmf, oldPhi, oldGm, Fpx, Fpy;
        std::vector<Real> nwPhi, nwGm; // end-of-step copies (see nw)
        std::vector<Real> rkPhi0, rkGm0; // RK start (WENO two-gas)
        std::vector<Cons> cutDcS, cutDS; // moving cut cells, two gases
        moving::GammaFaces Fg;           // Gamma face registers (reflux)
    };

    struct Level { // level l >= 1; stored at lvls_[l-1]
        int nbx = 0, nby = 0;  // block grid dims
        std::vector<int> blockOf;
        std::vector<Patch> patches;
    };

    Grid base;

    std::function<void(Grid&, double)> fillPhysicalGhosts;
    std::function<void(Grid&, double, unsigned)> fillPatchPhysical;
    // Two gases: ghosts of the physical sides that depend on the state AND
    // on the gas (cf. CaseDef::fillGhostSidesSpecies), state and scalars
    // together. Called after the two fills above, with the scalars of the
    // cells of the grid: phi and Gamma, one value every `stride` Reals.
    std::function<void(Grid&, Real* phi, Real* Gm, int stride, double,
                       unsigned)>
        fillSpeciesPhysical;

    // Optional immersed-solid mask: 1 where (x, y) is solid. Threaded
    // through every level — base + patch steps, restriction, refluxing,
    // prolongation and boundary tagging (the N-level mirror of Amr2).
    std::function<std::uint8_t(Real, Real)> solidAt;
    // Optional tight walls: true where (x, y) lies beyond a side of the
    // domain that is a wall carrying no convective flux (CaseDef::wallAt).
    // Such ghost cells get the mask value 2: the step gives their faces the
    // wall flux of the interior state (no mass through them), the viscous
    // flux still reads their values (wall velocity, temperature). Geometric
    // queries (restriction, reflux, tagging) do not see them.
    std::function<bool(Real, Real)> wallAt;
    std::uint8_t maskAt_(Real x, Real y) const {
        const std::uint8_t s = solidAt ? solidAt(x, y) : std::uint8_t(0);
        return s ? s : std::uint8_t(wallAt && wallAt(x, y) ? 2 : 0);
    }
    bool masked_() const { return bool(solidAt) || bool(wallAt); }

    // Cut-cell embedded boundary: analytic moments for the cell box
    // [x0,x1] x [y0,y1]. With cfg.cutCell, every level uses aperture-weighted
    // cut-cell fluxes + cross-patch flux redistribution instead of the
    // staircase mask (the N-level mirror of Amr2's cut-cell path).
    std::function<CellMoments(double, double, double, double)> momentFn;
    // Injection through pieces of the embedded boundary: `injectState`
    // is blown through `injectEdges` instead of them being a wall (cf.
    // injectDcO2). Static 2nd-order cut cells only.
    std::vector<cutcell::InjEdge> injectEdges;
    Prim injectState{};
    Real injectY = 0; // two gases: mass fraction of gas 2 in what is blown

    // Moving cut cells (rigid motion: translation and rotation): the body
    // polygons at time t, always in the same order and vertex for vertex (a static body
    // just returns the same polygon). With cfg.cutCell this replaces momentFn:
    // every level rebuilds its geometry over each of its own (sub)steps and
    // advances with the moving scheme of solver/CutCellMoving.hpp, 1st order
    // or 2nd order with cfg.cutCellO2. No WENO; with cfg.species (two gases,
    // solver/CutCellSpecies.hpp) Euler only. A body must not cross a periodic
    // seam.
    std::function<std::vector<cutcell::Polygon>(double)> bodiesAt;
    // Thermal option of the wall of each of these bodies, in the same order
    // ([solid] wall.N; empty: adiabatic walls). Moving path only: at rest
    // the option rides the moments (momentFn).
    std::vector<WallHeat> bodyWalls;

    AmrML(int nx, int ny, Real x0, Real y0, Real lx, Real ly,
          AmrConfig cfg)
        : base(nx, ny, x0, y0, lx, ly), cfg_(cfg), nf_(2 * cfg.blockC) {
        assert(nx % cfg.blockC == 0 && ny % cfg.blockC == 0);
        assert(cfg.maxLevels >= 1);
        if (cfg_.react) cfg_.species = true; // reaction rides on phi=rho*lam
        gas_ = GasPair{cfg_.gamma1, cfg_.gamma2};
        if (cfg_.gasTransport && !cfg_.species)
            throw std::runtime_error(
                "gases with their own mu, Pr or R: two gases only");
        if (cfg_.species) {
            basePhi_.assign(base.q.size(), 0);
            baseGm_.assign(base.q.size(), gas_.Gamma(0));
        }
        lvls_.resize(cfg.maxLevels - 1);
        for (int l = 1; l < cfg_.maxLevels; ++l) {
            Level& L = lvls_[l - 1];
            L.nbx = (nx << (l - 1)) / cfg.blockC;
            L.nby = (ny << (l - 1)) / cfg.blockC;
            L.blockOf.assign(std::size_t(L.nbx) * L.nby, -1);
        }
    }

    int numLevels() const { return cfg_.maxLevels; }
    bool species() const { return cfg_.species; }
    std::vector<Real>& basePhi() { return basePhi_; }
    Real injectGm() const { return gas_.Gamma(injectY); } // Gamma of the jet
    // Gamma of every cell of a grid, for bodyLoads: Gm[gmStride() * cell]
    const Real* gmBase() const { return baseGm_.data(); }
    const Real* gmPatch(int, const Patch& p) const { return p.Gmf.data(); }
    static int gmStride() { return 1; }
    std::vector<Real>& baseGm() { return baseGm_; }
    const std::vector<Real>& basePhi() const { return basePhi_; }
    const std::vector<Real>& baseGm() const { return baseGm_; }
    const GasPair& gas() const { return gas_; }
    int fineCells() const { return nf_; }
    const Level& level(int l) const { return lvls_[l - 1]; }

    bool covered(int l, int bi, int bj) const { // block of level l (>=1)
        const Level& L = lvls_[l - 1];
        return L.blockOf[std::size_t(bj) * L.nbx + bi] >= 0;
    }

    // The lattice the cut-cell geometry is built on. The grids hold their
    // origin and cell size in fp32: a wall the case puts on a grid line is
    // then 1e-8 off it, and the geometry sees a row of slivers along it
    // (volume fraction ~1e-5). The runner gives the lattice of the case in
    // double (CaseDef::lattice); left at dx = 0, it is the one of the grid.
    cutcell::Lattice lattice{0, 0, 0, 0};
    cutcell::Lattice geoLattice() const {
        if (lattice.dx > 0) return lattice;
        return cutcell::Lattice{double(base.x0), double(base.y0), double(base.dx),
                                double(base.dy)};
    }
    template <class IC>
    void init(IC ic) {
        init(ic, [](Real, Real) { return Real(0); });
    }

    // Two-gas init: icY gives the mass fraction Y of gas 2.
    template <class IC, class ICY>
    void init(IC ic, ICY icY) {
        for (int j = NG; j < NG + base.ny; ++j)
            for (int i = NG; i < NG + base.nx; ++i) {
                base.at(i, j) = ic(base.xc(i), base.yc(j));
                if (cfg_.species) {
                    const std::size_t id = base.idx(i, j);
                    const Real Y = icY(base.xc(i), base.yc(j));
                    basePhi_[id] = base.q[id].rho * Y;
                    baseGm_[id] = gas_.Gamma(Y);
                }
            }
        buildCoarseSolid_();
        // (a single-level run never regrids: build the cut geometry here)
        if (cutCellOn_() && baseGeo_.cell.empty()) {
            baseGeo_ = buildGeo_(base);
            baseInj_ = buildInj_(base, baseGeo_);
        }
        fillPhysicalGhosts(base, 0);
        if (cfg_.species) baseScalarGhosts_(0);
        // Repeated regrids let each new level tag from real (IC) data.
        for (int pass = 1; pass < cfg_.maxLevels; ++pass) {
            regrid();
            for (Level& L : lvls_)
                for (Patch& p : L.patches)
                    for (int j = NG; j < NG + nf_; ++j)
                        for (int i = NG; i < NG + nf_; ++i) {
                            p.grid.at(i, j) =
                                ic(p.grid.xc(i), p.grid.yc(j));
                            if (cfg_.species) {
                                const std::size_t id = p.grid.idx(i, j);
                                const Real Y =
                                    icY(p.grid.xc(i), p.grid.yc(j));
                                p.phi[id] = p.grid.q[id].rho * Y;
                                p.Gmf[id] = gas_.Gamma(Y);
                            }
                        }
            for (int l = cfg_.maxLevels - 1; l >= 1; --l)
                restrictLevel_(l);
            // the ghosts of the patches, before the next pass tags from
            // them: left at zero, every edge of every patch showed a jump
            // and was refined (5-level rocket: 16458 patches at init for a
            // hierarchy of 1602)
            fillPhysicalGhosts(base, 0);
            if (cfg_.species) baseScalarGhosts_(0);
            for (int l = 1; l < cfg_.maxLevels; ++l)
                fillLevelGhosts_(l, 0, Real(-1));
        }
    }

    // Gases with their own viscosity, Prandtl number and gas constant
    // (two gases, MUSCL and WENO5, no cut cells), or nullptr.
    const GasTransport* tr_() const {
        return cfg_.gasTransport ? &cfg_.transport : nullptr;
    }

    Real maxStableDtAll(Real cfl) const {
        const Real gMax = std::max(gas_.gamma1, gas_.gamma2);
        // the cells a body covers hold no fluid: they do not bound the step
        const auto dry = [](const cutcell::Geometry& geo) {
            return [&geo](int i, int j) {
                return !geo.cell.empty() && cutcell::isCovered(geo.at(i, j));
            };
        };
        Real dt = cfg_.species
            ? maxStableDtY(base, baseGm_, cfl, cfg_.mu, gMax, tr_(),
                           basePhi_.data(), dry(baseGeo_))
            : maxStableDt(base, cfl, cfg_.mu, dry(baseGeo_));
        for (std::size_t k = 0; k < lvls_.size(); ++k)
            for (const Patch& p : lvls_[k].patches) {
                Real dtl = cfg_.species
                    ? maxStableDtY(p.grid, p.Gmf, cfl, cfg_.mu, gMax, tr_(),
                                   p.phi.data(), dry(p.geo))
                    : maxStableDt(p.grid, cfl, cfg_.mu, dry(p.geo));
                if (cfg_.subcycle) dtl *= Real(1 << (k + 1));
                dt = std::min(dt, dtl);
            }
        return dt;
    }

    void step(Real dt, double t) {
        if (cfg_.species && cutCellOn_() && !movingOn_())
            throw std::runtime_error(
                "two gases with cut cells: give the bodies through bodiesAt "
                "(the static cut path is single gas)");
        if (movingOn_() && baseGeo_.cell.empty()) tGeo_ = t;
        if (cutCellOn_() && baseGeo_.cell.empty()) {
            baseGeo_ = buildGeo_(base);
            baseInj_ = buildInj_(base, baseGeo_);
        }
        fillPhysicalGhosts(base, t);
        if (cfg_.species) baseScalarGhosts_(t);
        advanceTree_(0, dt, t, 0, 1);
    }

    double totalSpeciesMass() const {
        // cut cells: weighted by the fluid fraction of the current geometry
        const bool cut = cutCellOn_() && !baseGeo_.cell.empty();
        double m = 0;
        const double a0 = double(base.dx) * base.dy;
        for (int j = 0; j < base.ny; ++j)
            for (int i = 0; i < base.nx; ++i)
                if (cfg_.maxLevels < 2 ||
                    !covered(1, i / cfg_.blockC, j / cfg_.blockC))
                    m += double(basePhi_[base.idx(NG + i, NG + j)]) * a0 *
                         (cut ? double(baseGeo_.at(NG + i, NG + j).vol) : 1.0);
        for (std::size_t k = 0; k < lvls_.size(); ++k) {
            const int l = int(k) + 1;
            for (const Patch& p : lvls_[k].patches) {
                const double al = double(p.grid.dx) * p.grid.dy;
                for (int j = 0; j < nf_; ++j)
                    for (int i = 0; i < nf_; ++i) {
                        const int gi = 2 * p.ci0 + i;
                        const int gj = 2 * p.cj0 + j;
                        if (l < cfg_.maxLevels - 1 &&
                            covered(l + 1, gi / cfg_.blockC,
                                    gj / cfg_.blockC))
                            continue;
                        m += double(p.phi[p.grid.idx(NG + i, NG + j)]) *
                             al *
                             (cut ? double(p.geo.at(NG + i, NG + j).vol)
                                  : 1.0);
                    }
            }
        }
        return m;
    }

    double totalMass() const {
        // cut cells: fluid mass (kappa-weighted on the current geometry)
        if (cutCellOn_() && !baseGeo_.cell.empty()) return fluidIntegral(0);
        double m = 0;
        const double a0 = double(base.dx) * base.dy;
        for (int j = 0; j < base.ny; ++j)
            for (int i = 0; i < base.nx; ++i)
                if (cfg_.maxLevels < 2 ||
                    !covered(1, i / cfg_.blockC, j / cfg_.blockC))
                    m += double(base.at(NG + i, NG + j).rho) * a0;
        for (std::size_t k = 0; k < lvls_.size(); ++k) {
            const int l = int(k) + 1;
            for (const Patch& p : lvls_[k].patches) {
                const double al = double(p.grid.dx) * p.grid.dy;
                for (int j = 0; j < nf_; ++j)
                    for (int i = 0; i < nf_; ++i) {
                        // own-level cell index of this patch cell
                        const int gi = 2 * p.ci0 + i;
                        const int gj = 2 * p.cj0 + j;
                        if (l < cfg_.maxLevels - 1 &&
                            covered(l + 1, gi / cfg_.blockC,
                                    gj / cfg_.blockC))
                            continue;
                        m += double(p.grid.at(NG + i, NG + j).rho) * al;
                    }
            }
        }
        return m;
    }

    // Cut-cell diagnostics: base moments, and the composite integral of a
    // conserved component (0 rho, 1 mx, 2 my, 3 E) weighted by the fluid
    // fraction of the CURRENT geometry.
    const cutcell::Geometry& baseGeo() const { return baseGeo_; }
    double fluidIntegral(int comp = 0) const {
        const auto pick = [comp](const Cons& q) {
            return double(comp == 0 ? q.rho : comp == 1 ? q.mx
                                    : comp == 2 ? q.my : q.E);
        };
        double m = 0;
        const double a0 = double(base.dx) * base.dy;
        for (int j = 0; j < base.ny; ++j)
            for (int i = 0; i < base.nx; ++i)
                if (cfg_.maxLevels < 2 ||
                    !covered(1, i / cfg_.blockC, j / cfg_.blockC))
                    m += double(baseGeo_.at(NG + i, NG + j).vol) * a0 *
                         pick(base.at(NG + i, NG + j));
        for (std::size_t k = 0; k < lvls_.size(); ++k) {
            const int l = int(k) + 1;
            for (const Patch& p : lvls_[k].patches) {
                const double al = double(p.grid.dx) * p.grid.dy;
                for (int j = 0; j < nf_; ++j)
                    for (int i = 0; i < nf_; ++i) {
                        const int gi = 2 * p.ci0 + i, gj = 2 * p.cj0 + j;
                        if (l < cfg_.maxLevels - 1 &&
                            covered(l + 1, gi / cfg_.blockC, gj / cfg_.blockC))
                            continue;
                        m += double(p.geo.at(NG + i, NG + j).vol) * al *
                             pick(p.grid.at(NG + i, NG + j));
                    }
            }
        }
        return m;
    }

    std::size_t cellCount() const {
        std::size_t n = std::size_t(base.nx) * base.ny;
        for (const Level& L : lvls_)
            n += L.patches.size() * std::size_t(nf_) * nf_;
        return n;
    }

    std::size_t patchCount(int l) const {
        return lvls_[l - 1].patches.size();
    }

    // Nesting invariant: every patch's parent region (grown by one
    // parent cell) must be representable at the parent level.
    bool checkNesting() const {
        for (std::size_t k = 1; k < lvls_.size(); ++k)
            for (const Patch& p : lvls_[k].patches) {
                // parent-level cells [ci0-1, ci0+blockC] must be covered
                for (int dj = -1; dj <= cfg_.blockC; dj += 1)
                    for (int di = -1; di <= cfg_.blockC; di += 1) {
                        int cg = p.ci0 + di, cgj = p.cj0 + dj;
                        const int nxp = base.nx << k, nyp = base.ny << k;
                        if (cfg_.periodicX) cg = (cg % nxp + nxp) % nxp;
                        if (cfg_.periodicY) cgj = (cgj % nyp + nyp) % nyp;
                        if (cg < 0 || cg >= nxp || cgj < 0 || cgj >= nyp)
                            continue; // physical boundary
                        if (!covered(int(k), cg / nf_, cgj / nf_))
                            return false;
                    }
            }
        return true;
    }

    void regrid() { regridFrom_(1); }

    // ---- composite views (writers) ------------------------------------
    GridRef coarseRef() const {
        return GridRef{base.nx, base.ny, base.x0,
                       base.y0, base.dx, base.dy,
                       const_cast<Cons*>(base.q.data())};
    }
    GridRef patchRef(const Patch& p) const {
        return GridRef{p.grid.nx, p.grid.ny, p.grid.x0,
                       p.grid.y0, p.grid.dx, p.grid.dy,
                       const_cast<Cons*>(p.grid.q.data())};
    }
    GridRef patchRef(int /*level*/, const Patch& p) const {
        return patchRef(p); // grids are self-describing on the CPU side
    }

    // ---- checkpoint (amr/TreeState.hpp), between two base steps ---------
    TreeState snapshot() const {
        TreeState s;
        s.base = base.q;
        if (cfg_.species) s.baseS = pairS_(basePhi_, baseGm_);
        s.stepCounts = stepCounts_;
        if (movingOn_()) {
            s.baseGeo = baseGeo_.cell;
            s.tGeo = tGeo_;
            s.horizon = horizon_;
        }
        s.levels.resize(lvls_.size());
        for (std::size_t k = 0; k < lvls_.size(); ++k)
            for (const Patch& p : lvls_[k].patches)
                s.levels[k].push_back(
                    {p.bi, p.bj, p.grid.q,
                     cfg_.species ? pairS_(p.phi, p.Gmf)
                                  : std::vector<Real>{},
                     movingOn_() ? p.geo.cell : std::vector<CellMoments>{}});
        return s;
    }
    // On an object just constructed and wired (no init): the hierarchy and
    // the state of `s`.
    void restore(const TreeState& s) {
        if (s.base.size() != base.q.size() ||
            s.levels.size() != lvls_.size() ||
            s.stepCounts.size() != stepCounts_.size())
            throw std::runtime_error(
                "checkpoint: grid or levels differ from the current case");
        base.q = s.base;
        if (cfg_.species) splitS_(s.baseS, basePhi_, baseGm_);
        stepCounts_ = s.stepCounts;
        tGeo_ = s.tGeo;
        horizon_ = s.horizon;
        buildCoarseSolid_();
        if (cutCellOn_()) {
            baseGeo_ = buildGeo_(base);
            if (movingOn_()) setGeo_(baseGeo_, s.baseGeo);
            baseInj_ = buildInj_(base, baseGeo_);
        }
        for (Level& L : lvls_) {
            L.patches.clear();
            L.blockOf.assign(L.blockOf.size(), -1);
        }
        for (std::size_t k = 0; k < lvls_.size(); ++k) {
            Level& L = lvls_[k];
            for (const TreeState::Patch& sp : s.levels[k]) {
                if (sp.bi < 0 || sp.bi >= L.nbx || sp.bj < 0 ||
                    sp.bj >= L.nby)
                    throw std::runtime_error("checkpoint: patch out of range");
                Patch p = makePatch_(int(k) + 1, sp.bi, sp.bj);
                if (sp.q.size() != p.grid.q.size())
                    throw std::runtime_error(
                        "checkpoint: amr.block differs from the current case");
                p.grid.q = sp.q;
                if (cfg_.species) splitS_(sp.s, p.phi, p.Gmf);
                if (movingOn_()) setGeo_(p.geo, sp.geo);
                L.blockOf[std::size_t(sp.bj) * L.nbx + sp.bi] =
                    int(L.patches.size());
                L.patches.push_back(std::move(p));
            }
        }
        if (!checkNesting())
            throw std::runtime_error("checkpoint: levels are not nested");
    }

private:
    // ---- immersed-solid mask helpers -----------------------------------
    // Geometric queries (the mask is a static function of position), used
    // by restriction / refluxing / prolongation / tagging at every level —
    // no need to find which level the parent cell lives on.
    bool solCell_(const Grid& g, int i, int j) const {
        return solidAt && solidAt(g.xc(i), g.yc(j)) != 0;
    }
    bool solAtGlobal_(int lp, int cg, int cgj) const { // global cell @ level lp
        if (!solidAt) return false;
        const Real dx = base.dx / Real(1 << lp), dy = base.dy / Real(1 << lp);
        return solidAt(base.x0 + (cg + Real(0.5)) * dx,
                       base.y0 + (cgj + Real(0.5)) * dy) != 0;
    }
    bool solBound_(const Grid& g, int i, int j, int ip, int im, int jp,
                   int jm) const { // fluid cell touching a solid?
        return solidAt && cfg_.tagThreshold < Real(1e29) &&
               !solCell_(g, NG + i, NG + j) &&
               (solCell_(g, NG + ip, NG + j) || solCell_(g, NG + im, NG + j) ||
                solCell_(g, NG + i, NG + jp) || solCell_(g, NG + i, NG + jm));
    }
    // Stored contiguous masks (for step2D's buffer pointer only).
    const std::uint8_t* coarseSolid_() const {
        return coarseSolidMask_.empty() ? nullptr : coarseSolidMask_.data();
    }
    static const std::uint8_t* psolid_(const Patch& p) {
        return p.solid.empty() ? nullptr : p.solid.data();
    }
    void buildCoarseSolid_() {
        if (!masked_()) { coarseSolidMask_.clear(); return; }
        coarseSolidMask_.assign(base.q.size(), 0);
        for (int j = 0; j < base.toty(); ++j)
            for (int i = 0; i < base.totx(); ++i)
                coarseSolidMask_[base.idx(i, j)] =
                    maskAt_(base.xc(i), base.yc(j));
    }
    void buildPatchSolid_(Patch& p) const {
        if (!masked_()) { p.solid.clear(); return; }
        p.solid.assign(p.grid.q.size(), 0);
        for (int j = 0; j < p.grid.toty(); ++j)
            for (int i = 0; i < p.grid.totx(); ++i)
                p.solid[p.grid.idx(i, j)] =
                    maskAt_(p.grid.xc(i), p.grid.yc(j));
    }

    // ---- geometry helpers ----------------------------------------------
    int nxAt_(int l) const { return base.nx << l; }
    int nyAt_(int l) const { return base.ny << l; }

    const Patch* ownerAt_(int l, int cg, int cgj) const { // l >= 1 cells
        const Level& L = lvls_[l - 1];
        const int pi =
            L.blockOf[std::size_t(cgj / nf_) * L.nbx + cg / nf_];
        return pi >= 0 ? &L.patches[pi] : nullptr;
    }
    Patch* ownerAt_(int l, int cg, int cgj) {
        return const_cast<Patch*>(
            const_cast<const AmrML*>(this)->ownerAt_(l, cg, cgj));
    }

    unsigned domainSides_(int l, const Patch& p) const {
        const int nxp = nxAt_(l - 1), nyp = nyAt_(l - 1);
        unsigned s = 0;
        if (!cfg_.periodicX)
            s |= (p.ci0 == 0 ? SideLeft : 0u) |
                 (p.ci0 + cfg_.blockC == nxp ? SideRight : 0u);
        if (!cfg_.periodicY)
            s |= (p.cj0 == 0 ? SideBottom : 0u) |
                 (p.cj0 + cfg_.blockC == nyp ? SideTop : 0u);
        return s;
    }

    // ---- cut-cell embedded boundary ------------------------------------
    bool cutCellOn_() const {
        return cfg_.cutCell && (bool(momentFn) || bool(bodiesAt));
    }
    bool movingOn_() const { return cfg_.cutCell && bool(bodiesAt); }
    cutcell::Lattice lattice_() const {
        return geoLattice();
    }
    cutcell::Geometry geoAt_(const Grid& g, double t) const {
        return cutcell::buildPolygons(g, bodiesAt(t), lattice_(), &bodyWalls);
    }

    // (phi, Gamma) of every cell, interleaved (TreeState)
    static std::vector<Real> pairS_(const std::vector<Real>& phi,
                                    const std::vector<Real>& gm) {
        std::vector<Real> s(2 * phi.size());
        for (std::size_t k = 0; k < phi.size(); ++k) {
            s[2 * k] = phi[k];
            s[2 * k + 1] = gm[k];
        }
        return s;
    }
    static void splitS_(const std::vector<Real>& s, std::vector<Real>& phi,
                        std::vector<Real>& gm) {
        if (s.size() != 2 * phi.size())
            throw std::runtime_error(
                "checkpoint: no two-gas fields (saved without [species]?)");
        for (std::size_t k = 0; k < phi.size(); ++k) {
            phi[k] = s[2 * k];
            gm[k] = s[2 * k + 1];
        }
    }
    static void setGeo_(cutcell::Geometry& geo,
                        const std::vector<CellMoments>& cell) {
        if (cell.size() != geo.cell.size())
            throw std::runtime_error(
                "checkpoint: no moving-body geometry (saved without moving "
                "bodies?)");
        geo.cell = cell;
    }

    cutcell::Geometry buildGeo_(const Grid& g) const {
        if (movingOn_()) return geoAt_(g, tGeo_); // geometry "now"
        return cutcell::build(g, [&](double x0, double x1, double y0,
                                     double y1) {
            return momentFn(x0, x1, y0, y1);
        }, geoLattice());
    }

    std::vector<cutcell::InjCell> buildInj_(const Grid& g,
                                            const cutcell::Geometry& geo) const {
        if (injectEdges.empty()) return {};
        if (movingOn_()) return {}; // rebuilt at each step (advanceMoving)
        if (!cutO2On_())
            throw std::runtime_error(
                "injection through a body face needs 2nd-order cut cells");
        return cutcell::buildInjection(
            g, injectEdges, geo,
            geoLattice());
    }

    // Geometry of the (l-1)-level parent grid that owns cell (cg,cgj); pairs
    // with parentCell_. Base -> baseGeo_, patch -> that patch's geo.
    const cutcell::Geometry* parentGeo_(int lp, int cg, int cgj) {
        if (lp == 0) return &baseGeo_;
        return &ownerAt_(lp, cg, cgj)->geo;
    }

    // Composite cut-cell advance of one level (no reflux): Dc per patch, Dc
    // ghosts filled from same-level siblings, hybrid divergence + FRD, the
    // redistribution that lands in a patch's ghosts scattered into the sibling
    // that owns them, then the update. Records extensive fluxes in p.Fx/p.Fy.
    void advanceCutLevel_(int l, Real dt) {
        if (l == 0) {
            cutCellStepFluxed(base, baseGeo_, dt, [](Grid&) {}, baseFx_,
                              baseFy_);
            return;
        }
        std::vector<Patch>& ps = lvls_[l - 1].patches;
        for (Patch& p : ps) p.cutDc = cutCellDc(p.grid, p.geo, p.Fx, p.Fy);
        for (Patch& p : ps) fillPatchDcGhosts_(l, p);
        for (Patch& p : ps) p.cutD = cutCellHybridD(p.grid, p.geo, p.cutDc);
        for (Patch& p : ps) scatterPatchDGhosts_(l, p);
        for (Patch& p : ps) applyCutUpdate(p.grid, p.geo, p.cutD, dt);
    }

    // ---- 2nd-order (SSP-RK2) cut path -----------------------------------
    bool cutO2On_() const { return cutCellOn_() && cfg_.cutCellO2; }

    static void avgFlux_(std::vector<Cons>& a, const std::vector<Cons>& b) {
        for (std::size_t i = 0; i < a.size(); ++i)
            a[i] = Real(0.5) * (a[i] + b[i]);
    }
    void rk2Combine_(Grid& g, const cutcell::Geometry& geo,
                     const std::vector<Cons>& old, const std::vector<Cons>& D,
                     Real dt) const {
        const Real tiny = cutcell::kTiny;
        for (int j = NG; j < NG + g.ny; ++j)
            for (int i = NG; i < NG + g.nx; ++i)
                if (double(geo.at(i, j).vol) > double(tiny)) {
                    const std::size_t id = g.idx(i, j);
                    g.at(i, j) = floorState(Real(0.5) * old[id] +
                                            Real(0.5) * (g.at(i, j) +
                                                         dt * D[id]));
                }
    }
    // Fill patch p's gradient ghosts from same-level siblings (2nd-order
    // reconstruction at sibling seams); no sibling -> stays 0 (constant
    // there), or, in a viscous run, the nearest interior cell: the viscous
    // face fluxes average the gradients of both cells of a face, a zero
    // ghost would halve the tangential derivatives on coarse-fine faces.
    void fillPatchGradGhosts_(int l, Patch& p) {
        for (int j = 0; j < p.grid.toty(); ++j)
            for (int i = 0; i < p.grid.totx(); ++i) {
                if (i >= NG && i < NG + nf_ && j >= NG && j < NG + nf_)
                    continue;
                int si, sj;
                if (Patch* s = siblingCell_(l, p, i, j, si, sj))
                    p.cutGrad[p.grid.idx(i, j)] =
                        s->cutGrad[s->grid.idx(si, sj)];
                else if (cfg_.mu > 0) // viscous tangential derivatives
                    p.cutGrad[p.grid.idx(i, j)] = p.cutGrad[p.grid.idx(
                        std::clamp(i, NG, NG + nf_ - 1),
                        std::clamp(j, NG, NG + nf_ - 1))];
            }
    }
    // Gradient ghosts of the base grid: periodic image, otherwise the
    // nearest interior cell. The viscous face fluxes average the gradients of
    // the two cells of a face for the tangential derivatives: a zero ghost
    // gradient would halve the shear on every face of the domain boundary.
    void fillBaseGradGhosts_(std::vector<PrimGrad>& grad) const {
        const int nx = base.nx, ny = base.ny;
        for (int j = 0; j < base.toty(); ++j)
            for (int i = 0; i < base.totx(); ++i) {
                if (i >= NG && i < NG + nx && j >= NG && j < NG + ny) continue;
                int si = i - NG, sj = std::clamp(j - NG, 0, ny - 1);
                si = cfg_.periodicX ? (si % nx + nx) % nx
                                    : std::clamp(si, 0, nx - 1);
                grad[base.idx(i, j)] = grad[base.idx(NG + si, NG + sj)];
            }
    }
    // Hybrid divergence of the base grid. Periodic in x: the conservative
    // divergence of the ghost columns is that of their periodic image, and
    // what the redistribution sheds into them goes to that image. (Without
    // this the neighbourhood averages of the edge columns saw D^c = 0 there
    // and their redistribution was lost.)
    std::vector<Cons> baseHybridD_(std::vector<Cons> Dc) const {
        if (!cfg_.periodicX) return cutCellHybridD(base, baseGeo_, Dc);
        baseWrapX_(Dc);
        std::vector<Cons> D = cutCellHybridD(base, baseGeo_, Dc);
        baseFoldX_(D);
        return D;
    }
    // x-ghost columns of a base-grid field <- their periodic image
    void baseWrapX_(std::vector<Cons>& f) const {
        const int nx = base.nx;
        for (int j = NG; j < NG + base.ny; ++j)
            for (int k = 0; k < NG; ++k) {
                f[base.idx(k, j)] = f[base.idx(k + nx, j)];
                f[base.idx(NG + nx + k, j)] = f[base.idx(NG + k, j)];
            }
    }
    // what landed in the x-ghost columns goes to their periodic image
    void baseFoldX_(std::vector<Cons>& f) const {
        const int nx = base.nx;
        for (int j = NG; j < NG + base.ny; ++j)
            for (int k = 0; k < NG; ++k) {
                Cons& lo = f[base.idx(k, j)];
                Cons& hi = f[base.idx(NG + nx + k, j)];
                f[base.idx(k + nx, j)] = f[base.idx(k + nx, j)] + lo;
                f[base.idx(NG + k, j)] = f[base.idx(NG + k, j)] + hi;
                lo = hi = Cons{0, 0, 0, 0};
            }
    }
    // Per-patch 2nd-order composite divergence (records extensive fluxes in
    // p.Fx/p.Fy): LSQ gradients + seam exchange, reconstruct (constant only at
    // true domain walls), Dc ghosts from siblings, hybrid + FRD scatter.
    void cutFineDivergenceO2_(int l) {
        std::vector<Patch>& ps = lvls_[l - 1].patches;
        for (Patch& p : ps) {
            p.cutGrad = lsqGradients(p.grid, p.geo);
            noInjSlope_(p.grid, p.inj, p.cutGrad);
        }
        for (Patch& p : ps) fillPatchGradGhosts_(l, p);
        for (Patch& p : ps) {
            p.cutDc = cutCellDcO2(p.grid, p.geo, p.cutGrad, p.Fx, p.Fy,
                                  withTightSides(domainSides_(l, p),
                                                 cfg_.tightSides),
                                  cfg_.mu);
            injectDcO2(p.grid, p.geo, p.cutGrad, p.inj, injectState, p.cutDc);
        }
        for (Patch& p : ps) fillPatchDcGhosts_(l, p);
        for (Patch& p : ps) p.cutD = cutCellHybridD(p.grid, p.geo, p.cutDc);
        for (Patch& p : ps) scatterPatchDGhosts_(l, p);
    }

    // One SSP-RK2 advance of level l over dt. Stage-1 ghosts are already filled
    // by the caller; stage-2 ghosts are refilled here at (tS2, thetaS2) — the
    // parent-interpolation fraction at the end of this level's step. Leaves the
    // TIME-AVERAGED extensive fluxes (0.5*(F1+F2)) in the flux registers, so the
    // existing refluxBackOut_/refluxFineApply_ stay conservative.
    // An injecting cell is reconstructed at 1st order: its upstream neighbour
    // is the injected state, which it holds once the piece blows, and its
    // only fluid neighbour across is downstream (the jet, its shock) — a
    // one-sided slope towards it drains the cell.
    static void noInjSlope_(const Grid& g,
                            const std::vector<cutcell::InjCell>& cells,
                            std::vector<PrimGrad>& grad) {
        for (const cutcell::InjCell& c : cells)
            grad[g.idx(c.i, c.j)] = PrimGrad{};
    }
    std::vector<Cons> baseDcO2_(const std::vector<PrimGrad>& grad) {
        std::vector<Cons> Dc =
            cutCellDcO2(base, baseGeo_, grad, baseFx_, baseFy_,
                        withTightSides(SideLeft | SideRight | SideBottom |
                                           SideTop, cfg_.tightSides),
                        cfg_.mu);
        injectDcO2(base, baseGeo_, grad, baseInj_, injectState, Dc);
        return Dc;
    }
    void advanceCutLevelO2_(int l, Real dt, double tS2, Real thetaS2) {
        if (l == 0) {
            auto grad = lsqGradients(base, baseGeo_);
            noInjSlope_(base, baseInj_, grad);
            fillBaseGradGhosts_(grad);
            const std::vector<Cons> D1 = baseHybridD_(baseDcO2_(grad));
            std::vector<Cons> F1x = baseFx_, F1y = baseFy_;
            rkB0_ = base.q;
            applyCutUpdate(base, baseGeo_, D1, dt);
            fillPhysicalGhosts(base, tS2);
            grad = lsqGradients(base, baseGeo_);
            noInjSlope_(base, baseInj_, grad);
            fillBaseGradGhosts_(grad);
            const std::vector<Cons> D2 = baseHybridD_(baseDcO2_(grad));
            rk2Combine_(base, baseGeo_, rkB0_, D2, dt);
            avgFlux_(baseFx_, F1x);
            avgFlux_(baseFy_, F1y);
            return;
        }
        std::vector<Patch>& ps = lvls_[l - 1].patches;
        cutFineDivergenceO2_(l); // stage 1 -> p.cutD, p.Fx/p.Fy = F1
        std::vector<std::vector<Cons>> F1x(ps.size()), F1y(ps.size());
        for (std::size_t k = 0; k < ps.size(); ++k) {
            F1x[k] = ps[k].Fx;
            F1y[k] = ps[k].Fy;
            ps[k].rk0 = ps[k].grid.q;
            applyCutUpdate(ps[k].grid, ps[k].geo, ps[k].cutD, dt); // -> U1
        }
        fillLevelGhosts_(l, tS2, thetaS2);
        cutFineDivergenceO2_(l); // stage 2 -> p.cutD, p.Fx/p.Fy = F2
        for (std::size_t k = 0; k < ps.size(); ++k) {
            rk2Combine_(ps[k].grid, ps[k].geo, ps[k].rk0, ps[k].cutD, dt);
            avgFlux_(ps[k].Fx, F1x[k]);
            avgFlux_(ps[k].Fy, F1y[k]);
        }
    }

    // ---- moving cut cells ------------------------------------------------
    // One step of level l over [t, t+dt] with the bodies in prescribed motion.
    // Same scheme as stepCutCellMoving / stepCutCellMovingO2, run as a
    // COMPOSITE over the level's patches: uncovered cells extended, then the
    // ghosts refilled; gradients, D^c and the redistributed part of D / of the
    // covered cells' content exchanged with the siblings. The redistribution
    // only involves the cells the level owns (patch interiors), so the level
    // is conservative on its own; coarse-fine seams go through the usual
    // reflux, fed by the extensive fluxes left in the registers (averaged
    // over the two stages at 2nd order). On exit geo = geometry at t+dt.
    void advanceMovingLevel_(int l, Real dt, double t, Real thBase,
                             Real thSpan) {
        const bool o2 = cfg_.cutCellO2;
        struct Unit {
            Grid* g;
            MovingScratch* s;
            cutcell::Geometry* geo;
            std::vector<Cons>*Fx, *Fy, *Dc, *D;
            std::vector<PrimGrad>* grad;
            unsigned sides;
            Patch* p;
            // two gases
            std::vector<Real>*phi, *Gm, *Fpx, *Fpy;
            std::vector<Cons>*DcS, *DS;
            moving::GammaFaces* Fg;
        };
        const bool sp = cfg_.species;
        std::vector<Unit> us;
        if (l == 0) {
            us.push_back({&base, &baseMv_, &baseGeo_, &baseFx_, &baseFy_,
                          &baseDc_, &baseD_, &baseGrad_,
                          SideLeft | SideRight | SideBottom | SideTop,
                          nullptr, &basePhi_, &baseGm_, &baseFpx_, &baseFpy_,
                          &baseDcS_, &baseDS_, &baseFg_});
        } else {
            for (Patch& p : lvls_[l - 1].patches)
                us.push_back({&p.grid, &p.mv, &p.geo, &p.Fx, &p.Fy, &p.cutDc,
                              &p.cutD, &p.cutGrad, domainSides_(l, p), &p,
                              &p.phi, &p.Gmf, &p.Fpx, &p.Fpy, &p.cutDcS,
                              &p.cutDS, &p.Fg});
        }
        if (us.empty()) return;

        // bodies over the step; the end polygon is the one every level gets
        // for this time, so their geometries agree when they meet again
        const double t1 = t + double(dt);
        const std::vector<cutcell::Body> bodies =
            cutcell::stepBodies(bodiesAt, t, double(dt));
        // injecting pieces: edges of the bodies, where they are at t
        std::vector<cutcell::InjEdge> injE;
        std::vector<cutcell::InjDisp> injD;
        cutcell::movingInjEdges(injectEdges, bodies, injE, injD);
        for (Unit& u : us) {
            u.s->M = cutcell::buildMoving(*u.g, bodies, double(dt), lattice_(),
                                          u.geo, &bodyWalls);
            u.s->inj = cutcell::buildInjectionMoving(*u.g, injE, injD, u.s->M,
                                                     lattice_());
            u.s->own.assign(u.g->q.size(), 0);
            for (int j = 0; j < u.g->toty(); ++j)
                for (int i = 0; i < u.g->totx(); ++i) {
                    int si, sj;
                    const bool in = i >= NG && i < NG + u.g->nx && j >= NG &&
                                    j < NG + u.g->ny;
                    // base grid, periodic in x: the x-ghost columns are the
                    // image of interior cells (exchanged in `composite`)
                    const bool img = !u.p && cfg_.periodicX && j >= NG &&
                                     j < NG + u.g->ny;
                    if (in || img ||
                        (u.p && siblingCell_(l, *u.p, i, j, si, sj)))
                        u.s->own[u.g->idx(i, j)] = 1;
                }
        }

        const auto refill = [&](double tt, Real th) {
            if (l == 0) {
                fillPhysicalGhosts(base, tt);
                if (sp) baseScalarGhosts_(tt);
            } else {
                fillLevelGhosts_(l, tt, th);
            }
        };
        const auto gradients = [&](bool end) {
            if (!o2) return;
            for (Unit& u : us) {
                *u.grad = lsqGradients(*u.g, end ? u.s->M.g1 : u.s->M.g0, true,
                                       sp ? u.Gm : nullptr);
                noInjSlope_(*u.g, u.s->inj, *u.grad);
            }
            for (Unit& u : us) {
                if (u.p) fillPatchGradGhosts_(l, *u.p);
                else fillBaseGradGhosts_(*u.grad);
            }
        };
        // Gradients on the stage geometry; cells without fluid there but alive
        // during the step get a state by extension, then the ghosts follow.
        const auto prepare = [&](bool end, double tt, Real th) {
            gradients(end);
            bool any = false;
            for (Unit& u : us) {
                const cutcell::Geometry& geo = end ? u.s->M.g1 : u.s->M.g0;
                if (sp)
                    any = moving::extendG(
                              *u.g, *u.phi, *u.Gm, u.s->M, geo,
                              o2 ? u.grad : nullptr, [&](int i, int j) {
                                  return i >= NG && i < NG + u.g->nx &&
                                         j >= NG && j < NG + u.g->ny;
                              }) || any;
                else
                    any = moving::extend(*u.g, u.s->M, geo,
                                         o2 ? u.grad : nullptr) || any;
            }
            if (any) {
                refill(tt, th);
                gradients(end);
            }
        };
        const auto rates = [&](bool end, bool second) {
            for (Unit& u : us) {
                double pw = 0;
                std::vector<Cons> d;
                if (sp) {
                    const cutcell::Geometry& geo = end ? u.s->M.g1 : u.s->M.g0;
                    std::vector<Cons> dS;
                    d = moving::rateG(*u.g, *u.phi, *u.Gm, gas_, u.s->M, geo,
                                      o2 ? u.grad : nullptr,
                                      withTightSides(u.sides,
                                                     cfg_.tightSides),
                                      u.Fx, u.Fy, u.Fpx, u.Fpy, dS, pw,
                                      cfg_.mu, tr_(), cfg_.weno && o2, u.Fg);
                    moving::injectG(*u.g, *u.phi, *u.Gm, gas_, u.s->M, geo,
                                    o2 ? u.grad : nullptr, u.s->inj,
                                    injectState, injectY, d, dS);
                    if (!second) {
                        u.s->dS = std::move(dS);
                    } else {
                        for (std::size_t k = 0; k < dS.size(); ++k)
                            u.s->dS[k] = Real(0.5) * (u.s->dS[k] + dS[k]);
                    }
                } else {
                    d = moving::rate(
                        *u.g, u.s->M, end ? u.s->M.g1 : u.s->M.g0,
                        o2 ? u.grad : nullptr,
                        withTightSides(u.sides, cfg_.tightSides), u.Fx, u.Fy,
                        pw, cfg_.mu, cfg_.weno && o2);
                    moving::inject(*u.g, u.s->M, end ? u.s->M.g1 : u.s->M.g0,
                                   o2 ? u.grad : nullptr, u.s->inj,
                                   injectState, d);
                }
                if (!second) {
                    u.s->dU = std::move(d);
                } else {
                    for (std::size_t k = 0; k < d.size(); ++k)
                        u.s->dU[k] = Real(0.5) * (u.s->dU[k] + d[k]);
                }
            }
        };
        const auto scatter = [&](std::vector<Cons> Patch::*f,
                                 std::vector<Cons> MovingScratch::*fs) {
            for (Unit& u : us) {
                if (!u.p) continue;
                Patch& p = *u.p;
                for (int j = 0; j < p.grid.toty(); ++j)
                    for (int i = 0; i < p.grid.totx(); ++i) {
                        if (i >= NG && i < NG + nf_ && j >= NG && j < NG + nf_)
                            continue;
                        int si, sj;
                        Patch* q = siblingCell_(l, p, i, j, si, sj);
                        if (!q) continue;
                        const std::size_t d = q->grid.idx(si, sj);
                        const std::size_t a = p.grid.idx(i, j);
                        if (f) (q->*f)[d] = (q->*f)[d] + (p.*f)[a];
                        else (q->mv.*fs)[d] = (q->mv.*fs)[d] + (p.mv.*fs)[a];
                    }
            }
        };
        // in-place update U_ref -> U_ref + dt D + extra from the rates in dU
        const auto composite = [&]() {
            for (Unit& u : us) {
                const auto own = [&](int i, int j) {
                    return u.s->own[u.g->idx(i, j)] != 0;
                };
                moving::conservative(*u.g, u.s->M, u.s->dU, dt, own, *u.Dc,
                                     u.s->extra);
                if (sp)
                    moving::conservativeS(*u.g, *u.phi, *u.Gm, u.s->M,
                                          u.s->dS, dt, own, *u.DcS,
                                          u.s->extraS);
            }
            for (Unit& u : us) {
                if (u.p) {
                    fillPatchDcGhosts_(l, *u.p);
                    if (sp) fillPatchDcGhosts_(l, *u.p, &Patch::cutDcS);
                } else if (cfg_.periodicX) {
                    baseWrapX_(*u.Dc);
                    if (sp) baseWrapX_(*u.DcS);
                }
            }
            for (Unit& u : us) {
                const auto own = [&](int i, int j) {
                    return u.s->own[u.g->idx(i, j)] != 0;
                };
                moving::hybrid(*u.g, u.s->M, *u.Dc, own, *u.D);
                if (sp) moving::hybrid(*u.g, u.s->M, *u.DcS, own, *u.DS);
            }
            scatter(&Patch::cutD, nullptr);
            scatter(nullptr, &MovingScratch::extra);
            if (sp) {
                scatter(&Patch::cutDS, nullptr);
                scatter(nullptr, &MovingScratch::extraS);
            }
            for (Unit& u : us)
                if (!u.p && cfg_.periodicX) {
                    baseFoldX_(*u.D);
                    baseFoldX_(u.s->extra);
                    if (sp) {
                        baseFoldX_(*u.DS);
                        baseFoldX_(u.s->extraS);
                    }
                }
            for (Unit& u : us) {
                if (sp)
                    moving::applyG(*u.g, *u.phi, *u.Gm, gas_, u.s->M, *u.D,
                                   u.s->extra, *u.DS, u.s->extraS, dt);
                else
                    moving::apply(*u.g, *u.g, u.s->M, *u.D, u.s->extra, dt);
            }
        };

        prepare(false, t, thBase);               // caller filled the ghosts
        rates(false, false);
        if (o2) {
            std::vector<std::vector<Cons>> F1x(us.size()), F1y(us.size());
            std::vector<std::vector<Real>> F1px(us.size()), F1py(us.size());
            std::vector<moving::GammaFaces> F1g(us.size());
            for (std::size_t k = 0; k < us.size(); ++k) {
                F1x[k] = *us[k].Fx;
                F1y[k] = *us[k].Fy;
                us[k].s->ref = us[k].g->q;       // U^n (extended, with ghosts)
                if (sp) {
                    F1px[k] = *us[k].Fpx;
                    F1py[k] = *us[k].Fpy;
                    F1g[k] = *us[k].Fg;
                    us[k].s->refPhi = *us[k].phi;
                    us[k].s->refGm = *us[k].Gm;
                }
            }
            composite();                         // predictor U*
            refill(t1, thBase + thSpan);
            prepare(true, t1, thBase + thSpan);
            rates(true, true);                   // dU = average of both stages
            for (std::size_t k = 0; k < us.size(); ++k) {
                avgFlux_(*us[k].Fx, F1x[k]);
                avgFlux_(*us[k].Fy, F1y[k]);
                us[k].g->q = us[k].s->ref;
                if (sp) {
                    for (std::size_t n = 0; n < F1px[k].size(); ++n) {
                        (*us[k].Fpx)[n] =
                            Real(0.5) * ((*us[k].Fpx)[n] + F1px[k][n]);
                        (*us[k].Fpy)[n] =
                            Real(0.5) * ((*us[k].Fpy)[n] + F1py[k][n]);
                    }
                    us[k].Fg->average(F1g[k]);
                    *us[k].phi = us[k].s->refPhi;
                    *us[k].Gm = us[k].s->refGm;
                }
            }
        }
        composite();
        for (Unit& u : us) *u.geo = u.s->M.g1;
    }

    // Tagging band of a moving body: cells the boundary cuts, or sweeps, by
    // the time of the next regrid (`fut` = geometry at that time).
    bool movedBand_(const cutcell::Geometry& geo, const cutcell::Geometry& fut,
                    int i, int j) const {
        if (fut.cell.empty()) return false;
        return cutBand_(fut, i, j) ||
               std::fabs(fut.at(NG + i, NG + j).vol -
                         geo.at(NG + i, NG + j).vol) > cutcell::kTagMargin;
    }
    cutcell::Geometry futureGeo_(const Grid& g) const {
        if (!movingOn_() || !(horizon_ > 0)) return {};
        return geoAt_(g, tGeo_ + horizon_);
    }

    // Global (own-level) fine cell that patch cell (i,j) maps to, and the
    // sibling patch owning it (nullptr if none / coarse-fine / domain).
    Patch* siblingCell_(int l, const Patch& p, int i, int j, int& si,
                        int& sj) {
        const int nxl = nxAt_(l), nyl = nyAt_(l);
        int gfi = 2 * p.ci0 + (i - NG), gfj = 2 * p.cj0 + (j - NG);
        if (cfg_.periodicX) gfi = (gfi % nxl + nxl) % nxl;
        if (cfg_.periodicY) gfj = (gfj % nyl + nyl) % nyl;
        if (gfi < 0 || gfi >= nxl || gfj < 0 || gfj >= nyl) return nullptr;
        Patch* s = ownerAt_(l, gfi, gfj);
        if (!s) return nullptr;
        si = NG + gfi - 2 * s->ci0;
        sj = NG + gfj - 2 * s->cj0;
        return s;
    }

    // Fill patch p's Dc ghosts from the sibling that owns each ghost cell.
    void fillPatchDcGhosts_(int l, Patch& p,
                            std::vector<Cons> Patch::*f = &Patch::cutDc) {
        for (int j = 0; j < p.grid.toty(); ++j)
            for (int i = 0; i < p.grid.totx(); ++i) {
                if (i >= NG && i < NG + nf_ && j >= NG && j < NG + nf_)
                    continue;
                int si, sj;
                if (Patch* s = siblingCell_(l, p, i, j, si, sj))
                    (p.*f)[p.grid.idx(i, j)] = (s->*f)[s->grid.idx(si, sj)];
            }
    }

    // Scatter the redistribution that landed in p's ghosts into the sibling
    // interior that owns them (reads ghosts, writes interiors -> order-free).
    void scatterPatchDGhosts_(int l, Patch& p) {
        for (int j = 0; j < p.grid.toty(); ++j)
            for (int i = 0; i < p.grid.totx(); ++i) {
                if (i >= NG && i < NG + nf_ && j >= NG && j < NG + nf_)
                    continue;
                int si, sj;
                if (Patch* s = siblingCell_(l, p, i, j, si, sj)) {
                    const std::size_t d = s->grid.idx(si, sj);
                    s->cutD[d] = s->cutD[d] + p.cutD[p.grid.idx(i, j)];
                }
            }
    }

    // EB band: an interior cell the boundary cuts (0 < kappa < 1). The ±2
    // dilation extends it into the surrounding fluid, so refinement follows
    // the body without over-refining the solid interior.
    bool cutBand_(const cutcell::Geometry& geo, int i, int j) const {
        if (!cutCellOn_() || geo.cell.empty()) return false;
        const Real k = geo.at(NG + i, NG + j).vol;
        return k > cutcell::kTagMargin && k < Real(1) - cutcell::kTagMargin;
    }

    // ---- tagging --------------------------------------------------------
    template <class At>
    bool tagCell_(At&& at, int i, int j, int ip, int im, int jp,
                  int jm) const {
        const Real r0 = at(i, j).rho;
        const Real ex = std::fabs(at(ip, j).rho - at(im, j).rho);
        const Real ey = std::fabs(at(i, jp).rho - at(i, jm).rho);
        if (std::max(ex, ey) / r0 > cfg_.tagThreshold) return true;
        if (cfg_.tagVelocity <= 0) return false;
        const auto u = [&](int a, int b) {
            const Cons& q = at(a, b);
            return q.mx / std::max(q.rho, RHO_FLOOR);
        };
        const auto v = [&](int a, int b) {
            const Cons& q = at(a, b);
            return q.my / std::max(q.rho, RHO_FLOOR);
        };
        const Real du = std::max(std::fabs(u(ip, j) - u(im, j)),
                                 std::fabs(u(i, jp) - u(i, jm)));
        const Real dv = std::max(std::fabs(v(ip, j) - v(im, j)),
                                 std::fabs(v(i, jp) - v(i, jm)));
        const Real c0 = soundSpeed(toPrim(at(i, j)));
        return std::max(du, dv) / c0 > cfg_.tagVelocity;
    }

    void markDilated_(std::vector<std::uint8_t>& want, const Level& lv,
                      int nx, int ny, int ci, int cj) const {
        // mark level-(l+1) blocks holding cells [ci±2, cj±2] (wrapped)
        for (int b = cj - 2; b <= cj + 2; ++b)
            for (int a = ci - 2; a <= ci + 2; ++a) {
                int x = a, y = b;
                if (cfg_.periodicX) x = (x % nx + nx) % nx;
                if (cfg_.periodicY) y = (y % ny + ny) % ny;
                if (x < 0 || x >= nx || y < 0 || y >= ny) continue;
                want[std::size_t(y / cfg_.blockC) * lv.nbx +
                     x / cfg_.blockC] = 1;
            }
    }

    void tagBase_(std::vector<std::uint8_t>& want) const {
        const Level& lv = lvls_[0];
        const auto at = [&](int a, int b) -> const Cons& {
            return base.at(NG + a, NG + b);
        };
        const cutcell::Geometry fut = futureGeo_(base);
        for (int j = 0; j < base.ny; ++j)
            for (int i = 0; i < base.nx; ++i) {
                const int ip = std::min(i + 1, base.nx - 1),
                          im = std::max(i - 1, 0);
                const int jp = std::min(j + 1, base.ny - 1),
                          jm = std::max(j - 1, 0);
                if ((cfg_.inTagBox(base.xc(NG + i), base.yc(NG + j)) &&
                     tagCell_(at, i, j, ip, im, jp, jm)) ||
                    solBound_(base, i, j, ip, im, jp, jm) ||
                    cutBand_(baseGeo_, i, j) ||
                    movedBand_(baseGeo_, fut, i, j))
                    markDilated_(want, lv, base.nx, base.ny, i, j);
            }
    }

    void tagLevel_(int l, std::vector<std::uint8_t>& want) const {
        // tags from level-l patch interiors, in own-level global cells
        const Level& kid = lvls_[l]; // level l+1 bookkeeping
        const int nx = nxAt_(l), ny = nyAt_(l);
        for (const Patch& p : lvls_[l - 1].patches) {
            const auto at = [&](int a, int b) -> const Cons& {
                return p.grid.at(NG + a, NG + b);
            };
            const cutcell::Geometry fut = futureGeo_(p.grid);
            for (int j = 0; j < nf_; ++j)
                for (int i = 0; i < nf_; ++i) {
                    // the +-1 stencil reads the ghost ring at patch
                    // edges — clamping there would blind the tagging to
                    // gradients straddling a patch seam
                    if ((cfg_.inTagBox(p.grid.xc(NG + i), p.grid.yc(NG + j)) &&
                         tagCell_(at, i, j, i + 1, i - 1, j + 1, j - 1)) ||
                        solBound_(p.grid, i, j, i + 1, i - 1, j + 1, j - 1) ||
                        cutBand_(p.geo, i, j) ||
                        movedBand_(p.geo, fut, i, j))
                        markDilated_(want, kid, nx, ny, 2 * p.ci0 + i,
                                     2 * p.cj0 + j);
                }
        }
    }

    // ---- patch construction / prolongation -------------------------------
    // theta < 0: current state (regrid-time prolongation); theta = 0:
    // substep-start copy; in between: time blend.
    // Fine ghosts are interpolated in time between the parent state at the
    // start of its step (`oldArr`) and at its END (`nwArr`), the latter saved
    // BEFORE the reflux back-out. Interpolating towards the live state would
    // be wrong: by then it has lost its coarse flux along the coarse-fine
    // seams (and gained the first fine one), so the ghosts of the later
    // substeps / stages would be off by O(dt F / dx) and a uniform flow would
    // not survive subcycling.
    Cons blend_(const Cons& cur, const Cons* oldArr, const Cons* nwArr,
                std::size_t idx, Real theta) const {
        if (nwArr != nullptr && oldArr != nullptr && theta >= 0) {
            if (theta <= 0) return oldArr[idx];
            if (theta >= 1) return nwArr[idx];
            return (1 - theta) * oldArr[idx] + theta * nwArr[idx];
        }
        if (theta < 0 || theta >= 1 || oldArr == nullptr) return cur;
        if (theta <= 0) return oldArr[idx];
        return (1 - theta) * oldArr[idx] + theta * cur;
    }

    // Value of level-(l-1) cell (cg, cgj) for prolongation, theta-blended
    // between the saved substep-start state and the current one. `home`
    // is the patch whose block contains the requesting child (fallback
    // storage whose ghosts always cover the stencil).
    Cons parentVal_(int l, const Patch* home, int cg, int cgj,
                    Real theta) const {
        // Periodic wrap at the PARENT level too: stencil neighbours of a
        // wrapped coordinate cross the seam again (cg = 0 -> cg-1 = -1),
        // and the home fallback would index wildly out of range there.
        const int nxp = nxAt_(l - 1), nyp = nyAt_(l - 1);
        if (cfg_.periodicX) cg = (cg % nxp + nxp) % nxp;
        if (cfg_.periodicY) cgj = (cgj % nyp + nyp) % nyp;
        if (l == 1) {
            const std::size_t id = base.idx(NG + cg, NG + cgj);
            return blend_(base.q[id],
                          baseOld_.empty() ? nullptr : baseOld_.data(),
                          baseNew_.empty() ? nullptr : baseNew_.data(),
                          id, theta);
        }
        const Patch* Q = (cg >= 0 && cg < nxp && cgj >= 0 && cgj < nyp)
                             ? ownerAt_(l - 1, cg, cgj)
                             : nullptr;
        if (Q == nullptr) Q = home;
        const std::size_t id =
            Q->grid.idx(NG + cg - 2 * Q->ci0, NG + cgj - 2 * Q->cj0);
        return blend_(Q->grid.q[id],
                      Q->old.empty() ? nullptr : Q->old.data(),
                      Q->nw.empty() ? nullptr : Q->nw.data(), id, theta);
    }

    Cons prolong_(int l, const Patch* home, int cg, int cgj, int ox,
                  int oy, Real theta) const {
        const Cons q0 = parentVal_(l, home, cg, cgj, theta);
        // Near a solid, drop to piecewise-constant in that direction: a
        // frozen solid parent must not feed the slope (mirrors Amr2).
        const bool sX = solAtGlobal_(l - 1, cg - 1, cgj) ||
                        solAtGlobal_(l - 1, cg + 1, cgj);
        const bool sY = solAtGlobal_(l - 1, cg, cgj - 1) ||
                        solAtGlobal_(l - 1, cg, cgj + 1);
        const Cons dqx =
            sX ? Cons{0, 0, 0, 0}
               : limitedSlope(parentVal_(l, home, cg - 1, cgj, theta), q0,
                              parentVal_(l, home, cg + 1, cgj, theta));
        const Cons dqy =
            sY ? Cons{0, 0, 0, 0}
               : limitedSlope(parentVal_(l, home, cg, cgj - 1, theta), q0,
                              parentVal_(l, home, cg, cgj + 1, theta));
        const Real sx = ox ? Real(0.25) : Real(-0.25);
        const Real sy = oy ? Real(0.25) : Real(-0.25);
        return q0 + sx * dqx + sy * dqy;
    }

    Patch makePatch_(int l, int bi, int bj) {
        const int bC = cfg_.blockC;
        const int ci0 = bi * bC, cj0 = bj * bC;
        const Real dxp = base.dx / Real(1 << (l - 1));
        const Real dyp = base.dy / Real(1 << (l - 1));
        Patch p{bi,
                bj,
                ci0,
                cj0,
                Grid(nf_, nf_, base.x0 + ci0 * dxp, base.y0 + cj0 * dyp,
                     bC * dxp, bC * dyp),
                {},
                {},
                {}};
        const Patch* home = l >= 2 ? ownerAt_(l - 1, ci0, cj0) : nullptr;
        if (cfg_.species) {
            p.phi.assign(p.grid.q.size(), 0);
            p.Gmf.assign(p.grid.q.size(), gas_.Gamma(0));
        }
        for (int j = NG; j < NG + nf_; ++j)
            for (int i = NG; i < NG + nf_; ++i) {
                const int gfi = 2 * ci0 + (i - NG);
                const int gfj = 2 * cj0 + (j - NG);
                p.grid.at(i, j) = prolong_(l, home, gfi / 2, gfj / 2,
                                           gfi & 1, gfj & 1, Real(-1));
                if (cfg_.species) {
                    const std::size_t id = p.grid.idx(i, j);
                    p.phi[id] = scalarProlong_(l, home, true, gfi / 2,
                                               gfj / 2, gfi & 1, gfj & 1,
                                               Real(-1));
                    p.Gmf[id] = scalarProlong_(l, home, false, gfi / 2,
                                               gfj / 2, gfi & 1, gfj & 1,
                                               Real(-1));
                }
            }
        buildPatchSolid_(p);
        if (cutCellOn_()) {
            p.geo = buildGeo_(p.grid);
            p.inj = buildInj_(p.grid, p.geo);
        }
        return p;
    }

    // Scalar (phi / Gamma) analogues of parentVal_/prolong_.
    Real scalarParentVal_(int l, const Patch* home, bool isPhi, int cg,
                          int cgj, Real theta) const {
        const int nxp = nxAt_(l - 1), nyp = nyAt_(l - 1);
        if (cfg_.periodicX) cg = (cg % nxp + nxp) % nxp;
        if (cfg_.periodicY) cgj = (cgj % nyp + nyp) % nyp;
        const auto pick = [&](const std::vector<Real>& cur,
                              const std::vector<Real>& old,
                              const std::vector<Real>& nw, std::size_t id) {
            if (theta >= 0 && !old.empty() && !nw.empty()) { // cf. blend_
                if (theta <= 0) return old[id];
                if (theta >= 1) return nw[id];
                return (1 - theta) * old[id] + theta * nw[id];
            }
            if (theta < 0 || theta >= 1 || old.empty()) return cur[id];
            if (theta <= 0) return old[id];
            return (1 - theta) * old[id] + theta * cur[id];
        };
        if (l == 1) {
            const std::size_t id = base.idx(NG + cg, NG + cgj);
            return pick(isPhi ? basePhi_ : baseGm_,
                        isPhi ? baseOldPhi_ : baseOldGm_,
                        isPhi ? baseNewPhi_ : baseNewGm_, id);
        }
        const Patch* Q = (cg >= 0 && cg < nxp && cgj >= 0 && cgj < nyp)
                             ? ownerAt_(l - 1, cg, cgj)
                             : nullptr;
        if (Q == nullptr) Q = home;
        const std::size_t id =
            Q->grid.idx(NG + cg - 2 * Q->ci0, NG + cgj - 2 * Q->cj0);
        return pick(isPhi ? Q->phi : Q->Gmf,
                    isPhi ? Q->oldPhi : Q->oldGm,
                    isPhi ? Q->nwPhi : Q->nwGm, id);
    }

    Real scalarProlong_(int l, const Patch* home, bool isPhi, int cg,
                        int cgj, int ox, int oy, Real theta) const {
        const Real q0 = scalarParentVal_(l, home, isPhi, cg, cgj, theta);
        const Real dx = mcSlope(
            q0 - scalarParentVal_(l, home, isPhi, cg - 1, cgj, theta),
            scalarParentVal_(l, home, isPhi, cg + 1, cgj, theta) - q0);
        const Real dy = mcSlope(
            q0 - scalarParentVal_(l, home, isPhi, cg, cgj - 1, theta),
            scalarParentVal_(l, home, isPhi, cg, cgj + 1, theta) - q0);
        return q0 + (ox ? Real(0.25) : Real(-0.25)) * dx +
               (oy ? Real(0.25) : Real(-0.25)) * dy;
    }

    // Transmissive physical ghosts for the scalar fields, restricted to
    // the requested domain sides (interior sides keep their sibling /
    // prolongation values).
    static void scalarPhysicalSides_(const Grid& g, std::vector<Real>& a,
                                     std::vector<Real>& b,
                                     unsigned sides) {
        for (auto* f : {&a, &b}) {
            if (f->empty()) continue;
            for (int j = 0; j < g.toty(); ++j)
                for (int k = 0; k < NG; ++k) {
                    if (sides & SideLeft)
                        (*f)[g.idx(k, j)] = (*f)[g.idx(NG, j)];
                    if (sides & SideRight)
                        (*f)[g.idx(NG + g.nx + k, j)] =
                            (*f)[g.idx(NG + g.nx - 1, j)];
                }
            for (int i = 0; i < g.totx(); ++i)
                for (int k = 0; k < NG; ++k) {
                    if (sides & SideBottom)
                        (*f)[g.idx(i, k)] = (*f)[g.idx(i, NG)];
                    if (sides & SideTop)
                        (*f)[g.idx(i, NG + g.ny + k)] =
                            (*f)[g.idx(i, NG + g.ny - 1)];
                }
        }
    }
    // Base scalar ghosts: periodic wrap on periodic axes (matching the
    // conserved fields), transmissive on physical sides.
    void baseScalarGhosts_(double t) {
        for (auto* f : {&basePhi_, &baseGm_}) {
            if (cfg_.periodicX)
                for (int j = 0; j < base.toty(); ++j)
                    for (int k = 0; k < NG; ++k) {
                        (*f)[base.idx(k, j)] =
                            (*f)[base.idx(base.nx + k, j)];
                        (*f)[base.idx(NG + base.nx + k, j)] =
                            (*f)[base.idx(NG + k, j)];
                    }
            if (cfg_.periodicY)
                for (int i = 0; i < base.totx(); ++i)
                    for (int k = 0; k < NG; ++k) {
                        (*f)[base.idx(i, k)] =
                            (*f)[base.idx(i, base.ny + k)];
                        (*f)[base.idx(i, NG + base.ny + k)] =
                            (*f)[base.idx(i, NG + k)];
                    }
        }
        const unsigned sides =
            (cfg_.periodicX ? 0u : (SideLeft | SideRight)) |
            (cfg_.periodicY ? 0u : (SideBottom | SideTop));
        if (sides)
            scalarPhysicalSides_(base, basePhi_, baseGm_, sides);
        if (sides && fillSpeciesPhysical)
            fillSpeciesPhysical(base, basePhi_.data(), baseGm_.data(), 1, t,
                                sides);
    }

    static void scalarPhysical_(const Grid& g, std::vector<Real>& a,
                                std::vector<Real>& b) {
        scalarPhysicalSides_(g, a, b,
                             SideLeft | SideRight | SideBottom | SideTop);
    }

    // ---- ghosts -----------------------------------------------------------
    void fillLevelGhosts_(int l, double t, Real theta) {
        Level& lv = lvls_[l - 1];
        const int nxl = nxAt_(l), nyl = nyAt_(l);
        for (Patch& p : lv.patches) {
            const Patch* home =
                l >= 2 ? ownerAt_(l - 1, p.ci0, p.cj0) : nullptr;
            const auto fillCell = [&](int i, int j) {
                int gfi = 2 * p.ci0 + (i - NG);
                int gfj = 2 * p.cj0 + (j - NG);
                if (cfg_.periodicX) gfi = (gfi % nxl + nxl) % nxl;
                if (cfg_.periodicY) gfj = (gfj % nyl + nyl) % nyl;
                if (gfi >= 0 && gfi < nxl && gfj >= 0 && gfj < nyl)
                    if (const Patch* s = ownerAt_(l, gfi, gfj)) {
                        const std::size_t src = s->grid.idx(
                            NG + gfi - 2 * s->ci0, NG + gfj - 2 * s->cj0);
                        p.grid.q[p.grid.idx(i, j)] = s->grid.q[src];
                        if (cfg_.species) {
                            p.phi[p.grid.idx(i, j)] = s->phi[src];
                            p.Gmf[p.grid.idx(i, j)] = s->Gmf[src];
                        }
                        return;
                    }
                const int cg = (gfi >= 0) ? gfi / 2 : (gfi - 1) / 2;
                const int cgj = (gfj >= 0) ? gfj / 2 : (gfj - 1) / 2;
                p.grid.at(i, j) = prolong_(l, home, cg, cgj,
                                           gfi - 2 * cg, gfj - 2 * cgj,
                                           theta);
                if (cfg_.species) {
                    const std::size_t id = p.grid.idx(i, j);
                    p.phi[id] =
                        scalarProlong_(l, home, true, cg, cgj,
                                       gfi - 2 * cg, gfj - 2 * cgj, theta);
                    p.Gmf[id] =
                        scalarProlong_(l, home, false, cg, cgj,
                                       gfi - 2 * cg, gfj - 2 * cgj, theta);
                }
            };
            for (int j = 0; j < NG; ++j)
                for (int i = 0; i < p.grid.totx(); ++i) fillCell(i, j);
            for (int j = NG + nf_; j < p.grid.toty(); ++j)
                for (int i = 0; i < p.grid.totx(); ++i) fillCell(i, j);
            for (int j = NG; j < NG + nf_; ++j) {
                for (int i = 0; i < NG; ++i) fillCell(i, j);
                for (int i = NG + nf_; i < p.grid.totx(); ++i)
                    fillCell(i, j);
            }
            if (fillPatchPhysical)
                if (const unsigned sides = domainSides_(l, p))
                    fillPatchPhysical(p.grid, t, sides);
            if (cfg_.species)
                if (const unsigned sides = domainSides_(l, p)) {
                    scalarPhysicalSides_(p.grid, p.phi, p.Gmf, sides);
                    if (fillSpeciesPhysical)
                        fillSpeciesPhysical(p.grid, p.phi.data(),
                                            p.Gmf.data(), 1, t, sides);
                }
        }
    }

    // ---- time advance -----------------------------------------------------
    void saveOld_(int l) {
        if (l == 0) {
            baseOld_ = base.q;
            if (cfg_.species) {
                baseOldPhi_ = basePhi_;
                baseOldGm_ = baseGm_;
            }
            return;
        }
        for (Patch& p : lvls_[l - 1].patches) {
            p.old = p.grid.q;
            if (cfg_.species) {
                p.oldPhi = p.phi;
                p.oldGm = p.Gmf;
            }
        }
    }

    void saveNew_(int l) {
        if (l == 0) {
            baseNew_ = base.q;
            if (cfg_.species) {
                baseNewPhi_ = basePhi_;
                baseNewGm_ = baseGm_;
            }
            return;
        }
        for (Patch& p : lvls_[l - 1].patches) {
            p.nw = p.grid.q;
            if (cfg_.species) {
                p.nwPhi = p.phi;
                p.nwGm = p.Gmf;
            }
        }
    }

    // Strang reaction half-step over a level's cells (base or patches):
    // constant-volume per-cell source — heat into E, progress lambda
    // (carried as phi = rho*lambda) advanced. lambda transport is done
    // by the species hyperbolic step; here only the source acts.
    void reactLevel_(int l, Real dt) {
        const auto cells = [&](Grid& g, std::vector<Real>& phi) {
            for (int j = NG; j < NG + g.ny; ++j)
                for (int i = NG; i < NG + g.nx; ++i) {
                    const std::size_t id = g.idx(i, j);
                    Cons& c = g.q[id];
                    const Real rho = std::max(c.rho, RHO_FLOOR);
                    const Real ke =
                        Real(0.5) * (c.mx * c.mx + c.my * c.my) / rho;
                    Real eInt = (c.E - ke) / rho;
                    Real lam =
                        std::clamp(phi[id] / rho, Real(0), Real(1));
                    react(eInt, lam, dt, cfg_.reaction, gas_.gamma1);
                    c.E = rho * eInt + ke;
                    phi[id] = rho * lam;
                }
        };
        if (l == 0) cells(base, basePhi_);
        else
            for (Patch& p : lvls_[l - 1].patches) cells(p.grid, p.phi);
    }

    void stepLevel_(int l, Real dt) {
        if (cutCellOn_()) { advanceCutLevel_(l, dt); return; }
        if (l == 0) {
            if (cfg_.species) {
                step2DY(base, basePhi_, baseGm_, dt, scratchYB_, gas_,
                        cfg_.mu, coarseSolid_(), tr_());
                if (cfg_.reflux && cfg_.maxLevels > 1) { // Gamma registers
                    baseFg_.sgx = scratchYB_.Fgx;
                    baseFg_.sgy = scratchYB_.Fgy;
                    baseFg_.sx = scratchYB_.Ssx;
                    baseFg_.sy = scratchYB_.Ssy;
                }
            } else
                step2D(base, dt, scratchB_, cfg_.mu, cfg_.gx, cfg_.gy,
                       coarseSolid_(), nullptr,
                       cfg_.bodyWalls);
            return;
        }
        for (Patch& p : lvls_[l - 1].patches) {
            if (cfg_.species) {
                step2DY(p.grid, p.phi, p.Gmf, dt, scratchY_, gas_, cfg_.mu,
                        psolid_(p), tr_());
                p.Fx = scratchY_.Fx;
                p.Fy = scratchY_.Fy;
                p.Fpx = scratchY_.Fpx;
                p.Fpy = scratchY_.Fpy;
                if (cfg_.reflux) { // Gamma registers
                    p.Fg.sgx = scratchY_.Fgx;
                    p.Fg.sgy = scratchY_.Fgy;
                    p.Fg.sx = scratchY_.Ssx;
                    p.Fg.sy = scratchY_.Ssy;
                }
            } else {
                step2D(p.grid, dt, scratch_, cfg_.mu, cfg_.gx, cfg_.gy,
                       psolid_(p), nullptr,
                       cfg_.bodyWalls);
                p.Fx = scratch_.Fx;
                p.Fy = scratch_.Fy;
            }
        }
    }

    // WENO5 + SSP-RK3 level step: every stage advances ALL grids of
    // the level, then the level ghosts are refilled at the stage time
    // (theta interpolates the parent between its old and new states).
    // The face fluxes are accumulated with the RK weights (1/6, 1/6,
    // 2/3) so the refluxing machinery consumes the time-integrated
    // flux exactly like the one-step MUSCL fluxes.
    void stepLevelWeno_(int l, Real dt, double t, Real thBase,
                        Real thSpan) {
        struct St { Real c, a, b, w; }; // q = a*u0 + b*(q + dt L)
        static constexpr St ST[3] = {
            {0, 0, 1, Real(1.0 / 6.0)},
            {1, Real(0.75), Real(0.25), Real(1.0 / 6.0)},
            {Real(0.5), Real(1.0 / 3.0), Real(2.0 / 3.0),
             Real(2.0 / 3.0)}};

        const auto stageGrid = [&](Grid& g, std::vector<Cons>& u0,
                                   std::vector<Cons>& Fxa,
                                   std::vector<Cons>& Fya, const St& st,
                                   bool first,
                                   const std::uint8_t* wall) {
            if (first) {
                u0 = g.q;
                Fxa.assign(g.q.size(), Cons{});
                Fya.assign(g.q.size(), Cons{});
            }
            wenoFluxes(g, scratchW_, cfg_.mu, wall);
            const Real lx = dt / g.dx, ly = dt / g.dy;
            for (int j = NG - 1; j < NG + g.ny; ++j)
                for (int i = NG - 1; i < NG + g.nx; ++i) {
                    const std::size_t id = g.idx(i, j);
                    Fxa[id] += st.w * scratchW_.Fx[id];
                    Fya[id] += st.w * scratchW_.Fy[id];
                }
            for (int j = NG; j < NG + g.ny; ++j)
                for (int i = NG; i < NG + g.nx; ++i) {
                    const std::size_t id = g.idx(i, j);
                    const Cons adv =
                        g.q[id] +
                        lx * (scratchW_.Fx[g.idx(i - 1, j)] -
                              scratchW_.Fx[id]) +
                        ly * (scratchW_.Fy[g.idx(i, j - 1)] -
                              scratchW_.Fy[id]);
                    // not a u0 + b adv: in fp32 the weights of the last
                    // stage sum to 1 + 3e-8 (mass gain at every step)
                    g.q[id] = adv + st.a * (u0[id] - adv);
                }
        };

        // two-gas variant: advance q, phi (conservative) and Gamma
        // (quasi-conservative) per stage; accumulate the RK-weighted
        // conserved and species fluxes for refluxing
        const GammaBounds GB(gas_); // wider than the two gases (TwoGas.hpp)
        const auto stageGridY =
            [&](Grid& g, std::vector<Real>& phi, std::vector<Real>& Gm,
                std::vector<Cons>& u0, std::vector<Real>& phi0,
                std::vector<Real>& Gm0, std::vector<Cons>& Fxa,
                std::vector<Cons>& Fya, std::vector<Real>& Fpxa,
                std::vector<Real>& Fpya, moving::GammaFaces& Fga,
                const St& st, bool first, const std::uint8_t* wall) {
                if (first) {
                    u0 = g.q;
                    phi0 = phi;
                    Gm0 = Gm;
                    Fxa.assign(g.q.size(), Cons{});
                    Fya.assign(g.q.size(), Cons{});
                    Fpxa.assign(g.q.size(), Real(0));
                    Fpya.assign(g.q.size(), Real(0));
                    Fga.sgx.assign(g.q.size(), Real(0));
                    Fga.sgy.assign(g.q.size(), Real(0));
                    Fga.sx.assign(g.q.size(), Real(0));
                    Fga.sy.assign(g.q.size(), Real(0));
                }
                wenoFluxesY(g, phi, Gm, scratchWY_, gas_, cfg_.mu, wall,
                            tr_());
                const ScratchWY& w = scratchWY_;
                const Real lx = dt / g.dx, ly = dt / g.dy;
                for (int j = NG - 1; j < NG + g.ny; ++j)
                    for (int i = NG - 1; i < NG + g.nx; ++i) {
                        const std::size_t id = g.idx(i, j);
                        Fxa[id] += st.w * w.Fx[id];
                        Fya[id] += st.w * w.Fy[id];
                        Fpxa[id] += st.w * w.Fpx[id];
                        Fpya[id] += st.w * w.Fpy[id];
                        Fga.sgx[id] += st.w * w.Fgx[id];
                        Fga.sgy[id] += st.w * w.Fgy[id];
                        Fga.sx[id] += st.w * w.Ssx[id];
                        Fga.sy[id] += st.w * w.Ssy[id];
                    }
                for (int j = NG; j < NG + g.ny; ++j)
                    for (int i = NG; i < NG + g.nx; ++i) {
                        const std::size_t id = g.idx(i, j);
                        const std::size_t iw = g.idx(i - 1, j);
                        const std::size_t js = g.idx(i, j - 1);
                        const Cons adv = g.q[id] +
                                         lx * (w.Fx[iw] - w.Fx[id]) +
                                         ly * (w.Fy[js] - w.Fy[id]);
                        g.q[id] = adv + st.a * (u0[id] - adv);
                        const Real phiAdv =
                            phi[id] + lx * (w.Fpx[iw] - w.Fpx[id]) +
                            ly * (w.Fpy[js] - w.Fpy[id]);
                        phi[id] = phiAdv + st.a * (phi0[id] - phiAdv);
                        const Real GmAdv =
                            Gm[id] -
                            lx * (w.Fgx[id] - w.Fgx[iw] -
                                  Gm[id] * (w.Ssx[id] - w.Ssx[iw])) -
                            ly * (w.Fgy[id] - w.Fgy[js] -
                                  Gm[id] * (w.Ssy[id] - w.Ssy[js]));
                        Gm[id] = std::clamp(
                            GmAdv + st.a * (Gm0[id] - GmAdv), GB.lo, GB.hi);
                    }
            };

        for (int s = 0; s < 3; ++s) {
            const St& st = ST[s];
            // stage 1 reuses the ghosts the caller just filled
            if (s > 0) {
                if (l == 0) {
                    fillPhysicalGhosts(base, t + double(st.c) * dt);
                    if (cfg_.species)
                        baseScalarGhosts_(t + double(st.c) * dt);
                } else {
                    fillLevelGhosts_(l, t + double(st.c) * dt,
                                     thBase + st.c * thSpan);
                }
            }
            if (cfg_.species) {
                if (l == 0)
                    stageGridY(base, basePhi_, baseGm_, rkB0_, rkPhiB0_,
                               rkGmB0_, wFxB_, wFyB_, wFpxB_, wFpyB_,
                               baseFg_, st, s == 0, coarseSolid_());
                else
                    for (Patch& p : lvls_[l - 1].patches)
                        stageGridY(p.grid, p.phi, p.Gmf, p.rk0, p.rkPhi0,
                                   p.rkGm0, p.Fx, p.Fy, p.Fpx, p.Fpy, p.Fg,
                                   st, s == 0, psolid_(p));
            } else if (l == 0) {
                stageGrid(base, rkB0_, wFxB_, wFyB_, st, s == 0,
                          coarseSolid_());
            } else {
                for (Patch& p : lvls_[l - 1].patches)
                    stageGrid(p.grid, p.rk0, p.Fx, p.Fy, st, s == 0,
                              psolid_(p));
            }
        }
    }

    void advanceTree_(int l, Real dt, double t, Real thBase,
                      Real thSpan) {
        const bool hasKids =
            (l + 1 < cfg_.maxLevels) && !lvls_[l].patches.empty();
        if (hasKids) saveOld_(l); // captures the true start (incl. phi)
        // Strang split: R(dt/2) . A(dt) . R(dt/2). The reaction is a
        // per-cell source (no flux), so it is bracketed around this
        // level's own hyperbolic advance at this level's dt; children
        // react in their own recursion.
        if (cfg_.react) reactLevel_(l, dt / 2);
        if (movingOn_())
            advanceMovingLevel_(l, dt, t, thBase, thSpan);
        else if (cfg_.weno && !cutCellOn_())
            stepLevelWeno_(l, dt, t, thBase, thSpan);
        else if (cutO2On_())
            advanceCutLevelO2_(l, dt, t + dt, thBase + thSpan);
        else
            stepLevel_(l, dt);
        if (cfg_.react) reactLevel_(l, dt / 2);
        if (hasKids) saveNew_(l); // interpolation target, reflux-free
        if (hasKids) {
            const int lc = l + 1;
            if (cfg_.reflux) refluxBackOut_(lc, dt);
            const int n = cfg_.subcycle ? 2 : 1;
            const Real cdt = dt / n;
            for (int k = 0; k < n; ++k) {
                fillLevelGhosts_(lc, t + k * cdt, Real(k) / Real(n));
                advanceTree_(lc, cdt, t + k * cdt, Real(k) / Real(n),
                             Real(1) / Real(n));
                if (cfg_.reflux) refluxFineApply_(lc, cdt);
            }
            restrictLevel_(lc);
        }
        // Per-level regrid cadence: children of level l are remeshed
        // every regridEvery steps OF LEVEL l, so the dilation buffer is
        // scale-invariant (features advance the same number of own-level
        // cells per own-level regrid period at every depth).
        if (l + 1 < cfg_.maxLevels &&
            ++stepCounts_[l] % cfg_.regridEvery == 0) {
            if (l == 0) {
                fillPhysicalGhosts(base, t + dt);
                if (cfg_.species && fillSpeciesPhysical)
                    baseScalarGhosts_(t + double(dt));
            }
            if (movingOn_()) { // band where the bodies will be at next regrid
                tGeo_ = t + double(dt);
                horizon_ = cfg_.regridEvery < 4096
                               ? double(cfg_.regridEvery) * double(dt) : 0.0;
            }
            regridFrom_(l + 1);
        }
    }

    // ---- coarse-fine coupling ----------------------------------------------
    struct ParentCell { // an (l-1)-level cell with its flux arrays
        Grid* g;
        const std::vector<Cons>*Fx, *Fy;
        int li, lj; // local indices (ghost offset included)
        // two-gas fields (null when species disabled)
        std::vector<Real>*phi = nullptr, *Gm = nullptr;
        const std::vector<Real>*Fpx = nullptr, *Fpy = nullptr;
        const moving::GammaFaces* Fg = nullptr; // moving cut cells only
        const std::vector<Real>* Gm0 = nullptr; // Gamma at the step start
    };
    ParentCell parentCell_(int lp, int cg, int cgj) {
        if (lp == 0) {
            ParentCell pc{&base,
                          cutCellOn_()  ? &baseFx_
                          : cfg_.weno   ? &wFxB_
                          : cfg_.species ? &scratchYB_.Fx
                                         : &scratchB_.Fx,
                          cutCellOn_()  ? &baseFy_
                          : cfg_.weno   ? &wFyB_
                          : cfg_.species ? &scratchYB_.Fy
                                         : &scratchB_.Fy,
                          NG + cg,
                          NG + cgj};
            if (cfg_.species) {
                pc.phi = &basePhi_;
                pc.Gm = &baseGm_;
                // WENO accumulates the base species flux into wFpxB_/
                // wFpyB_; MUSCL leaves it in the scratch
                pc.Fpx = cutCellOn_() ? &baseFpx_
                         : cfg_.weno  ? &wFpxB_ : &scratchYB_.Fpx;
                pc.Fpy = cutCellOn_() ? &baseFpy_
                         : cfg_.weno  ? &wFpyB_ : &scratchYB_.Fpy;
                pc.Fg = &baseFg_;
                pc.Gm0 = &baseOldGm_;
            }
            return pc;
        }
        Patch* Q = ownerAt_(lp, cg, cgj);
        assert(Q != nullptr); // guaranteed by nesting
        ParentCell pc{&Q->grid, &Q->Fx, &Q->Fy, NG + cg - 2 * Q->ci0,
                      NG + cgj - 2 * Q->cj0};
        if (cfg_.species) {
            pc.phi = &Q->phi;
            pc.Gm = &Q->Gmf;
            pc.Fpx = &Q->Fpx;
            pc.Fpy = &Q->Fpy;
            pc.Fg = &Q->Fg;
            pc.Gm0 = &Q->oldGm;
        }
        return pc;
    }

    // Cut-aware reflux correction of the uncovered coarse cell (li,lj) by the
    // extensive flux increment `dflux`. A full cell just gets dt/V*dflux; a cut
    // cell must pass the increment through the SAME hybrid flux redistribution
    // as its advance (kappa D^c + (1-kappa) D^nc, shedding the rest over its
    // 3x3 fluid neighbourhood) — otherwise reflux would treat it as full and
    // leak at the coarse-fine seam. The redistribution is conservative by
    // construction (sum over the neighbourhood = dflux).
    void cutRefluxCorr_(ParentCell& pc, const cutcell::Geometry& geo,
                        const Cons& dflux, Real dt) {
        Grid& g = *pc.g;
        const int i = pc.li, j = pc.lj;
        const double V = double(g.dx) * double(g.dy);
        const double kc = double(geo.at(i, j).vol);
        if (kc <= cutcell::kTinyD) return;
        const Cons Dc = Real(1.0 / (kc * V)) * dflux; // conservative rate
        if (kc >= 1.0 - cutcell::kTinyD) {                        // full cell: direct
            g.at(i, j) = floorState(g.at(i, j) + dt * Dc);
            return;
        }
        double S = 0;
        for (int dj = -1; dj <= 1; ++dj)
            for (int di = -1; di <= 1; ++di) {
                const double kk = double(geo.at(i + di, j + dj).vol);
                if (kk > cutcell::kTinyD) S += kk;
            }
        const Cons Dnc = Real(kc / S) * Dc;
        const Cons dD = Real(kc * (1 - kc) / S) * (Dc - Dnc);
        g.at(i, j) = floorState(g.at(i, j) +
                                dt * (Real(kc) * Dc + Real(1 - kc) * Dnc));
        for (int dj = -1; dj <= 1; ++dj)
            for (int di = -1; di <= 1; ++di)
                if (double(geo.at(i + di, j + dj).vol) > cutcell::kTinyD)
                    g.at(i + di, j + dj) =
                        floorState(g.at(i + di, j + dj) + dt * dD);
    }

    // The same for the species mass phi (two gases): it is redistributed as
    // the mass is.
    void cutRefluxCorrPhi_(ParentCell& pc, const cutcell::Geometry& geo,
                           Real dflux, Real dt) {
        cutRefluxCorrScal_(pc, *pc.phi, geo, dflux, dt);
    }
    // Gamma is advected, not conserved: a face of contact flux s and of
    // face value Gf gives -s (Gf - Gamma) to its lower cell. The energy of
    // the uncovered coarse cell being refluxed, its Gamma must be as well,
    // or E = p Gamma + ... leaves a pressure error where the fine faces do
    // not carry the Gamma the coarse face did. `sg`, `s`: the s Gf and s of
    // the face(s), signed as the flux increment of the cell. The Gamma
    // that multiplies s is the one of the start of the step of the coarse
    // level, the same for the back-out and for every fine substep: with
    // the live value, which each correction moves, the s of the coarse face
    // and those of the fine ones no longer cancel in a uniform flow
    // (measured: 3.5e-6 on the pressure instead of 1.1e-6, 2 subcycled
    // levels).
    void cutRefluxCorrGm_(ParentCell& pc, const cutcell::Geometry& geo,
                          Real sg, Real s, Real dt) {
        if (!pc.Fg || pc.Fg->sx.empty()) return;
        const std::size_t id = pc.g->idx(pc.li, pc.lj);
        const moving::ScalarBounds B(gas_);
        Real G = (*pc.Gm)[id];
        if (pc.Gm0 && pc.Gm0->size() == pc.Gm->size()) {
            const Real G0 = (*pc.Gm0)[id]; // (a cell the body just freed
            if (G0 >= B.Glo && G0 <= B.Ghi) G = G0; // has no start value)
        }
        cutRefluxCorrScal_(pc, *pc.Gm, geo, sg - G * s, dt);
    }
    // The same without bodies (step2DY, WENO5 + RK3): `sg`, `s` are the
    // s Gf and s per unit length of the face(s), `lam` = dt / dx signed as
    // the correction of the species mass is.
    void refluxGm_(ParentCell& pc, Real sg, Real s, Real lam) {
        if (!pc.Fg || pc.Fg->sx.empty()) return;
        const std::size_t id = pc.g->idx(pc.li, pc.lj);
        Real G = (*pc.Gm)[id];
        if (pc.Gm0 && pc.Gm0->size() == pc.Gm->size()) G = (*pc.Gm0)[id];
        (*pc.Gm)[id] += lam * (sg - G * s);
    }
    void cutRefluxCorrScal_(ParentCell& pc, std::vector<Real>& phi,
                            const cutcell::Geometry& geo, Real dflux,
                            Real dt) {
        const Grid& g = *pc.g;
        const int i = pc.li, j = pc.lj;
        const double V = double(g.dx) * double(g.dy);
        const double kc = double(geo.at(i, j).vol);
        if (kc <= cutcell::kTinyD) return;
        const Real Dc = Real(1.0 / (kc * V)) * dflux;
        if (kc >= 1.0 - cutcell::kTinyD) {
            phi[g.idx(i, j)] += dt * Dc;
            return;
        }
        double S = 0;
        for (int dj = -1; dj <= 1; ++dj)
            for (int di = -1; di <= 1; ++di) {
                const double kk = double(geo.at(i + di, j + dj).vol);
                if (kk > cutcell::kTinyD) S += kk;
            }
        const Real Dnc = Real(kc / S) * Dc;
        const Real dD = Real(kc * (1 - kc) / S) * (Dc - Dnc);
        phi[g.idx(i, j)] += dt * (Real(kc) * Dc + Real(1 - kc) * Dnc);
        for (int dj = -1; dj <= 1; ++dj)
            for (int di = -1; di <= 1; ++di)
                if (double(geo.at(i + di, j + dj).vol) > cutcell::kTinyD)
                    phi[g.idx(i + di, j + dj)] += dt * dD;
    }

    struct SideNb {
        bool ok;
        int blockBi, blockBj; // neighbour block at child level
        int cg, cgj;          // corrected (l-1) cell start (wrapped)
    };
    // dir: 0 left, 1 right, 2 bottom, 3 top
    SideNb sideNb_(int lc, const Patch& p, int dir) const {
        const Level& L = lvls_[lc - 1];
        const int bC = cfg_.blockC;
        const int nxp = nxAt_(lc - 1), nyp = nyAt_(lc - 1);
        int bi = p.bi, bj = p.bj, cg = 0, cgj = 0;
        switch (dir) {
        case 0:
            bi -= 1; cg = p.ci0 - 1; cgj = p.cj0;
            if (bi < 0) {
                if (!cfg_.periodicX) return {false, 0, 0, 0, 0};
                bi = L.nbx - 1; cg = nxp - 1;
            }
            break;
        case 1:
            bi += 1; cg = p.ci0 + bC; cgj = p.cj0;
            if (bi >= L.nbx) {
                if (!cfg_.periodicX) return {false, 0, 0, 0, 0};
                bi = 0; cg = 0;
            }
            break;
        case 2:
            bj -= 1; cg = p.ci0; cgj = p.cj0 - 1;
            if (bj < 0) {
                if (!cfg_.periodicY) return {false, 0, 0, 0, 0};
                bj = L.nby - 1; cgj = nyp - 1;
            }
            break;
        default:
            bj += 1; cg = p.ci0; cgj = p.cj0 + bC;
            if (bj >= L.nby) {
                if (!cfg_.periodicY) return {false, 0, 0, 0, 0};
                bj = 0; cgj = 0;
            }
            break;
        }
        return {true, bi, bj, cg, cgj};
    }

    // Back the parent-level flux out of every uncovered neighbour cell
    // along the coarse-fine interfaces of level lc.
    void refluxBackOut_(int lc, Real dtParent) {
        const int bC = cfg_.blockC;
        for (const Patch& p : lvls_[lc - 1].patches)
            for (int dir = 0; dir < 4; ++dir) {
                const SideNb n = sideNb_(lc, p, dir);
                if (!n.ok || covered(lc, n.blockBi, n.blockBj)) continue;
                for (int r = 0; r < bC; ++r) {
                    const int cg = (dir < 2) ? n.cg : n.cg + r;
                    const int cgj = (dir < 2) ? n.cgj + r : n.cgj;
                    ParentCell pc = parentCell_(lc - 1, cg, cgj);
                    if (cutCellOn_()) { // back the coarse EXTENSIVE flux out
                        const cutcell::Geometry& geo =
                            *parentGeo_(lc - 1, cg, cgj);
                        Cons d;
                        if (dir == 0)
                            d = (*pc.Fx)[pc.g->idx(pc.li, pc.lj)];
                        else if (dir == 1)
                            d = Real(-1) *
                                (*pc.Fx)[pc.g->idx(pc.li - 1, pc.lj)];
                        else if (dir == 2)
                            d = (*pc.Fy)[pc.g->idx(pc.li, pc.lj)];
                        else
                            d = Real(-1) *
                                (*pc.Fy)[pc.g->idx(pc.li, pc.lj - 1)];
                        cutRefluxCorr_(pc, geo, d, dtParent);
                        if (pc.phi) {
                            const Real dp =
                                dir == 0 ? (*pc.Fpx)[pc.g->idx(pc.li, pc.lj)]
                                : dir == 1
                                    ? -(*pc.Fpx)[pc.g->idx(pc.li - 1, pc.lj)]
                                : dir == 2 ? (*pc.Fpy)[pc.g->idx(pc.li, pc.lj)]
                                    : -(*pc.Fpy)[pc.g->idx(pc.li, pc.lj - 1)];
                            cutRefluxCorrPhi_(pc, geo, dp, dtParent);
                            if (pc.Fg && !pc.Fg->sx.empty()) {
                                const moving::GammaFaces& R = *pc.Fg;
                                const std::size_t k =
                                    dir == 0   ? pc.g->idx(pc.li, pc.lj)
                                    : dir == 1 ? pc.g->idx(pc.li - 1, pc.lj)
                                    : dir == 2 ? pc.g->idx(pc.li, pc.lj)
                                               : pc.g->idx(pc.li, pc.lj - 1);
                                const Real sgn =
                                    (dir == 0 || dir == 2) ? Real(1) : Real(-1);
                                cutRefluxCorrGm_(
                                    pc, geo,
                                    sgn * (dir < 2 ? R.sgx[k] : R.sgy[k]),
                                    sgn * (dir < 2 ? R.sx[k] : R.sy[k]),
                                    dtParent);
                            }
                        }
                        continue;
                    }
                    if (solCell_(*pc.g, pc.li, pc.lj)) continue; // solid
                    const Real lam =
                        dtParent / (dir < 2 ? pc.g->dx : pc.g->dy);
                    const std::size_t pid =
                        std::size_t(pc.lj) * pc.g->totx() + pc.li;
                    if (dir == 0) { // its right face
                        pc.g->at(pc.li, pc.lj) +=
                            lam * (*pc.Fx)[pc.g->idx(pc.li, pc.lj)];
                        if (pc.phi)
                            (*pc.phi)[pid] +=
                                lam *
                                (*pc.Fpx)[pc.g->idx(pc.li, pc.lj)];
                    } else if (dir == 1) { // its left face
                        pc.g->at(pc.li, pc.lj) -=
                            lam * (*pc.Fx)[pc.g->idx(pc.li - 1, pc.lj)];
                        if (pc.phi)
                            (*pc.phi)[pid] -=
                                lam *
                                (*pc.Fpx)[pc.g->idx(pc.li - 1, pc.lj)];
                    } else if (dir == 2) { // its top face
                        pc.g->at(pc.li, pc.lj) +=
                            lam * (*pc.Fy)[pc.g->idx(pc.li, pc.lj)];
                        if (pc.phi)
                            (*pc.phi)[pid] +=
                                lam *
                                (*pc.Fpy)[pc.g->idx(pc.li, pc.lj)];
                    } else { // its bottom face
                        pc.g->at(pc.li, pc.lj) -=
                            lam * (*pc.Fy)[pc.g->idx(pc.li, pc.lj - 1)];
                        if (pc.phi)
                            (*pc.phi)[pid] -=
                                lam *
                                (*pc.Fpy)[pc.g->idx(pc.li, pc.lj - 1)];
                    }
                    if (pc.phi && pc.Fg && !pc.Fg->sx.empty()) {
                        const moving::GammaFaces& R = *pc.Fg;
                        const std::size_t k =
                            dir == 0   ? pc.g->idx(pc.li, pc.lj)
                            : dir == 1 ? pc.g->idx(pc.li - 1, pc.lj)
                            : dir == 2 ? pc.g->idx(pc.li, pc.lj)
                                       : pc.g->idx(pc.li, pc.lj - 1);
                        refluxGm_(pc, dir < 2 ? R.sgx[k] : R.sgy[k],
                                  dir < 2 ? R.sx[k] : R.sy[k],
                                  (dir == 0 || dir == 2) ? lam : -lam);
                    }
                }
            }
    }

    // Apply one substep's area-averaged fine fluxes to the same cells.
    void refluxFineApply_(int lc, Real dtChild) {
        const int bC = cfg_.blockC;
        for (const Patch& p : lvls_[lc - 1].patches)
            for (int dir = 0; dir < 4; ++dir) {
                const SideNb n = sideNb_(lc, p, dir);
                if (!n.ok || covered(lc, n.blockBi, n.blockBj)) continue;
                for (int r = 0; r < bC; ++r) {
                    const int cg = (dir < 2) ? n.cg : n.cg + r;
                    const int cgj = (dir < 2) ? n.cgj + r : n.cgj;
                    ParentCell pc = parentCell_(lc - 1, cg, cgj);
                    if (cutCellOn_()) { // apply the SUM of fine EXTENSIVE fluxes
                        const cutcell::Geometry& geo =
                            *parentGeo_(lc - 1, cg, cgj);
                        std::size_t a, b;
                        if (dir == 0) {
                            a = p.grid.idx(NG - 1, NG + 2 * r);
                            b = p.grid.idx(NG - 1, NG + 2 * r + 1);
                        } else if (dir == 1) {
                            a = p.grid.idx(NG + nf_ - 1, NG + 2 * r);
                            b = p.grid.idx(NG + nf_ - 1, NG + 2 * r + 1);
                        } else if (dir == 2) {
                            a = p.grid.idx(NG + 2 * r, NG - 1);
                            b = p.grid.idx(NG + 2 * r + 1, NG - 1);
                        } else {
                            a = p.grid.idx(NG + 2 * r, NG + nf_ - 1);
                            b = p.grid.idx(NG + 2 * r + 1, NG + nf_ - 1);
                        }
                        const Cons sf = (dir < 2) ? p.Fx[a] + p.Fx[b]
                                                  : p.Fy[a] + p.Fy[b];
                        cutRefluxCorr_(pc, geo,
                                       (dir == 0 || dir == 2) ? Real(-1) * sf
                                                              : sf,
                                       dtChild);
                        if (pc.phi) {
                            const Real sp = (dir < 2) ? p.Fpx[a] + p.Fpx[b]
                                                      : p.Fpy[a] + p.Fpy[b];
                            cutRefluxCorrPhi_(
                                pc, geo, (dir == 0 || dir == 2) ? -sp : sp,
                                dtChild);
                            if (!p.Fg.sx.empty()) {
                                const Real sgn =
                                    (dir == 0 || dir == 2) ? Real(-1) : Real(1);
                                const Real sg = dir < 2
                                                    ? p.Fg.sgx[a] + p.Fg.sgx[b]
                                                    : p.Fg.sgy[a] + p.Fg.sgy[b];
                                const Real s = dir < 2
                                                   ? p.Fg.sx[a] + p.Fg.sx[b]
                                                   : p.Fg.sy[a] + p.Fg.sy[b];
                                cutRefluxCorrGm_(pc, geo, sgn * sg, sgn * s,
                                                 dtChild);
                            }
                        }
                        continue;
                    }
                    if (solCell_(*pc.g, pc.li, pc.lj)) continue; // solid
                    const Real lam =
                        dtChild / (dir < 2 ? pc.g->dx : pc.g->dy);
                    Cons ff;
                    Real fp = 0;
                    const auto take = [&](const std::vector<Cons>& F,
                                          const std::vector<Real>& Fp,
                                          std::size_t a, std::size_t b) {
                        ff = Real(0.5) * (F[a] + F[b]);
                        if (cfg_.species)
                            fp = Real(0.5) * (Fp[a] + Fp[b]);
                    };
                    if (dir == 0)
                        take(p.Fx, p.Fpx,
                             p.grid.idx(NG - 1, NG + 2 * r),
                             p.grid.idx(NG - 1, NG + 2 * r + 1));
                    else if (dir == 1)
                        take(p.Fx, p.Fpx,
                             p.grid.idx(NG + nf_ - 1, NG + 2 * r),
                             p.grid.idx(NG + nf_ - 1, NG + 2 * r + 1));
                    else if (dir == 2)
                        take(p.Fy, p.Fpy,
                             p.grid.idx(NG + 2 * r, NG - 1),
                             p.grid.idx(NG + 2 * r + 1, NG - 1));
                    else
                        take(p.Fy, p.Fpy,
                             p.grid.idx(NG + 2 * r, NG + nf_ - 1),
                             p.grid.idx(NG + 2 * r + 1, NG + nf_ - 1));
                    const std::size_t pid =
                        std::size_t(pc.lj) * pc.g->totx() + pc.li;
                    if (cfg_.species && !p.Fg.sx.empty()) {
                        const std::size_t a =
                            dir == 0   ? p.grid.idx(NG - 1, NG + 2 * r)
                            : dir == 1 ? p.grid.idx(NG + nf_ - 1, NG + 2 * r)
                            : dir == 2 ? p.grid.idx(NG + 2 * r, NG - 1)
                                       : p.grid.idx(NG + 2 * r, NG + nf_ - 1);
                        const std::size_t b =
                            a + (dir < 2 ? std::size_t(p.grid.totx()) : 1);
                        const Real sg =
                            Real(0.5) * (dir < 2 ? p.Fg.sgx[a] + p.Fg.sgx[b]
                                                 : p.Fg.sgy[a] + p.Fg.sgy[b]);
                        const Real ss =
                            Real(0.5) * (dir < 2 ? p.Fg.sx[a] + p.Fg.sx[b]
                                                 : p.Fg.sy[a] + p.Fg.sy[b]);
                        refluxGm_(pc, sg, ss,
                                  (dir == 0 || dir == 2) ? -lam : lam);
                    }
                    if (dir == 0 || dir == 2) {
                        pc.g->at(pc.li, pc.lj) -= lam * ff;
                        if (pc.phi) (*pc.phi)[pid] -= lam * fp;
                    } else {
                        pc.g->at(pc.li, pc.lj) += lam * ff;
                        if (pc.phi) (*pc.phi)[pid] += lam * fp;
                    }
                }
            }
    }

    void restrictLevel_(int l) { // level l (>=1) onto l-1
        const int bC = cfg_.blockC;
        for (const Patch& p : lvls_[l - 1].patches)
            for (int b = 0; b < bC; ++b)
                for (int a = 0; a < bC; ++a) {
                    const int fi = NG + 2 * a, fj = NG + 2 * b;
                    ParentCell pc =
                        parentCell_(l - 1, p.ci0 + a, p.cj0 + b);
                    if (cutCellOn_()) { // volume (kappa) weighted restriction
                        const cutcell::Geometry& geo =
                            *parentGeo_(l - 1, p.ci0 + a, p.cj0 + b);
                        if (double(geo.at(pc.li, pc.lj).vol) <= cutcell::kTinyD) continue;
                        double nr = 0, nmx = 0, nmy = 0, nE = 0, den = 0;
                        double np = 0, ng = 0;
                        for (int dj = 0; dj < 2; ++dj)
                            for (int di = 0; di < 2; ++di) {
                                const double kk =
                                    double(p.geo.at(fi + di, fj + dj).vol);
                                if (kk <= cutcell::kTinyD) continue;
                                const Cons& q = p.grid.at(fi + di, fj + dj);
                                nr += kk * double(q.rho);
                                nmx += kk * double(q.mx);
                                nmy += kk * double(q.my);
                                nE += kk * double(q.E);
                                den += kk;
                                if (cfg_.species) {
                                    const std::size_t f =
                                        p.grid.idx(fi + di, fj + dj);
                                    np += kk * double(p.phi[f]);
                                    ng += kk * double(p.Gmf[f]);
                                }
                            }
                        if (den > 1e-12) {
                            pc.g->at(pc.li, pc.lj) =
                                Cons{Real(nr / den), Real(nmx / den),
                                     Real(nmy / den), Real(nE / den)};
                            if (cfg_.species) {
                                const std::size_t pid =
                                    pc.g->idx(pc.li, pc.lj);
                                (*pc.phi)[pid] = Real(np / den);
                                (*pc.Gm)[pid] = Real(ng / den);
                            }
                        }
                        continue;
                    }
                    // Solid parent stays frozen; otherwise average only the
                    // FLUID fine children (mirrors Amr2).
                    if (solCell_(*pc.g, pc.li, pc.lj)) continue;
                    if (const std::uint8_t* ps = psolid_(p)) {
                        Cons s{0, 0, 0, 0};
                        int n = 0;
                        for (int dj = 0; dj < 2; ++dj)
                            for (int di = 0; di < 2; ++di) {
                                if (ps[p.grid.idx(fi + di, fj + dj)]) continue;
                                s += p.grid.at(fi + di, fj + dj);
                                ++n;
                            }
                        if (n > 0) pc.g->at(pc.li, pc.lj) = (Real(1) / n) * s;
                    } else {
                        pc.g->at(pc.li, pc.lj) =
                            Real(0.25) * (p.grid.at(fi, fj) +
                                          p.grid.at(fi + 1, fj) +
                                          p.grid.at(fi, fj + 1) +
                                          p.grid.at(fi + 1, fj + 1));
                    }
                    if (cfg_.species) {
                        const auto avg = [&](const std::vector<Real>& f) {
                            return Real(0.25) *
                                   (f[p.grid.idx(fi, fj)] +
                                    f[p.grid.idx(fi + 1, fj)] +
                                    f[p.grid.idx(fi, fj + 1)] +
                                    f[p.grid.idx(fi + 1, fj + 1)]);
                        };
                        const std::size_t pid =
                            std::size_t(pc.lj) * pc.g->totx() + pc.li;
                        (*pc.phi)[pid] = avg(p.phi);
                        (*pc.Gm)[pid] = avg(p.Gmf);
                    }
                }
    }

    // Rebuild levels lstart..L-1 from tags on current data. Nesting is
    // enforced two ways: wanted blocks force their parent blocks within
    // the rebuilt range (bottom-up), and want[lstart] is clipped to nest
    // inside the *existing* level lstart-1 coverage (whose own dilation
    // buffer guarantees features have not reached its edge).
    void regridFrom_(int lstart) {
        const int L = cfg_.maxLevels;
        if (lstart >= L) return;
        const int bC = cfg_.blockC;
        if (cutCellOn_() && baseGeo_.cell.empty()) {
            baseGeo_ = buildGeo_(base);
            baseInj_ = buildInj_(base, baseGeo_);
        }

        std::vector<std::vector<std::uint8_t>> want(L - 1);
        for (int l = lstart; l < L; ++l) {
            Level& lv = lvls_[l - 1];
            want[l - 1].assign(std::size_t(lv.nbx) * lv.nby, 0);
        }
        if (lstart == 1) tagBase_(want[0]);
        for (int l = std::max(lstart - 1, 1); l < L - 1; ++l)
            tagLevel_(l, want[l]);

        // Bottom-up nesting force within the rebuilt range.
        for (int l = L - 1; l >= lstart + 1; --l)
            forceParents_(l, want[l - 1], want[l - 2]);

        // Clip want[lstart] against the existing lstart-1 coverage.
        if (lstart >= 2) {
            Level& lv = lvls_[lstart - 1];
            for (int bj = 0; bj < lv.nby; ++bj)
                for (int bi = 0; bi < lv.nbx; ++bi) {
                    std::uint8_t& w =
                        want[lstart - 1][std::size_t(bj) * lv.nbx + bi];
                    if (w && !grownRegionCovered_(lstart, bi, bj)) w = 0;
                }
            // Drop deeper wants whose parent want vanished (top-down).
            for (int l = lstart + 1; l < L; ++l)
                clipToParentWant_(l, want[l - 1], want[l - 2]);
        }

        for (int l = lstart; l < L; ++l) {
            Level& lv = lvls_[l - 1];
            std::vector<Patch> next;
            std::vector<int> nextOf(lv.blockOf.size(), -1);
            for (int bj = 0; bj < lv.nby; ++bj)
                for (int bi = 0; bi < lv.nbx; ++bi) {
                    const std::size_t b = std::size_t(bj) * lv.nbx + bi;
                    if (!want[l - 1][b]) continue;
                    const int old = lv.blockOf[b];
                    if (old >= 0)
                        next.push_back(std::move(lv.patches[old]));
                    else
                        next.push_back(makePatch_(l, bi, bj));
                    nextOf[b] = int(next.size()) - 1;
                }
            lv.patches = std::move(next);
            lv.blockOf = std::move(nextOf);
        }
        assert(checkNesting());
    }

    // For every wanted block of level l, force the level-(l-1) blocks
    // covering its region grown by one level-(l-1) cell.
    void forceParents_(int l, const std::vector<std::uint8_t>& kidWant,
                       std::vector<std::uint8_t>& parWant) const {
        const int bC = cfg_.blockC;
        const Level& kid = lvls_[l - 1];
        const Level& par = lvls_[l - 2];
        const int nxp = base.nx << (l - 1);
        const int nyp = base.ny << (l - 1);
        for (int bj = 0; bj < kid.nby; ++bj)
            for (int bi = 0; bi < kid.nbx; ++bi) {
                if (!kidWant[std::size_t(bj) * kid.nbx + bi]) continue;
                for (int y = bj * bC - 1; y <= (bj + 1) * bC; ++y)
                    for (int x = bi * bC - 1; x <= (bi + 1) * bC; ++x) {
                        int cx = x, cy = y;
                        if (cfg_.periodicX) cx = (cx % nxp + nxp) % nxp;
                        if (cfg_.periodicY) cy = (cy % nyp + nyp) % nyp;
                        if (cx < 0 || cx >= nxp || cy < 0 || cy >= nyp)
                            continue;
                        parWant[std::size_t(cy / nf_) * par.nbx +
                                cx / nf_] = 1;
                    }
            }
    }

    // Is block (bi, bj) of level l, grown by one level-(l-1) cell,
    // covered by the existing level-(l-1) patches?
    bool grownRegionCovered_(int l, int bi, int bj) const {
        const int bC = cfg_.blockC;
        const int nxp = base.nx << (l - 1), nyp = base.ny << (l - 1);
        for (int y = bj * bC - 1; y <= (bj + 1) * bC; ++y)
            for (int x = bi * bC - 1; x <= (bi + 1) * bC; ++x) {
                int cx = x, cy = y;
                if (cfg_.periodicX) cx = (cx % nxp + nxp) % nxp;
                if (cfg_.periodicY) cy = (cy % nyp + nyp) % nyp;
                if (cx < 0 || cx >= nxp || cy < 0 || cy >= nyp) continue;
                if (!covered(l - 1, cx / nf_, cy / nf_)) return false;
            }
        return true;
    }

    // Drop level-l wants whose grown region is not inside the level-(l-1)
    // wants (used after clipping shallower levels).
    void clipToParentWant_(int l, std::vector<std::uint8_t>& kidWant,
                           const std::vector<std::uint8_t>& parWant) const {
        const int bC = cfg_.blockC;
        const Level& kid = lvls_[l - 1];
        const Level& par = lvls_[l - 2];
        const int nxp = base.nx << (l - 1), nyp = base.ny << (l - 1);
        for (int bj = 0; bj < kid.nby; ++bj)
            for (int bi = 0; bi < kid.nbx; ++bi) {
                std::uint8_t& w =
                    kidWant[std::size_t(bj) * kid.nbx + bi];
                if (!w) continue;
                for (int y = bj * bC - 1; w && y <= (bj + 1) * bC; ++y)
                    for (int x = bi * bC - 1; w && x <= (bi + 1) * bC;
                         ++x) {
                        int cx = x, cy = y;
                        if (cfg_.periodicX) cx = (cx % nxp + nxp) % nxp;
                        if (cfg_.periodicY) cy = (cy % nyp + nyp) % nyp;
                        if (cx < 0 || cx >= nxp || cy < 0 || cy >= nyp)
                            continue;
                        if (!parWant[std::size_t(cy / nf_) * par.nbx +
                                     cx / nf_])
                            w = 0;
                    }
            }
    }

    AmrConfig cfg_;
    int nf_;
    std::vector<Level> lvls_;
    Scratch2D scratchB_, scratch_;
    ScratchY scratchYB_, scratchY_; // two-gas variants
    ScratchW scratchW_;             // WENO mode (single-gas)
    ScratchWY scratchWY_;           // WENO mode (two-gas)
    std::vector<Cons> rkB0_, wFxB_, wFyB_; // base RK start + flux sums
    std::vector<Real> rkPhiB0_, rkGmB0_;   // base RK start (two-gas)
    std::vector<Real> wFpxB_, wFpyB_;      // base species flux sums
    std::vector<Cons> baseOld_, baseNew_;
    cutcell::Geometry baseGeo_;              // base cut-cell moments
    std::vector<cutcell::InjCell> baseInj_;  // base injecting cells
    std::vector<Cons> baseFx_, baseFy_;      // base extensive cut fluxes
    MovingScratch baseMv_;                   // moving cut cells: base scratch
    std::vector<Cons> baseDc_, baseD_;
    std::vector<Cons> baseDcS_, baseDS_;     // two gases: {phi, Gamma, 0, 0}
    std::vector<Real> baseFpx_, baseFpy_;    // base extensive species fluxes
    moving::GammaFaces baseFg_;              // base Gamma face registers
    std::vector<PrimGrad> baseGrad_;
    double tGeo_ = 0;    // time of the stored geometry outside a level step
    double horizon_ = 0; // time to the next regrid (tagging look-ahead)
    std::vector<std::uint8_t> coarseSolidMask_; // base mask (empty = none)
    std::vector<Real> basePhi_, baseGm_, baseOldPhi_, baseOldGm_;
    std::vector<Real> baseNewPhi_, baseNewGm_;
    GasPair gas_;
    std::vector<int> stepCounts_ = std::vector<int>(16, 0);
};

} // namespace mm
