#pragma once

// Hybrid CPU/GPU ARBITRARY-DEPTH AMR with embedded-boundary CUT CELLS — the
// GPU analogue of AmrML's cut-cell path (which AmrGpuCut is to Amr2). The base
// level and every refinement level live in shared Metal buffers: a
// CutCell2DGpu for the base, one pooled CutCell2DGpu per level. The GPU forms
// the divergence (aperture-weighted fluxes + gather-form flux redistribution);
// the CPU orchestrates the recursive Berger-Colella subcycling, cross-patch
// D^c ghost exchange, cut-aware reflux, kappa-restriction, EB-band tagging and
// slot management in place (unified memory, zero copies).
//
// As in AmrGpuCut, the gather-form FRD makes the CPU D-scatter unnecessary:
// exchanging each patch's D^c ghosts from its same-level siblings reproduces
// the cross-patch coupling exactly (a patch's interior D equals the monolithic
// single-grid divergence over the tiled region), so this matches AmrML's
// scatter path. Inviscid, single-gas (the cut path); no WENO / species / solid
// mask (cut cells replace the staircase).

#include "amr/TreeState.hpp"
#include "amr/Amr2.hpp" // AmrConfig, cut helpers, limitedSlope, floorState
#include "backend/metal/CutCell2DGpu.hpp"
#include "core/Boundary.hpp"
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "solver/CutCellMoving.hpp"
#include "solver/CutCellSpecies.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace mm {

class AmrGpuMLCut {
public:
    // Moving path: what the packed geometry of a unit holds. Outside the
    // cell window [i0,i1] x [j0,j1] it is the pack of a geometry at rest
    // (g1 = g0, no wall velocity), which stays valid as long as no body
    // comes there; `valid` falls when the hierarchy changes.
    struct MvWin {
        bool valid = false;
        int i0 = 0, i1 = -1, j0 = 0, j1 = -1; // empty: at rest everywhere
        bool empty() const { return i0 > i1 || j0 > j1; }
    };
    // A state ghost whose value the CPU prepares before the step (it does not
    // depend on the stage-1 result): prolonged from the parent level, or set
    // by a physical condition that ignores the grid content (inflow,
    // analytic). `patch` indexes the level's patches (base grid: unused).
    struct MvStageCell { int patch, i, j; bool phys; };
    struct Patch {
        int bi, bj;    // block coords (in level l-1 cells / blockC)
        int ci0, cj0;  // block origin in level-(l-1) cells
        int slot;      // index into the level's pool
        cutcell::Geometry geo;   // cut-cell moments (CPU mirror)
        std::vector<cutcell::InjCell> inj; // injecting cells
        std::vector<Cons> old;   // own state at parent-substep start (subcycle)
        std::vector<Cons> nw;    // own state at the end of its step, pre-reflux
        MvWin mvWin;             // moving path: state of the slot's pack
        std::vector<Cons> oldS, nwS; // two gases: as old / nw, the scalars
    };

    struct Level { // level l >= 1, stored at lvls_[l-1]
        int nbx = 0, nby = 0;
        std::vector<int> blockOf;
        std::vector<Patch> patches;
        std::vector<int> freeSlots; // of the `cap` slots the pool holds
        int cap = 0;
        std::unique_ptr<CutCell2DGpu> pool;
        bool mvMaps = false; // GPU ghost-exchange maps up to date
        bool mvGhostGpu = false; // state ghosts filled on the GPU
        std::vector<MvStageCell> mvStageCells; // cf. stageGhosts_
        std::vector<MvStageCell> mvStageCellsS; // the same for the scalars
    };

    std::function<void(GridRef&, double)> fillPhysicalGhosts;
    std::function<void(GridRef&, double, unsigned)> fillPatchPhysical;
    // Two gases: ghosts of the physical sides that depend on the state AND
    // on the gas (cf. CaseDef::fillGhostSidesSpecies), state and scalars
    // together. Called after the two fills above, with the scalars of the
    // cells of the grid: phi and Gamma, one value every `stride` Reals.
    std::function<void(GridRef&, Real* phi, Real* Gm, int stride, double,
                       unsigned)>
        fillSpeciesPhysical;
    std::function<CellMoments(double, double, double, double)> momentFn;
    // Injection through pieces of the embedded boundary, as in AmrML:
    // `injectState` is blown through `injectEdges` (cf. injectDcO2). Body at
    // rest (momentFn): the few cells concerned are corrected by the CPU
    // where the divergence is synchronised anyway (shared buffers), same
    // code as the CPU class. Moving path (bodiesAt): the correction is a GPU
    // kernel (mv_inject), so a stage needs no synchronisation for it;
    // `injectOnCpu` keeps the CPU correction there (reference of the kernel).
    std::vector<cutcell::InjEdge> injectEdges;
    Prim injectState{};
    bool injectOnCpu = false;
    // Promise of the caller about the two callbacks above: each ghost cell
    // they write is either the copy of a cell of the same grid, up to the
    // sign of each component, WHATEVER THE STATE (transmissive, reflective,
    // no-slip, periodic), or a value that does not depend on the grid
    // content (inflow, analytic). The moving path then fills the ghosts
    // between its two stages on the GPU, from maps derived by probing the
    // callbacks. Leave false for anything else (back pressure, reservoir,
    // hydrostatic wall: they branch on the state, a probe cannot tell).
    bool ghostsCopyOrData = false;

    // Moving cut cells (rigid motion: translation and rotation): the body
    // polygons at time t, same order and vertex for vertex. Replaces momentFn; GPU mirror
    // of AmrML::bodiesAt (1st order, or 2nd order with cfg.cutCellO2; Euler).
    std::function<std::vector<cutcell::Polygon>(double)> bodiesAt;
    // Thermal option of the wall of each of these bodies, in the same order
    // ([solid] wall.N; empty: adiabatic walls). Moving path only: at rest
    // the option rides the moments (momentFn).
    std::vector<WallHeat> bodyWalls;

    // Two gases (cfg.species; moving path only, Euler): GPU mirror of the
    // two-gas moving path of AmrML (solver/CutCellSpecies.hpp). The scalars
    // of a cell are packed in a Cons, {phi = rho Y, Gamma, 0, 0}, in a
    // buffer of their own next to the state. `injectY`: mass fraction of
    // gas 2 in what the injecting pieces blow.
    Real injectY = 0;
    bool species() const { return cfg_.species; }
    const GasPair& gas() const { return gas_; }
    Real injectGm() const { return gas_.Gamma(injectY); }
    const Cons* baseScalars() const { return coarse_.mvS(-1); }
    const Cons* patchScalars(int l, const Patch& p) const {
        return lvls_[l - 1].pool->mvS(p.slot);
    }
    // Gamma of every cell of a grid, for bodyLoads: Gm[gmStride() * cell]
    const Real* gmBase() const { return &baseScalars()->mx; }
    const Real* gmPatch(int l, const Patch& p) const {
        return &patchScalars(l, p)->mx;
    }
    static int gmStride() { return 4; }

    AmrGpuMLCut(MetalContext& ctx, int nx, int ny, Real x0, Real y0, Real lx,
                Real ly, AmrConfig cfg)
        : ctx_(ctx), cfg_(cfg), x0_(x0), y0_(y0), nx_(nx), ny_(ny),
          dxc_(lx / nx), dyc_(ly / ny),
          coarse_(ctx, nx, ny, lx / nx, ly / ny), nf_(2 * cfg.blockC) {
        coarse_.setTightSides(cfg.tightSides);
        assert(nx % cfg.blockC == 0 && ny % cfg.blockC == 0);
        assert(cfg.maxLevels >= 1);
        ptx_ = nf_ + 2 * NG;
        ctxs_ = nx_ + 2 * NG;
        gas_ = GasPair{cfg_.gamma1, cfg_.gamma2};
        if (cfg_.gasTransport && !cfg_.species)
            throw std::runtime_error(
                "gases with their own mu, Pr or R: two gases only");
        const moving::ScalarBounds sb(gas_);
        if (cfg_.species) {
            coarse_.enableSpecies();
            coarse_.setGas(sb.Glo, sb.Ghi, cfg_.cutCellO2);
            std::fill(coarse_.mvS(-1), coarse_.mvS(-1) + coarseN_(),
                      Cons{0, gas_.Gamma(0), 0, 0});
        }
        lvls_.resize(cfg.maxLevels - 1);
        for (int l = 1; l < cfg.maxLevels; ++l) {
            Level& L = lvls_[l - 1];
            L.nbx = (nx << (l - 1)) / cfg.blockC;
            L.nby = (ny << (l - 1)) / cfg.blockC;
            L.blockOf.assign(std::size_t(L.nbx) * L.nby, -1);
            // the pool of a level holds the patches the level has had, not
            // those the domain could hold (growSlots_): at depth these are
            // 50 times more, and every slot is memory the machine commits
            const int cap = std::min(L.nbx * L.nby, std::max(1, cfg.poolChunk));
            L.cap = cap;
            L.pool = std::make_unique<CutCell2DGpu>(ctx, nf_, nf_, dxAt_(l),
                                                    dyAt_(l));
            L.pool->enablePool(cap);
            if (cfg_.species) {
                L.pool->enableSpeciesPool();
                L.pool->setGas(sb.Glo, sb.Ghi, cfg_.cutCellO2);
            }
            for (int s = cap - 1; s >= 0; --s) L.freeSlots.push_back(s);
        }
    }

    AmrGpuMLCut(const AmrGpuMLCut&) = delete;
    AmrGpuMLCut& operator=(const AmrGpuMLCut&) = delete;

    int numLevels() const { return cfg_.maxLevels; }
    int fineCells() const { return nf_; }
    std::size_t cellCount() const {
        std::size_t n = std::size_t(nx_) * ny_;
        for (const Level& L : lvls_)
            n += L.patches.size() * std::size_t(nf_) * nf_;
        return n;
    }
    const Level& level(int l) const { return lvls_[l - 1]; }
    std::size_t patchCount(int l) const {
        return l >= 1 ? lvls_[l - 1].patches.size() : 1;
    }

    bool covered(int l, int bi, int bj) const {
        const Level& L = lvls_[l - 1];
        return L.blockOf[std::size_t(bj) * L.nbx + bi] >= 0;
    }

    GridRef coarseRef() const {
        return const_cast<CutCell2DGpu&>(coarse_).ref(x0_, y0_);
    }
    GridRef patchRef(int l, const Patch& p) const {
        return GridRef{nf_,
                       nf_,
                       x0_ + p.ci0 * dxAt_(l - 1),
                       y0_ + p.cj0 * dyAt_(l - 1),
                       dxAt_(l),
                       dyAt_(l),
                       lvls_[l - 1].pool->poolData(p.slot)};
    }

    // The lattice the cut-cell geometry is built on. The grids hold their
    // origin and cell size in fp32: a wall the case puts on a grid line is
    // then 1e-8 off it, and the geometry sees a row of slivers along it
    // (volume fraction ~1e-5). The runner gives the lattice of the case in
    // double (CaseDef::lattice); left at dx = 0, it is the one of the grid.
    cutcell::Lattice lattice{0, 0, 0, 0};
    cutcell::Lattice geoLattice() const {
        if (lattice.dx > 0) return lattice;
        return cutcell::Lattice{double(x0_), double(y0_), double(dxc_), double(dyc_)};
    }
    template <class IC>
    void init(IC ic) {
        init(ic, [](Real, Real) { return Real(0); });
    }
    // Two-gas init: icY gives the mass fraction Y of gas 2.
    template <class IC, class ICY>
    void init(IC ic, ICY icY) {
        const bool sp = cfg_.species;
        GridRef b = coarseRef();
        const auto set = [&](GridRef& g, Cons* S) {
            for (int j = NG; j < NG + g.ny; ++j)
                for (int i = NG; i < NG + g.nx; ++i) {
                    g.at(i, j) = ic(g.xc(i), g.yc(j));
                    if (sp) {
                        const Real Y = icY(g.xc(i), g.yc(j));
                        S[g.idx(i, j)] =
                            Cons{g.at(i, j).rho * Y, gas_.Gamma(Y), 0, 0};
                    }
                }
        };
        set(b, sp ? coarse_.mvS(-1) : nullptr);
        buildBaseGeo_();
        fillPhysicalGhosts(b, 0);
        if (sp) baseScalarGhosts_(coarse_.mvS(-1));
        if (sp) baseSpeciesGhosts_(b, 0);
        for (int pass = 1; pass < cfg_.maxLevels; ++pass) {
            regrid();
            for (Level& L : lvls_)
                for (Patch& p : L.patches) {
                    GridRef g = patchRefFor_(L, p);
                    set(g, sp ? L.pool->mvS(p.slot) : nullptr);
                }
            for (int l = cfg_.maxLevels - 1; l >= 1; --l) restrictLevel_(l);
            // the ghosts of the patches, before the next pass tags from
            // them: left at zero, every edge of every patch showed a jump
            // and was refined (5-level rocket: 16458 patches at init for a
            // hierarchy of 1602)
            fillPhysicalGhosts(b, 0);
            if (sp) baseScalarGhosts_(coarse_.mvS(-1));
            if (sp) baseSpeciesGhosts_(b, 0);
            for (int l = 1; l < cfg_.maxLevels; ++l)
                fillLevelGhosts_(l, 0, Real(-1));
        }
    }

    Real maxStableDtAll(Real cfl) const {
        // convective limit + explicit diffusion limit (as maxStableDt)
        const Real mu = cfg_.mu;
        // (maxima over the cells: exact whatever the order, so the rows of
        // a large grid and the patches of a level go in parallel)
        // (`geo`: the cells a body covers hold no fluid and do not bound
        // the step, as AmrML)
        const auto waveDt = [&](const GridRef& g, const Cons* S,
                                const cutcell::Geometry& geo) {
            const bool cut = !geo.cell.empty();
            struct Mx { Real sx = 0, sy = 0, nuMax = 0, nuTr = 0; };
            const bool par = std::size_t(g.nx) * g.ny >= 4096;
            std::vector<Mx> rows(par ? std::size_t(g.ny) : 1);
            const auto row = [&](std::size_t r) {
                const int j = NG + int(r);
                Real& sx = rows[par ? r : 0].sx;
                Real& sy = rows[par ? r : 0].sy;
                Real& nuMax = rows[par ? r : 0].nuMax;
                Real& nuTr = rows[par ? r : 0].nuTr;
                for (int i = NG; i < NG + g.nx; ++i) {
                    if (cut && cutcell::isCovered(geo.at(i, j))) continue;
                    // (two gases: the Gamma of the cell, as maxStableDtY)
                    const Real G = S ? S[g.idx(i, j)].mx : Real(0);
                    const Prim w =
                        S ? toPrimG(g.at(i, j), G) : toPrim(g.at(i, j));
                    const Real c = S ? soundSpeedG(w, 1 + 1 / G)
                                     : soundSpeed(w);
                    sx = std::max(sx, std::fabs(w.u) + c);
                    sy = std::max(sy, std::fabs(w.v) + c);
                    if (mu > 0) nuMax = std::max(nuMax, mu / w.rho);
                    if (mu > 0 && S && cfg_.gasTransport)
                        nuTr = std::max(
                            nuTr, cfg_.transport.diffusivity(
                                      GasTransport::Yof(S[g.idx(i, j)].rho,
                                                        w.rho), G) / w.rho);
                }
            };
            if (par)
                parallelFor(std::size_t(g.ny), [&](std::size_t r) { row(r); });
            else
                for (std::size_t r = 0; r < std::size_t(g.ny); ++r) row(r);
            Real sx = 0, sy = 0, nuMax = 0, nuTr = 0;
            for (const Mx& m : rows) {
                sx = std::max(sx, m.sx);
                sy = std::max(sy, m.sy);
                nuMax = std::max(nuMax, m.nuMax);
                nuTr = std::max(nuTr, m.nuTr);
            }
            Real dt = cfl * std::min(g.dx / sx, g.dy / sy);
            if (mu > 0) {
                // (gases with their own properties: the diffusivity of
                // each cell, as AmrML)
                const Real nuEff =
                    nuTr > 0
                        ? nuTr
                        : nuMax *
                              std::max(Real(4.0 / 3.0),
                                       (S ? std::max(cfg_.gamma1, cfg_.gamma2)
                                          : GAMMA) / PRANDTL);
                dt = std::min(dt, cfl * Real(0.5) /
                                      (nuEff * (1 / (g.dx * g.dx) +
                                                1 / (g.dy * g.dy))));
            }
            return dt;
        };
        const bool sp = cfg_.species;
        Real dt = waveDt(coarseRef(), sp ? baseScalars() : nullptr, baseGeo_);
        for (std::size_t k = 0; k < lvls_.size(); ++k) {
            const auto& ps = lvls_[k].patches;
            std::vector<Real> dts(ps.size());
            parallelFor(ps.size(), [&](std::size_t n) {
                dts[n] = waveDt(patchRef(int(k) + 1, ps[n]),
                                sp ? patchScalars(int(k) + 1, ps[n])
                                   : nullptr,
                                ps[n].geo);
            });
            for (Real dtl : dts) {
                if (cfg_.subcycle) dtl *= Real(1 << (k + 1));
                dt = std::min(dt, dtl);
            }
        }
        return dt;
    }

    const cutcell::Geometry& baseGeo() const { return baseGeo_; }

    void step(Real dt, double t) {
        if (cfg_.species && !movingOn_())
            throw std::runtime_error(
                "two gases with cut cells: give the bodies through bodiesAt "
                "(the static cut path is single gas)");
        if (movingOn_() && baseGeo_.cell.empty()) tGeo_ = t;
        if (baseGeo_.cell.empty()) buildBaseGeo_();
        GridRef b = coarseRef();
        fillPhysicalGhosts(b, t);
        if (cfg_.species) baseScalarGhosts_(coarse_.mvS(-1));
        if (cfg_.species) baseSpeciesGhosts_(b, t);
        advanceTree_(0, dt, t, 0, 1);
    }

    // Mass of gas 2 in the fluid (leaf cells, kappa-weighted).
    double totalSpeciesMass() const {
        if (!cfg_.species) return 0;
        double m = 0;
        const GridRef b = coarseRef();
        const double Vb = double(b.dx) * b.dy;
        const Cons* S = baseScalars();
        for (int j = 0; j < ny_; ++j)
            for (int i = 0; i < nx_; ++i) {
                if (cfg_.maxLevels >= 2 &&
                    covered(1, i / cfg_.blockC, j / cfg_.blockC))
                    continue;
                m += double(S[cidx_(NG + i, NG + j)].rho) * Vb *
                     double(baseGeo_.at(NG + i, NG + j).vol);
            }
        for (int l = 1; l < cfg_.maxLevels; ++l) {
            const double Vl = Vb / double(1 << (2 * l));
            for (const Patch& p : lvls_[l - 1].patches) {
                const Cons* Sp = patchScalars(l, p);
                for (int j = 0; j < nf_; ++j)
                    for (int i = 0; i < nf_; ++i) {
                        const int gi = 2 * p.ci0 + i, gj = 2 * p.cj0 + j;
                        if (l < cfg_.maxLevels - 1 &&
                            covered(l + 1, gi / cfg_.blockC, gj / cfg_.blockC))
                            continue;
                        m += double(Sp[pidx_(NG + i, NG + j)].rho) * Vl *
                             double(p.geo.at(NG + i, NG + j).vol);
                    }
            }
        }
        return m;
    }

    double totalMass() const {
        double m = 0;
        const GridRef b = coarseRef();
        const double Vb = double(b.dx) * b.dy;
        for (int j = 0; j < ny_; ++j)
            for (int i = 0; i < nx_; ++i) {
                if (cfg_.maxLevels >= 2 &&
                    covered(1, i / cfg_.blockC, j / cfg_.blockC))
                    continue;
                m += double(baseGeo_.at(NG + i, NG + j).vol) * Vb *
                     double(b.at(NG + i, NG + j).rho);
            }
        for (int l = 1; l < cfg_.maxLevels; ++l) {
            const double Vl = Vb / double(1 << (2 * l));
            for (const Patch& p : lvls_[l - 1].patches) {
                const GridRef g = patchRef(l, p);
                for (int j = 0; j < nf_; ++j)
                    for (int i = 0; i < nf_; ++i) {
                        const int gi = 2 * p.ci0 + i, gj = 2 * p.cj0 + j;
                        if (l < cfg_.maxLevels - 1 &&
                            covered(l + 1, gi / cfg_.blockC, gj / cfg_.blockC))
                            continue;
                        m += double(p.geo.at(NG + i, NG + j).vol) * Vl *
                             double(g.at(NG + i, NG + j).rho);
                    }
            }
        }
        return m;
    }

    void regrid() { regridFrom_(1); }

    // ---- checkpoint (amr/TreeState.hpp), between two base steps ---------
    TreeState snapshot() const {
        TreeState s;
        const GridRef b = coarseRef();
        s.base.assign(b.q, b.q + std::size_t(b.totx()) * b.toty());
        s.stepCounts = stepCounts_;
        if (cfg_.species) s.baseS = pairS_(baseScalars(), coarseN_());
        if (movingOn_()) {
            s.baseGeo = baseGeo_.cell;
            s.tGeo = tGeo_;
            s.horizon = horizon_;
        }
        s.levels.resize(lvls_.size());
        for (std::size_t k = 0; k < lvls_.size(); ++k)
            for (const Patch& p : lvls_[k].patches) {
                const GridRef g = patchRef(int(k) + 1, p);
                s.levels[k].push_back(
                    {p.bi, p.bj,
                     std::vector<Cons>(g.q,
                                       g.q + std::size_t(g.totx()) * g.toty()),
                     cfg_.species ? pairS_(patchScalars(int(k) + 1, p), poolN_())
                                  : std::vector<Real>{},
                     movingOn_() ? p.geo.cell : std::vector<CellMoments>{}});
            }
        return s;
    }
    // On an object just constructed and wired (no init): the hierarchy and
    // the state of `s`.
    void restore(const TreeState& s) {
        GridRef b = coarseRef();
        if (s.base.size() != std::size_t(b.totx()) * b.toty() ||
            s.levels.size() != lvls_.size() ||
            s.stepCounts.size() != stepCounts_.size())
            throw std::runtime_error(
                "checkpoint: grid or levels differ from the current case");
        std::copy(s.base.begin(), s.base.end(), b.q);
        if (cfg_.species) splitS_(s.baseS, coarse_.mvS(-1), coarseN_());
        stepCounts_ = s.stepCounts;
        tGeo_ = s.tGeo;
        horizon_ = s.horizon;
        buildBaseGeo_();
        if (movingOn_()) {
            setGeo_(baseGeo_, s.baseGeo);
            baseMv_.rest = false;
            coarse_.setGeometry(baseGeo_, x0_, y0_);
        }
        baseMvWin_ = MvWin{};
        baseMvMaps_ = false;
        for (Level& L : lvls_) {
            L.patches.clear();
            L.blockOf.assign(L.blockOf.size(), -1);
            L.freeSlots.clear();
            for (int sl = L.cap - 1; sl >= 0; --sl)
                L.freeSlots.push_back(sl);
            L.mvMaps = false;
        }
        for (std::size_t k = 0; k < lvls_.size(); ++k) {
            Level& L = lvls_[k];
            const int l = int(k) + 1;
            for (const TreeState::Patch& sp : s.levels[k]) {
                if (sp.bi < 0 || sp.bi >= L.nbx || sp.bj < 0 ||
                    sp.bj >= L.nby)
                    throw std::runtime_error("checkpoint: patch out of range");
                if (sp.q.size() != std::size_t(ptx_) * ptx_)
                    throw std::runtime_error(
                        "checkpoint: amr.block differs from the current case");
                Patch p = makePatch_(l, sp.bi, sp.bj);
                const GridRef g = patchRef(l, p);
                std::copy(sp.q.begin(), sp.q.end(), g.q);
                if (cfg_.species)
                    splitS_(sp.s, L.pool->mvS(p.slot), poolN_());
                if (movingOn_()) {
                    setGeo_(p.geo, sp.geo);
                    L.pool->setPoolGeometry(p.slot, p.geo,
                                            x0_ + p.ci0 * dxAt_(l - 1),
                                            y0_ + p.cj0 * dyAt_(l - 1));
                }
                L.blockOf[std::size_t(sp.bj) * L.nbx + sp.bi] =
                    int(L.patches.size());
                L.patches.push_back(std::move(p));
            }
        }
        if (!checkNesting())
            throw std::runtime_error("checkpoint: levels are not nested");
    }

private:
    // (phi, Gamma) of every cell, interleaved (TreeState, as AmrML)
    static std::vector<Real> pairS_(const Cons* S, std::size_t n) {
        std::vector<Real> s(2 * n);
        for (std::size_t k = 0; k < n; ++k) {
            s[2 * k] = S[k].rho;
            s[2 * k + 1] = S[k].mx;
        }
        return s;
    }
    static void splitS_(const std::vector<Real>& s, Cons* S, std::size_t n) {
        if (s.size() != 2 * n)
            throw std::runtime_error(
                "checkpoint: no two-gas fields (saved without [species]?)");
        for (std::size_t k = 0; k < n; ++k)
            S[k] = Cons{s[2 * k], s[2 * k + 1], 0, 0};
    }
    // Transmissive physical ghosts of a field on the given sides of a grid
    // of nx x ny cells (AmrML::scalarPhysicalSides_). T: the packed scalars,
    // or cell indices (to derive the copies the GPU has to make).
    template <class T>
    static void scalarSides_(T* f, int nx, int ny, unsigned sides) {
        const int tx = nx + 2 * NG, ty = ny + 2 * NG;
        const auto at = [&](int i, int j) -> T& {
            return f[std::size_t(j) * tx + i];
        };
        for (int j = 0; j < ty; ++j)
            for (int k = 0; k < NG; ++k) {
                if (sides & SideLeft) at(k, j) = at(NG, j);
                if (sides & SideRight) at(NG + nx + k, j) = at(NG + nx - 1, j);
            }
        for (int i = 0; i < tx; ++i)
            for (int k = 0; k < NG; ++k) {
                if (sides & SideBottom) at(i, k) = at(i, NG);
                if (sides & SideTop) at(i, NG + ny + k) = at(i, NG + ny - 1);
            }
    }
    // Base-grid ghosts of the scalars: periodic image, transmissive on the
    // physical sides (AmrML::baseScalarGhosts_).
    template <class T>
    void baseScalarGhosts_(T* f) const {
        const int tx = ctxs_, ty = ny_ + 2 * NG;
        const auto at = [&](int i, int j) -> T& {
            return f[std::size_t(j) * tx + i];
        };
        if (cfg_.periodicX)
            for (int j = 0; j < ty; ++j)
                for (int k = 0; k < NG; ++k) {
                    at(k, j) = at(nx_ + k, j);
                    at(NG + nx_ + k, j) = at(NG + k, j);
                }
        if (cfg_.periodicY)
            for (int i = 0; i < tx; ++i)
                for (int k = 0; k < NG; ++k) {
                    at(i, k) = at(i, ny_ + k);
                    at(i, NG + ny_ + k) = at(i, NG + k);
                }
        const unsigned sides =
            (cfg_.periodicX ? 0u : (SideLeft | SideRight)) |
            (cfg_.periodicY ? 0u : (SideBottom | SideTop));
        if (sides) scalarSides_(f, nx_, ny_, sides);
    }
    // Base-grid ghosts of the sides that depend on the state and the gas
    // (fillSpeciesPhysical), after the two fills above.
    void baseSpeciesGhosts_(GridRef& b, double t) {
        const unsigned sides =
            (cfg_.periodicX ? 0u : (SideLeft | SideRight)) |
            (cfg_.periodicY ? 0u : (SideBottom | SideTop));
        if (!sides || !fillSpeciesPhysical) return;
        Cons* S = coarse_.mvS(-1);
        fillSpeciesPhysical(b, &S[0].rho, &S[0].mx, 4, t, sides);
    }
    static void setGeo_(cutcell::Geometry& geo,
                        const std::vector<CellMoments>& cell) {
        if (cell.size() != geo.cell.size())
            throw std::runtime_error(
                "checkpoint: no moving-body geometry (saved without moving "
                "bodies?)");
        geo.cell = cell;
    }
    Real dxAt_(int l) const { return dxc_ / Real(1 << l); }
    Real dyAt_(int l) const { return dyc_ / Real(1 << l); }
    int nxAt_(int l) const { return nx_ << l; }
    int nyAt_(int l) const { return ny_ << l; }
    std::size_t pidx_(int i, int j) const { return std::size_t(j) * ptx_ + i; }
    std::size_t cidx_(int i, int j) const { return std::size_t(j) * ctxs_ + i; }

    // patchRef given the level object (used when the level index is implicit).
    GridRef patchRefFor_(Level& L, const Patch& p) const {
        // find l such that &lvls_[l-1] == &L
        for (std::size_t k = 0; k < lvls_.size(); ++k)
            if (&lvls_[k] == &L) return patchRef(int(k) + 1, p);
        return GridRef{};
    }

    const Patch* ownerAt_(int l, int cg, int cgj) const { // l>=1, own-level cell
        const Level& L = lvls_[l - 1];
        const int pi = L.blockOf[std::size_t(cgj / nf_) * L.nbx + cg / nf_];
        return pi >= 0 ? &L.patches[pi] : nullptr;
    }
    Patch* ownerAt_(int l, int cg, int cgj) {
        return const_cast<Patch*>(
            const_cast<const AmrGpuMLCut*>(this)->ownerAt_(l, cg, cgj));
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

    // ---- geometry --------------------------------------------------------
    cutcell::Geometry buildGeo_(int nx, int ny, Real ox, Real oy, Real lx,
                                Real ly) const {
        Grid tmp(nx, ny, ox, oy, lx, ly); // geometry-only
        if (movingOn_()) // geometry "now"
            return cutcell::buildPolygons(tmp, bodiesAt(tGeo_), lattice_(),
                                          &bodyWalls);
        return cutcell::build(tmp, [&](double a, double b, double c0,
                                       double d) {
            return momentFn(a, b, c0, d);
        }, geoLattice());
    }
    std::vector<cutcell::InjCell> buildInj_(int nx, int ny, Real ox, Real oy,
                                            Real lx, Real ly,
                                            const cutcell::Geometry& geo) const {
        if (injectEdges.empty()) return {};
        if (movingOn_()) return {}; // rebuilt at each step (advanceMoving)
        if (!cutO2On_())
            throw std::runtime_error(
                "injection through a body face needs 2nd-order cut cells");
        Grid tmp(nx, ny, ox, oy, lx, ly); // geometry-only
        return cutcell::buildInjection(
            tmp, injectEdges, geo,
            geoLattice());
    }
    // an injecting cell is reconstructed at 1st order (cf. AmrML)
    static void noInjSlope_(const GridRef& g,
                            const std::vector<cutcell::InjCell>& cells,
                            Cons* gx, Cons* gy) {
        for (const cutcell::InjCell& c : cells)
            gx[g.idx(c.i, c.j)] = gy[g.idx(c.i, c.j)] = Cons{0, 0, 0, 0};
    }
    // D^c of grid `g` (shared buffer `Dc`) += the injection of its cells
    void inject_(const GridRef& g, const cutcell::Geometry& geo,
                 const Cons* gx, const Cons* gy,
                 const std::vector<cutcell::InjCell>& cells, Cons* Dc) const {
        if (cells.empty()) return;
        injectDcO2(geo, g.dx, g.dy,
                   [&](int i, int j) { return g.at(i, j); },
                   [&](int i, int j) {
                       const std::size_t id = g.idx(i, j);
                       return PrimGrad{
                           Prim{gx[id].rho, gx[id].mx, gx[id].my, gx[id].E},
                           Prim{gy[id].rho, gy[id].mx, gy[id].my, gy[id].E}};
                   },
                   [&](int i) { return g.xc(i); },
                   [&](int j) { return g.yc(j); }, cells, injectState, Dc);
    }
    void buildBaseGeo_() {
        baseGeo_ = buildGeo_(nx_, ny_, x0_, y0_, nx_ * dxc_, ny_ * dyc_);
        baseMv_.rest = false;
        baseInj_ = buildInj_(nx_, ny_, x0_, y0_, nx_ * dxc_, ny_ * dyc_,
                             baseGeo_);
        coarse_.setGeometry(baseGeo_, x0_, y0_);
        if (movingOn_()) { // own pipelines + (zeroed) gradient buffers
            if (!mvReady_) {
                coarse_.enableMoving();
                for (Level& L : lvls_) L.pool->enableMovingPool();
                if (cfg_.mu > 0 && cfg_.cutCellO2) { // as moving::rate
                    const Real kT = heatConductivity(cfg_.mu);
                    coarse_.setViscosity(cfg_.mu, kT);
                    for (Level& L : lvls_) L.pool->setViscosity(cfg_.mu, kT);
                    if (cfg_.gasTransport) {
                        coarse_.setTransport(cfg_.transport);
                        for (Level& L : lvls_)
                            L.pool->setTransport(cfg_.transport);
                    }
                }
                if (cfg_.weno && cfg_.cutCellO2) { // as moving::rate
                    coarse_.setWeno();
                    for (Level& L : lvls_) L.pool->setWeno();
                }
                mvReady_ = true;
            }
            return;
        }
        if (cfg_.cutCellO2 && !o2Ready_) {
            coarse_.enableO2();
            for (Level& L : lvls_) L.pool->enableO2Pool();
            if (cfg_.mu > 0) {
                const Real kT = heatConductivity(cfg_.mu);
                coarse_.setViscosity(cfg_.mu, kT);
                for (Level& L : lvls_) L.pool->setViscosity(cfg_.mu, kT);
            }
            o2Ready_ = true;
        }
    }
    const cutcell::Geometry* parentGeo_(int lp, int cg, int cgj) const {
        if (lp == 0) return &baseGeo_;
        return &ownerAt_(lp, cg, cgj)->geo;
    }

    // ---- moving cut cells ------------------------------------------------
public:
    // Cost counters of the moving path since the start: level stages run,
    // GPU synchronisations they took (1 per stage, plus one where cells are
    // uncovered / covered), units (base grid, patches) advanced and how many
    // of them needed no geometry at all (no body within reach).
    // gpuFills / cpuFills: ghost fills between the two stages of a 2nd-order
    // level step, done on the GPU / left to the CPU (a physical condition
    // the GPU cannot reproduce, or mvCpuGhosts).
    struct MovingStats {
        std::size_t stages = 0, syncs = 0, units = 0, skipped = 0;
        std::size_t gpuFills = 0, cpuFills = 0;
    };
    // Force the CPU fill of the state ghosts between the stages (reference
    // for the gate: the GPU fill must give the same bits).
    bool mvCpuGhosts = false;
    MovingStats movingStats() const {
        MovingStats s = mvStats_;
        s.syncs = coarse_.mvSyncs();
        for (const Level& L : lvls_)
            if (L.pool) s.syncs += L.pool->mvSyncs();
        return s;
    }

private:
    bool movingOn_() const { return bool(bodiesAt); }
    cutcell::Lattice lattice_() const {
        return geoLattice();
    }

    // One step of level l over [t, t+dt] with the bodies in prescribed motion:
    // GPU mirror of AmrML::advanceMovingLevel_. CPU: geometry of the step,
    // ghosts, extension of the uncovered cells, sibling exchanges, hand-over
    // of the covered cells. GPU: gradients, fluxes, rate, D^c, gathered
    // redistribution, update. The flux registers end up with the extensive
    // fluxes (stage average at 2nd order); on exit geo = geometry at t+dt.
    void advanceMovingLevel_(int l, Real dt, double t, Real thBase,
                             Real thSpan) {
        const bool o2 = cfg_.cutCellO2;
        const bool sp = cfg_.species; // two gases: cf. CutCellSpecies.hpp
        struct Unit {
            GridRef g;
            int slot; // -1: base
            cutcell::Geometry* geo;
            unsigned sides;
            Patch* p;
            cutcell::MovingGeometry M;
            std::vector<std::uint8_t> own;
            bool skip = false; // nothing moves here, pack still valid
            bool handed = false; // a covered cell handed its content over
            std::vector<cutcell::InjCell> inj; // injecting cells of the step
        };
        std::vector<Unit> us;
        std::vector<int> active;
        CutCell2DGpu* dev = &coarse_;
        if (l == 0) {
            us.push_back({coarseRef(), -1, &baseGeo_,
                          withTightSides(SideLeft | SideRight | SideBottom |
                                             SideTop, cfg_.tightSides),
                          nullptr, {}, {}});
        } else {
            Level& L = lvls_[l - 1];
            if (L.patches.empty()) return;
            dev = L.pool.get();
            for (Patch& p : L.patches) {
                us.push_back({patchRef(l, p), p.slot, &p.geo,
                              withTightSides(domainSides_(l, p),
                                             cfg_.tightSides),
                              &p, {}, {}});
                active.push_back(p.slot);
            }
        }
        const std::vector<int>* act = l ? &active : nullptr;

        const double t1 = t + double(dt);
        const std::vector<cutcell::Body> bodies =
            cutcell::stepBodies(bodiesAt, t, double(dt));
        const auto interior = [&](const GridRef& g, int i, int j) {
            return i >= NG && i < NG + g.nx && j >= NG && j < NG + g.ny;
        };
        // Box swept by the moving bodies over the step. A unit it does not
        // reach (ghosts + one cell of margin) keeps its geometry: g1 = g0,
        // no wall velocity, nothing covered or uncovered. Once such a unit
        // has been packed in that state, the pack stays valid until a body
        // arrives or the hierarchy changes: nothing to rebuild.
        double bx0 = 1e300, bx1 = -1e300, by0 = 1e300, by1 = -1e300;
        for (const cutcell::Body& b : bodies) {
            if (b.dx == 0 && b.dy == 0 && b.rot == 0) continue;
            for (const auto* poly : {&b.poly, &b.end})
                for (const auto& v : *poly) {
                    bx0 = std::min(bx0, v[0]); bx1 = std::max(bx1, v[0]);
                    by0 = std::min(by0, v[1]); by1 = std::max(by1, v[1]);
                }
        }
        // cells of a unit the swept box reaches (2 cells of margin: the pack
        // of a cell reads its neighbours), ghosts included
        const auto window = [&](const GridRef& g) {
            MvWin w;
            w.valid = true;
            if (bx0 > bx1) return w;
            const double ox = double(g.x0) - NG * double(g.dx);
            const double oy = double(g.y0) - NG * double(g.dy);
            w.i0 = std::max(0, int(std::floor((bx0 - ox) / double(g.dx))) - 2);
            w.i1 = std::min(g.totx() - 1,
                            int(std::floor((bx1 - ox) / double(g.dx))) + 2);
            w.j0 = std::max(0, int(std::floor((by0 - oy) / double(g.dy))) - 2);
            w.j1 = std::min(g.toty() - 1,
                            int(std::floor((by1 - oy) / double(g.dy))) + 2);
            return w;
        };
        // injecting pieces: edges of the bodies, where they are at t. A unit
        // one of them reaches is never skipped (a body at rest still blows).
        std::vector<cutcell::InjEdge> injE;
        std::vector<cutcell::InjDisp> injD;
        cutcell::movingInjEdges(injectEdges, bodies, injE, injD);
        const auto blows = [&](const GridRef& g) {
            const double m = NG * double(g.dx);
            const double x0 = double(g.x0) - m, y0 = double(g.y0) - m;
            const double x1 = double(g.x0) + g.nx * double(g.dx) + m;
            const double y1 = double(g.y0) + g.ny * double(g.dy) + m;
            for (std::size_t k = 0; k < injE.size(); ++k) {
                const cutcell::InjEdge& e = injE[k];
                const auto& d = injD[k]; // both ends (they differ: rotation)
                const double ax = std::min(e.x0, e.x1) + std::min({0.0, d[0], d[2]});
                const double bx = std::max(e.x0, e.x1) + std::max({0.0, d[0], d[2]});
                const double ay = std::min(e.y0, e.y1) + std::min({0.0, d[1], d[3]});
                const double by = std::max(e.y0, e.y1) + std::max({0.0, d[1], d[3]});
                if (bx >= x0 && ax <= x1 && by >= y0 && ay <= y1) return true;
            }
            return false;
        };
        // The units are independent (each builds and packs its own
        // geometry): in parallel over the patches of a level. The base grid
        // is one unit, whose rows buildMoving spreads itself.
        parallelFor(us.size(), [&](std::size_t ku) {
            Unit& u = us[ku];
            const GridRef& g = u.g;
            MvWin& prev = u.p ? u.p->mvWin : baseMvWin_;
            const MvWin cur = window(g);
            if (prev.valid && prev.empty() && cur.empty() && !blows(g)) {
                u.skip = true; // at rest, and packed as such
                return;
            }
            // repack where a body is or just was; everything the first time
            MvWin pk = cur;
            if (!prev.valid) {
                pk.i0 = pk.j0 = 0;
                pk.i1 = g.totx() - 1;
                pk.j1 = g.toty() - 1;
            } else if (!prev.empty()) {
                if (pk.empty()) {
                    pk = prev;
                } else {
                    pk.i0 = std::min(pk.i0, prev.i0);
                    pk.i1 = std::max(pk.i1, prev.i1);
                    pk.j0 = std::min(pk.j0, prev.j0);
                    pk.j1 = std::max(pk.j1, prev.j1);
                }
            }
            prev = cur;
            Grid tmp(g.nx, g.ny, g.x0, g.y0, g.nx * g.dx, g.ny * g.dy);
            // (the base grid keeps its geometry from step to step: only the
            // cells the bodies reach are written, cf. commitMoving)
            u.M = cutcell::buildMoving(tmp, bodies, double(dt), lattice_(),
                                       u.geo, &bodyWalls,
                                       u.p ? nullptr : &baseMv_);
            u.inj = cutcell::buildInjectionMoving(tmp, injE, injD, u.M,
                                                  lattice_());
            u.own.assign(std::size_t(g.totx()) * g.toty(), 0);
            for (int j = 0; j < g.toty(); ++j)
                for (int i = 0; i < g.totx(); ++i) {
                    int si, sj;
                    // base grid, periodic in x: the x-ghost columns are the
                    // image of interior cells (exchanged in `composite`)
                    const bool img = !u.p && cfg_.periodicX && j >= NG &&
                                     j < NG + g.ny;
                    if (interior(g, i, j) || img ||
                        (u.p && siblingCell_(l, *u.p, i, j, si, sj)))
                        u.own[g.idx(i, j)] = 1;
                }
            dev->packMoving(u.M, g.x0, g.y0, u.own.data(), u.sides,
                            dev->mvMom(u.slot), dev->mvFlags(u.slot), pk.i0,
                            pk.i1, pk.j0, pk.j1);
            // injecting cells: no slope (mv_grad reads the mark; the cells
            // that stop blowing are in the window just packed, mark cleared)
            for (const cutcell::InjCell& c : u.inj)
                dev->mvMarkInject(u.slot, g.idx(c.i, c.j));
        });
        bool anyInj = false;
        for (const Unit& u : us) anyInj = anyInj || !u.inj.empty();
        // injecting cells of the level for mv_inject; the CPU keeps the
        // correction when asked to, or when a cell is listed twice (two
        // pieces in one cell: the kernel would write it from two threads)
        bool injGpu = anyInj && !injectOnCpu;
        if (injGpu) {
            std::vector<CutCell2DGpu::MVInj> recs;
            const std::size_t n = std::size_t(us[0].g.totx()) * us[0].g.toty();
            for (const Unit& u : us)
                if (!u.skip && !u.inj.empty())
                    dev->packInject(u.M, u.inj,
                                    u.slot < 0 ? 0 : std::size_t(u.slot) * n,
                                    recs);
            std::vector<std::uint32_t> ids(recs.size());
            for (std::size_t k = 0; k < recs.size(); ++k) ids[k] = recs[k].cell;
            std::sort(ids.begin(), ids.end());
            if (std::adjacent_find(ids.begin(), ids.end()) != ids.end())
                injGpu = false;
            else
                dev->mvSetInject(l > 0, recs);
        }

        const auto refill = [&](double tt, Real th) {
            if (l == 0) {
                GridRef b = coarseRef();
                fillPhysicalGhosts(b, tt);
                if (sp) baseScalarGhosts_(coarse_.mvS(-1));
                if (sp) baseSpeciesGhosts_(b, tt);
            } else {
                fillLevelGhosts_(l, tt, th);
            }
        };
        // What the CPU must do in the middle of a stage is known from the
        // geometry alone: extension of the cells without fluid on the stage
        // geometry, hand-over of the content of the cells the bodies cover.
        // Where there is none, the whole stage is ONE command buffer (the
        // ghost exchanges of the gradients and of D^c run on the GPU).
        bool needExt[2] = {false, false}, needHand = false;
        for (const Unit& u : us) {
            if (u.skip) continue;
            for (int j = NG; j < NG + u.g.ny; ++j)
                for (int i = NG; i < NG + u.g.nx; ++i) {
                    if (!moving::alive(u.M, i, j)) continue;
                    if (double(u.M.g0.at(i, j).vol) <= cutcell::kTinyD) needExt[0] = true;
                    if (double(u.M.g1.at(i, j).vol) <= cutcell::kTinyD)
                        needExt[1] = needHand = true;
                }
        }
        for (const Unit& u : us) {
            ++mvStats_.units;
            if (u.skip) ++mvStats_.skipped;
        }
        mvStats_.stages += o2 ? 2 : 1;
        ensureMvMaps_(l, t);
        // 2nd order: the ghosts of the predictor are filled on the GPU, so
        // both stages go in one command buffer (CPU fallback: a physical
        // condition that is neither a copy nor independent of the content)
        const bool gpuGhosts =
            o2 && !mvCpuGhosts &&
            (l ? lvls_[l - 1].mvGhostGpu : baseMvGhostGpu_);
        if (gpuGhosts) stageGhosts_(l, t1, thBase + thSpan);
        if (o2) ++(gpuGhosts ? mvStats_.gpuFills : mvStats_.cpuFills);
        dev->mvBatch(true);
        const auto gradients = [&](int stage) {
            if (!o2) return; // gradient buffers stay zero: 1st order
            dev->mvGradPhase(stage, act); // + ghost exchange (GPU)
        };
        const auto prepare = [&](int stage, double tt, Real th) {
            gradients(stage);
            if (!needExt[stage]) return;
            dev->mvFlush();
            bool any = false;
            for (Unit& u : us) {
                if (u.skip) continue;
                const Cons* gx = dev->mvGdx(u.slot);
                const Cons* gy = dev->mvGdy(u.slot);
                const auto gradAt = [&](std::size_t id) {
                    return PrimGrad{
                        Prim{gx[id].rho, gx[id].mx, gx[id].my, gx[id].E},
                        Prim{gy[id].rho, gy[id].mx, gy[id].my, gy[id].E}};
                };
                if (sp) {
                    Cons* S = dev->mvS(u.slot);
                    any = moving::extendGWith(
                              u.g, u.M, stage ? u.M.g1 : u.M.g0, o2, gradAt,
                              [&](int i, int j) {
                                  return interior(u.g, i, j);
                              },
                              [&](std::size_t id) -> Real& {
                                  return S[id].rho;
                              },
                              [&](std::size_t id) -> Real& {
                                  return S[id].mx;
                              }) ||
                          any;
                    continue;
                }
                any = moving::extendWith(
                          u.g, u.M, stage ? u.M.g1 : u.M.g0, o2, gradAt,
                          [&](int i, int j) { return interior(u.g, i, j); }) ||
                      any;
            }
            if (any) {
                refill(tt, th);
                gradients(stage);
            }
        };
        // in-place update U_ref -> U_ref + dt D + extra from the rate of the
        // step: dUa, or 0.5 (dUa + dUb) at the end of a 2nd-order step
        // (`second`: the state is first put back to U^n)
        // The patches whose ghosts the GPU fills between the stages (every
        // ghost cell is then in one of its lists, cf. ensureMvMaps_): the
        // predictor is written beside U^n and the two trade their buffers,
        // instead of U^n being copied aside and copied back.
        const bool swapRef = o2 && l > 0 && gpuGhosts;
        const auto swapState = [&] {
            dev->mvSwapRef(true);
            for (Unit& u : us) u.g = patchRef(l, *u.p);
        };
        const auto composite = [&](bool second) {
            if (second && swapRef) swapState(); // the state is U^n again
            else if (second) dev->mvRestoreRefGpu(act);
            dev->mvDcPhase(dt, second, act); // + D^c ghost exchange (GPU)
            if (needHand) { // freshly covered cells: hand M1 over (CPU)
                dev->mvFlush(); // (also: the update before read `extra`)
                const std::size_t n =
                    std::size_t(us[0].g.totx()) * us[0].g.toty();
                parallelFor(us.size(), [&](std::size_t ku) {
                    const Unit& u = us[ku];
                    std::memset(dev->mvExtra(u.slot), 0, n * sizeof(Cons));
                    if (sp)
                        std::memset(dev->mvExtraS(u.slot), 0,
                                    n * sizeof(Cons));
                });
                for (Unit& u : us) {
                    u.handed = false;
                    if (u.skip) continue;
                    const GridRef& g = u.g;
                    const Real V = g.dx * g.dy;
                    const Cons* dUa = dev->mvDU(u.slot);
                    const Cons* dUb = dev->mvDUb(u.slot);
                    const Cons* dSa = sp ? dev->mvDS(u.slot) : nullptr;
                    const Cons* dSb = sp ? dev->mvDSb(u.slot) : nullptr;
                    const Cons* S = sp ? dev->mvS(u.slot) : nullptr;
                    const auto own = [&](int i, int j) {
                        return u.own[g.idx(i, j)] != 0;
                    };
                    for (int j = NG; j < NG + g.ny; ++j)
                        for (int i = NG; i < NG + g.nx; ++i) {
                            if (!moving::alive(u.M, i, j) ||
                                double(u.M.g1.at(i, j).vol) > cutcell::kTinyD)
                                continue;
                            const std::size_t id = g.idx(i, j);
                            const double k0 = double(u.M.g0.at(i, j).vol);
                            u.handed = true;
                            Cons M1 =
                                dt * (second ? Real(0.5) * (dUa[id] + dUb[id])
                                             : dUa[id]);
                            if (k0 > cutcell::kTinyD)
                                M1 = M1 + Real(k0 * double(V)) * g.at(i, j);
                            moving::handOver(g, u.M, i, j, M1, own,
                                             dev->mvExtra(u.slot));
                            if (!sp) continue;
                            // the scalars it still holds, as its energy
                            // (moving::conservativeS)
                            Cons S1 =
                                dt * (second ? Real(0.5) * (dSa[id] + dSb[id])
                                             : dSa[id]);
                            if (k0 > cutcell::kTinyD)
                                S1 = S1 + Real(k0 * double(V)) *
                                              Cons{S[id].rho, S[id].mx, 0, 0};
                            moving::handOver(g, u.M, i, j, S1, own,
                                             dev->mvExtraS(u.slot));
                        }
                }
                // extra in ghosts -> owning sibling. Only the units where a
                // cell was handed over hold anything (the others are zero).
                for (Unit& u : us) {
                    if (!u.p || !u.handed) continue;
                    const Cons* ex = dev->mvExtra(u.slot);
                    for (int j = 0; j < ptx_; ++j)
                        for (int i = 0; i < ptx_; ++i) {
                            if (interior(u.g, i, j)) continue;
                            int si, sj;
                            const Patch* q =
                                siblingCell_(l, *u.p, i, j, si, sj);
                            if (!q) continue;
                            Cons& d = dev->mvExtra(q->slot)[pidx_(si, sj)];
                            d = d + ex[pidx_(i, j)];
                            if (sp) {
                                Cons& ds =
                                    dev->mvExtraS(q->slot)[pidx_(si, sj)];
                                ds = ds + dev->mvExtraS(u.slot)[pidx_(i, j)];
                            }
                        }
                }
                if (l == 0 && cfg_.periodicX) {
                    baseFoldX_(dev->mvExtra(-1));
                    if (sp) baseFoldX_(dev->mvExtraS(-1));
                }
            }
            dev->mvUpdatePhase(dt, act, swapRef && !second);
            if (swapRef && !second) swapState(); // the state is U* now
        };
        if (!needHand) { // `extra` stays zero for the whole step
            const std::size_t n = std::size_t(us[0].g.totx()) * us[0].g.toty();
            parallelFor(us.size(), [&](std::size_t ku) {
                const Unit& u = us[ku];
                std::memset(dev->mvExtra(u.slot), 0, n * sizeof(Cons));
                if (sp)
                    std::memset(dev->mvExtraS(u.slot), 0, n * sizeof(Cons));
            });
        }

        // Injection: the rate of the few injecting cells is corrected by the
        // CPU in the shared buffers, with the very code of AmrML
        // (moving::injectWith) — one more synchronisation per stage, only
        // when something blows on this level.
        const auto injectStage = [&](int stage, bool second) {
            if (!anyInj) return;
            if (injGpu) {
                const moving::ScalarBounds B(gas_);
                dev->mvInjectPhase(stage, second, o2, injectState, injectY,
                                   injectGm(), B.Ylo, B.Yhi, act);
                return;
            }
            dev->mvFlush();
            for (Unit& u : us) {
                if (u.skip || u.inj.empty()) continue;
                const GridRef& g = u.g;
                const Cons* gx = dev->mvGdx(u.slot);
                const Cons* gy = dev->mvGdy(u.slot);
                if (sp) { // + the composition of what is blown
                    const Cons* S = dev->mvS(u.slot);
                    moving::injectGWith(
                        u.M, stage ? u.M.g1 : u.M.g0, g.dx, g.dy, o2,
                        [&](int i, int j) { return g.at(i, j); },
                        [&](int i, int j) {
                            const std::size_t id = g.idx(i, j);
                            return PrimGrad{
                                Prim{gx[id].rho, gx[id].mx, gx[id].my,
                                     gx[id].E},
                                Prim{gy[id].rho, gy[id].mx, gy[id].my,
                                     gy[id].E}};
                        },
                        [&](int i) { return g.xc(i); },
                        [&](int j) { return g.yc(j); },
                        [&](std::size_t id) { return S[id].rho; },
                        [&](std::size_t id) { return S[id].mx; }, gas_, u.inj,
                        injectState, injectY,
                        second ? const_cast<Cons*>(dev->mvDUb(u.slot))
                               : dev->mvDU(u.slot),
                        second ? dev->mvDSb(u.slot) : dev->mvDS(u.slot));
                    continue;
                }
                moving::injectWith(
                    u.M, stage ? u.M.g1 : u.M.g0, g.dx, g.dy, o2,
                    [&](int i, int j) { return g.at(i, j); },
                    [&](int i, int j) {
                        const std::size_t id = g.idx(i, j);
                        return PrimGrad{
                            Prim{gx[id].rho, gx[id].mx, gx[id].my, gx[id].E},
                            Prim{gy[id].rho, gy[id].mx, gy[id].my, gy[id].E}};
                    },
                    [&](int i) { return g.xc(i); },
                    [&](int j) { return g.yc(j); }, u.inj, injectState,
                    second ? const_cast<Cons*>(dev->mvDUb(u.slot))
                           : dev->mvDU(u.slot));
            }
        };

        prepare(0, t, thBase); // caller filled the ghosts
        if (o2) {
            const std::size_t n = std::size_t(us[0].g.totx()) * us[0].g.toty();
            if (!swapRef) parallelFor(us.size(), [&](std::size_t ku) {
                dev->mvSaveRef(us[ku].slot); // U^n (extended, with ghosts)
            });
            dev->mvRatePhase(0, false, act, true); // fluxes kept aside
            injectStage(0, false);
            composite(false); // predictor U*
            if (gpuGhosts) {
                dev->mvGhostPhase(act);
            } else {
                dev->mvFlush();
                refill(t1, thBase + thSpan);
            }
            prepare(1, t1, thBase + thSpan);
            dev->mvRatePhase(1, true, act);
            injectStage(1, true);
            composite(true); // U^n + dt D(average rate)
            dev->mvFlush();
            // The patches of a level without children: their registers are
            // read on their four sides only (refluxFineApply_), so only
            // those faces are averaged. Elsewhere the parent cells of the
            // level below read them anywhere (parentCell_): all of them.
            const bool leaf = l > 0 && (l + 1 >= cfg_.maxLevels ||
                                        lvls_[l].patches.empty());
            parallelFor(us.size(), [&](std::size_t ku) {
                const Unit& u = us[ku];
                if (leaf) {
                    const auto sides = [&](Cons* fx, const Cons* f1x,
                                           Cons* fy, const Cons* f1y) {
                        for (int r = NG; r < NG + nf_; ++r)
                            for (int e : {NG - 1, NG + nf_ - 1}) {
                                const std::size_t a = pidx_(e, r);
                                const std::size_t b = pidx_(r, e);
                                fx[a] = Real(0.5) * (fx[a] + f1x[a]);
                                fy[b] = Real(0.5) * (fy[b] + f1y[b]);
                            }
                    };
                    sides(dev->mvFx(u.slot), dev->mvF1x(u.slot),
                          dev->mvFy(u.slot), dev->mvF1y(u.slot));
                    if (sp)
                        sides(dev->mvFSx(u.slot), dev->mvF1Sx(u.slot),
                              dev->mvFSy(u.slot), dev->mvF1Sy(u.slot));
                    return;
                }
                avgInPlace_(dev->mvFx(u.slot), dev->mvF1x(u.slot), n);
                avgInPlace_(dev->mvFy(u.slot), dev->mvF1y(u.slot), n);
                if (sp) { // species fluxes of the registers
                    avgInPlace_(dev->mvFSx(u.slot), dev->mvF1Sx(u.slot), n);
                    avgInPlace_(dev->mvFSy(u.slot), dev->mvF1Sy(u.slot), n);
                }
            });
        } else {
            dev->mvRatePhase(0, false, act);
            injectStage(0, false);
            composite(false);
            dev->mvFlush();
        }
        dev->mvBatch(false);
        for (Unit& u : us) {
            if (u.skip) continue;
            if (u.p) { *u.geo = std::move(u.M.g1); continue; }
            cutcell::commitMoving(u.M, *u.geo);
            baseMv_ = std::move(u.M);
        }
    }

    // Ghost-exchange maps of level l for the GPU (cf. mv_copy): after the
    // gradients, the sibling-owned ghosts (and, in a viscous run, the others
    // from the nearest interior cell — base grid: periodic image or nearest
    // cell); after D^c, the sibling-owned ghosts (base grid: periodic
    // columns). Ghosts outside the maps are zeroed once and never written.
    // Rebuilt when the hierarchy changes.
    //
    // State ghosts (between the two stages of a 2nd-order step), in the order
    // of the CPU fill: sibling-owned ghosts (copy), coarse-fine ghosts
    // (prolonged from the parent: prepared by stageGhosts_ before the step),
    // then the physical conditions. Those are opaque callbacks: they are
    // PROBED (probeGhosts_) and sorted into copies of a cell, with signs
    // (transmissive, reflective, no-slip, periodic), values that ignore the
    // grid content (inflow, analytic: prepared by stageGhosts_ too), and the
    // rest (back pressure, reservoir, hydrostatic wall) — with any of those
    // the level keeps the CPU fill. Probing alone cannot prove a condition is
    // a copy for every state: the caller vouches for it (ghostsCopyOrData).
    void ensureMvMaps_(int l, double t) {
        bool& ok = l ? lvls_[l - 1].mvMaps : baseMvMaps_;
        if (ok) return;
        ok = true;
        std::vector<std::uint32_t> gm, dm, sm, pm, im;
        std::vector<std::uint8_t> kind;
        std::vector<std::uint32_t> src, sgn;
        // two gases: the same three lists for the scalars. Their physical
        // ghosts are copies whatever the case (transmissive, periodic image):
        // the fill is run on cell indices to get the source of each.
        const bool sp = cfg_.species;
        std::vector<std::uint32_t> smS, pmS, imS, cellOf;
        if (l == 0) {
            const std::size_t n = coarseN_();
            baseMvStageCells_.clear();
            if (sp) {
                cellOf.resize(n);
                for (std::size_t c = 0; c < n; ++c)
                    cellOf[c] = std::uint32_t(c);
                baseScalarGhosts_(cellOf.data());
                for (std::size_t c = 0; c < n; ++c)
                    if (cellOf[c] != c) {
                        pmS.push_back(std::uint32_t(c));
                        pmS.push_back(cellOf[c]);
                        pmS.push_back(0);
                    }
            }
            baseMvGhostGpu_ =
                ghostsCopyOrData &&
                probeGhosts_(
                    coarseRef(),
                    [&](GridRef& g) { fillPhysicalGhosts(g, t); }, kind, src,
                    sgn);
            if (baseMvGhostGpu_)
                for (int j = 0; j < ny_ + 2 * NG; ++j)
                    for (int i = 0; i < ctxs_; ++i) {
                        const std::size_t c = cidx_(i, j);
                        if (kind[c] == 1) {
                            pm.push_back(std::uint32_t(c));
                            pm.push_back(src[c]);
                            pm.push_back(sgn[c]);
                        } else if (kind[c] == 2) {
                            im.push_back(std::uint32_t(c));
                            baseMvStageCells_.push_back({0, i, j, true});
                        }
                    }
            coarse_.mvSetMap(2, sm);
            coarse_.mvSetMap(3, pm);
            coarse_.mvSetMap(4, im);
            if (sp) {
                if (!baseMvGhostGpu_) pmS.clear();
                coarse_.mvSetMap(5, smS);
                coarse_.mvSetMap(6, pmS);
                coarse_.mvSetMap(7, imS);
            }
            if (cfg_.mu > 0) {
                for (int j = 0; j < ny_ + 2 * NG; ++j)
                    for (int i = 0; i < ctxs_; ++i) {
                        if (i >= NG && i < NG + nx_ && j >= NG && j < NG + ny_)
                            continue;
                        int si = i - NG;
                        const int sj = std::clamp(j - NG, 0, ny_ - 1);
                        si = cfg_.periodicX ? (si % nx_ + nx_) % nx_
                                            : std::clamp(si, 0, nx_ - 1);
                        gm.push_back(std::uint32_t(cidx_(i, j)));
                        gm.push_back(std::uint32_t(cidx_(NG + si, NG + sj)));
                    }
            } else {
                std::memset(coarse_.mvGdx(-1), 0, n * sizeof(Cons));
                std::memset(coarse_.mvGdy(-1), 0, n * sizeof(Cons));
            }
            if (cfg_.periodicX)
                for (int j = NG; j < NG + ny_; ++j)
                    for (int k = 0; k < NG; ++k) {
                        dm.push_back(std::uint32_t(cidx_(k, j)));
                        dm.push_back(std::uint32_t(cidx_(k + nx_, j)));
                        dm.push_back(std::uint32_t(cidx_(NG + nx_ + k, j)));
                        dm.push_back(std::uint32_t(cidx_(NG + k, j)));
                    }
            coarse_.mvSetMap(0, gm);
            coarse_.mvSetMap(1, dm);
            return;
        }
        Level& L = lvls_[l - 1];
        const std::size_t n = poolN_();
        L.mvStageCells.clear();
        L.mvStageCellsS.clear();
        L.mvGhostGpu = ghostsCopyOrData;
        for (std::size_t pi = 0; pi < L.patches.size(); ++pi) {
            const Patch& p = L.patches[pi];
            const unsigned sides =
                fillPatchPhysical ? domainSides_(l, p) : 0u;
            Cons* dcS = sp ? L.pool->mvDcS(p.slot) : nullptr;
            if (sp) {
                cellOf.resize(n);
                for (std::size_t c = 0; c < n; ++c)
                    cellOf[c] = std::uint32_t(c);
                if (const unsigned sd = domainSides_(l, p))
                    scalarSides_(cellOf.data(), nf_, nf_, sd);
            }
            if (sides && L.mvGhostGpu)
                L.mvGhostGpu = probeGhosts_(
                    patchRef(l, p),
                    [&](GridRef& g) { fillPatchPhysical(g, t, sides); }, kind,
                    src, sgn);
            Cons* gx = L.pool->mvGdx(p.slot);
            Cons* gy = L.pool->mvGdy(p.slot);
            Cons* dc = L.pool->mvDc(p.slot);
            const std::uint32_t base = std::uint32_t(p.slot * n);
            for (int j = 0; j < ptx_; ++j)
                for (int i = 0; i < ptx_; ++i) {
                    if (i >= NG && i < NG + nf_ && j >= NG && j < NG + nf_)
                        continue;
                    const std::uint32_t dst = base + std::uint32_t(pidx_(i, j));
                    gx[pidx_(i, j)] = gy[pidx_(i, j)] = dc[pidx_(i, j)] =
                        Cons{0, 0, 0, 0};
                    int si, sj;
                    const Patch* q = siblingCell_(l, p, i, j, si, sj);
                    if (sp) {
                        dcS[pidx_(i, j)] = Cons{0, 0, 0, 0};
                        const std::uint32_t from = cellOf[pidx_(i, j)];
                        if (from != pidx_(i, j)) { // physical side: copy
                            pmS.push_back(dst);
                            pmS.push_back(base + from);
                            pmS.push_back(0);
                        } else if (q) {
                            smS.push_back(dst);
                            smS.push_back(
                                std::uint32_t(q->slot * n + pidx_(si, sj)));
                        } else { // prolonged from the parent level
                            imS.push_back(dst);
                            L.mvStageCellsS.push_back({int(pi), i, j, false});
                        }
                    }
                    const std::uint8_t kd =
                        sides && L.mvGhostGpu ? kind[pidx_(i, j)] : 0;
                    if (kd == 1) { // physical condition: copy with signs
                        pm.push_back(dst);
                        pm.push_back(base + src[pidx_(i, j)]);
                        pm.push_back(sgn[pidx_(i, j)]);
                    } else if (kd == 2 || !q) { // prepared by the CPU
                        im.push_back(dst);
                        L.mvStageCells.push_back({int(pi), i, j, kd == 2});
                    } else {
                        sm.push_back(dst);
                        sm.push_back(
                            std::uint32_t(q->slot * n + pidx_(si, sj)));
                    }
                    if (q) {
                        const std::uint32_t src =
                            std::uint32_t(q->slot * n + pidx_(si, sj));
                        gm.push_back(dst); gm.push_back(src);
                        dm.push_back(dst); dm.push_back(src);
                    } else if (cfg_.mu > 0) {
                        gm.push_back(dst);
                        gm.push_back(base + std::uint32_t(pidx_(
                                 std::clamp(i, NG, NG + nf_ - 1),
                                 std::clamp(j, NG, NG + nf_ - 1))));
                    }
                }
        }
        L.pool->mvSetMap(0, gm);
        L.pool->mvSetMap(1, dm);
        if (!L.mvGhostGpu) { sm.clear(); pm.clear(); im.clear(); }
        L.pool->mvSetMap(2, sm);
        L.pool->mvSetMap(3, pm);
        L.pool->mvSetMap(4, im);
        if (sp) {
            if (!L.mvGhostGpu) { smS.clear(); pmS.clear(); imS.clear(); }
            L.pool->mvSetMap(5, smS);
            L.pool->mvSetMap(6, pmS);
            L.pool->mvSetMap(7, imS);
        }
    }

    // What does a ghost-filling callback do to each cell of grid `g`? Run on
    // two grids of distinct tags: kind 0 = untouched, 1 = copy of cell `src`
    // with component signs `sgn` (bit c flips component c; chains of copies
    // resolve to the cell that is not written), 2 = a value independent of
    // the grid content. False if a cell is anything else.
    template <class Bc>
    bool probeGhosts_(GridRef g, Bc&& bc, std::vector<std::uint8_t>& kind,
                      std::vector<std::uint32_t>& src,
                      std::vector<std::uint32_t>& sgn) const {
        const std::size_t n = std::size_t(g.totx()) * g.toty();
        if (4 * (n + 1) + 3 >= (std::size_t(1) << 24)) return false; // fp32
        const auto tagA = [](std::size_t c, int) { return Real(c + 1); };
        const auto tagB = [](std::size_t c, int k) {
            return Real(4 * (c + 1) + std::size_t(k));
        };
        std::vector<Cons> A(n), B(n);
        for (std::size_t c = 0; c < n; ++c) {
            A[c] = Cons{tagA(c, 0), tagA(c, 1), tagA(c, 2), tagA(c, 3)};
            B[c] = Cons{tagB(c, 0), tagB(c, 1), tagB(c, 2), tagB(c, 3)};
        }
        g.q = A.data(); bc(g);
        g.q = B.data(); bc(g);
        kind.assign(n, 0); src.assign(n, 0); sgn.assign(n, 0);
        for (std::size_t c = 0; c < n; ++c) {
            const Real a[4] = {A[c].rho, A[c].mx, A[c].my, A[c].E};
            const Real b[4] = {B[c].rho, B[c].mx, B[c].my, B[c].E};
            bool same = true, equal = true;
            for (int k = 0; k < 4; ++k) {
                same = same && a[k] == tagA(c, k) && b[k] == tagB(c, k);
                equal = equal && std::memcmp(&a[k], &b[k], sizeof(Real)) == 0;
            }
            if (same) continue;
            const double id = std::fabs(double(a[0])) - 1;
            bool copy = id >= 0 && id < double(n) && id == std::floor(id);
            std::uint32_t sg = 0;
            for (int k = 0; copy && k < 4; ++k) {
                const std::size_t s = std::size_t(id);
                copy = std::fabs(a[k]) == tagA(s, k) &&
                       std::fabs(b[k]) == tagB(s, k) &&
                       std::signbit(a[k]) == std::signbit(b[k]);
                if (std::signbit(a[k])) sg |= 1u << k;
            }
            if (copy) {
                kind[c] = 1; src[c] = std::uint32_t(id); sgn[c] = sg;
            } else if (equal) {
                kind[c] = 2;
            } else {
                return false;
            }
        }
        return true;
    }

    // Values of the ghosts the GPU cannot derive from the stage-1 state, for
    // the fill between the two stages (time t1, parent interpolated at
    // `theta`): written in the order of the level's map 4.
    void stageGhosts_(int l, double t1, Real theta) {
        if (l == 0) {
            if (baseMvStageCells_.empty()) return;
            GridRef s = coarseRef();
            mvScratch_.assign(coarseN_(), Cons{1, 0, 0, Real(2.5)});
            s.q = mvScratch_.data();
            fillPhysicalGhosts(s, t1);
            Cons* out = coarse_.mvStage();
            for (std::size_t k = 0; k < baseMvStageCells_.size(); ++k)
                out[k] = s.at(baseMvStageCells_[k].i, baseMvStageCells_[k].j);
            return;
        }
        Level& L = lvls_[l - 1];
        refreshBases_();
        Cons* out = L.pool->mvStage();
        // The prolonged cells read the parent level only: in parallel, by
        // chunks of the list. The physical ones share a scratch patch.
        const auto prolonged = [&](const std::vector<MvStageCell>& cells,
                                   Cons* dst, bool sc) {
            const std::size_t chunk = 1024;
            parallelFor((cells.size() + chunk - 1) / chunk,
                        [&](std::size_t kc) {
                const std::size_t k1 =
                    std::min(cells.size(), (kc + 1) * chunk);
                for (std::size_t k = kc * chunk; k < k1; ++k) {
                    const MvStageCell& c = cells[k];
                    if (c.phys) continue;
                    const Patch& p = L.patches[std::size_t(c.patch)];
                    const Patch* home =
                        l >= 2 ? ownerAt_(l - 1, p.ci0, p.cj0) : nullptr;
                    const int gfi = 2 * p.ci0 + (c.i - NG);
                    const int gfj = 2 * p.cj0 + (c.j - NG);
                    const int cg = (gfi >= 0) ? gfi / 2 : (gfi - 1) / 2;
                    const int cgj = (gfj >= 0) ? gfj / 2 : (gfj - 1) / 2;
                    dst[k] = prolong_(l, home, cg, cgj, gfi - 2 * cg,
                                      gfj - 2 * cgj, theta, sc);
                }
            });
        };
        prolonged(L.mvStageCells, out, false);
        int scratchOf = -1;
        for (std::size_t k = 0; k < L.mvStageCells.size(); ++k) {
            const MvStageCell& c = L.mvStageCells[k];
            if (!c.phys) continue;
            const Patch& p = L.patches[std::size_t(c.patch)];
            GridRef s = patchRef(l, p);
            if (scratchOf != c.patch) {
                mvScratch_.assign(poolN_(), Cons{1, 0, 0, Real(2.5)});
                s.q = mvScratch_.data();
                fillPatchPhysical(s, t1, domainSides_(l, p));
                scratchOf = c.patch;
            }
            out[k] = mvScratch_[pidx_(c.i, c.j)];
        }
        if (!cfg_.species) return;
        prolonged(L.mvStageCellsS, L.pool->mvStageS(), true);
    }

    // Tagging band of a moving body: where the boundary is, and where it will
    // be at the next regrid (cf. AmrML::movedBand_).
    bool movedBand_(const cutcell::Geometry& geo, const cutcell::Geometry& fut,
                    int i, int j) const {
        if (fut.cell.empty()) return false;
        return cutBand_(fut, i, j) ||
               std::fabs(fut.at(NG + i, NG + j).vol -
                         geo.at(NG + i, NG + j).vol) > cutcell::kTagMargin;
    }
    cutcell::Geometry futureGeo_(const GridRef& g) const {
        if (!movingOn_() || !(horizon_ > 0)) return {};
        Grid tmp(g.nx, g.ny, g.x0, g.y0, g.nx * g.dx, g.ny * g.dy);
        return cutcell::buildPolygons(tmp, bodiesAt(tGeo_ + horizon_),
                                      lattice_());
    }

    // ---- base-grid ghosts of the cut-cell operator (cf. AmrML) -----------
    // Gradient ghosts: periodic image, otherwise the nearest interior cell
    // (the viscous face fluxes average the gradients of both cells of a face).
    void fillBaseGradGhosts_(Cons* gx, Cons* gy) const {
        for (int j = 0; j < ny_ + 2 * NG; ++j)
            for (int i = 0; i < ctxs_; ++i) {
                if (i >= NG && i < NG + nx_ && j >= NG && j < NG + ny_)
                    continue;
                int si = i - NG;
                const int sj = std::clamp(j - NG, 0, ny_ - 1);
                si = cfg_.periodicX ? (si % nx_ + nx_) % nx_
                                    : std::clamp(si, 0, nx_ - 1);
                gx[cidx_(i, j)] = gx[cidx_(NG + si, NG + sj)];
                gy[cidx_(i, j)] = gy[cidx_(NG + si, NG + sj)];
            }
    }
    // x-ghost columns of a base-grid field <- their periodic image
    void baseWrapX_(Cons* f) const {
        for (int j = NG; j < NG + ny_; ++j)
            for (int k = 0; k < NG; ++k) {
                f[cidx_(k, j)] = f[cidx_(k + nx_, j)];
                f[cidx_(NG + nx_ + k, j)] = f[cidx_(NG + k, j)];
            }
    }
    // what landed in the x-ghost columns goes to their periodic image
    void baseFoldX_(Cons* f) const {
        for (int j = NG; j < NG + ny_; ++j)
            for (int k = 0; k < NG; ++k) {
                Cons& lo = f[cidx_(k, j)];
                Cons& hi = f[cidx_(NG + nx_ + k, j)];
                f[cidx_(k + nx_, j)] = f[cidx_(k + nx_, j)] + lo;
                f[cidx_(NG + k, j)] = f[cidx_(NG + k, j)] + hi;
                lo = hi = Cons{0, 0, 0, 0};
            }
    }
    // Base-grid 2nd-order divergence with its ghost exchanges; a CPU pass
    // (one synchronisation) only where it changes something.
    void baseDivO2_() {
        std::function<void()> afterGrad, afterDc;
        if (cfg_.mu > 0 || !baseInj_.empty())
            afterGrad = [&] {
                noInjSlope_(coarseRef(), baseInj_, coarse_.gdxData(),
                            coarse_.gdyData());
                if (cfg_.mu > 0)
                    fillBaseGradGhosts_(coarse_.gdxData(), coarse_.gdyData());
            };
        if (cfg_.periodicX || !baseInj_.empty())
            afterDc = [&] {
                inject_(coarseRef(), baseGeo_, coarse_.gdxData(),
                        coarse_.gdyData(), baseInj_, coarse_.dcData());
                if (cfg_.periodicX) baseWrapX_(coarse_.dcData());
            };
        coarse_.divO2(afterGrad, afterDc);
    }

    // ---- composite cut-cell advance of one level (no reflux) -------------
    void advanceCutLevel_(int l, Real dt) {
        if (l == 0) {
            coarse_.step(dt); // base: single-grid GPU cut operator
            return;
        }
        Level& L = lvls_[l - 1];
        if (L.patches.empty()) return;
        std::vector<int> active;
        active.reserve(L.patches.size());
        for (const Patch& p : L.patches) active.push_back(p.slot);

        L.pool->dcPhasePool(active);            // interior D^c + fluxes
        for (const Patch& p : L.patches) fillPatchDcGhosts_(l, p);
        L.pool->hybridPhasePool(active);        // interior D (gather, no scatter)
        L.pool->updatePhasePool(dt, active);    // floored update
    }

    // Global own-level cell that patch cell (i,j) maps to + owning sibling.
    const Patch* siblingCell_(int l, const Patch& p, int i, int j, int& si,
                              int& sj) const {
        const int nxl = nxAt_(l), nyl = nyAt_(l);
        int gfi = 2 * p.ci0 + (i - NG), gfj = 2 * p.cj0 + (j - NG);
        if (cfg_.periodicX) gfi = (gfi % nxl + nxl) % nxl;
        if (cfg_.periodicY) gfj = (gfj % nyl + nyl) % nyl;
        if (gfi < 0 || gfi >= nxl || gfj < 0 || gfj >= nyl) return nullptr;
        const Patch* s = ownerAt_(l, gfi, gfj);
        if (!s) return nullptr;
        si = NG + gfi - 2 * s->ci0;
        sj = NG + gfj - 2 * s->cj0;
        return s;
    }

    // Fill patch p's D^c ghosts from same-level siblings; zero the rest
    // (coarse-fine / domain) to match the CPU (cutCellDc: zero ghosts).
    void fillPatchDcGhosts_(int l, const Patch& p) {
        Level& L = lvls_[l - 1];
        Cons* dcp = L.pool->poolDc(p.slot);
        for (int j = 0; j < ptx_; ++j)
            for (int i = 0; i < ptx_; ++i) {
                if (i >= NG && i < NG + nf_ && j >= NG && j < NG + nf_)
                    continue;
                int si, sj;
                const Patch* s = siblingCell_(l, p, i, j, si, sj);
                dcp[pidx_(i, j)] =
                    s ? L.pool->poolDc(s->slot)[pidx_(si, sj)]
                      : Cons{0, 0, 0, 0};
            }
    }

    // ---- 2nd-order composite (SSP-RK2) -----------------------------------
    bool cutO2On_() const { return cfg_.cutCellO2; }
    std::size_t coarseN_() const {
        return std::size_t(ctxs_) * (ny_ + 2 * NG);
    }
    std::size_t poolN_() const { return std::size_t(ptx_) * ptx_; }
    static void avgInPlace_(Cons* a, const Cons* b, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) a[i] = Real(0.5) * (a[i] + b[i]);
    }

    // Fill patch p's gradient ghosts from same-level siblings (2nd-order at
    // seams); no sibling -> zeroed (constant reconstruction there), or, in a
    // viscous run, the nearest interior cell (cf. AmrML).
    void fillPatchGradGhosts_(int l, const Patch& p) {
        Level& L = lvls_[l - 1];
        Cons* gx = L.pool->poolGdx(p.slot);
        Cons* gy = L.pool->poolGdy(p.slot);
        for (int j = 0; j < ptx_; ++j)
            for (int i = 0; i < ptx_; ++i) {
                if (i >= NG && i < NG + nf_ && j >= NG && j < NG + nf_)
                    continue;
                int si, sj;
                const Patch* s = siblingCell_(l, p, i, j, si, sj);
                if (s) {
                    gx[pidx_(i, j)] = L.pool->poolGdx(s->slot)[pidx_(si, sj)];
                    gy[pidx_(i, j)] = L.pool->poolGdy(s->slot)[pidx_(si, sj)];
                } else if (cfg_.mu > 0) {
                    const std::size_t c =
                        pidx_(std::clamp(i, NG, NG + nf_ - 1),
                              std::clamp(j, NG, NG + nf_ - 1));
                    gx[pidx_(i, j)] = gx[c];
                    gy[pidx_(i, j)] = gy[c];
                } else {
                    gx[pidx_(i, j)] = Cons{0, 0, 0, 0};
                    gy[pidx_(i, j)] = Cons{0, 0, 0, 0};
                }
            }
    }

    // One composite 2nd-order divergence of level l's patches (no update).
    void fineDivergenceO2_(int l, const std::vector<int>& active) {
        Level& L = lvls_[l - 1];
        L.pool->gradPhasePool(active);
        for (const Patch& p : L.patches)
            noInjSlope_(patchRef(l, p), p.inj, L.pool->poolGdx(p.slot),
                        L.pool->poolGdy(p.slot));
        for (const Patch& p : L.patches) fillPatchGradGhosts_(l, p);
        L.pool->dcO2PhasePool(active);
        for (const Patch& p : L.patches)
            inject_(patchRef(l, p), p.geo, L.pool->poolGdx(p.slot),
                    L.pool->poolGdy(p.slot), p.inj, L.pool->poolDc(p.slot));
        for (const Patch& p : L.patches) fillPatchDcGhosts_(l, p);
        L.pool->hybridPhasePool(active);
    }

    // One SSP-RK2 advance of level l over dt; stage-2 ghosts refilled at
    // (tS2, thetaS2). Leaves the time-averaged extensive fluxes in the flux
    // registers so the existing reflux stays conservative.
    void advanceCutLevelO2_(int l, Real dt, double tS2, Real thetaS2) {
        if (l == 0) {
            baseDivO2_();
            std::vector<Cons> F1x(coarse_.fxData(),
                                  coarse_.fxData() + coarseN_());
            std::vector<Cons> F1y(coarse_.fyData(),
                                  coarse_.fyData() + coarseN_());
            coarse_.rk2Stage1(dt);
            GridRef b = coarseRef();
            fillPhysicalGhosts(b, tS2);
            baseDivO2_();
            coarse_.rk2Stage2(dt);
            avgInPlace_(const_cast<Cons*>(coarse_.fxData()), F1x.data(),
                        coarseN_());
            avgInPlace_(const_cast<Cons*>(coarse_.fyData()), F1y.data(),
                        coarseN_());
            return;
        }
        Level& L = lvls_[l - 1];
        if (L.patches.empty()) return;
        std::vector<int> active;
        active.reserve(L.patches.size());
        for (const Patch& p : L.patches) active.push_back(p.slot);
        const std::size_t np = L.patches.size();

        fineDivergenceO2_(l, active); // stage 1
        std::vector<std::vector<Cons>> F1x(np), F1y(np);
        for (std::size_t k = 0; k < np; ++k) {
            const int s = L.patches[k].slot;
            F1x[k].assign(L.pool->poolFx(s), L.pool->poolFx(s) + poolN_());
            F1y[k].assign(L.pool->poolFy(s), L.pool->poolFy(s) + poolN_());
        }
        L.pool->rk2Stage1Pool(dt, active);

        fillLevelGhosts_(l, tS2, thetaS2);
        fineDivergenceO2_(l, active); // stage 2
        L.pool->rk2Stage2Pool(dt, active);
        for (std::size_t k = 0; k < np; ++k) {
            const int s = L.patches[k].slot;
            avgInPlace_(const_cast<Cons*>(L.pool->poolFx(s)), F1x[k].data(),
                        poolN_());
            avgInPlace_(const_cast<Cons*>(L.pool->poolFy(s)), F1y[k].data(),
                        poolN_());
        }
    }

    // ---- ghost fill / prolongation ---------------------------------------
    // `nwArr`: the parent state at the END of its step, saved BEFORE the
    // reflux back-out (the live state has lost its coarse flux along the
    // seams by then; cf. AmrML::blend_).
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

    // `sc`: the packed scalars of the two gases instead of the state (the
    // same limited slopes, component by component: AmrML::scalarProlong_).
    Cons parentVal_(int l, const Patch* home, int cg, int cgj, Real theta,
                    bool sc = false) const {
        const int nxp = nxAt_(l - 1), nyp = nyAt_(l - 1);
        if (cfg_.periodicX) cg = (cg % nxp + nxp) % nxp;
        if (cfg_.periodicY) cgj = (cgj % nyp + nyp) % nyp;
        const auto ptr = [](const std::vector<Cons>& v) {
            return v.empty() ? nullptr : v.data();
        };
        // (state and scalars read through `bases_`: asking Metal for the
        // address of a shared buffer at every cell cost ~10 % of a moving
        // run; cf. refreshBases_)
        if (l == 1) {
            const GridRef& b = bases_[0].g;
            const std::size_t id = b.idx(NG + cg, NG + cgj);
            if (sc)
                return blend_(bases_[0].S[id], ptr(baseOldS_), ptr(baseNewS_), id,
                              theta);
            return blend_(b.at(NG + cg, NG + cgj),
                          baseOld_.empty() ? nullptr : baseOld_.data(),
                          baseNew_.empty() ? nullptr : baseNew_.data(), id,
                          theta);
        }
        const Patch* Q = (cg >= 0 && cg < nxp && cgj >= 0 && cgj < nyp)
                             ? ownerAt_(l - 1, cg, cgj)
                             : nullptr;
        if (Q == nullptr) Q = home;
        const std::size_t id = pidx_(NG + cg - 2 * Q->ci0,
                                     NG + cgj - 2 * Q->cj0);
        const std::size_t off = std::size_t(Q->slot) * poolN_();
        if (sc)
            return blend_(bases_[l - 1].S[off + id], ptr(Q->oldS), ptr(Q->nwS),
                          id, theta);
        return blend_(bases_[l - 1].q[off + id],
                      Q->old.empty() ? nullptr : Q->old.data(),
                      Q->nw.empty() ? nullptr : Q->nw.data(), id, theta);
    }

    // Addresses of the shared buffers of every level (state, scalars), read
    // once instead of at every cell. The buffers live as long as the
    // object; refreshed on entry of each consumer anyway (a few calls).
    struct Bases {
        GridRef g{};               // base grid (level 0)
        const Cons* q = nullptr;   // state: base grid, or slot 0 of the pool
        const Cons* S = nullptr;   // scalars of the two gases, likewise
    };
    mutable std::vector<Bases> bases_;
    void refreshBases_() const {
        bases_.assign(lvls_.size() + 1, Bases{});
        bases_[0].g = coarseRef();
        bases_[0].q = bases_[0].g.q;
        if (cfg_.species) bases_[0].S = baseScalars();
        for (std::size_t k = 0; k < lvls_.size(); ++k) {
            if (!lvls_[k].pool) continue;
            bases_[k + 1].q = lvls_[k].pool->poolData(0);
            if (cfg_.species) bases_[k + 1].S = lvls_[k].pool->mvS(0);
        }
    }

    Cons prolong_(int l, const Patch* home, int cg, int cgj, int ox, int oy,
                  Real theta, bool sc = false) const {
        const Cons q0 = parentVal_(l, home, cg, cgj, theta, sc);
        const Cons dqx =
            limitedSlope(parentVal_(l, home, cg - 1, cgj, theta, sc), q0,
                         parentVal_(l, home, cg + 1, cgj, theta, sc));
        const Cons dqy =
            limitedSlope(parentVal_(l, home, cg, cgj - 1, theta, sc), q0,
                         parentVal_(l, home, cg, cgj + 1, theta, sc));
        const Real sx = ox ? Real(0.25) : Real(-0.25);
        const Real sy = oy ? Real(0.25) : Real(-0.25);
        return q0 + sx * dqx + sy * dqy;
    }

    void fillLevelGhosts_(int l, double t, Real theta) {
        Level& lv = lvls_[l - 1];
        const int nxl = nxAt_(l), nyl = nyAt_(l);
        refreshBases_();
        Cons* const Q0 = const_cast<Cons*>(bases_[l].q);
        Cons* const S0 = const_cast<Cons*>(bases_[l].S);
        const std::size_t pn = poolN_();
        // Sibling copies and prolongation: the ghosts of a patch are written
        // from interior cells of its siblings and from the parent level,
        // which this fill does not touch — the patches are independent.
        parallelFor(lv.patches.size(), [&](std::size_t k) {
            Patch& p = lv.patches[k];
            const Patch* home =
                l >= 2 ? ownerAt_(l - 1, p.ci0, p.cj0) : nullptr;
            Cons* const q = Q0 + std::size_t(p.slot) * pn;
            Cons* const S = S0 ? S0 + std::size_t(p.slot) * pn : nullptr;
            const auto fillCell = [&](int i, int j) {
                int gfi = 2 * p.ci0 + (i - NG);
                int gfj = 2 * p.cj0 + (j - NG);
                if (cfg_.periodicX) gfi = (gfi % nxl + nxl) % nxl;
                if (cfg_.periodicY) gfj = (gfj % nyl + nyl) % nyl;
                if (gfi >= 0 && gfi < nxl && gfj >= 0 && gfj < nyl)
                    if (const Patch* s = ownerAt_(l, gfi, gfj)) {
                        const std::size_t src =
                            std::size_t(s->slot) * pn +
                            pidx_(NG + gfi - 2 * s->ci0, NG + gfj - 2 * s->cj0);
                        q[pidx_(i, j)] = Q0[src];
                        if (S) S[pidx_(i, j)] = S0[src];
                        return;
                    }
                const int cg = (gfi >= 0) ? gfi / 2 : (gfi - 1) / 2;
                const int cgj = (gfj >= 0) ? gfj / 2 : (gfj - 1) / 2;
                q[pidx_(i, j)] = prolong_(l, home, cg, cgj, gfi - 2 * cg,
                                          gfj - 2 * cgj, theta);
                if (S)
                    S[pidx_(i, j)] = prolong_(l, home, cg, cgj, gfi - 2 * cg,
                                              gfj - 2 * cgj, theta, true);
            };
            for (int j = 0; j < NG; ++j)
                for (int i = 0; i < ptx_; ++i) fillCell(i, j);
            for (int j = NG + nf_; j < ptx_; ++j)
                for (int i = 0; i < ptx_; ++i) fillCell(i, j);
            for (int j = NG; j < NG + nf_; ++j) {
                for (int i = 0; i < NG; ++i) fillCell(i, j);
                for (int i = NG + nf_; i < ptx_; ++i) fillCell(i, j);
            }
        });
        // Physical conditions of the edge patches (callbacks of the case:
        // kept in sequence; they only read and write their own patch)
        for (Patch& p : lv.patches) {
            const unsigned sides = domainSides_(l, p);
            if (!sides) continue;
            GridRef g = patchRef(l, p);
            if (fillPatchPhysical) fillPatchPhysical(g, t, sides);
            if (S0) {
                Cons* S = S0 + std::size_t(p.slot) * pn;
                scalarSides_(S, nf_, nf_, sides);
                if (fillSpeciesPhysical)
                    fillSpeciesPhysical(g, &S[0].rho, &S[0].mx, 4, t, sides);
            }
        }
    }

    // ---- time advance ----------------------------------------------------
    void saveOld_(int l) {
        if (l == 0) {
            const GridRef b = coarseRef();
            baseOld_.assign(b.q, b.q + std::size_t(b.totx()) * b.toty());
            if (cfg_.species)
                baseOldS_.assign(baseScalars(), baseScalars() + coarseN_());
            return;
        }
        Level& L = lvls_[l - 1];
        for (Patch& p : L.patches) {
            const Cons* q = L.pool->poolData(p.slot);
            p.old.assign(q, q + std::size_t(ptx_) * ptx_);
            if (cfg_.species)
                p.oldS.assign(patchScalars(l, p), patchScalars(l, p) + poolN_());
        }
    }

    void saveNew_(int l) { // end-of-step copy, before reflux (cf. blend_)
        if (l == 0) {
            const GridRef b = coarseRef();
            baseNew_.assign(b.q, b.q + std::size_t(b.totx()) * b.toty());
            if (cfg_.species)
                baseNewS_.assign(baseScalars(), baseScalars() + coarseN_());
            return;
        }
        Level& L = lvls_[l - 1];
        for (Patch& p : L.patches) {
            const Cons* q = L.pool->poolData(p.slot);
            p.nw.assign(q, q + std::size_t(ptx_) * ptx_);
            if (cfg_.species)
                p.nwS.assign(patchScalars(l, p), patchScalars(l, p) + poolN_());
        }
    }

    void advanceTree_(int l, Real dt, double t, Real thBase, Real thSpan) {
        const bool hasKids =
            (l + 1 < cfg_.maxLevels) && !lvls_[l].patches.empty();
        if (hasKids) saveOld_(l);
        if (movingOn_())
            advanceMovingLevel_(l, dt, t, thBase, thSpan);
        else if (cutO2On_())
            advanceCutLevelO2_(l, dt, t + dt, thBase + thSpan);
        else
            advanceCutLevel_(l, dt);
        if (hasKids) saveNew_(l);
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
        if (l + 1 < cfg_.maxLevels &&
            ++stepCounts_[l] % cfg_.regridEvery == 0) {
            if (l == 0) {
                GridRef b = coarseRef();
                fillPhysicalGhosts(b, t + dt);
                if (cfg_.species && fillSpeciesPhysical) {
                    baseScalarGhosts_(coarse_.mvS(-1));
                    baseSpeciesGhosts_(b, t + double(dt));
                }
            }
            if (movingOn_()) { // band where the bodies will be at next regrid
                tGeo_ = t + double(dt);
                horizon_ = cfg_.regridEvery < 4096
                               ? double(cfg_.regridEvery) * double(dt) : 0.0;
            }
            regridFrom_(l + 1);
        }
    }

    // ---- coarse-fine coupling --------------------------------------------
    struct ParentCell {
        GridRef g;
        const Cons *Fx, *Fy;
        int li, lj;
        const cutcell::Geometry* geo;
        // two gases (null otherwise): scalars, face scalars (.rho = species
        // flux of the registers)
        Cons* S = nullptr;
        const Cons *FSx = nullptr, *FSy = nullptr;
        // scalars at the start of the step of the level (null if not kept)
        const Cons* S0 = nullptr;
    };
    ParentCell parentCell_(int lp, int cg, int cgj) {
        const bool sp = cfg_.species;
        if (lp == 0)
            return ParentCell{coarseRef(), coarse_.fxData(), coarse_.fyData(),
                              NG + cg, NG + cgj, &baseGeo_,
                              sp ? coarse_.mvS(-1) : nullptr,
                              sp ? coarse_.mvFSx(-1) : nullptr,
                              sp ? coarse_.mvFSy(-1) : nullptr,
                              sp && baseOldS_.size() == coarseN_()
                                  ? baseOldS_.data() : nullptr};
        Patch* Q = ownerAt_(lp, cg, cgj);
        assert(Q != nullptr);
        Level& L = lvls_[lp - 1];
        return ParentCell{patchRef(lp, *Q), L.pool->poolFx(Q->slot),
                          L.pool->poolFy(Q->slot), NG + cg - 2 * Q->ci0,
                          NG + cgj - 2 * Q->cj0, &Q->geo,
                          sp ? L.pool->mvS(Q->slot) : nullptr,
                          sp ? L.pool->mvFSx(Q->slot) : nullptr,
                          sp ? L.pool->mvFSy(Q->slot) : nullptr,
                          sp && Q->oldS.size() == poolN_() ? Q->oldS.data()
                                                           : nullptr};
    }
    // The same for the species mass phi (two gases): redistributed as the
    // mass is (AmrML::cutRefluxCorrPhi_).
    void cutRefluxCorrS_(ParentCell& pc, const cutcell::Geometry& geo,
                         Real dflux, Real dt, Real Cons::*c = &Cons::rho) {
        const GridRef& g = pc.g;
        const int i = pc.li, j = pc.lj;
        const double V = double(g.dx) * double(g.dy);
        const double kc = double(geo.at(i, j).vol);
        if (kc <= cutcell::kTinyD) return;
        const Real Dc = Real(1.0 / (kc * V)) * dflux;
        if (kc >= 1.0 - cutcell::kTinyD) {
            pc.S[g.idx(i, j)].*c += dt * Dc;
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
        pc.S[g.idx(i, j)].*c += dt * (Real(kc) * Dc + Real(1 - kc) * Dnc);
        for (int dj = -1; dj <= 1; ++dj)
            for (int di = -1; di <= 1; ++di)
                if (double(geo.at(i + di, j + dj).vol) > cutcell::kTinyD)
                    pc.S[g.idx(i + di, j + dj)].*c += dt * dD;
    }

    // Gamma (S.mx) is advected, not conserved: the reflux of the energy
    // needs the one of Gamma (AmrML::cutRefluxCorrGm_). `sg`, `s`: the
    // s Gf (.E) and s (.mx) of the face registers, signed as the flux
    // increment; multiplied by the Gamma of the start of the step.
    void cutRefluxCorrGm_(ParentCell& pc, const cutcell::Geometry& geo,
                          Real sg, Real s, Real dt) {
        const std::size_t id = pc.g.idx(pc.li, pc.lj);
        const moving::ScalarBounds B(gas_);
        Real G = pc.S[id].mx;
        if (pc.S0) {
            const Real G0 = pc.S0[id].mx;
            if (G0 >= B.Glo && G0 <= B.Ghi) G = G0;
        }
        cutRefluxCorrS_(pc, geo, sg - G * s, dt, &Cons::mx);
    }
    // Cut-aware reflux correction: pass the extensive increment through the
    // SAME hybrid flux redistribution as the advance (kappa D^c + (1-kappa)
    // D^nc, shedding the rest over the 3x3 fluid neighbourhood).
    void cutRefluxCorr_(ParentCell& pc, const cutcell::Geometry& geo,
                        const Cons& dflux, Real dt) {
        GridRef g = pc.g;
        const int i = pc.li, j = pc.lj;
        const double V = double(g.dx) * double(g.dy);
        const double kc = double(geo.at(i, j).vol);
        if (kc <= cutcell::kTinyD) return;
        const Cons Dc = Real(1.0 / (kc * V)) * dflux;
        if (kc >= 1.0 - cutcell::kTinyD) {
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

    struct SideNb {
        bool ok;
        int blockBi, blockBj;
        int cg, cgj;
    };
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
                    const cutcell::Geometry& geo = *pc.geo;
                    Cons d;
                    if (dir == 0)
                        d = pc.Fx[parentIdx_(pc, pc.li, pc.lj)];
                    else if (dir == 1)
                        d = Real(-1) * pc.Fx[parentIdx_(pc, pc.li - 1, pc.lj)];
                    else if (dir == 2)
                        d = pc.Fy[parentIdx_(pc, pc.li, pc.lj)];
                    else
                        d = Real(-1) * pc.Fy[parentIdx_(pc, pc.li, pc.lj - 1)];
                    cutRefluxCorr_(pc, geo, d, dtParent);
                    if (pc.S) {
                        const Real dp =
                            dir == 0 ? pc.FSx[parentIdx_(pc, pc.li, pc.lj)].rho
                            : dir == 1
                                ? -pc.FSx[parentIdx_(pc, pc.li - 1, pc.lj)].rho
                            : dir == 2
                                ? pc.FSy[parentIdx_(pc, pc.li, pc.lj)].rho
                                : -pc.FSy[parentIdx_(pc, pc.li, pc.lj - 1)]
                                       .rho;
                        cutRefluxCorrS_(pc, geo, dp, dtParent);
                        const Cons& R =
                            dir == 0 ? pc.FSx[parentIdx_(pc, pc.li, pc.lj)]
                            : dir == 1
                                ? pc.FSx[parentIdx_(pc, pc.li - 1, pc.lj)]
                            : dir == 2
                                ? pc.FSy[parentIdx_(pc, pc.li, pc.lj)]
                                : pc.FSy[parentIdx_(pc, pc.li, pc.lj - 1)];
                        const Real sgn =
                            (dir == 0 || dir == 2) ? Real(1) : Real(-1);
                        cutRefluxCorrGm_(pc, geo, sgn * R.E, sgn * R.mx,
                                         dtParent);
                    }
                }
            }
    }

    void refluxFineApply_(int lc, Real dtChild) {
        const int bC = cfg_.blockC;
        Level& L = lvls_[lc - 1];
        for (const Patch& p : L.patches)
            for (int dir = 0; dir < 4; ++dir) {
                const SideNb n = sideNb_(lc, p, dir);
                if (!n.ok || covered(lc, n.blockBi, n.blockBj)) continue;
                const Cons* Fx = L.pool->poolFx(p.slot);
                const Cons* Fy = L.pool->poolFy(p.slot);
                for (int r = 0; r < bC; ++r) {
                    const int cg = (dir < 2) ? n.cg : n.cg + r;
                    const int cgj = (dir < 2) ? n.cgj + r : n.cgj;
                    ParentCell pc = parentCell_(lc - 1, cg, cgj);
                    const cutcell::Geometry& geo = *pc.geo;
                    std::size_t a, b;
                    if (dir == 0) {
                        a = pidx_(NG - 1, NG + 2 * r);
                        b = pidx_(NG - 1, NG + 2 * r + 1);
                    } else if (dir == 1) {
                        a = pidx_(NG + nf_ - 1, NG + 2 * r);
                        b = pidx_(NG + nf_ - 1, NG + 2 * r + 1);
                    } else if (dir == 2) {
                        a = pidx_(NG + 2 * r, NG - 1);
                        b = pidx_(NG + 2 * r + 1, NG - 1);
                    } else {
                        a = pidx_(NG + 2 * r, NG + nf_ - 1);
                        b = pidx_(NG + 2 * r + 1, NG + nf_ - 1);
                    }
                    const Cons sf = (dir < 2) ? Fx[a] + Fx[b] : Fy[a] + Fy[b];
                    cutRefluxCorr_(pc, geo,
                                   (dir == 0 || dir == 2) ? Real(-1) * sf : sf,
                                   dtChild);
                    if (pc.S) {
                        const Cons* FS = dir < 2 ? L.pool->mvFSx(p.slot)
                                                 : L.pool->mvFSy(p.slot);
                        const Real fp = FS[a].rho + FS[b].rho;
                        cutRefluxCorrS_(pc, geo,
                                        (dir == 0 || dir == 2) ? -fp : fp,
                                        dtChild);
                        const Real sgn =
                            (dir == 0 || dir == 2) ? Real(-1) : Real(1);
                        cutRefluxCorrGm_(pc, geo, sgn * (FS[a].E + FS[b].E),
                                         sgn * (FS[a].mx + FS[b].mx),
                                         dtChild);
                    }
                }
            }
    }

    std::size_t parentIdx_(const ParentCell& pc, int i, int j) const {
        return std::size_t(j) * pc.g.totx() + i;
    }

    void restrictLevel_(int l) { // level l (>=1) onto l-1
        const int bC = cfg_.blockC;
        Level& L = lvls_[l - 1];
        // (each patch writes the parent cells it covers, and no other)
        parallelFor(L.patches.size(), [&](std::size_t kp) {
            const Patch& p = L.patches[kp];
            const GridRef g = patchRef(l, p);
            const Cons* Sf = cfg_.species ? L.pool->mvS(p.slot) : nullptr;
            for (int b = 0; b < bC; ++b)
                for (int a = 0; a < bC; ++a) {
                    const int fi = NG + 2 * a, fj = NG + 2 * b;
                    ParentCell pc = parentCell_(l - 1, p.ci0 + a, p.cj0 + b);
                    const cutcell::Geometry& geo = *pc.geo;
                    if (double(geo.at(pc.li, pc.lj).vol) <= cutcell::kTinyD) continue;
                    double nr = 0, nmx = 0, nmy = 0, nE = 0, den = 0;
                    double np = 0, ng = 0; // two gases: phi, Gamma
                    for (int dj = 0; dj < 2; ++dj)
                        for (int di = 0; di < 2; ++di) {
                            const double kk =
                                double(p.geo.at(fi + di, fj + dj).vol);
                            if (kk <= cutcell::kTinyD) continue;
                            const Cons& q = g.at(fi + di, fj + dj);
                            nr += kk * double(q.rho);
                            nmx += kk * double(q.mx);
                            nmy += kk * double(q.my);
                            nE += kk * double(q.E);
                            den += kk;
                            if (Sf) {
                                const Cons& sc = Sf[pidx_(fi + di, fj + dj)];
                                np += kk * double(sc.rho);
                                ng += kk * double(sc.mx);
                            }
                        }
                    if (den > 1e-12) {
                        pc.g.at(pc.li, pc.lj) =
                            Cons{Real(nr / den), Real(nmx / den),
                                 Real(nmy / den), Real(nE / den)};
                        if (Sf)
                            pc.S[parentIdx_(pc, pc.li, pc.lj)] =
                                Cons{Real(np / den), Real(ng / den), 0, 0};
                    }
                }
        });
    }

    // ---- tagging ---------------------------------------------------------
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
    bool cutBand_(const cutcell::Geometry& geo, int i, int j) const {
        if (geo.cell.empty()) return false;
        const Real k = geo.at(NG + i, NG + j).vol;
        return k > cutcell::kTagMargin && k < Real(1) - cutcell::kTagMargin;
    }
    void markDilated_(std::vector<std::uint8_t>& want, const Level& lv, int nx,
                      int ny, int ci, int cj) const {
        for (int b = cj - 2; b <= cj + 2; ++b)
            for (int a = ci - 2; a <= ci + 2; ++a) {
                int x = a, y = b;
                if (cfg_.periodicX) x = (x % nx + nx) % nx;
                if (cfg_.periodicY) y = (y % ny + ny) % ny;
                if (x < 0 || x >= nx || y < 0 || y >= ny) continue;
                want[std::size_t(y / cfg_.blockC) * lv.nbx + x / cfg_.blockC] =
                    1;
            }
    }
    void tagBase_(std::vector<std::uint8_t>& want) const {
        const Level& lv = lvls_[0];
        const GridRef b = coarseRef();
        const auto at = [&](int a, int bb) -> const Cons& {
            return b.at(NG + a, NG + bb);
        };
        const cutcell::Geometry fut = futureGeo_(b);
        for (int j = 0; j < ny_; ++j)
            for (int i = 0; i < nx_; ++i) {
                const int ip = std::min(i + 1, nx_ - 1),
                          im = std::max(i - 1, 0);
                const int jp = std::min(j + 1, ny_ - 1),
                          jm = std::max(j - 1, 0);
                if ((cfg_.inTagBox(b.xc(NG + i), b.yc(NG + j)) &&
                     tagCell_(at, i, j, ip, im, jp, jm)) ||
                    cutBand_(baseGeo_, i, j) ||
                    movedBand_(baseGeo_, fut, i, j))
                    markDilated_(want, lv, nx_, ny_, i, j);
            }
    }
    void tagLevel_(int l, std::vector<std::uint8_t>& want) const {
        const Level& kid = lvls_[l];
        const int nx = nxAt_(l), ny = nyAt_(l);
        for (const Patch& p : lvls_[l - 1].patches) {
            const GridRef g = patchRef(l, p);
            const auto at = [&](int a, int b) -> const Cons& {
                return g.at(NG + a, NG + b);
            };
            const cutcell::Geometry fut = futureGeo_(g);
            for (int j = 0; j < nf_; ++j)
                for (int i = 0; i < nf_; ++i)
                    if ((cfg_.inTagBox(g.xc(NG + i), g.yc(NG + j)) &&
                         tagCell_(at, i, j, i + 1, i - 1, j + 1, j - 1)) ||
                        cutBand_(p.geo, i, j) ||
                        movedBand_(p.geo, fut, i, j))
                        markDilated_(want, kid, nx, ny, 2 * p.ci0 + i,
                                     2 * p.cj0 + j);
        }
    }

    // ---- nesting helpers -------------------------------------------------
    void forceParents_(int l, const std::vector<std::uint8_t>& kidWant,
                       std::vector<std::uint8_t>& parWant) const {
        const int bC = cfg_.blockC;
        const Level& kid = lvls_[l - 1];
        const Level& par = lvls_[l - 2];
        const int nxp = nxAt_(l - 1), nyp = nyAt_(l - 1);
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
                        parWant[std::size_t(cy / nf_) * par.nbx + cx / nf_] = 1;
                    }
            }
    }
    bool grownRegionCovered_(int l, int bi, int bj) const {
        const int bC = cfg_.blockC;
        const int nxp = nxAt_(l - 1), nyp = nyAt_(l - 1);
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
    void clipToParentWant_(int l, std::vector<std::uint8_t>& kidWant,
                           const std::vector<std::uint8_t>& parWant) const {
        const int bC = cfg_.blockC;
        const Level& kid = lvls_[l - 1];
        const Level& par = lvls_[l - 2];
        const int nxp = nxAt_(l - 1), nyp = nyAt_(l - 1);
        for (int bj = 0; bj < kid.nby; ++bj)
            for (int bi = 0; bi < kid.nbx; ++bi) {
                std::uint8_t& w = kidWant[std::size_t(bj) * kid.nbx + bi];
                if (!w) continue;
                for (int y = bj * bC - 1; w && y <= (bj + 1) * bC; ++y)
                    for (int x = bi * bC - 1; w && x <= (bi + 1) * bC; ++x) {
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
    bool checkNesting() const {
        for (std::size_t k = 1; k < lvls_.size(); ++k)
            for (const Patch& p : lvls_[k].patches)
                for (int dj = -1; dj <= cfg_.blockC; ++dj)
                    for (int di = -1; di <= cfg_.blockC; ++di) {
                        int cg = p.ci0 + di, cgj = p.cj0 + dj;
                        const int nxp = nx_ << k, nyp = ny_ << k;
                        if (cfg_.periodicX) cg = (cg % nxp + nxp) % nxp;
                        if (cfg_.periodicY) cgj = (cgj % nyp + nyp) % nyp;
                        if (cg < 0 || cg >= nxp || cgj < 0 || cgj >= nyp)
                            continue;
                        if (!covered(int(k), cg / nf_, cgj / nf_)) return false;
                    }
        return true;
    }

public:
    // Slots in use and slots held, all levels together; bytes of the pools.
    std::size_t slotsUsed() const {
        std::size_t n = 0;
        for (const Level& L : lvls_) n += std::size_t(L.cap) - L.freeSlots.size();
        return n;
    }
    std::size_t slotsHeld() const {
        std::size_t n = 0;
        for (const Level& L : lvls_) n += std::size_t(L.cap);
        return n;
    }
    std::size_t poolBytes() const {
        std::size_t n = 0;
        for (const Level& L : lvls_) n += L.pool->poolBytes();
        return n;
    }
    // The most slots in use at once so far.
    std::size_t slotsPeak() const { return slotsPeak_; }

private:
    // amr.max_patches, if given, bounds the patches of all the levels
    // together: beyond it the run would leave the memory of the machine,
    // and says so instead.
    void checkPatchBudget_() const {
        const std::size_t used = slotsUsed();
        if (cfg_.maxPatches > 0 && used >= std::size_t(cfg_.maxPatches)) {
            const double kb =
                double(poolBytes()) / double(slotsHeld()) / 1024.0;
            const std::size_t bigger = std::size_t(cfg_.maxPatches) * 2;
            throw std::runtime_error(
                "AMR GPU slot pool exhausted: all " +
                std::to_string(cfg_.maxPatches) + " patches of "
                "amr.max_patches in use at levels=" +
                std::to_string(cfg_.maxLevels) + " (~" +
                std::to_string(int(kb)) + " KB/patch, " +
                std::to_string(std::size_t(used * kb / 1024)) +
                " MB). Refine less (raise amr.tag_threshold), lower "
                "amr.levels, or set amr.max_patches = " +
                std::to_string(bigger) + " (~" +
                std::to_string(std::size_t(bigger * kb / 1024)) +
                " MB) if memory allows.");
        }
    }
    // The pool of level l has no free slot left: an eighth more of them
    // (poolChunk at least), up to what the level can hold. The new slots
    // come after the others and are taken in increasing order, as those of
    // a pool that had held them from the start.
    void growSlots_(int l) {
        Level& L = lvls_[l - 1];
        const int full = L.nbx * L.nby;
        const int cap = std::min(
            full, L.cap + std::max({1, cfg_.poolChunk, L.cap / 8}));
        assert(cap > L.cap);
        L.pool->growPool(cap);
        for (int sl = cap - 1; sl >= L.cap; --sl) L.freeSlots.push_back(sl);
        L.cap = cap;
    }

    Patch makePatch_(int l, int bi, int bj) {
        Level& L = lvls_[l - 1];
        checkPatchBudget_();
        if (L.freeSlots.empty()) growSlots_(l);
        slotsPeak_ = std::max(slotsPeak_, slotsUsed() + 1);
        const int slot = L.freeSlots.back();
        L.freeSlots.pop_back();
        const int bC = cfg_.blockC;
        const int ci0 = bi * bC, cj0 = bj * bC;
        Patch p{bi, bj, ci0, cj0, slot, {}, {}};
        const Patch* home = l >= 2 ? ownerAt_(l - 1, ci0, cj0) : nullptr;
        const GridRef g = patchRef(l, p);
        refreshBases_();
        // the slot holds what its last patch left: the ghosts start from
        // zero, as on the CPU, so the content of a new patch does not depend
        // on the history of the pool (checkpoint: bit-for-bit restart)
        std::fill(g.q, g.q + std::size_t(ptx_) * ptx_, Cons{0, 0, 0, 0});
        for (int j = NG; j < NG + nf_; ++j)
            for (int i = NG; i < NG + nf_; ++i) {
                const int gfi = 2 * ci0 + (i - NG);
                const int gfj = 2 * cj0 + (j - NG);
                g.at(i, j) = prolong_(l, home, gfi / 2, gfj / 2, gfi & 1,
                                      gfj & 1, Real(-1));
            }
        if (cfg_.species) { // as AmrML: gas 1 in the ghosts to start with
            Cons* S = L.pool->mvS(slot);
            std::fill(S, S + poolN_(), Cons{0, gas_.Gamma(0), 0, 0});
            for (int j = NG; j < NG + nf_; ++j)
                for (int i = NG; i < NG + nf_; ++i) {
                    const int gfi = 2 * ci0 + (i - NG);
                    const int gfj = 2 * cj0 + (j - NG);
                    S[pidx_(i, j)] = prolong_(l, home, gfi / 2, gfj / 2,
                                              gfi & 1, gfj & 1, Real(-1), true);
                }
        }
        p.geo = buildGeo_(nf_, nf_, x0_ + ci0 * dxAt_(l - 1),
                          y0_ + cj0 * dyAt_(l - 1), nf_ * dxAt_(l),
                          nf_ * dyAt_(l));
        p.inj = buildInj_(nf_, nf_, x0_ + ci0 * dxAt_(l - 1),
                          y0_ + cj0 * dyAt_(l - 1), nf_ * dxAt_(l),
                          nf_ * dyAt_(l), p.geo);
        L.pool->setPoolGeometry(slot, p.geo, x0_ + ci0 * dxAt_(l - 1),
                                y0_ + cj0 * dyAt_(l - 1));
        L.pool->setPoolSides(
            slot, withTightSides(domainSides_(l, p), cfg_.tightSides));
        return p;
    }

    void regridFrom_(int lstart) {
        const int L = cfg_.maxLevels;
        if (lstart >= L) return;
        // sibling layout (ownership masks) and geometries change: repack
        for (Level& lv : lvls_)
            for (Patch& p : lv.patches) p.mvWin = MvWin{};
        baseMvWin_ = MvWin{};
        for (Level& lv : lvls_) lv.mvMaps = false;
        if (baseGeo_.cell.empty()) buildBaseGeo_();

        std::vector<std::vector<std::uint8_t>> want(L - 1);
        for (int l = lstart; l < L; ++l) {
            Level& lv = lvls_[l - 1];
            want[l - 1].assign(std::size_t(lv.nbx) * lv.nby, 0);
        }
        if (lstart == 1) tagBase_(want[0]);
        for (int l = std::max(lstart - 1, 1); l < L - 1; ++l)
            tagLevel_(l, want[l]);

        for (int l = L - 1; l >= lstart + 1; --l)
            forceParents_(l, want[l - 1], want[l - 2]);

        if (lstart >= 2) {
            Level& lv = lvls_[lstart - 1];
            for (int bj = 0; bj < lv.nby; ++bj)
                for (int bi = 0; bi < lv.nbx; ++bi) {
                    std::uint8_t& w =
                        want[lstart - 1][std::size_t(bj) * lv.nbx + bi];
                    if (w && !grownRegionCovered_(lstart, bi, bj)) w = 0;
                }
            for (int l = lstart + 1; l < L; ++l)
                clipToParentWant_(l, want[l - 1], want[l - 2]);
        }

        for (int l = lstart; l < L; ++l) {
            Level& lv = lvls_[l - 1];
            std::vector<Patch> next;
            std::vector<int> nextOf(lv.blockOf.size(), -1);
            for (const Patch& p : lv.patches)
                if (!want[l - 1][std::size_t(p.bj) * lv.nbx + p.bi])
                    lv.freeSlots.push_back(p.slot);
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

    MetalContext& ctx_;
    AmrConfig cfg_;
    Real x0_, y0_;
    int nx_, ny_;
    Real dxc_, dyc_;
    CutCell2DGpu coarse_;
    int nf_, ptx_ = 0, ctxs_ = 0;
    std::vector<Level> lvls_;
    cutcell::Geometry baseGeo_;
    // moving path: the MovingGeometry of the base grid, at rest on baseGeo_
    // between two steps (cutcell::commitMoving); `rest` is dropped whenever
    // baseGeo_ is written from elsewhere
    cutcell::MovingGeometry baseMv_;
    std::vector<cutcell::InjCell> baseInj_;
    std::vector<Cons> baseOld_, baseNew_;
    GasPair gas_;                            // two gases
    std::vector<Cons> baseOldS_, baseNewS_;  // as baseOld_ / baseNew_
    std::vector<int> stepCounts_ = std::vector<int>(16, 0);
    bool baseMvMaps_ = false, baseMvGhostGpu_ = false;
    std::vector<MvStageCell> baseMvStageCells_;
    std::vector<Cons> mvScratch_;
    MovingStats mvStats_;
    MvWin baseMvWin_;          // cf. Patch::mvWin, for the base grid
    std::size_t slotsPeak_ = 0;
    bool o2Ready_ = false; // O2 pipelines/buffers enabled
    bool mvReady_ = false; // moving pipelines/buffers enabled
    double tGeo_ = 0;      // time of the stored geometry outside a level step
    double horizon_ = 0;   // time to the next regrid (tagging look-ahead)
};

} // namespace mm
