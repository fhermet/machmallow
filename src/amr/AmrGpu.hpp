#pragma once

// Hybrid CPU/GPU two-level AMR. Same algorithm as Amr2 (the CPU
// reference), but every grid lives in shared Metal buffers:
//   GPU — coarse step + all patches batched in one pooled dispatch
//   CPU — ghost fill, refluxing, restriction, tagging, regridding
// Unified memory means the CPU orchestrates in place: zero copies.

#include "amr/Amr2.hpp" // AmrConfig
#include "backend/metal/Euler2DGpu.hpp"
#include "backend/metal/MetalContext.hpp"
#include "core/Boundary.hpp"
#include "core/Grid.hpp"
#include "core/Parallel.hpp"
#include "numerics/Limiter.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace mm {

class AmrGpu {
public:
    struct Patch {
        int bi, bj, ci0, cj0;
        int slot; // index into the pooled buffers
    };

    std::vector<Patch> patches;

    std::function<void(GridRef&, double)> fillPhysicalGhosts;
    std::function<void(GridRef&, double, unsigned)> fillPatchPhysical;

    // Optional immersed-solid mask: 1 where (x, y) is solid. Threaded
    // through the coarse step, the patch pool, restriction, refluxing,
    // prolongation and boundary tagging — the GPU mirror of Amr2.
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

    // Cumulative wall time per step section (seconds).
    struct Timings {
        double ghost = 0, gpu = 0, reflux = 0, restrict_ = 0, regrid = 0;
        double total() const {
            return ghost + gpu + reflux + restrict_ + regrid;
        }
    };
    Timings timings;

    AmrGpu(MetalContext& ctx, int nx, int ny, Real x0, Real y0, Real lx,
           Real ly, AmrConfig cfg)
        : ctx_(ctx), cfg_(cfg), x0_(x0), y0_(y0),
          coarse_(ctx, nx, ny, lx / nx, ly / ny),
          nbx_(nx / cfg.blockC), nby_(ny / cfg.blockC),
          blockOf_(std::size_t(nbx_) * nby_, -1) {
        assert(nx % cfg.blockC == 0 && ny % cfg.blockC == 0);
        nf_ = 2 * cfg.blockC;
        pTot_ = nf_ + 2 * NG;
        stride_ = pTot_ * pTot_;
        capacity_ = nbx_ * nby_;

        const std::size_t bytes =
            std::size_t(capacity_) * stride_ * sizeof(Cons);
        const auto mk = [&] {
            return ctx.device()->newBuffer(bytes,
                                           MTL::ResourceStorageModeShared);
        };
        qP_ = mk(); xLP_ = mk(); xRP_ = mk(); yBP_ = mk(); yTP_ = mk();
        FxP_ = mk(); FyP_ = mk();
        smaxP_ = ctx.device()->newBuffer(3 * sizeof(std::uint32_t),
                                         MTL::ResourceStorageModeShared);
        // Pooled immersed-solid mask (1 byte/cell, one slot per patch).
        // Always allocated and zero by default → no-op unless populated.
        smaskP_ = ctx.device()->newBuffer(
            std::size_t(capacity_) * stride_, MTL::ResourceStorageModeShared);
        std::memset(smaskP_->contents(), 0,
                    std::size_t(capacity_) * stride_);
        ctotx_ = nx + 2 * NG;
        ctoty_ = ny + 2 * NG;
        coarse_.setViscosity(cfg.mu);
        coarse_.setBodyWalls(cfg.bodyWalls);
        coarse_.setGravity(cfg.gx, cfg.gy);
        slotsBuf_ = ctx.device()->newBuffer(
            std::size_t(capacity_) * sizeof(std::uint32_t),
            MTL::ResourceStorageModeShared);
        for (int s = capacity_ - 1; s >= 0; --s) freeSlots_.push_back(s);

        lib_ = ctx.compileLibrary("euler2d.metal");
        predictorP_ = ctx.makePipeline(lib_, "predictor_pool");
        fluxXP_ = ctx.makePipeline(lib_, "flux_x_pool");
        fluxYP_ = ctx.makePipeline(lib_, "flux_y_pool");
        updateP_ = ctx.makePipeline(lib_, "update_pool");
        waveP_ = ctx.makePipeline(lib_, "wave_pool");
    }

    ~AmrGpu() {
        for (MTL::Buffer* b : {qP_, xLP_, xRP_, yBP_, yTP_, FxP_, FyP_,
                               smaxP_, smaskP_, slotsBuf_})
            b->release();
        for (MTL::ComputePipelineState* p :
             {predictorP_, fluxXP_, fluxYP_, updateP_, waveP_})
            p->release();
        lib_->release();
    }

    AmrGpu(const AmrGpu&) = delete;
    AmrGpu& operator=(const AmrGpu&) = delete;

    GridRef coarseRef() { return coarse_.ref(x0_, y0_); }
    GridRef coarseRef() const {
        return const_cast<AmrGpu*>(this)->coarseRef();
    }

    GridRef patchRef(const Patch& p) const {
        return GridRef{nf_,
                       nf_,
                       x0_ + p.ci0 * dxc_(),
                       y0_ + p.cj0 * dyc_(),
                       dxc_() / 2,
                       dyc_() / 2,
                       static_cast<Cons*>(qP_->contents()) +
                           std::size_t(p.slot) * stride_};
    }

    bool covered(int bi, int bj) const {
        return blockOf_[std::size_t(bj) * nbx_ + bi] >= 0;
    }

    unsigned domainSides(const Patch& p) const {
        unsigned s = 0;
        if (!cfg_.periodicX)
            s |= (p.bi == 0 ? SideLeft : 0u) |
                 (p.bi == nbx_ - 1 ? SideRight : 0u);
        if (!cfg_.periodicY)
            s |= (p.bj == 0 ? SideBottom : 0u) |
                 (p.bj == nby_ - 1 ? SideTop : 0u);
        return s;
    }

    template <class IC>
    void init(IC ic) {
        GridRef c = coarseRef();
        for (int j = NG; j < NG + c.ny; ++j)
            for (int i = NG; i < NG + c.nx; ++i)
                c.at(i, j) = ic(c.xc(i), c.yc(j));
        buildCoarseSolid_();
        fillPhysicalGhosts(c, 0);
        regrid();
        for (const Patch& p : patches) {
            GridRef g = patchRef(p);
            for (int j = NG; j < NG + g.ny; ++j)
                for (int i = NG; i < NG + g.nx; ++i)
                    g.at(i, j) = ic(g.xc(i), g.yc(j));
        }
        restrictFine_();
    }

    // CFL dt. step() leaves the post-update wave speeds behind (the
    // reduction rides at the end of its command buffer), so this is free
    // except on the very first call.
    Real maxStableDtAll(Real cfl) {
        if (!haveWave_) {
            zeroWaveAll_();
            MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
            encodeWaveAll_(cmd);
            cmd->commit();
            cmd->waitUntilCompleted();
            readWave_();
        }
        const Real dxc = dxc_(), dyc = dyc_();
        Real dt = cfl * std::min(dxc / sxC_, dyc / syC_);
        if (cfg_.mu > 0)
            dt = std::min(dt, Euler2DGpu::viscousDtLimit(
                                  cfl, dxc, dyc, cfg_.mu / rhoMin_));
        if (sxF_ > 0) {
            Real dtF = cfl * std::min(dxc / 2 / sxF_, dyc / 2 / syF_);
            if (cfg_.mu > 0)
                dtF = std::min(dtF,
                               Euler2DGpu::viscousDtLimit(
                                   cfl, dxc / 2, dyc / 2,
                                   cfg_.mu / rhoMin_));
            if (cfg_.subcycle) dtF *= 2; // fine takes two half steps
            dt = std::min(dt, dtF);
        }
        return dt;
    }

    void step(Real dt, double t) {
        using Clk = std::chrono::steady_clock;
        auto mark = Clk::now();
        const auto lap = [&](double& acc) {
            const auto now = Clk::now();
            acc += std::chrono::duration<double>(now - mark).count();
            mark = now;
        };

        GridRef c = coarseRef();
        if (cfg_.subcycle && !patches.empty())
            stepSubcycled_(dt, t, lap);
        else
            stepSingleRate_(dt, t, lap);

        restrictFine_();
        lap(timings.restrict_);

        if (++stepCount_ % cfg_.regridEvery == 0) {
            const bool hadPatches = !patches.empty();
            fillPhysicalGhosts(c, t + dt);
            regrid();
            // The cached wave speeds lack a fine-level bound if the pool
            // was empty when they were measured.
            if (!hadPatches && !patches.empty()) haveWave_ = false;
            lap(timings.regrid);
        }
    }

    double totalMass() const {
        double m = 0;
        const GridRef c = coarseRef();
        const double ac = double(c.dx) * c.dy;
        for (int j = 0; j < c.ny; ++j)
            for (int i = 0; i < c.nx; ++i)
                if (!covered(i / cfg_.blockC, j / cfg_.blockC))
                    m += double(c.at(NG + i, NG + j).rho) * ac;
        for (const Patch& p : patches) {
            const GridRef g = patchRef(p);
            const double af = double(g.dx) * g.dy;
            for (int j = NG; j < NG + g.ny; ++j)
                for (int i = NG; i < NG + g.nx; ++i)
                    m += double(g.at(i, j).rho) * af;
        }
        return m;
    }

    std::size_t cellCount() const {
        const GridRef c = coarseRef();
        std::size_t n = std::size_t(c.nx) * c.ny;
        n += patches.size() * std::size_t(nf_) * nf_;
        return n;
    }

    int blockCount() const { return nbx_ * nby_; }
    int fineCells() const { return nf_; }
    int stepCount() const { return stepCount_; }

    // Checkpoint: the wave speeds step() left behind for the next time step
    // (measured inside the step: reducing them again from the saved state
    // gives another last digit, and a restart that is not bit for bit).
    // {valid, sxC, syC, sxF, syF, rhoMin}
    std::array<Real, 6> waveCache() const {
        return {haveWave_ ? Real(1) : Real(0), sxC_, syC_, sxF_, syF_,
                rhoMin_};
    }
    void setWaveCache(const std::array<Real, 6>& w) {
        haveWave_ = w[0] != 0;
        sxC_ = w[1];
        syC_ = w[2];
        sxF_ = w[3];
        syF_ = w[4];
        rhoMin_ = w[5];
    }

    // Rebuild the patch set at the given blocks (checkpoint restart).
    // Patch data is prolongated then expected to be overwritten by the
    // caller; stepCount keeps the regrid cadence in phase.
    void restoreBlocks(const std::vector<std::pair<int, int>>& blocks,
                       int stepCount) {
        for (const Patch& p : patches) freeSlots_.push_back(p.slot);
        patches.clear();
        std::fill(blockOf_.begin(), blockOf_.end(), -1);
        for (const auto& [bi, bj] : blocks) {
            patches.push_back(makePatch_(bi, bj));
            blockOf_[std::size_t(bj) * nbx_ + bi] = int(patches.size()) - 1;
        }
        auto* slots = static_cast<std::uint32_t*>(slotsBuf_->contents());
        for (std::size_t k = 0; k < patches.size(); ++k)
            slots[k] = std::uint32_t(patches[k].slot);
        stepCount_ = stepCount;
        haveWave_ = false; // dt must be re-reduced from the loaded state
    }

    void regrid() {
        const GridRef c = coarseRef();
        const int nx = c.nx, ny = c.ny, bc = cfg_.blockC;

        std::vector<std::uint8_t> tag(std::size_t(nx) * ny, 0);
        parallelFor(std::size_t(ny), [&](std::size_t row) {
            const int j = int(row);
            for (int i = 0; i < nx; ++i) {
                const int ip = std::min(i + 1, nx - 1),
                          im = std::max(i - 1, 0);
                const int jp = std::min(j + 1, ny - 1),
                          jm = std::max(j - 1, 0);
                const Real r0 = c.at(NG + i, NG + j).rho;
                const Real ex = std::fabs(c.at(NG + ip, NG + j).rho -
                                          c.at(NG + im, NG + j).rho);
                const Real ey = std::fabs(c.at(NG + i, NG + jp).rho -
                                          c.at(NG + i, NG + jm).rho);
                // (gradient criteria: inside the refinement box only)
                const bool inBox =
                    cfg_.inTagBox(c.xc(NG + i), c.yc(NG + j));
                bool t = inBox && std::max(ex, ey) / r0 > cfg_.tagThreshold;
                if (inBox && !t && cfg_.tagVelocity > 0) {
                    const auto uOf = [&](int a, int b) {
                        const Cons& q = c.at(NG + a, NG + b);
                        return q.mx / std::max(q.rho, RHO_FLOOR);
                    };
                    const auto vOf = [&](int a, int b) {
                        const Cons& q = c.at(NG + a, NG + b);
                        return q.my / std::max(q.rho, RHO_FLOOR);
                    };
                    const Real du = std::max(
                        std::fabs(uOf(ip, j) - uOf(im, j)),
                        std::fabs(uOf(i, jp) - uOf(i, jm)));
                    const Real dv = std::max(
                        std::fabs(vOf(ip, j) - vOf(im, j)),
                        std::fabs(vOf(i, jp) - vOf(i, jm)));
                    const Real c0 =
                        soundSpeed(toPrim(c.at(NG + i, NG + j)));
                    t = std::max(du, dv) / c0 > cfg_.tagVelocity;
                }
                // Immersed boundary: tag fluid cells touching a solid so
                // the body surface gets refined (unless AMR is disabled).
                if (!t && !coarseSolidMask_.empty() &&
                    cfg_.tagThreshold < Real(1e29) &&
                    !solCoarse_(NG + i, NG + j) &&
                    (solCoarse_(NG + ip, NG + j) ||
                     solCoarse_(NG + im, NG + j) ||
                     solCoarse_(NG + i, NG + jp) ||
                     solCoarse_(NG + i, NG + jm)))
                    t = true;
                tag[std::size_t(j) * nx + i] = t;
            }
        });

        std::vector<std::uint8_t> want(std::size_t(nbx_) * nby_, 0);
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                if (!tag[std::size_t(j) * nx + i]) continue;
                // dilation by 2 folded into the block mapping
                for (int b = std::max(j - 2, 0);
                     b <= std::min(j + 2, ny - 1); ++b)
                    for (int a = std::max(i - 2, 0);
                         a <= std::min(i + 2, nx - 1); ++a)
                        want[std::size_t(b / bc) * nbx_ + a / bc] = 1;
            }

        std::vector<Patch> next;
        std::vector<int> nextOf(std::size_t(nbx_) * nby_, -1);
        // Free removed blocks first so their slots are reusable below.
        for (const Patch& p : patches)
            if (!want[std::size_t(p.bj) * nbx_ + p.bi])
                freeSlots_.push_back(p.slot);
        for (int bj = 0; bj < nby_; ++bj)
            for (int bi = 0; bi < nbx_; ++bi) {
                if (!want[std::size_t(bj) * nbx_ + bi]) continue;
                const int old = blockOf_[std::size_t(bj) * nbx_ + bi];
                if (old >= 0) {
                    next.push_back(patches[old]);
                } else {
                    next.push_back(makePatch_(bi, bj));
                }
                nextOf[std::size_t(bj) * nbx_ + bi] = int(next.size()) - 1;
            }
        patches = std::move(next);
        blockOf_ = std::move(nextOf);

        auto* slots = static_cast<std::uint32_t*>(slotsBuf_->contents());
        for (std::size_t k = 0; k < patches.size(); ++k)
            slots[k] = std::uint32_t(patches[k].slot);
    }

private:
    Real dxc_() const { return coarseRef().dx; }
    Real dyc_() const { return coarseRef().dy; }

    // --- immersed-solid mask helpers (mirror Amr2) ---
    bool solCoarse_(int i, int j) const {
        return !coarseSolidMask_.empty() &&
               maskBody(coarseSolidMask_[std::size_t(j) * ctotx_ + i]);
    }
    const std::uint8_t* psolid_(const Patch& p) const {
        return masked_() ? static_cast<const std::uint8_t*>(
                             smaskP_->contents()) +
                             std::size_t(p.slot) * stride_
                       : nullptr;
    }
    // Sample the mask onto the coarse grid: CPU mirror (for restriction /
    // reflux / prolong / tagging) AND the GPU buffer (for the coarse step).
    void buildCoarseSolid_() {
        if (!masked_()) { coarseSolidMask_.clear(); return; }
        GridRef c = coarseRef();
        coarseSolidMask_.assign(std::size_t(ctotx_) * ctoty_, 0);
        auto* gpu = coarse_.solidData();
        for (int j = 0; j < ctoty_; ++j)
            for (int i = 0; i < ctotx_; ++i) {
                const std::uint8_t s = maskAt_(c.xc(i), c.yc(j));
                coarseSolidMask_[std::size_t(j) * ctotx_ + i] = s;
                gpu[std::size_t(j) * ctotx_ + i] = s;
            }
    }
    // Sample the mask onto a patch's pool slot (ghosts included).
    void buildPatchSolid_(const Patch& p) {
        if (!masked_()) return;
        GridRef g = patchRef(p);
        auto* m = static_cast<std::uint8_t*>(smaskP_->contents()) +
                  std::size_t(p.slot) * stride_;
        for (int j = 0; j < g.toty(); ++j)
            for (int i = 0; i < g.totx(); ++i)
                m[std::size_t(j) * pTot_ + i] = maskAt_(g.xc(i), g.yc(j));
    }

    void fillAllPatchGhosts_(double t, Real theta) {
        parallelFor(patches.size(), [&](std::size_t k) {
            const Patch& p = patches[k];
            fillPatchGhosts_(p, theta);
            if (fillPatchPhysical)
                if (const unsigned sides = domainSides(p)) {
                    GridRef g = patchRef(p);
                    fillPatchPhysical(g, t, sides);
                }
        });
    }

    void encodePoolStep_(MTL::CommandBuffer* cmd, Real dt) const {
        encodePool_(cmd, predictorP_, {qP_, xLP_, xRP_, yBP_, yTP_, smaskP_},
                    dt, pTot_ - 2, pTot_ - 2, 1, 1);
        encodePool_(cmd, fluxXP_, {xLP_, xRP_, qP_, FxP_, smaskP_}, dt,
                    nf_ + 1, nf_, NG - 1, NG);
        encodePool_(cmd, fluxYP_, {yBP_, yTP_, qP_, FyP_, smaskP_}, dt, nf_,
                    nf_ + 1, NG, NG - 1);
        encodePool_(cmd, updateP_, {qP_, FxP_, FyP_, smaskP_}, dt, nf_, nf_,
                    NG, NG);
    }

    void zeroWaveAll_() {
        coarse_.zeroWave();
        auto* smp = static_cast<std::uint32_t*>(smaxP_->contents());
        smp[0] = smp[1] = 0;
        smp[2] = std::bit_cast<std::uint32_t>(
            std::numeric_limits<float>::max());
    }

    template <class Lap>
    void stepSingleRate_(Real dt, double t, Lap&& lap) {
        GridRef c = coarseRef();
        fillPhysicalGhosts(c, t);
        fillAllPatchGhosts_(t, Real(-1));
        lap(timings.ghost);

        // GPU: coarse + all patches + next-step wave reduction, one
        // command buffer, one sync.
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        coarse_.encodeStep(cmd, dt);
        if (!patches.empty()) encodePoolStep_(cmd, dt);
        zeroWaveAll_();
        encodeWaveAll_(cmd); // hazard tracking runs it after the updates
        cmd->commit();
        cmd->waitUntilCompleted();
        readWave_(); // post-step speeds; regrid below only prolongates
                     // coarse data, so they remain a valid dt bound
        lap(timings.gpu);

        if (cfg_.reflux)
            for (const Patch& p : patches) {
                refluxCoarse_(p, dt);
                refluxFine_(p, dt);
            }
        lap(timings.reflux);
    }

    // Berger-Colella subcycling: coarse and fine substep 1 share the
    // first submission (independent buffers), substep 2 rides with the
    // wave reduction — still two syncs per coarse step, half the coarse
    // work of two single-rate steps.
    template <class Lap>
    void stepSubcycled_(Real dtC, double t, Lap&& lap) {
        const Real dtF = dtC / 2;
        GridRef c = coarseRef();

        coarseOld_.assign(c.q, c.q + std::size_t(c.totx()) * c.toty());
        fillPhysicalGhosts(c, t);
        fillAllPatchGhosts_(t, Real(-1)); // substep 1 ghosts at t^n
        lap(timings.ghost);

        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        coarse_.encodeStep(cmd, dtC);
        encodePoolStep_(cmd, dtF); // substep 1
        cmd->commit();
        cmd->waitUntilCompleted();
        // t^{n+1} coarse copy for the substep-2 ghosts, before reflux
        coarseNew_.assign(c.q, c.q + std::size_t(c.totx()) * c.toty());
        lap(timings.gpu);

        if (cfg_.reflux)
            for (const Patch& p : patches) {
                refluxCoarse_(p, dtC);
                refluxFine_(p, dtF);
            }
        lap(timings.reflux);

        // Substep 2 ghosts: siblings are current, coarse prolongation
        // blends t^n and t^{n+1} at the half time.
        fillAllPatchGhosts_(t + dtF, Real(0.5));
        lap(timings.ghost);

        cmd = ctx_.queue()->commandBuffer();
        encodePoolStep_(cmd, dtF); // substep 2
        zeroWaveAll_();
        encodeWaveAll_(cmd);
        cmd->commit();
        cmd->waitUntilCompleted();
        readWave_();
        lap(timings.gpu);

        if (cfg_.reflux)
            for (const Patch& p : patches) refluxFine_(p, dtF);
        lap(timings.reflux);
    }

    void encodeWaveAll_(MTL::CommandBuffer* cmd) const {
        coarse_.encodeWave(cmd);
        if (!patches.empty())
            encodePool_(cmd, waveP_, {qP_, smaxP_}, 0, nf_, nf_, NG, NG);
    }

    void readWave_() {
        const auto [sx, sy] = coarse_.waveSpeeds();
        sxC_ = sx;
        syC_ = sy;
        rhoMin_ = coarse_.rhoMin();
        const auto* smp =
            static_cast<const std::uint32_t*>(smaxP_->contents());
        sxF_ = patches.empty() ? Real(0) : std::bit_cast<float>(smp[0]);
        syF_ = patches.empty() ? Real(0) : std::bit_cast<float>(smp[1]);
        if (!patches.empty())
            rhoMin_ = std::min(rhoMin_, std::bit_cast<float>(smp[2]));
        haveWave_ = true;
    }

    void encodePool_(MTL::CommandBuffer* cmd,
                     MTL::ComputePipelineState* pso,
                     std::initializer_list<MTL::Buffer*> bufs, Real dt,
                     int w, int h, int, int) const {
        const float kT = cfg_.mu > 0
            ? cfg_.mu * GAMMA / ((GAMMA - 1) * PRANDTL)
            : 0;
        Euler2DGpu::Params p{pTot_, pTot_,  nf_, nf_,
                             dxc_() / 2, dyc_() / 2, dt, stride_,
                             cfg_.mu, kT, cfg_.gx, cfg_.gy};
        p.setBodyWalls(cfg_.bodyWalls);
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        int slot = 0;
        for (MTL::Buffer* b : bufs) enc->setBuffer(b, 0, slot++);
        enc->setBytes(&p, sizeof(p), slot++);
        enc->setBuffer(slotsBuf_, 0, slot);
        enc->dispatchThreads(MTL::Size(w, h, patches.size()),
                             MTL::Size(8, 8, 1));
        enc->endEncoding();
    }

    Patch makePatch_(int bi, int bj) {
        assert(!freeSlots_.empty());
        const int slot = freeSlots_.back();
        freeSlots_.pop_back();
        Patch p{bi, bj, bi * cfg_.blockC, bj * cfg_.blockC, slot};
        GridRef g = patchRef(p);
        for (int j = NG; j < NG + nf_; ++j)
            for (int i = NG; i < NG + nf_; ++i) {
                const int gfi = 2 * p.ci0 + (i - NG);
                const int gfj = 2 * p.cj0 + (j - NG);
                g.at(i, j) = prolong_(gfi / 2, gfj / 2, gfi & 1, gfj & 1);
            }
        buildPatchSolid_(p);
        return p;
    }

    // Coarse value at (I, J): current state, or the theta-blend between
    // the saved t^n copy and the current state (subcycled ghosts).
    // The t^{n+1} side of the blend is a copy taken BEFORE reflux (the live
    // state has lost its coarse flux along the seams; cf. Amr2::coarseAt_).
    Cons coarseAt_(const GridRef& c, int I, int J, Real theta) const {
        if (theta < 0) return c.at(I, J);
        const std::size_t id = c.idx(I, J);
        return (1 - theta) * coarseOld_[id] + theta * coarseNew_[id];
    }

    Cons prolong_(int ci, int cj, int ox, int oy,
                  Real theta = Real(-1)) const {
        const GridRef c = coarseRef();
        const int I = NG + ci, J = NG + cj;
        const Cons q0 = coarseAt_(c, I, J, theta);
        // Near a solid, drop to piecewise-constant in the affected
        // direction: a frozen solid neighbour must not feed the slope.
        const bool sX = solCoarse_(I - 1, J) || solCoarse_(I + 1, J);
        const bool sY = solCoarse_(I, J - 1) || solCoarse_(I, J + 1);
        const Cons dqx = sX ? Cons{0, 0, 0, 0}
                            : limitedSlope(coarseAt_(c, I - 1, J, theta), q0,
                                           coarseAt_(c, I + 1, J, theta));
        const Cons dqy = sY ? Cons{0, 0, 0, 0}
                            : limitedSlope(coarseAt_(c, I, J - 1, theta), q0,
                                           coarseAt_(c, I, J + 1, theta));
        const Real sx = ox ? Real(0.25) : Real(-0.25);
        const Real sy = oy ? Real(0.25) : Real(-0.25);
        return q0 + sx * dqx + sy * dqy;
    }

    void fillPatchGhosts_(const Patch& p, Real theta = Real(-1)) const {
        GridRef g = patchRef(p);
        const GridRef c = coarseRef();
        const int nxf = 2 * c.nx, nyf = 2 * c.ny;

        const auto fillCell = [&](int i, int j) {
            int gfi = 2 * p.ci0 + (i - NG);
            int gfj = 2 * p.cj0 + (j - NG);
            // Periodic wrap: the cell beyond the seam lives on the other
            // side (sibling copy or interior prolongation).
            if (cfg_.periodicX) gfi = (gfi % nxf + nxf) % nxf;
            if (cfg_.periodicY) gfj = (gfj % nyf + nyf) % nyf;

            if (gfi >= 0 && gfi < nxf && gfj >= 0 && gfj < nyf) {
                const int bi = gfi / (2 * cfg_.blockC);
                const int bj = gfj / (2 * cfg_.blockC);
                const int pi = blockOf_[std::size_t(bj) * nbx_ + bi];
                if (pi >= 0) {
                    const GridRef s = patchRef(patches[pi]);
                    g.at(i, j) = s.at(NG + gfi - 2 * patches[pi].ci0,
                                      NG + gfj - 2 * patches[pi].cj0);
                    return;
                }
            }
            const int ci = (gfi >= 0) ? gfi / 2 : (gfi - 1) / 2;
            const int cj = (gfj >= 0) ? gfj / 2 : (gfj - 1) / 2;
            g.at(i, j) =
                prolong_(ci, cj, gfi - 2 * ci, gfj - 2 * cj, theta);
        };

        // Ghost bands only (bottom/top full width, then side strips).
        for (int j = 0; j < NG; ++j)
            for (int i = 0; i < g.totx(); ++i) fillCell(i, j);
        for (int j = NG + nf_; j < g.toty(); ++j)
            for (int i = 0; i < g.totx(); ++i) fillCell(i, j);
        for (int j = NG; j < NG + nf_; ++j) {
            for (int i = 0; i < NG; ++i) fillCell(i, j);
            for (int i = NG + nf_; i < g.totx(); ++i) fillCell(i, j);
        }
    }

    // Neighbour-side geometry for refluxing, with periodic wrap (mirrors
    // Amr2). ok=false: physical boundary, no coarse-fine face there.
    struct SideNb {
        bool ok;
        int block, cell;
    };
    SideNb leftNb_(const Patch& p) const {
        if (p.bi > 0) return {true, p.bi - 1, p.ci0 - 1};
        return cfg_.periodicX ? SideNb{true, nbx_ - 1, coarseRef().nx - 1}
                              : SideNb{false, 0, 0};
    }
    SideNb rightNb_(const Patch& p) const {
        const int bc = cfg_.blockC;
        if (p.bi < nbx_ - 1) return {true, p.bi + 1, p.ci0 + bc};
        return cfg_.periodicX ? SideNb{true, 0, 0} : SideNb{false, 0, 0};
    }
    SideNb bottomNb_(const Patch& p) const {
        if (p.bj > 0) return {true, p.bj - 1, p.cj0 - 1};
        return cfg_.periodicY ? SideNb{true, nby_ - 1, coarseRef().ny - 1}
                              : SideNb{false, 0, 0};
    }
    SideNb topNb_(const Patch& p) const {
        const int bc = cfg_.blockC;
        if (p.bj < nby_ - 1) return {true, p.bj + 1, p.cj0 + bc};
        return cfg_.periodicY ? SideNb{true, 0, 0} : SideNb{false, 0, 0};
    }

    // Refluxing split as in Amr2: refluxCoarse_ backs the coarse flux out
    // of uncovered neighbours, refluxFine_ applies one substep's fine flux
    // (read straight from the pool buffers).
    void refluxCoarse_(const Patch& p, Real dt) {
        GridRef c = coarseRef();
        const int bc = cfg_.blockC;
        const Real lx = dt / c.dx, ly = dt / c.dy;
        const int ctx = c.totx();
        const Cons* fxC = coarse_.fx();
        const Cons* fyC = coarse_.fy();
        const auto cid = [&](int i, int j) { return j * ctx + i; };

        // A solid uncovered neighbour is frozen — never reflux into it.
        if (const SideNb n = leftNb_(p); n.ok && !covered(n.block, p.bj))
            for (int r = 0; r < bc; ++r) {
                if (solCoarse_(NG + n.cell, NG + p.cj0 + r)) continue;
                c.at(NG + n.cell, NG + p.cj0 + r) +=
                    lx * fxC[cid(NG + n.cell, NG + p.cj0 + r)];
            }
        if (const SideNb n = rightNb_(p); n.ok && !covered(n.block, p.bj))
            for (int r = 0; r < bc; ++r) {
                if (solCoarse_(NG + n.cell, NG + p.cj0 + r)) continue;
                c.at(NG + n.cell, NG + p.cj0 + r) -=
                    lx * fxC[cid(NG + n.cell - 1, NG + p.cj0 + r)];
            }
        if (const SideNb n = bottomNb_(p); n.ok && !covered(p.bi, n.block))
            for (int r = 0; r < bc; ++r) {
                if (solCoarse_(NG + p.ci0 + r, NG + n.cell)) continue;
                c.at(NG + p.ci0 + r, NG + n.cell) +=
                    ly * fyC[cid(NG + p.ci0 + r, NG + n.cell)];
            }
        if (const SideNb n = topNb_(p); n.ok && !covered(p.bi, n.block))
            for (int r = 0; r < bc; ++r) {
                if (solCoarse_(NG + p.ci0 + r, NG + n.cell)) continue;
                c.at(NG + p.ci0 + r, NG + n.cell) -=
                    ly * fyC[cid(NG + p.ci0 + r, NG + n.cell - 1)];
            }
    }

    void refluxFine_(const Patch& p, Real dt) {
        GridRef c = coarseRef();
        const int bc = cfg_.blockC;
        const Real lx = dt / c.dx, ly = dt / c.dy;
        const Cons* fxF = static_cast<const Cons*>(FxP_->contents()) +
                          std::size_t(p.slot) * stride_;
        const Cons* fyF = static_cast<const Cons*>(FyP_->contents()) +
                          std::size_t(p.slot) * stride_;
        const auto fid = [&](int i, int j) { return j * pTot_ + i; };

        if (const SideNb n = leftNb_(p); n.ok && !covered(n.block, p.bj))
            for (int r = 0; r < bc; ++r) {
                if (solCoarse_(NG + n.cell, NG + p.cj0 + r)) continue;
                const Cons ff =
                    Real(0.5) * (fxF[fid(NG - 1, NG + 2 * r)] +
                                 fxF[fid(NG - 1, NG + 2 * r + 1)]);
                c.at(NG + n.cell, NG + p.cj0 + r) -= lx * ff;
            }
        if (const SideNb n = rightNb_(p); n.ok && !covered(n.block, p.bj))
            for (int r = 0; r < bc; ++r) {
                if (solCoarse_(NG + n.cell, NG + p.cj0 + r)) continue;
                const Cons ff =
                    Real(0.5) * (fxF[fid(NG + nf_ - 1, NG + 2 * r)] +
                                 fxF[fid(NG + nf_ - 1, NG + 2 * r + 1)]);
                c.at(NG + n.cell, NG + p.cj0 + r) += lx * ff;
            }
        if (const SideNb n = bottomNb_(p); n.ok && !covered(p.bi, n.block))
            for (int r = 0; r < bc; ++r) {
                if (solCoarse_(NG + p.ci0 + r, NG + n.cell)) continue;
                const Cons ff =
                    Real(0.5) * (fyF[fid(NG + 2 * r, NG - 1)] +
                                 fyF[fid(NG + 2 * r + 1, NG - 1)]);
                c.at(NG + p.ci0 + r, NG + n.cell) -= ly * ff;
            }
        if (const SideNb n = topNb_(p); n.ok && !covered(p.bi, n.block))
            for (int r = 0; r < bc; ++r) {
                if (solCoarse_(NG + p.ci0 + r, NG + n.cell)) continue;
                const Cons ff =
                    Real(0.5) * (fyF[fid(NG + 2 * r, NG + nf_ - 1)] +
                                 fyF[fid(NG + 2 * r + 1, NG + nf_ - 1)]);
                c.at(NG + p.ci0 + r, NG + n.cell) += ly * ff;
            }
    }

    // Patches cover disjoint coarse blocks: parallel-safe. With an
    // immersed mask: solid coarse cells stay frozen, and only the FLUID
    // fine children contribute (mirrors Amr2).
    void restrictFine_() {
        GridRef c = coarseRef();
        parallelFor(patches.size(), [&](std::size_t k) {
            const Patch& p = patches[k];
            const GridRef g = patchRef(p);
            const std::uint8_t* ps = psolid_(p);
            for (int b = 0; b < cfg_.blockC; ++b)
                for (int a = 0; a < cfg_.blockC; ++a) {
                    const int ci = NG + p.ci0 + a, cj = NG + p.cj0 + b;
                    if (solCoarse_(ci, cj)) continue; // solid: frozen
                    const int fi = NG + 2 * a, fj = NG + 2 * b;
                    if (!ps) {
                        c.at(ci, cj) =
                            Real(0.25) * (g.at(fi, fj) + g.at(fi + 1, fj) +
                                          g.at(fi, fj + 1) +
                                          g.at(fi + 1, fj + 1));
                        continue;
                    }
                    Cons sum{0, 0, 0, 0};
                    int n = 0;
                    for (int dj = 0; dj < 2; ++dj)
                        for (int di = 0; di < 2; ++di) {
                            if (ps[g.idx(fi + di, fj + dj)]) continue;
                            sum += g.at(fi + di, fj + dj);
                            ++n;
                        }
                    if (n > 0) c.at(ci, cj) = (Real(1) / n) * sum;
                }
        });
    }

    MetalContext& ctx_;
    AmrConfig cfg_;
    Real x0_, y0_;
    Euler2DGpu coarse_;
    int nbx_, nby_, nf_ = 0, pTot_ = 0, stride_ = 0, capacity_ = 0;
    int ctotx_ = 0, ctoty_ = 0; // coarse grid dims incl. ghosts
    std::vector<std::uint8_t> coarseSolidMask_; // CPU mirror (empty = none)
    std::vector<int> blockOf_;
    std::vector<int> freeSlots_;
    std::vector<Cons> coarseOld_; // coarse t^n copy (subcycled ghosts)
    std::vector<Cons> coarseNew_; // coarse t^{n+1} copy, before reflux
    int stepCount_ = 0;
    bool haveWave_ = false;
    Real sxC_ = 0, syC_ = 0, sxF_ = 0, syF_ = 0;
    Real rhoMin_ = Real(1);

    MTL::Library* lib_ = nullptr;
    MTL::ComputePipelineState *predictorP_ = nullptr, *fluxXP_ = nullptr,
                              *fluxYP_ = nullptr, *updateP_ = nullptr,
                              *waveP_ = nullptr;
    MTL::Buffer *qP_ = nullptr, *xLP_ = nullptr, *xRP_ = nullptr,
                *yBP_ = nullptr, *yTP_ = nullptr, *FxP_ = nullptr,
                *FyP_ = nullptr, *smaxP_ = nullptr, *slotsBuf_ = nullptr;
    MTL::Buffer* smaskP_ = nullptr; // pooled solid mask (capacity*stride)
};

} // namespace mm
