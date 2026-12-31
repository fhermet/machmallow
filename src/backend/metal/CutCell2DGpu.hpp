#pragma once

// GPU (Metal) 1st-order cut-cell step, the embedded-boundary analogue of
// Euler2DGpu. Conserved state lives in a shared buffer (CPU fills ghosts / does
// I-O on the same memory). The embedded geometry (per-cell moments) is uploaded
// once via setGeometry(). One step = five kernels: aperture-weighted x/y face
// fluxes, conservative divergence D^c, hybrid divergence + gathered flux
// redistribution, positivity-floored update. Validated in lock-step against the
// CPU cutCellStepFluxed oracle.

#include "backend/metal/MetalContext.hpp"
#include "core/Boundary.hpp"
#include "core/Grid.hpp"
#include "geometry/CutCell.hpp"
#include "physics/TwoGas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <functional>
#include <vector>

namespace mm {

class CutCell2DGpu {
public:
    // Per-cell EB moments, matching struct CCMom in cutcell.metal.
    struct CCMom {
        float vol = 1;
        float apXhi = 1, apYhi = 1;
        float ebArea = 0, ebnx = 0, ebny = 0;
        float pad0 = 0, pad1 = 0;
        float wkind = 0, wval = 0; // thermal option of the wall (1: T, 2: flux)
    };
    struct Params {
        std::int32_t tx, ty, nx, ny;
        float dx, dy, dt;
        std::int32_t stride; // cells per pool slot (0 = plain)
        float mu = 0, kT = 0; // viscosity + heat conductivity (0 = inviscid)
        std::uint32_t tight = 0; // plain grid: sides that are tight walls
    };

    // Enable the viscous (Stokes/Fourier + no-slip EB) terms in the 2nd-order
    // path. kT = mu*GAMMA/((GAMMA-1)*Pr) (pass heatConductivity(mu)).
    void setViscosity(Real mu, Real kT) { mu_ = mu; kT_ = kT; }
    // two gases with their own viscosity, Prandtl number and gas constant
    // (moving two-gas kernels)
    void setTransport(const GasTransport& tr) { tr_ = tr; trOn_ = true; }
    // Moving path: WENO5 states on the faces away from the bodies (mirror
    // of the `weno` argument of moving::rate / rateG). The flux kernels
    // come from a library of their own, compiled with MV_WENO: those of
    // the 2nd-order scheme are left as they are, bit for bit. To be called
    // once the moving path (and the species) are enabled.
    void setWeno() {
        if (!libW_)
            libW_ = ctx_.compileLibrary("cutcell.metal", "#define MV_WENO 1\n");
        for (int k = 0; k < 2; ++k) {
            const std::string sfx = k ? "_pool" : "";
            const auto swap = [&](MTL::ComputePipelineState*& pso,
                                  const char* name) {
                if (!pso) return;
                pso->release();
                pso = ctx_.makePipeline(libW_, (name + sfx).c_str());
            };
            swap(mv_[k].fluxX, "mv_flux_x");
            swap(mv_[k].fluxY, "mv_flux_y");
            swap(sp_[k].flux, "mv_flux_g");
        }
    }
    // Sides of the plain grid (mm::Side bits) that are tight walls: their
    // faces get the wall flux (2nd-order path). A pool slot carries them in
    // its side mask (setPoolSides, withTightSides); the moving path in the
    // side mask given to packMoving.
    void setTightSides(unsigned tight) { tight_ = tight; }

    CutCell2DGpu(MetalContext& ctx, int nx, int ny, Real dx, Real dy)
        : ctx_(ctx), nx_(nx), ny_(ny), tx_(nx + 2 * NG), ty_(ny + 2 * NG),
          dx_(dx), dy_(dy) {
        lib_ = ctx.compileLibrary("cutcell.metal");
        fluxX_ = ctx.makePipeline(lib_, "cc_flux_x");
        fluxY_ = ctx.makePipeline(lib_, "cc_flux_y");
        dc_ = ctx.makePipeline(lib_, "cc_dc");
        hybrid_ = ctx.makePipeline(lib_, "cc_hybrid");
        update_ = ctx.makePipeline(lib_, "cc_update");
        const std::size_t n = std::size_t(tx_) * ty_;
        const auto mk4 = [&] {
            return ctx.device()->newBuffer(n * sizeof(Cons),
                                           MTL::ResourceStorageModeShared);
        };
        q_ = mk4(); Fx_ = mk4(); Fy_ = mk4(); Dc_ = mk4(); D_ = mk4();
        geo_ = ctx.device()->newBuffer(n * sizeof(CCMom),
                                       MTL::ResourceStorageModeShared);
        auto* g = static_cast<CCMom*>(geo_->contents());
        for (std::size_t k = 0; k < n; ++k) g[k] = CCMom{}; // default full
    }
    ~CutCell2DGpu() {
        for (MTL::Buffer* b : {q_, Fx_, Fy_, Dc_, D_, geo_}) b->release();
        for (MTL::Buffer* b : {qP_, FxP_, FyP_, DcP_, DP_, geoP_, slots_})
            if (b) b->release();
        for (MTL::Buffer* b : {Gdx_, Gdy_, qn_, GdxP_, GdyP_, qnP_})
            if (b) b->release();
        for (MTL::ComputePipelineState* p :
             {fluxX_, fluxY_, dc_, hybrid_, update_})
            p->release();
        for (MTL::ComputePipelineState* p :
             {fluxXP_, fluxYP_, dcP_, hybridP_, updateP_})
            if (p) p->release();
        for (MTL::ComputePipelineState* p :
             {grad_, fluxXo2_, fluxYo2_, dcO2_, rk2_})
            if (p) p->release();
        for (MTL::ComputePipelineState* p :
             {gradP_, fluxXo2P_, fluxYo2P_, dcO2P_, rk2P_})
            if (p) p->release();
        for (MTL::ComputePipelineState* p : {mvInjPso_, mvInjGPso_})
            if (p) p->release();
        for (int k = 0; k < 2; ++k) {
            for (MTL::Buffer* b : {mv_[k].M, mv_[k].dUa, mv_[k].dUb,
                                   mv_[k].extra})
                if (b) b->release();
            if (inj_[k].buf) inj_[k].buf->release();
            for (MTL::ComputePipelineState* p :
                 {mv_[k].grad, mv_[k].fluxX, mv_[k].fluxY, mv_[k].du,
                  mv_[k].dc, mv_[k].hybrid, mv_[k].apply})
                if (p) p->release();
            for (MTL::Buffer* b :
                 {sp_[k].S, sp_[k].Sn, sp_[k].dSa, sp_[k].dSb, sp_[k].DcS,
                  sp_[k].DS, sp_[k].extraS, sp_[k].FSx, sp_[k].FSy,
                  sp_[k].f1Sx, sp_[k].f1Sy})
                if (b) b->release();
            for (MTL::ComputePipelineState* p :
                 {sp_[k].grad, sp_[k].flux, sp_[k].du, sp_[k].apply,
                  sp_[k].dc})
                if (p) p->release();
        }
        if (libW_) libW_->release();
        lib_->release();
    }
    CutCell2DGpu(const CutCell2DGpu&) = delete;
    CutCell2DGpu& operator=(const CutCell2DGpu&) = delete;

    Cons* data() { return static_cast<Cons*>(q_->contents()); }
    GridRef ref(Real x0, Real y0) {
        return GridRef{nx_, ny_, x0, y0, dx_, dy_, data()};
    }

    // Upload the embedded-boundary geometry (tx*ty cells, ghosts included).
    // (x0,y0) is the grid origin used to build G: pad0/pad1 store the EB
    // centroid offset from the cell centre (for 2nd-order EB reconstruction),
    // which is origin-independent, so the default 0 suffices at 1st order.
    void setGeometry(const cutcell::Geometry& G, Real x0 = 0, Real y0 = 0) {
        auto* g = static_cast<CCMom*>(geo_->contents());
        for (int j = 0; j < ty_; ++j)
            for (int i = 0; i < tx_; ++i) {
                const CellMoments& m = G.at(i, j);
                CCMom c;
                c.vol = float(m.vol);
                c.apXhi = float(m.apXhi);
                c.apYhi = float(m.apYhi);
                c.ebArea = float(m.eb.area);
                c.ebnx = float(m.eb.nx);
                c.ebny = float(m.eb.ny);
                const Real xc = x0 + (Real(i - NG) + Real(0.5)) * dx_;
                const Real yc = y0 + (Real(j - NG) + Real(0.5)) * dy_;
                c.pad0 = float(m.eb.cx - xc);
                c.pad1 = float(m.eb.cy - yc);
                c.wkind = float(m.eb.wall.kind);
                c.wval = float(m.eb.wall.value);
                g[std::size_t(j) * tx_ + i] = c;
            }
    }

    // One 1st-order forward-Euler cut-cell step. Ghosts filled by the caller.
    void step(Real dt) {
        const Params p{tx_, ty_, nx_, ny_, float(dx_), float(dy_),
                       float(dt), 0};
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encode(cmd, fluxX_, {q_, geo_, Fx_}, p, nx_ + 1, ny_);
        encode(cmd, fluxY_, {q_, geo_, Fy_}, p, nx_, ny_ + 1);
        encode(cmd, dc_, {q_, geo_, Fx_, Fy_, Dc_}, p, nx_, ny_);
        encode(cmd, hybrid_, {geo_, Dc_, D_}, p, nx_, ny_);
        encode(cmd, update_, {q_, geo_, D_}, p, nx_, ny_);
        cmd->commit();
        cmd->waitUntilCompleted();
    }

    // ---- phase-split single-grid step -----------------------------------
    // For composite AMR use: the caller interleaves CPU cross-patch passes
    // (Dc ghost fill / redistribution scatter) between the GPU phases.
    // dcPhase computes the extensive fluxes (Fx/Fy) and D^c; hybridPhase the
    // hybrid divergence + gathered FRD; updatePhase the floored update.
    void dcPhase() {
        const Params p{tx_, ty_, nx_, ny_, float(dx_), float(dy_), 0, 0};
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encode(cmd, fluxX_, {q_, geo_, Fx_}, p, nx_ + 1, ny_);
        encode(cmd, fluxY_, {q_, geo_, Fy_}, p, nx_, ny_ + 1);
        encode(cmd, dc_, {q_, geo_, Fx_, Fy_, Dc_}, p, nx_, ny_);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    void hybridPhase() {
        const Params p{tx_, ty_, nx_, ny_, float(dx_), float(dy_), 0, 0};
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encode(cmd, hybrid_, {geo_, Dc_, D_}, p, nx_, ny_);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    void updatePhase(Real dt) {
        const Params p{tx_, ty_, nx_, ny_, float(dx_), float(dy_),
                       float(dt), 0};
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encode(cmd, update_, {q_, geo_, D_}, p, nx_, ny_);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    Cons* dcData() { return static_cast<Cons*>(Dc_->contents()); }
    Cons* dData() { return static_cast<Cons*>(D_->contents()); }
    const Cons* fxData() const { return static_cast<Cons*>(Fx_->contents()); }
    const Cons* fyData() const { return static_cast<Cons*>(Fy_->contents()); }

    // ---- 2nd-order single-grid step (SSP-RK2) ----------------------------
    // Enable the 2nd-order path: least-squares gradients + reconstructed face
    // / EB fluxes, advanced with SSP-RK2. Allocates the gradient + t^n buffers.
    void enableO2() {
        grad_ = ctx_.makePipeline(lib_, "cc_grad");
        fluxXo2_ = ctx_.makePipeline(lib_, "cc_flux_x_o2");
        fluxYo2_ = ctx_.makePipeline(lib_, "cc_flux_y_o2");
        dcO2_ = ctx_.makePipeline(lib_, "cc_dc_o2");
        rk2_ = ctx_.makePipeline(lib_, "cc_rk2");
        const std::size_t n = std::size_t(tx_) * ty_;
        const auto mk4 = [&] {
            return ctx_.device()->newBuffer(n * sizeof(Cons),
                                            MTL::ResourceStorageModeShared);
        };
        Gdx_ = mk4(); Gdy_ = mk4(); qn_ = mk4();
    }
    // 2nd-order FRD'd divergence D from the current state (grad -> flux ->
    // D^c -> hybrid). Ghosts filled by the caller.
    // `afterGrad` / `afterDc` (optional): CPU work on the shared buffers
    // between the phases — gradient ghosts, D^c ghosts — as an AMR base grid
    // needs it; each one costs a synchronisation.
    void divO2(const std::function<void()>& afterGrad = {},
               const std::function<void()>& afterDc = {}) {
        const Params p{tx_,  ty_,        nx_,        ny_, float(dx_),
                       float(dy_), 0, 0, float(mu_), float(kT_), tight_};
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        const auto sync = [&](const std::function<void()>& f) {
            if (!f) return;
            cmd->commit();
            cmd->waitUntilCompleted();
            f();
            cmd = ctx_.queue()->commandBuffer();
        };
        encode(cmd, grad_, {q_, geo_, Gdx_, Gdy_}, p, nx_, ny_);
        sync(afterGrad);
        encode(cmd, fluxXo2_, {q_, geo_, Gdx_, Gdy_, Fx_}, p, nx_ + 1, ny_);
        encode(cmd, fluxYo2_, {q_, geo_, Gdx_, Gdy_, Fy_}, p, nx_, ny_ + 1);
        encode(cmd, dcO2_, {q_, geo_, Gdx_, Gdy_, Fx_, Fy_, Dc_}, p, nx_, ny_);
        sync(afterDc);
        encode(cmd, hybrid_, {geo_, Dc_, D_}, p, nx_, ny_);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    Cons* gdxData() { return static_cast<Cons*>(Gdx_->contents()); }
    Cons* gdyData() { return static_cast<Cons*>(Gdy_->contents()); }
    // RK2 stage 1: save q^n, then q <- floor(q + dt D). Call divO2() first.
    void rk2Stage1(Real dt) {
        std::memcpy(qn_->contents(), q_->contents(),
                    std::size_t(tx_) * ty_ * sizeof(Cons));
        const Params p{tx_, ty_, nx_, ny_, float(dx_), float(dy_), float(dt),
                       0};
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encode(cmd, update_, {q_, geo_, D_}, p, nx_, ny_);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    // RK2 stage 2: q <- floor(0.5 q^n + 0.5 (q + dt D)). Call divO2() (from
    // the stage-1 state) first.
    void rk2Stage2(Real dt) {
        const Params p{tx_, ty_, nx_, ny_, float(dx_), float(dy_), float(dt),
                       0};
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encode(cmd, rk2_, {q_, qn_, geo_, D_}, p, nx_, ny_);
        cmd->commit();
        cmd->waitUntilCompleted();
    }

    // ---- pooled multi-patch layout (all slots advanced in one dispatch) ---
    // Every slot holds a full tx*ty grid; the pool kernels select a slot via
    // gid.z -> slots[gid.z]. This is the layout AmrGpu batches its patches in.
    void enablePool(int nSlots) {
        nSlots_ = nSlots;
        fluxXP_ = ctx_.makePipeline(lib_, "cc_flux_x_pool");
        fluxYP_ = ctx_.makePipeline(lib_, "cc_flux_y_pool");
        dcP_ = ctx_.makePipeline(lib_, "cc_dc_pool");
        hybridP_ = ctx_.makePipeline(lib_, "cc_hybrid_pool");
        updateP_ = ctx_.makePipeline(lib_, "cc_update_pool");
        const std::size_t n = std::size_t(tx_) * ty_;
        const auto mk4 = [&](std::size_t m) {
            return ctx_.device()->newBuffer(m * sizeof(Cons),
                                            MTL::ResourceStorageModeShared);
        };
        qP_ = mk4(n * nSlots); FxP_ = mk4(n * nSlots); FyP_ = mk4(n * nSlots);
        DcP_ = mk4(n * nSlots); DP_ = mk4(n * nSlots);
        geoP_ = ctx_.device()->newBuffer(n * nSlots * sizeof(CCMom),
                                         MTL::ResourceStorageModeShared);
        auto* g = static_cast<CCMom*>(geoP_->contents());
        for (std::size_t k = 0; k < n * nSlots; ++k) g[k] = CCMom{};
        slots_ = ctx_.device()->newBuffer(nSlots * sizeof(std::uint32_t),
                                          MTL::ResourceStorageModeShared);
        sides_ = ctx_.device()->newBuffer(nSlots * sizeof(std::uint32_t),
                                          MTL::ResourceStorageModeShared);
        std::memset(sides_->contents(), 0, nSlots * sizeof(std::uint32_t));
    }
    int poolSlots() const { return nSlots_; }
    // Room for `nSlots` slots, more than the pool has: each of its buffers
    // is allocated anew, the slots it holds are kept and the new ones are
    // as enablePool and the enable*Pool that followed left theirs. The
    // addresses taken from the pool before the call are stale after it.
    void growPool(int nSlots) {
        if (nSlots <= nSlots_) return;
        mvFlush(); // nothing of the GPU may be on its way to the old ones
        const std::size_t o = std::size_t(nSlots_), n = std::size_t(nSlots);
        for (MTL::Buffer** b :
             {&qP_, &FxP_, &FyP_, &DcP_, &DP_, &geoP_, &slots_, &sides_,
              &GdxP_, &GdyP_, &qnP_, &mv_[1].M, &mv_[1].Mf, &mv_[1].dUa,
              &mv_[1].dUb, &mv_[1].extra, &f1x_[1], &f1y_[1], &sp_[1].S,
              &sp_[1].Sn, &sp_[1].dSa, &sp_[1].dSb, &sp_[1].DcS, &sp_[1].DS,
              &sp_[1].extraS, &sp_[1].FSx, &sp_[1].FSy, &sp_[1].f1Sx,
              &sp_[1].f1Sy}) {
            if (!*b) continue;
            const std::size_t was = (*b)->length(), per = was / o;
            MTL::Buffer* nb = ctx_.device()->newBuffer(
                per * n, MTL::ResourceStorageModeShared);
            if (!nb)
                throw std::runtime_error(
                    "AMR GPU pool: no memory for " + std::to_string(n) +
                    " patches on one level. Refine less (raise "
                    "amr.tag_threshold) or lower amr.levels.");
            std::memcpy(nb->contents(), (*b)->contents(), was);
            std::memset(static_cast<char*>(nb->contents()) + was, 0,
                        per * n - was);
            (*b)->release();
            *b = nb;
        }
        const std::size_t cells = std::size_t(tx_) * ty_;
        auto* g = static_cast<CCMom*>(geoP_->contents());
        for (std::size_t k = cells * o; k < cells * n; ++k) g[k] = CCMom{};
        nSlots_ = nSlots;
    }
    // Bytes of the pool, all its buffers together.
    std::size_t poolBytes() const {
        std::size_t s = 0;
        for (const MTL::Buffer* b :
             {qP_, FxP_, FyP_, DcP_, DP_, geoP_, slots_, sides_, GdxP_, GdyP_,
              qnP_, mv_[1].M, mv_[1].Mf, mv_[1].dUa, mv_[1].dUb, mv_[1].extra,
              f1x_[1], f1y_[1], sp_[1].S, sp_[1].Sn, sp_[1].dSa, sp_[1].dSb,
              sp_[1].DcS, sp_[1].DS, sp_[1].extraS, sp_[1].FSx, sp_[1].FSy,
              sp_[1].f1Sx, sp_[1].f1Sy})
            if (b) s += b->length();
        return s;
    }
    // Edges of the slot's patch that are physical domain sides (mm::Side
    // bits): the 2nd-order fluxes reconstruct constant there, as the CPU
    // (cutCellDcO2's physSides) — else the interior gradient against the
    // zero-gradient ghost leaks through a wall.
    void setPoolSides(int slot, unsigned sides) {
        static_cast<std::uint32_t*>(sides_->contents())[slot] = sides;
    }
    Cons* poolData(int slot) {
        return static_cast<Cons*>(qP_->contents()) +
               std::size_t(slot) * tx_ * ty_;
    }
    // (x0,y0) is the patch origin used to build G — needed for the EB-centroid
    // offset (pad0/pad1) that 2nd-order reconstruction uses. Origin-independent,
    // so the default 0 is fine at 1st order.
    void setPoolGeometry(int slot, const cutcell::Geometry& G, Real x0 = 0,
                         Real y0 = 0) {
        auto* g = static_cast<CCMom*>(geoP_->contents()) +
                  std::size_t(slot) * tx_ * ty_;
        for (int j = 0; j < ty_; ++j)
            for (int i = 0; i < tx_; ++i) {
                const CellMoments& m = G.at(i, j);
                const Real xc = x0 + (Real(i - NG) + Real(0.5)) * dx_;
                const Real yc = y0 + (Real(j - NG) + Real(0.5)) * dy_;
                g[std::size_t(j) * tx_ + i] =
                    CCMom{float(m.vol), float(m.apXhi), float(m.apYhi),
                          float(m.eb.area), float(m.eb.nx), float(m.eb.ny),
                          float(m.eb.cx - xc), float(m.eb.cy - yc),
                          float(m.eb.wall.kind), float(m.eb.wall.value)};
            }
    }
    // Advance the given slots in one pooled dispatch.
    void stepPool(Real dt, const std::vector<int>& active) {
        setSlots_(active);
        const Params p = poolParams_(dt);
        const int z = int(active.size());
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encodeP(cmd, fluxXP_, {qP_, geoP_, FxP_}, p, nx_ + 1, ny_, z);
        encodeP(cmd, fluxYP_, {qP_, geoP_, FyP_}, p, nx_, ny_ + 1, z);
        encodeP(cmd, dcP_, {qP_, geoP_, FxP_, FyP_, DcP_}, p, nx_, ny_, z);
        encodeP(cmd, hybridP_, {geoP_, DcP_, DP_}, p, nx_, ny_, z);
        encodeP(cmd, updateP_, {qP_, geoP_, DP_}, p, nx_, ny_, z);
        cmd->commit();
        cmd->waitUntilCompleted();
    }

    // ---- phase-split pool step (composite cross-patch FRD on the CPU) ----
    void dcPhasePool(const std::vector<int>& active) {
        setSlots_(active);
        const Params p = poolParams_(0);
        const int z = int(active.size());
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encodeP(cmd, fluxXP_, {qP_, geoP_, FxP_}, p, nx_ + 1, ny_, z);
        encodeP(cmd, fluxYP_, {qP_, geoP_, FyP_}, p, nx_, ny_ + 1, z);
        encodeP(cmd, dcP_, {qP_, geoP_, FxP_, FyP_, DcP_}, p, nx_, ny_, z);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    void hybridPhasePool(const std::vector<int>& active) {
        setSlots_(active);
        const Params p = poolParams_(0);
        const int z = int(active.size());
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encodeP(cmd, hybridP_, {geoP_, DcP_, DP_}, p, nx_, ny_, z);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    void updatePhasePool(Real dt, const std::vector<int>& active) {
        setSlots_(active);
        const Params p = poolParams_(dt);
        const int z = int(active.size());
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encodeP(cmd, updateP_, {qP_, geoP_, DP_}, p, nx_, ny_, z);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    Cons* poolDc(int slot) {
        return static_cast<Cons*>(DcP_->contents()) +
               std::size_t(slot) * tx_ * ty_;
    }
    Cons* poolD(int slot) {
        return static_cast<Cons*>(DP_->contents()) +
               std::size_t(slot) * tx_ * ty_;
    }
    const Cons* poolFx(int slot) const {
        return static_cast<Cons*>(FxP_->contents()) +
               std::size_t(slot) * tx_ * ty_;
    }
    const Cons* poolFy(int slot) const {
        return static_cast<Cons*>(FyP_->contents()) +
               std::size_t(slot) * tx_ * ty_;
    }

    // ---- 2nd-order pooled composite (SSP-RK2) ----------------------------
    // Enable the pooled O2 path: gradient + t^n buffers and pool O2 pipelines.
    // enablePool(nSlots) must have been called first.
    void enableO2Pool() {
        gradP_ = ctx_.makePipeline(lib_, "cc_grad_pool");
        fluxXo2P_ = ctx_.makePipeline(lib_, "cc_flux_x_o2_pool");
        fluxYo2P_ = ctx_.makePipeline(lib_, "cc_flux_y_o2_pool");
        dcO2P_ = ctx_.makePipeline(lib_, "cc_dc_o2_pool");
        rk2P_ = ctx_.makePipeline(lib_, "cc_rk2_pool");
        const std::size_t n = std::size_t(tx_) * ty_ * nSlots_;
        const auto mk4 = [&] {
            return ctx_.device()->newBuffer(n * sizeof(Cons),
                                            MTL::ResourceStorageModeShared);
        };
        GdxP_ = mk4(); GdyP_ = mk4(); qnP_ = mk4();
    }
    // GPU: least-squares gradients for the active slots (interior).
    void gradPhasePool(const std::vector<int>& active) {
        setSlots_(active);
        const Params p = poolParams_(0);
        const int z = int(active.size());
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encodeP(cmd, gradP_, {qP_, geoP_, GdxP_, GdyP_}, p, nx_, ny_, z);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    // GPU: 2nd-order reconstructed fluxes + D^c for the active slots. Call
    // after gradPhasePool and the CPU gradient-ghost exchange.
    void dcO2PhasePool(const std::vector<int>& active) {
        setSlots_(active);
        Params p = poolParams_(0);
        p.mu = float(mu_);
        p.kT = float(kT_);
        const int z = int(active.size());
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encodeP(cmd, fluxXo2P_, {qP_, geoP_, GdxP_, GdyP_, FxP_}, p, nx_ + 1,
                ny_, z, sides_);
        encodeP(cmd, fluxYo2P_, {qP_, geoP_, GdxP_, GdyP_, FyP_}, p, nx_,
                ny_ + 1, z, sides_);
        encodeP(cmd, dcO2P_, {qP_, geoP_, GdxP_, GdyP_, FxP_, FyP_, DcP_}, p,
                nx_, ny_, z);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    // RK2 stage 1: save q^n for the active slots, then q <- floor(q + dt D).
    void rk2Stage1Pool(Real dt, const std::vector<int>& active) {
        for (int s : active) {
            const std::size_t off = std::size_t(s) * tx_ * ty_;
            std::memcpy(static_cast<Cons*>(qnP_->contents()) + off,
                        static_cast<Cons*>(qP_->contents()) + off,
                        std::size_t(tx_) * ty_ * sizeof(Cons));
        }
        updatePhasePool(dt, active);
    }
    // RK2 stage 2: q <- floor(0.5 q^n + 0.5 (q + dt D)) for the active slots.
    void rk2Stage2Pool(Real dt, const std::vector<int>& active) {
        setSlots_(active);
        const Params p = poolParams_(dt);
        const int z = int(active.size());
        MTL::CommandBuffer* cmd = ctx_.queue()->commandBuffer();
        encodeP(cmd, rk2P_, {qP_, qnP_, geoP_, DP_}, p, nx_, ny_, z);
        cmd->commit();
        cmd->waitUntilCompleted();
    }
    Cons* poolGdx(int slot) {
        return static_cast<Cons*>(GdxP_->contents()) +
               std::size_t(slot) * tx_ * ty_;
    }
    Cons* poolGdy(int slot) {
        return static_cast<Cons*>(GdyP_->contents()) +
               std::size_t(slot) * tx_ * ty_;
    }

    // ==== moving cut cells (mirror of solver/CutCellMoving.hpp) =============
    // The CPU packs one MVMom per cell and per (sub)step (packMoving), fills
    // the ghosts, gives a state to the uncovered cells and hands the content
    // of the covered ones over (`extra`); the GPU does the gradients, the
    // fluxes, the extensive rate dU, D^c, the gathered redistribution and the
    // update. `active` = pool slots (nullptr: the plain single grid).
    struct MVMom { // matches struct MVMom in cutcell.metal (64 bytes)
        float k0 = 1, k1 = 1;
        float ax = 1, ay = 1;
        float ebA = 0, nox = 0, noy = 0;
        float wx = 0, wy = 0;
        float cx0 = 0, cy0 = 0, cx1 = 0, cy1 = 0;
        std::int32_t flags = 0;
        float pad0 = 0, pad1 = 0;
    };
    enum : std::int32_t {
        MV_OWN = 1, MV_ALIVE = 2, MV_CUT0 = 4, MV_CUT1 = 8, MV_CONSTX = 16,
        MV_CONSTY = 32, MV_WALLX = 64, MV_WALLY = 128,
        MV_HEATT = 256, MV_HEATQ = 512, // thermal option, value in pad1
        // (flag buffer only) the record is the one of a whole fluid cell
        // that nothing touches: the kernels do not read it (cf. the shader)
        MV_UNIT = 1 << 20
    };
    struct MVParams {
        std::int32_t tx, ty, nx, ny;
        float dx, dy, dt;
        std::int32_t stride, stage, avg;
        float mu = 0, kT = 0;
        float gLo = 0, gHi = 0, sHalf = 0; // two gases (cf. MVP)
        std::int32_t trOn = 0; // the gases have their own properties
        float mu1 = 0, mu2 = 0, mp1 = 0, mp2 = 0, r1 = 1, r2 = 1;
    };

    // Pack a MovingGeometry for the kernels, with the arithmetic of
    // moving::rate: averaged apertures closed where a neighbour never holds
    // fluid, EB vector from their closure. `own`: 1 on the interior and on the
    // ghosts a sibling owns. `physSides`: edges that are physical boundaries.
    // [wi0, wi1] x [wj0, wj1] (cell indices, ghosts included) restricts the
    // pack to a window: the caller guarantees `out` is up to date elsewhere.
    void packMoving(const cutcell::MovingGeometry& G, Real x0, Real y0,
                    const std::uint8_t* own, unsigned physSides, MVMom* out,
                    std::uint32_t* outF, int wi0 = 0, int wi1 = 1 << 30, int wj0 = 0,
                    int wj1 = 1 << 30) const {
        const double tiny = 1e-9;
        const auto alive = [&](int i, int j) {
            return G.g0.at(i, j).vol > Real(1e-9) ||
                   G.g1.at(i, j).vol > Real(1e-9);
        };
        const auto ax = [&](int i, int j) -> Real {
            if (i < 0 || i + 1 >= tx_) return 0;
            if (!alive(i, j) || !alive(i + 1, j)) return 0;
            return G.avg.at(i, j).apXhi;
        };
        const auto ay = [&](int i, int j) -> Real {
            if (j < 0 || j + 1 >= ty_) return 0;
            if (!alive(i, j) || !alive(i, j + 1)) return 0;
            return G.avg.at(i, j).apYhi;
        };
        for (int j = std::max(wj0, 0); j <= std::min(wj1, ty_ - 1); ++j)
            for (int i = std::max(wi0, 0); i <= std::min(wi1, tx_ - 1); ++i) {
                const std::size_t id = std::size_t(j) * tx_ + i;
                MVMom m;
                const CellMoments& a = G.g0.at(i, j);
                const CellMoments& b = G.g1.at(i, j);
                m.k0 = float(a.vol);
                m.k1 = float(b.vol);
                m.ax = float(ax(i, j));
                m.ay = float(ay(i, j));
                m.wx = float(G.wx[id]);
                m.wy = float(G.wy[id]);
                const Real xc = x0 + (Real(i - NG) + Real(0.5)) * dx_;
                const Real yc = y0 + (Real(j - NG) + Real(0.5)) * dy_;
                m.flags = 0;
                if (!G.wall.empty() && G.wall[id].kind != 0) {
                    m.flags |= G.wall[id].kind == 1 ? MV_HEATT : MV_HEATQ;
                    m.pad1 = float(G.wall[id].value);
                }
                if (own[id]) m.flags |= MV_OWN;
                if (alive(i, j)) {
                    m.flags |= MV_ALIVE;
                    const double sx = (double(ax(i, j)) -
                                       double(ax(i - 1, j))) * double(dy_);
                    const double sy = (double(ay(i, j)) -
                                       double(ay(i, j - 1))) * double(dx_);
                    const double A = std::hypot(sx, sy);
                    if (A > tiny * double(dx_)) {
                        m.ebA = float(A);
                        m.nox = float(-sx / A);
                        m.noy = float(-sy / A);
                    }
                }
                const Real tR = Real(1e-9);
                if (a.vol > tR && a.eb.area > tR * dx_) {
                    m.flags |= MV_CUT0;
                    m.cx0 = float(a.eb.cx - xc);
                    m.cy0 = float(a.eb.cy - yc);
                }
                if (b.vol > tR && b.eb.area > tR * dx_) {
                    m.flags |= MV_CUT1;
                    m.cx1 = float(b.eb.cx - xc);
                    m.cy1 = float(b.eb.cy - yc);
                }
                if ((i < NG && (physSides & SideLeft)) ||
                    (i + 1 >= NG + nx_ && (physSides & SideRight)))
                    m.flags |= MV_CONSTX;
                if ((j < NG && (physSides & SideBottom)) ||
                    (j + 1 >= NG + ny_ && (physSides & SideTop)))
                    m.flags |= MV_CONSTY;
                const unsigned tight = physSides >> SideTightShift;
                if ((i < NG && (tight & SideLeft)) ||
                    (i + 1 >= NG + nx_ && (tight & SideRight)))
                    m.flags |= MV_WALLX;
                if ((j < NG && (tight & SideBottom)) ||
                    (j + 1 >= NG + ny_ && (tight & SideTop)))
                    m.flags |= MV_WALLY;
                out[id] = m;
                const bool unit =
                    m.k0 == 1 && m.k1 == 1 && m.ax == 1 && m.ay == 1 &&
                    m.ebA == 0 && m.nox == 0 && m.noy == 0 && m.wx == 0 &&
                    m.wy == 0 && m.cx0 == 0 && m.cy0 == 0 && m.cx1 == 0 &&
                    m.cy1 == 0 && m.pad0 == 0 && m.pad1 == 0;
                outF[id] = std::uint32_t(m.flags) | (unit ? MV_UNIT : 0);
            }
    }

    // Injecting cells of a step for mv_inject (matches struct MVInj in
    // cutcell.metal, 48 bytes), with the arithmetic of moving::injectWith:
    // injecting vector, then what is left of the closure EB vector once the
    // injecting vector is taken away. `base`: index of the first cell of the
    // grid in the buffers (slot * cells per slot). Cells injectWith skips
    // (never holding fluid, or a vanishing piece) are left out.
    struct MVInj {
        std::uint32_t cell = 0;
        float L = 0, nix = 0, niy = 0;
        float rl = 0, nrx = 0, nry = 0;
        float cr = 1, sr = 0;
        float p0 = 0, p1 = 0, p2 = 0;
    };
    void packInject(const cutcell::MovingGeometry& G,
                    const std::vector<cutcell::InjCell>& cells,
                    std::size_t base, std::vector<MVInj>& out) const {
        const Real tiny = Real(1e-9);
        const auto alive = [&](int i, int j) {
            return G.g0.at(i, j).vol > Real(1e-9) ||
                   G.g1.at(i, j).vol > Real(1e-9);
        };
        const auto ax = [&](int i, int j) -> Real {
            if (!alive(i, j) || !alive(i + 1, j)) return 0;
            return G.avg.at(i, j).apXhi;
        };
        const auto ay = [&](int i, int j) -> Real {
            if (!alive(i, j) || !alive(i, j + 1)) return 0;
            return G.avg.at(i, j).apYhi;
        };
        for (const cutcell::InjCell& c : cells) {
            const int i = c.i, j = c.j;
            const Real L = std::hypot(c.ax, c.ay);
            if (!alive(i, j) || L <= tiny * dx_) continue;
            MVInj r;
            r.cell = std::uint32_t(base + std::size_t(j) * tx_ + i);
            r.L = L;
            r.nix = -c.ax / L;
            r.niy = -c.ay / L;
            r.cr = c.cr;
            r.sr = c.sr;
            const double sx =
                (double(ax(i, j)) - double(ax(i - 1, j))) * double(dy_);
            const double sy =
                (double(ay(i, j)) - double(ay(i, j - 1))) * double(dx_);
            const double A = std::hypot(sx, sy);
            if (A > double(tiny) * double(dx_)) {
                const double rx = sx - double(c.ax), ry = sy - double(c.ay);
                const double rl = std::hypot(rx, ry);
                if (rl > 1e-5 * double(dx_)) {
                    r.rl = Real(rl);
                    r.nrx = Real(-rx / rl);
                    r.nry = Real(-ry / rl);
                }
            }
            out.push_back(r);
        }
    }
    // Injecting cells of the step that starts (plain grid, or pool with
    // `pool`); read by mvInjectPhase at both stages.
    void mvSetInject(bool pool, const std::vector<MVInj>& cells) {
        Inj& J = inj_[pool ? 1 : 0];
        J.n = cells.size();
        if (cells.empty()) return;
        const std::size_t bytes = cells.size() * sizeof(MVInj);
        if (!J.buf || J.buf->length() < bytes) {
            if (J.buf) J.buf->release();
            J.buf = ctx_.device()->newBuffer(std::max<std::size_t>(bytes, 4096),
                                             MTL::ResourceStorageModeShared);
        }
        std::memcpy(J.buf->contents(), cells.data(), bytes);
    }
    // Correct the rate mvRatePhase just wrote in the injecting cells: `inj`
    // (frame of the wall; two gases: mass fraction Yinj, Gamma Ginj, guard
    // [Ylo, Yhi] on the mass fraction of the cell) is blown through the
    // pieces given to mvSetInject.
    void mvInjectPhase(int stage, bool second, bool o2, const Prim& inj,
                       Real Yinj, Real Ginj, Real Ylo, Real Yhi,
                       const std::vector<int>* active = nullptr) {
        const Inj& J = inj_[active ? 1 : 0];
        if (J.n == 0) return;
        const Mv& m = mvOf_(active);
        const Sp& sp = sp_[active ? 1 : 0];
        struct {
            float ir, iu, iv, ip, Yinj, Ginj, Ylo, Yhi;
            std::int32_t stage, o2, p0, p1;
        } ip{float(inj.rho), float(inj.u), float(inj.v), float(inj.p),
             float(Yinj), float(Ginj), float(Ylo), float(Yhi), stage,
             o2 ? 1 : 0, 0, 0};
        MTL::CommandBuffer* cmd = mvCmd_();
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        int slot = 0;
        enc->setComputePipelineState(sp.S ? mvInjGPso_ : mvInjPso_);
        enc->setBuffer(q(active), 0, slot++);
        enc->setBuffer(m.M, 0, slot++);
        enc->setBuffer(gx(active), 0, slot++);
        enc->setBuffer(gy(active), 0, slot++);
        if (sp.S) enc->setBuffer(sp.S, 0, slot++);
        enc->setBuffer(second ? m.dUb : m.dUa, 0, slot++);
        if (sp.S) enc->setBuffer(second ? sp.dSb : sp.dSa, 0, slot++);
        enc->setBuffer(J.buf, 0, slot++);
        enc->setBytes(&ip, sizeof(ip), slot++);
        enc->setBuffer(m.Mf, 0, 14);
        enc->dispatchThreads(MTL::Size(J.n, 1, 1), MTL::Size(64, 1, 1));
        enc->endEncoding();
        mvDone_(cmd);
    }

    // Allocate the moving path of the plain grid / of the pool (enablePool
    // first). Gradient and t^n buffers are shared with the 2nd-order path.
    void enableMoving() { enableMoving_(0, std::size_t(tx_) * ty_); }
    void enableMovingPool() {
        enableMoving_(1, std::size_t(tx_) * ty_ * nSlots_);
    }

    // Two gases on the moving path (solver/CutCellSpecies.hpp): the scalars
    // of a cell in a float4, S = {phi, Gamma, 0, 0}. Once enabled (the pool:
    // after enablePool), the phases of the moving path below carry them.
    // [gLo, gHi]: guard on Gamma (moving::ScalarBounds); `o2`: face values
    // of Y and Gamma with MC slopes.
    void enableSpecies() { enableSpecies_(0, std::size_t(tx_) * ty_); }
    void enableSpeciesPool() {
        enableSpecies_(1, std::size_t(tx_) * ty_ * nSlots_);
    }
    void setGas(Real gLo, Real gHi, bool o2) {
        gLo_ = gLo; gHi_ = gHi; sHalf_ = o2 ? Real(0.5) : Real(0);
    }
    bool species(int slot = -1) const { return spBuf_(slot).S != nullptr; }
    Cons* mvS(int slot = -1) { return at_<Cons>(spBuf_(slot).S, slot); }
    const Cons* mvS(int slot = -1) const {
        return at_<Cons>(spBuf_(slot).S, slot);
    }
    Cons* mvDS(int slot = -1) { return at_<Cons>(spBuf_(slot).dSa, slot); }
    Cons* mvDSb(int slot = -1) { return at_<Cons>(spBuf_(slot).dSb, slot); }
    Cons* mvExtraS(int slot = -1) {
        return at_<Cons>(spBuf_(slot).extraS, slot);
    }
    Cons* mvDcS(int slot = -1) { return at_<Cons>(spBuf_(slot).DcS, slot); }
    // face scalars: .rho = extensive species flux (for the flux registers)
    Cons* mvFSx(int slot = -1) { return at_<Cons>(spBuf_(slot).FSx, slot); }
    Cons* mvFSy(int slot = -1) { return at_<Cons>(spBuf_(slot).FSy, slot); }
    const Cons* mvF1Sx(int slot = -1) {
        return at_<Cons>(spBuf_(slot).f1Sx, slot);
    }
    const Cons* mvF1Sy(int slot = -1) {
        return at_<Cons>(spBuf_(slot).f1Sy, slot);
    }

    MVMom* mvMom(int slot = -1) { return at_<MVMom>(mvBuf_(slot).M, slot); }
    // flags of the cells, with MV_UNIT (written with the records: packMoving)
    std::uint32_t* mvFlags(int slot = -1) {
        return at_<std::uint32_t>(mvBuf_(slot).Mf, slot);
    }
    // injecting cell: no slope (mv_grad reads the mark in the record)
    void mvMarkInject(int slot, std::size_t id) {
        mvMom(slot)[id].pad0 = 1.0f;
        mvFlags(slot)[id] &= ~std::uint32_t(MV_UNIT);
    }
    Cons* mvDU(int slot = -1) { return at_<Cons>(mvBuf_(slot).dUa, slot); }
    Cons* mvExtra(int slot = -1) { return at_<Cons>(mvBuf_(slot).extra, slot); }
    Cons* mvState(int slot = -1) { return at_<Cons>(slot < 0 ? q_ : qP_, slot); }
    Cons* mvFx(int slot = -1) { return at_<Cons>(slot < 0 ? Fx_ : FxP_, slot); }
    Cons* mvFy(int slot = -1) { return at_<Cons>(slot < 0 ? Fy_ : FyP_, slot); }
    Cons* mvDc(int slot = -1) { return at_<Cons>(slot < 0 ? Dc_ : DcP_, slot); }
    Cons* mvGdx(int slot = -1) {
        return at_<Cons>(slot < 0 ? Gdx_ : GdxP_, slot);
    }
    Cons* mvGdy(int slot = -1) {
        return at_<Cons>(slot < 0 ? Gdy_ : GdyP_, slot);
    }
    // U^n (extended, with ghosts) kept aside across the predictor
    void mvSaveRef(int slot = -1) {
        std::memcpy(at_<Cons>(slot < 0 ? qn_ : qnP_, slot), mvState(slot),
                    std::size_t(tx_) * ty_ * sizeof(Cons));
        if (species(slot))
            std::memcpy(at_<Cons>(spBuf_(slot).Sn, slot), mvS(slot),
                        std::size_t(tx_) * ty_ * sizeof(Cons));
    }
    void mvRestoreRef(int slot = -1) {
        std::memcpy(mvState(slot), at_<Cons>(slot < 0 ? qn_ : qnP_, slot),
                    std::size_t(tx_) * ty_ * sizeof(Cons));
    }

    // LSQ gradients over the fluid cells of g0 (stage 0) or g1 (stage 1).
    void mvGradPhase(int stage, const std::vector<int>* active = nullptr) {
        const Mv& m = mvOf_(active);
        const MVParams p = mvParams_(active, 0, stage, 0);
        MTL::CommandBuffer* cmd = mvCmd_();
        const Sp& sp = sp_[active ? 1 : 0];
        if (sp.S)
            mvEncode_(cmd, sp.grad,
                      {q(active), m.M, sp.S, gx(active), gy(active)}, p, nx_,
                      ny_, active);
        else
            mvEncode_(cmd, m.grad, {q(active), m.M, gx(active), gy(active)},
                      p, nx_, ny_, active);
        mvCopy_(cmd, gx(active), 0);
        mvCopy_(cmd, gy(active), 0);
        mvDone_(cmd);
    }

    // ---- batching + GPU ghost exchange -----------------------------------
    // Between mvBatch(true) and mvFlush() the phases are encoded in ONE
    // command buffer: the caller flushes only where the CPU needs a result
    // (each flush is a synchronisation, ~0.3 ms whatever the grid size).
    void mvBatch(bool on) {
        mvFlush();
        batching_ = on;
    }
    void mvFlush() {
        if (!batch_) return;
        batch_->commit();
        batch_->waitUntilCompleted();
        mvCheck_(batch_);
        batch_->release();
        batch_ = nullptr;
        ++mvSyncs_;
    }
    // synchronisations (commit + wait) of the moving path so far
    std::size_t mvSyncs() const { return mvSyncs_; }
    // (dst, src) cell pairs copied on the GPU right after the gradients
    // (which = 0) / after D^c (which = 1); absolute indices in the buffers of
    // this device (slot * cells-per-slot + cell for a pool).
    // which = 2: state ghosts owned by a sibling; which = 3: TRIPLES (dst,
    // src, sign bits) of the copy-type physical boundary conditions; which =
    // 4: plain list of the coarse-fine ghost cells, whose values the caller
    // writes in mvStage() before each step. 2-4 are used by mvGhostPhase.
    // which = 5, 6, 7: the same three as 2, 3, 4 for the scalars of the two
    // gases (values of 7 in mvStageS()).
    void mvSetMap(int which, const std::vector<std::uint32_t>& pairs) {
        Map& m = map_[which];
        const bool put = which == 4 || which == 7;
        m.n = pairs.size() / (which == 3 || which == 6 ? 3 : put ? 1 : 2);
        if (put && m.n > 0) {
            MTL::Buffer*& st = which == 4 ? stage_ : stageS_;
            const std::size_t vb = m.n * sizeof(Cons);
            if (!st || st->length() < vb) {
                if (st) st->release();
                st = ctx_.device()->newBuffer(vb,
                                              MTL::ResourceStorageModeShared);
            }
        }
        if (pairs.empty()) return;
        const std::size_t bytes = pairs.size() * sizeof(std::uint32_t);
        if (!m.buf || m.buf->length() < bytes) {
            if (m.buf) m.buf->release();
            m.buf = ctx_.device()->newBuffer(bytes,
                                             MTL::ResourceStorageModeShared);
        }
        std::memcpy(m.buf->contents(), pairs.data(), bytes);
    }
    Cons* mvStage() {
        return stage_ ? static_cast<Cons*>(stage_->contents()) : nullptr;
    }
    Cons* mvStageS() {
        return stageS_ ? static_cast<Cons*>(stageS_->contents()) : nullptr;
    }
    // State ghosts between two stages, in the order of the CPU fill:
    // sibling copies, coarse-fine values (mvStage), physical conditions.
    void mvGhostPhase(const std::vector<int>* active = nullptr) {
        MTL::CommandBuffer* cmd = mvCmd_();
        const auto fill = [&](MTL::Buffer* f, int sib, int phys, int put,
                              MTL::Buffer* vals) {
            mvCopy_(cmd, f, sib);
            if (map_[put].n > 0) {
                MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
                enc->setComputePipelineState(mvPutPso_);
                enc->setBuffer(f, 0, 0);
                enc->setBuffer(map_[put].buf, 0, 1);
                enc->setBuffer(vals, 0, 2);
                enc->dispatchThreads(MTL::Size(map_[put].n, 1, 1),
                                     MTL::Size(64, 1, 1));
                enc->endEncoding();
            }
            if (map_[phys].n > 0) {
                MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
                enc->setComputePipelineState(mvCopySPso_);
                enc->setBuffer(f, 0, 0);
                enc->setBuffer(map_[phys].buf, 0, 1);
                enc->dispatchThreads(MTL::Size(map_[phys].n, 1, 1),
                                     MTL::Size(64, 1, 1));
                enc->endEncoding();
            }
        };
        fill(q(active), 2, 3, 4, stage_);
        if (MTL::Buffer* S = sp_[active ? 1 : 0].S) fill(S, 5, 6, 7, stageS_);
        mvDone_(cmd);
    }
    // stage-1 fluxes of the registers (written by mvRatePhase(keep))
    const Cons* mvF1x(int slot = -1) { return at_<Cons>(f1x_[slot < 0 ? 0 : 1], slot); }
    const Cons* mvF1y(int slot = -1) { return at_<Cons>(f1y_[slot < 0 ? 0 : 1], slot); }
    // The state and U^n trade their buffers (plain grid or pool; the scalars
    // too). With the predictor written beside U^n (mvUpdatePhase(toRef)),
    // one swap makes it the state and a second one brings U^n back: neither
    // the copy of mvSaveRef nor the one of mvRestoreRefGpu. The commands
    // already encoded keep the buffers they were given; every address taken
    // from the state before the swap is stale after it.
    void mvSwapRef(bool pool) {
        std::swap(pool ? qP_ : q_, pool ? qnP_ : qn_);
        Sp& sp = sp_[pool ? 1 : 0];
        if (sp.S) std::swap(sp.S, sp.Sn);
    }
    // q <- U^n (saved by mvSaveRef), on the GPU so it can sit in a batch
    void mvRestoreRefGpu(const std::vector<int>* active = nullptr) {
        MTL::CommandBuffer* cmd = mvCmd_();
        MTL::BlitCommandEncoder* enc = cmd->blitCommandEncoder();
        const std::size_t n = std::size_t(tx_) * ty_ * sizeof(Cons);
        const Sp& sp = sp_[active ? 1 : 0];
        if (active)
            for (int sl : *active) {
                enc->copyFromBuffer(qnP_, sl * n, qP_, sl * n, n);
                if (sp.S) enc->copyFromBuffer(sp.Sn, sl * n, sp.S, sl * n, n);
            }
        else {
            enc->copyFromBuffer(qn_, 0, q_, 0, n);
            if (sp.S) enc->copyFromBuffer(sp.Sn, 0, sp.S, 0, n);
        }
        enc->endEncoding();
        mvDone_(cmd);
    }
    // Face fluxes (-> flux registers) + extensive rate dU of the state on the
    // stage geometry; `second` stores it as the 2nd stage's (dUb): the rate
    // of the step is then 0.5 (dUa + dUb), cf. mvDcPhase(avg).
    // `keep`: the face fluxes go to the stage-1 buffers (mvF1x, ...), which
    // the registers average with those of the 2nd stage.
    void mvRatePhase(int stage, bool second,
                     const std::vector<int>* active = nullptr,
                     bool keep = false) {
        const Mv& m = mvOf_(active);
        const MVParams p = mvParams_(active, 0, stage, 0);
        const int kb = active ? 1 : 0;
        MTL::Buffer* F = keep ? f1x_[kb] : active ? FxP_ : Fx_;
        MTL::Buffer* H = keep ? f1y_[kb] : active ? FyP_ : Fy_;
        MTL::CommandBuffer* cmd = mvCmd_();
        const Sp& sp = sp_[active ? 1 : 0];
        if (sp.S) { // two gases: + face scalars and the rate of the scalars
            MTL::Buffer* FSx = keep ? sp.f1Sx : sp.FSx;
            MTL::Buffer* FSy = keep ? sp.f1Sy : sp.FSy;
            mvEncode_(cmd, sp.flux, // both families of faces in one pass
                      {q(active), m.M, gx(active), gy(active), sp.S, F,
                       FSx, H, FSy},
                      p, nx_ + 1, ny_ + 1, active);
            mvEncode_(cmd, sp.du,
                      {q(active), m.M, gx(active), gy(active), sp.S, F, H,
                       FSx, FSy, second ? m.dUb : m.dUa,
                       second ? sp.dSb : sp.dSa},
                      p, nx_, ny_, active);
            mvDone_(cmd);
            return;
        }
        mvEncode_(cmd, m.fluxX, {q(active), m.M, gx(active), gy(active), F},
                  p, nx_ + 1, ny_, active);
        mvEncode_(cmd, m.fluxY, {q(active), m.M, gx(active), gy(active), H},
                  p, nx_, ny_ + 1, active);
        mvEncode_(cmd, m.du,
                  {q(active), m.M, gx(active), gy(active), F, H,
                   second ? m.dUb : m.dUa},
                  p, nx_, ny_, active);
        mvDone_(cmd);
    }
    // D^c from the rate in dU (interior): dUa, or 0.5 (dUa + dUb) with `avg`.
    void mvDcPhase(Real dt, bool avg,
                   const std::vector<int>* active = nullptr) {
        const Mv& m = mvOf_(active);
        const MVParams p = mvParams_(active, dt, 0, avg ? 1 : 0);
        MTL::CommandBuffer* cmd = mvCmd_();
        const Sp& sp = sp_[active ? 1 : 0];
        if (sp.S) { // the scalars go through the formula of the state
            mvEncode_(cmd, sp.dc,
                      {q(active), sp.S, m.M, m.dUa, m.dUb, sp.dSa, sp.dSb,
                       active ? DcP_ : Dc_, sp.DcS},
                      p, nx_, ny_, active);
            mvCopy_(cmd, active ? DcP_ : Dc_, 1);
            mvCopy_(cmd, sp.DcS, 1);
            mvDone_(cmd);
            return;
        }
        mvEncode_(cmd, m.dc,
                  {q(active), m.M, m.dUa, m.dUb, active ? DcP_ : Dc_}, p, nx_,
                  ny_, active);
        mvCopy_(cmd, active ? DcP_ : Dc_, 1);
        mvDone_(cmd);
    }
    const Cons* mvDUb(int slot = -1) {
        return at_<Cons>(mvBuf_(slot).dUb, slot);
    }
    // Hybrid divergence + gathered redistribution, then the update
    // q <- floor(q + dt D + extra). D^c ghosts and `extra` set by the caller.
    // `toRef`: the new state goes to the buffers of U^n instead (cf.
    // mvSwapRef), the state is left untouched.
    void mvUpdatePhase(Real dt, const std::vector<int>* active = nullptr,
                       bool toRef = false) {
        const Mv& m = mvOf_(active);
        MTL::Buffer* qo = toRef ? (active ? qnP_ : qn_) : q(active);
        const MVParams p = mvParams_(active, dt, 0, 0);
        MTL::Buffer* Dc = active ? DcP_ : Dc_;
        MTL::Buffer* D = active ? DP_ : D_;
        MTL::CommandBuffer* cmd = mvCmd_();
        const Sp& sp = sp_[active ? 1 : 0];
        if (sp.S) { // both redistributions and the update in one pass
            mvEncode_(cmd, sp.apply,
                      {q(active), sp.S, m.M, Dc, m.extra, sp.DcS, sp.extraS},
                      p, nx_, ny_, active, qo, toRef ? sp.Sn : sp.S);
        } else {
            mvEncode_(cmd, m.hybrid, {m.M, Dc, D}, p, nx_, ny_, active);
            mvEncode_(cmd, m.apply, {q(active), m.M, D, m.extra}, p, nx_, ny_,
                      active, qo);
        }
        mvDone_(cmd);
    }

private:
    struct Mv { // moving path: [0] plain grid, [1] pool
        MTL::ComputePipelineState *grad = nullptr, *fluxX = nullptr,
                                  *fluxY = nullptr, *du = nullptr,
                                  *dc = nullptr, *hybrid = nullptr,
                                  *apply = nullptr;
        MTL::Buffer *M = nullptr, *Mf = nullptr, *dUa = nullptr, *dUb = nullptr,
                    *extra = nullptr;
    };
    Mv mv_[2];
    struct Sp { // two gases: [0] plain grid, [1] pool
        MTL::Buffer *S = nullptr, *Sn = nullptr, *dSa = nullptr,
                    *dSb = nullptr, *DcS = nullptr, *DS = nullptr,
                    *extraS = nullptr, *FSx = nullptr, *FSy = nullptr,
                    *f1Sx = nullptr, *f1Sy = nullptr;
        MTL::ComputePipelineState *grad = nullptr, *flux = nullptr,
                                  *du = nullptr, *apply = nullptr,
                                  *dc = nullptr;
    };
    Sp sp_[2];
    Real gLo_ = 0, gHi_ = 0, sHalf_ = 0;
    GasTransport tr_;
    bool trOn_ = false;
    const Sp& spBuf_(int slot) const { return sp_[slot < 0 ? 0 : 1]; }
    void enableSpecies_(int k, std::size_t n) {
        Sp& sp = sp_[k];
        if (sp.S) return;
        const char* sfx = k ? "_pool" : "";
        const auto pso = [&](const char* name) {
            return ctx_.makePipeline(lib_, (std::string(name) + sfx).c_str());
        };
        sp.grad = pso("mv_grad_g");
        sp.flux = pso("mv_flux_g");
        sp.du = pso("mv_du_g");
        sp.apply = pso("mv_happly_g");
        sp.dc = pso("mv_dc_g");
        for (MTL::Buffer** b :
             {&sp.S, &sp.Sn, &sp.dSa, &sp.dSb, &sp.DcS, &sp.DS, &sp.extraS,
              &sp.FSx, &sp.FSy, &sp.f1Sx, &sp.f1Sy}) {
            *b = ctx_.device()->newBuffer(n * sizeof(Cons),
                                          MTL::ResourceStorageModeShared);
            std::memset((*b)->contents(), 0, n * sizeof(Cons));
        }
    }
    struct Map { MTL::Buffer* buf = nullptr; std::size_t n = 0; };
    struct Inj { MTL::Buffer* buf = nullptr; std::size_t n = 0; };
    Inj inj_[2]; // injecting cells of the step: [0] plain grid, [1] pool
    MTL::ComputePipelineState *mvInjPso_ = nullptr, *mvInjGPso_ = nullptr;
    Map map_[8];
    MTL::Buffer *stage_ = nullptr, *stageS_ = nullptr;
    MTL::Buffer *f1x_[2] = {nullptr, nullptr}, *f1y_[2] = {nullptr, nullptr};
    MTL::ComputePipelineState *mvPutPso_ = nullptr, *mvCopySPso_ = nullptr;
    MTL::ComputePipelineState* mvCopyPso_ = nullptr;
    MTL::CommandBuffer* batch_ = nullptr;
    bool batching_ = false;
    std::size_t mvSyncs_ = 0;
    MTL::CommandBuffer* mvCmd_() {
        if (!batching_) return ctx_.queue()->commandBuffer();
        if (!batch_) {
            batch_ = ctx_.queue()->commandBuffer();
            batch_->retain();
        }
        return batch_;
    }
    void mvDone_(MTL::CommandBuffer* cmd) {
        if (batching_) return;
        cmd->commit();
        cmd->waitUntilCompleted();
        mvCheck_(cmd);
        ++mvSyncs_;
    }
    // A command buffer the GPU gave up leaves its buffers as they were, and
    // the run would go on with them: it stops instead. (Seen with pools of
    // more memory than the machine has.)
    static void mvCheck_(MTL::CommandBuffer* cmd) {
        if (cmd->status() != MTL::CommandBufferStatusError) return;
        const NS::Error* e = cmd->error();
        const NS::String* d = e ? e->localizedDescription() : nullptr;
        throw std::runtime_error(
            std::string("GPU: a command buffer of the moving path failed (") +
            (d ? d->utf8String() : "no description") +
            "). Out of memory is the usual cause: fewer levels, or less "
            "refinement (amr.tag_threshold).");
    }
    void mvCopy_(MTL::CommandBuffer* cmd, MTL::Buffer* f, int which) {
        const Map& m = map_[which];
        if (m.n == 0) return;
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(mvCopyPso_);
        enc->setBuffer(f, 0, 0);
        enc->setBuffer(m.buf, 0, 1);
        enc->dispatchThreads(MTL::Size(m.n, 1, 1), MTL::Size(64, 1, 1));
        enc->endEncoding();
    }
    const Mv& mvOf_(const std::vector<int>* active) const {
        return mv_[active ? 1 : 0];
    }
    const Mv& mvBuf_(int slot) const { return mv_[slot < 0 ? 0 : 1]; }
    MTL::Buffer* q(const std::vector<int>* a) const { return a ? qP_ : q_; }
    MTL::Buffer* gx(const std::vector<int>* a) const { return a ? GdxP_ : Gdx_; }
    MTL::Buffer* gy(const std::vector<int>* a) const { return a ? GdyP_ : Gdy_; }
    template <class T>
    T* at_(MTL::Buffer* b, int slot) const {
        return static_cast<T*>(b->contents()) +
               (slot < 0 ? 0 : std::size_t(slot) * tx_ * ty_);
    }
    MVParams mvParams_(const std::vector<int>* active, Real dt, int stage,
                       int avg) const {
        MVParams p{tx_, ty_, nx_, ny_, float(dx_), float(dy_), float(dt),
                   active ? tx_ * ty_ : 0, stage, avg, float(mu_),
                   float(kT_), float(gLo_), float(gHi_), float(sHalf_)};
        if (trOn_) {
            p.trOn = 1;
            p.mu1 = tr_.mu1; p.mu2 = tr_.mu2;
            p.mp1 = tr_.mu1 / tr_.pr1; p.mp2 = tr_.mu2 / tr_.pr2;
            p.r1 = tr_.r1; p.r2 = tr_.r2;
        }
        return p;
    }
    void mvEncode_(MTL::CommandBuffer* cmd, MTL::ComputePipelineState* pso,
                   std::initializer_list<MTL::Buffer*> bufs, const MVParams& p,
                   int w, int h, const std::vector<int>* active,
                   MTL::Buffer* out12 = nullptr,
                   MTL::Buffer* out13 = nullptr) {
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        int slot = 0;
        for (MTL::Buffer* b : bufs) enc->setBuffer(b, 0, slot++);
        enc->setBytes(&p, sizeof(p), slot++);
        enc->setBuffer(mvOf_(active).Mf, 0, 14); // flags (fixed index)
        if (out12) enc->setBuffer(out12, 0, 12); // outputs of the update
        if (out13) enc->setBuffer(out13, 0, 13);
        int z = 1;
        if (active) {
            setSlots_(*active);
            enc->setBuffer(slots_, 0, slot);
            z = int(active->size());
        }
        enc->dispatchThreads(MTL::Size(w, h, z), MTL::Size(16, 16, 1));
        enc->endEncoding();
    }
    void enableMoving_(int k, std::size_t n) {
        Mv& m = mv_[k];
        if (m.M) return;
        const char* sfx = k ? "_pool" : "";
        const auto pso = [&](const char* name) {
            return ctx_.makePipeline(lib_, (std::string(name) + sfx).c_str());
        };
        if (!mvCopyPso_) {
            mvCopyPso_ = ctx_.makePipeline(lib_, "mv_copy");
            mvPutPso_ = ctx_.makePipeline(lib_, "mv_put");
            mvCopySPso_ = ctx_.makePipeline(lib_, "mv_copy_s");
            mvInjPso_ = ctx_.makePipeline(lib_, "mv_inject");
            mvInjGPso_ = ctx_.makePipeline(lib_, "mv_inject_g");
        }
        m.grad = pso("mv_grad");
        m.fluxX = pso("mv_flux_x");
        m.fluxY = pso("mv_flux_y");
        m.du = pso("mv_du");
        m.dc = pso("mv_dc");
        m.hybrid = pso("mv_hybrid");
        m.apply = pso("mv_apply");
        const auto mk = [&](std::size_t bytes) {
            MTL::Buffer* b = ctx_.device()->newBuffer(
                bytes, MTL::ResourceStorageModeShared);
            std::memset(b->contents(), 0, bytes);
            return b;
        };
        m.M = mk(n * sizeof(MVMom));
        m.Mf = mk(n * sizeof(std::uint32_t));
        m.dUa = mk(n * sizeof(Cons));
        m.dUb = mk(n * sizeof(Cons));
        m.extra = mk(n * sizeof(Cons));
        f1x_[k] = mk(n * sizeof(Cons));
        f1y_[k] = mk(n * sizeof(Cons));
        // gradients (zero = 1st order) and the t^n copy
        MTL::Buffer*& Gx = k ? GdxP_ : Gdx_;
        MTL::Buffer*& Gy = k ? GdyP_ : Gdy_;
        MTL::Buffer*& Qn = k ? qnP_ : qn_;
        if (!Gx) Gx = mk(n * sizeof(Cons));
        if (!Gy) Gy = mk(n * sizeof(Cons));
        if (!Qn) Qn = mk(n * sizeof(Cons));
    }

    void encode(MTL::CommandBuffer* cmd, MTL::ComputePipelineState* pso,
                std::initializer_list<MTL::Buffer*> bufs, const Params& p,
                int w, int h) const {
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        int slot = 0;
        for (MTL::Buffer* b : bufs) enc->setBuffer(b, 0, slot++);
        enc->setBytes(&p, sizeof(p), slot);
        enc->dispatchThreads(MTL::Size(w, h, 1), MTL::Size(16, 16, 1));
        enc->endEncoding();
    }
    void setSlots_(const std::vector<int>& active) {
        auto* sl = static_cast<std::uint32_t*>(slots_->contents());
        for (std::size_t k = 0; k < active.size(); ++k)
            sl[k] = std::uint32_t(active[k]);
    }
    Params poolParams_(Real dt) const {
        return Params{tx_, ty_, nx_, ny_, float(dx_), float(dy_),
                      float(dt), tx_ * ty_};
    }
    void encodeP(MTL::CommandBuffer* cmd, MTL::ComputePipelineState* pso,
                 std::initializer_list<MTL::Buffer*> bufs, const Params& p,
                 int w, int h, int z, MTL::Buffer* extra = nullptr) const {
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        int slot = 0;
        for (MTL::Buffer* b : bufs) enc->setBuffer(b, 0, slot++);
        enc->setBytes(&p, sizeof(p), slot++);
        enc->setBuffer(slots_, 0, slot++);
        if (extra) enc->setBuffer(extra, 0, slot);
        enc->dispatchThreads(MTL::Size(w, h, z), MTL::Size(16, 16, 1));
        enc->endEncoding();
    }

    MetalContext& ctx_;
    int nx_, ny_, tx_, ty_;
    Real dx_, dy_;
    Real mu_ = 0, kT_ = 0; // viscous terms (0 = inviscid)
    std::uint32_t tight_ = 0; // tight walls of the plain grid
    MTL::Library* lib_ = nullptr;
    MTL::Library* libW_ = nullptr; // kernels compiled with MV_WENO
    MTL::ComputePipelineState *fluxX_ = nullptr, *fluxY_ = nullptr,
                              *dc_ = nullptr, *hybrid_ = nullptr,
                              *update_ = nullptr;
    MTL::Buffer *q_ = nullptr, *Fx_ = nullptr, *Fy_ = nullptr, *Dc_ = nullptr,
                *D_ = nullptr, *geo_ = nullptr;
    // 2nd-order path (allocated by enableO2)
    MTL::ComputePipelineState *grad_ = nullptr, *fluxXo2_ = nullptr,
                              *fluxYo2_ = nullptr, *dcO2_ = nullptr,
                              *rk2_ = nullptr;
    MTL::Buffer *Gdx_ = nullptr, *Gdy_ = nullptr, *qn_ = nullptr;
    // pooled multi-patch layout (allocated by enablePool)
    int nSlots_ = 0;
    MTL::ComputePipelineState *fluxXP_ = nullptr, *fluxYP_ = nullptr,
                              *dcP_ = nullptr, *hybridP_ = nullptr,
                              *updateP_ = nullptr;
    MTL::Buffer *qP_ = nullptr, *FxP_ = nullptr, *FyP_ = nullptr,
                *DcP_ = nullptr, *DP_ = nullptr, *geoP_ = nullptr,
                *slots_ = nullptr, *sides_ = nullptr;
    // 2nd-order pooled path (allocated by enableO2Pool)
    MTL::ComputePipelineState *gradP_ = nullptr, *fluxXo2P_ = nullptr,
                              *fluxYo2P_ = nullptr, *dcO2P_ = nullptr,
                              *rk2P_ = nullptr;
    MTL::Buffer *GdxP_ = nullptr, *GdyP_ = nullptr, *qnP_ = nullptr;
};

static_assert(sizeof(Cons) == 4 * sizeof(float), "Cons must be float4");
// The gradient kernels read the fluid fraction through a float view of the
// geometry buffer, with this stride (ccGradBody(q, geo, 10, 0, ...) in
// cutcell.metal): a change of CCMom must change it there too.
static_assert(sizeof(CutCell2DGpu::CCMom) == 10 * sizeof(float),
              "CCMom: 10 floats, as the stride given to ccGradBody");

} // namespace mm
