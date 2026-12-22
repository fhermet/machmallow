// AMR time interpolation gate: a density blob carried by a UNIFORM flow at
// uniform pressure (a pure contact) on subcycled, refluxed hierarchies. The
// velocity and the pressure must stay uniform: the coarse-fine seams sit in
// the uniform region, so anything the hierarchy injects there is an error of
// the coupling itself.
//
// This pins the subcycling bug fixed alongside: the fine ghosts of the later
// substeps were time-interpolated towards a coarse state from which the
// reflux back-out had already removed the coarse flux, which perturbed u and
// p by O(dt F / dx) (percent level) along every coarse-fine seam.
//
// Built twice: `amr_uniform` (CPU: Amr2, AmrML MUSCL / WENO5 / two-gas) and
// `amr_uniform_gpu` (MM_UNIFORM_GPU: AmrGpu, AmrGpuML MUSCL / WENO5, each also
// compared with its CPU oracle run in lock-step).

#include "amr/Amr2.hpp"
#include "amr/AmrML.hpp"
#include "core/Boundary.hpp"
#include "physics/Euler.hpp"
#ifdef MM_UNIFORM_GPU
#include "amr/AmrGpu.hpp"
#include "amr/AmrGpuML.hpp"
#include "backend/metal/MetalContext.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace mm;

namespace {

const double U0 = 0.5, V0 = 0.25, P0 = 1.0;
const int N = 32, STEPS = 40;

Cons blobIc(Real x, Real y) {
    const double r2 = (double(x) - 0.5) * (double(x) - 0.5) +
                      (double(y) - 0.5) * (double(y) - 0.5);
    return toCons({Real(1.0 + 0.3 * std::exp(-r2 / 0.004)), Real(U0), Real(V0),
                   Real(P0)});
}

AmrConfig config(int levels, bool weno, bool species) {
    AmrConfig cfg;
    cfg.blockC = 4;
    cfg.maxLevels = levels;
    cfg.subcycle = true;
    cfg.reflux = true;
    cfg.regridEvery = 2;
    cfg.tagThreshold = Real(0.02);
    cfg.periodicX = true;
    cfg.periodicY = true;
    cfg.weno = weno;
    cfg.species = species;
    return cfg;
}

template <class AMR>
void wire(AMR& amr) {
    amr.fillPhysicalGhosts = [](auto& g, double) {
        fillPeriodicX(g);
        fillPeriodicY(g);
    };
    amr.init(blobIc);
}

// max deviation of (u, v, p) from the uniform state over the base grid
// (restricted fine data + refluxed seam cells)
double deviation(const GridRef& g) {
    double e = 0;
    for (int j = NG; j < NG + g.ny; ++j)
        for (int i = NG; i < NG + g.nx; ++i) {
            const Prim w = toPrim(g.at(i, j));
            e = std::max({e, std::fabs(double(w.u) - U0),
                          std::fabs(double(w.v) - V0),
                          std::fabs(double(w.p) - P0) / P0});
        }
    return e;
}

template <class AMR>
double run(AMR& amr) {
    wire(amr);
    double t = 0;
    for (int s = 0; s < STEPS; ++s) {
        const Real dt = amr.maxStableDtAll(Real(0.4));
        amr.step(dt, t);
        t += double(dt);
    }
    return deviation(amr.coarseRef());
}

bool report(const char* name, double e, double tol) {
    std::printf("%-34s max |u - u0|, |p - p0|/p0 = %.3e (< %.0e) %s\n", name, e,
                tol, e < tol ? "ok" : "FAIL");
    return e < tol;
}

#ifdef MM_UNIFORM_GPU
// CPU oracle and GPU class in lock-step (same dt): deviation of the GPU run
// and the largest relative gap between the two base grids.
template <class CPU, class GPU>
bool lockstep(const char* name, CPU& cpu, GPU& gpu, double tol) {
    wire(cpu);
    wire(gpu);
    double t = 0;
    for (int s = 0; s < STEPS; ++s) {
        const Real dt = cpu.maxStableDtAll(Real(0.4));
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
    }
    const GridRef a = cpu.coarseRef(), b = gpu.coarseRef();
    double gap = 0;
    for (int j = NG; j < NG + N; ++j)
        for (int i = NG; i < NG + N; ++i) {
            const Cons& x = a.at(i, j);
            const Cons& y = b.at(i, j);
            gap = std::max({gap, std::fabs(double(x.rho - y.rho)),
                            std::fabs(double(x.mx - y.mx)),
                            std::fabs(double(x.my - y.my)),
                            std::fabs(double(x.E - y.E)) / 2.5});
        }
    const bool ok = report(name, deviation(b), tol);
    std::printf("%-34s CPU/GPU gap %.3e (< 5e-5) %s\n", "", gap,
                gap < 5e-5 ? "ok" : "FAIL");
    return ok && gap < 5e-5;
}
#endif

} // namespace

int main() {
    bool ok = true;
    // Tolerances: MUSCL-Hancock reconstructs primitives, so u and p stay
    // uniform down to fp32 rounding; WENO5 reconstructs characteristic
    // fluxes and leaves a small truncation residue on the blob itself.
    // Measured 4e-7 to 1.5e-5; the bug this gate pins gave 2e-2 to 4e-2 on
    // every line below.
    const double tolMuscl = 1e-4, tolWeno = 2e-4;
#ifndef MM_UNIFORM_GPU
    {
        Amr2 amr(N, N, 0, 0, 1, 1, config(2, false, false));
        ok = report("Amr2, 2 levels, MUSCL", run(amr), tolMuscl) && ok;
    }
    {
        AmrML amr(N, N, 0, 0, 1, 1, config(3, false, false));
        ok = report("AmrML, 3 levels, MUSCL", run(amr), tolMuscl) && ok;
    }
    {
        AmrML amr(N, N, 0, 0, 1, 1, config(3, true, false));
        ok = report("AmrML, 3 levels, WENO5", run(amr), tolWeno) && ok;
    }
    {
        AmrML amr(N, N, 0, 0, 1, 1, config(3, false, true));
        ok = report("AmrML, 3 levels, two-gas", run(amr), tolMuscl) && ok;
    }
#else
    MetalContext ctx;
    {
        Amr2 cpu(N, N, 0, 0, 1, 1, config(2, false, false));
        AmrGpu gpu(ctx, N, N, 0, 0, 1, 1, config(2, false, false));
        ok = lockstep("AmrGpu, 2 levels, MUSCL", cpu, gpu, tolMuscl) && ok;
    }
    {
        AmrML cpu(N, N, 0, 0, 1, 1, config(3, false, false));
        AmrGpuML gpu(ctx, N, N, 0, 0, 1, 1, config(3, false, false));
        ok = lockstep("AmrGpuML, 3 levels, MUSCL", cpu, gpu, tolMuscl) && ok;
    }
    {
        AmrML cpu(N, N, 0, 0, 1, 1, config(3, true, false));
        AmrGpuML gpu(ctx, N, N, 0, 0, 1, 1, config(3, true, false));
        ok = lockstep("AmrGpuML, 3 levels, WENO5", cpu, gpu, tolWeno) && ok;
    }
#endif
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
