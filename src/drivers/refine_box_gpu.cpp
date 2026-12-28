// Refinement box (`[amr] refine_box`, cf. refine_box.cpp) on the hybrid
// classes: the tagging is done on the CPU there too, from the GPU buffers.
// AmrGpuML against AmrML and AmrGpu against Amr2, step by step with the
// same dt, on a blast in a square twice as wide as its box: same hierarchy
// at every step, same state, and no patch away from the box.

#include "amr/Amr2.hpp"
#include "amr/AmrGpu.hpp"
#include "amr/AmrGpuML.hpp"
#include "amr/AmrML.hpp"
#include "backend/metal/MetalContext.hpp"
#include "core/Boundary.hpp"
#include "physics/Euler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace mm;

namespace {

constexpr int N = 128, BC = 8;

template <class Cpu, class Gpu>
bool compare(MetalContext& ctx, const char* name) {
    AmrConfig a;
    a.blockC = BC;
    a.maxLevels = 2;
    a.tagThreshold = Real(0.02);
    a.regridEvery = 2;
    a.subcycle = true;
    a.tagBox[0] = a.tagBox[2] = 0;
    a.tagBox[1] = a.tagBox[3] = 1;
    Cpu cpu(N, N, Real(-0.5), Real(-0.5), 2, 2, a);
    Gpu gpu(ctx, N, N, Real(-0.5), Real(-0.5), 2, 2, a);
    const auto wire = [](auto& amr) {
        const auto open = [](auto& g, unsigned sides) {
            if (sides & SideLeft) fillTransmissiveLeft(g);
            if (sides & SideRight) fillTransmissiveRight(g);
            if (sides & SideBottom) fillTransmissiveBottom(g);
            if (sides & SideTop) fillTransmissiveTop(g);
        };
        amr.fillPhysicalGhosts = [open](auto& g, double) {
            open(g, SideLeft | SideRight | SideBottom | SideTop);
        };
        amr.fillPatchPhysical = [open](auto& g, double, unsigned sides) {
            open(g, sides);
        };
        amr.init([](Real x, Real y) {
            const bool in =
                std::hypot(double(x) - 0.5, double(y) - 0.5) < 0.1;
            return toCons(in ? Prim{2, 0, 0, 5} : Prim{1, 0, 0, 1});
        });
    };
    wire(cpu);
    wire(gpu);
    const auto& b = [&]() -> const Grid& {
        if constexpr (requires { cpu.base; }) return cpu.base;
        else return cpu.coarse;
    }();
    const auto fineOf = [](const auto& x) {
        if constexpr (requires { x.patchCount(1); }) return x.patchCount(1);
        else return x.patches.size();
    };
    double gap = 0, t = 0;
    bool same = true;
    int steps = 0;
    std::size_t fine = 0;
    while (t < 1.0 - 1e-12) {
        Real dt = cpu.maxStableDtAll(Real(0.4));
        if (t + double(dt) > 1.0) dt = Real(1.0 - t);
        cpu.step(dt, t);
        gpu.step(dt, t);
        t += double(dt);
        ++steps;
        const GridRef gb = gpu.coarseRef();
        for (int j = NG; j < NG + N; ++j)
            for (int i = NG; i < NG + N; ++i) {
                const Cons& q = b.at(i, j);
                const Cons& c = gb.at(i, j);
                gap = std::max(
                    {gap,
                     std::fabs(double(q.rho) - double(c.rho)) / double(q.rho),
                     std::fabs(double(q.mx) - double(c.mx)) / double(q.rho),
                     std::fabs(double(q.my) - double(c.my)) / double(q.rho),
                     std::fabs(double(q.E) - double(c.E)) / double(q.E)});
            }
        same = same && fineOf(cpu) == fineOf(gpu);
        fine = std::max(fine, fineOf(gpu));
    }
    // a box of 64 x 64 base cells = 64 blocks; with the dilation, at most
    // one more ring of blocks: 100
    std::printf("  %s: %d steps, up to %zu fine patches (100 at most with "
                "the box, 256 without), state %.2e (gate 1e-4), same "
                "hierarchy: %s\n",
                name, steps, fine, gap, same ? "yes" : "NO");
    return gap < 1e-4 && same && fine > 0 && fine <= 100;
}

} // namespace

int main() {
    MetalContext ctx;
    std::printf("refinement box on the hybrid classes, blast leaving its "
                "box, 2 subcycled levels\n");
    bool ok = compare<AmrML, AmrGpuML>(ctx, "AmrGpuML against AmrML");
    ok = compare<Amr2, AmrGpu>(ctx, "AmrGpu against Amr2") && ok;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
