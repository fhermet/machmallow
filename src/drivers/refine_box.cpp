// Gate of the refinement box (`[amr] refine_box = x0 x1 y0 y1`): outside the
// box the gradient criteria tag nothing, so the part of the domain around
// it stays at the base resolution: a cheap BUFFER between the region of
// interest and the sides of the domain.
//
// Why: a blast that is still leaving. Once its front is out, the waves that
// follow it come back in from the exterior; a side of the domain, whatever
// its condition, does not know them. Only more domain does, and it is
// affordable if it stays coarse.
//
// Test: a blast in the unit square, transmissive sides, against the same
// blast in a domain 3 times as wide (reference):
//   - the unit square alone;
//   - the unit square in a domain twice as wide, refined in the square only;
//   - the same without the box (cost of refining the buffer too).
// Gates: no fine patch away from the box, error cut by 3 at least against
// the unit square alone, fewer fine patches than without the box. On AmrML
// (also 3 levels on a base twice as coarse) and on Amr2.

#include "amr/Amr2.hpp"
#include "amr/AmrML.hpp"
#include "core/Boundary.hpp"
#include "physics/Euler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace mm;

namespace {

constexpr int BC = 8;
constexpr double T_END = 1.0;

struct Out {
    std::vector<double> p; // pressure in the unit square, 32 x 32 (h = 1/32)
    double patchSteps = 0; // sum over the steps of the number of patches
    std::size_t outside = 0, maxFine = 0;
    int steps = 0;
};

Cons blast(Real x, Real y) {
    const bool in = std::hypot(double(x) - 0.5, double(y) - 0.5) < 0.1;
    return toCons(in ? Prim{2, 0, 0, 5} : Prim{1, 0, 0, 1});
}

// Is block (bi, bj) of level l (in cells of level l - 1, size hp) within
// `margin` parent cells of the box?
bool nearBox(const AmrConfig& a, double x0, double y0, double hp, int bi,
             int bj, int margin) {
    const double m = margin * hp;
    const double bx0 = x0 + bi * BC * hp, bx1 = bx0 + BC * hp;
    const double by0 = y0 + bj * BC * hp, by1 = by0 + BC * hp;
    return bx1 > double(a.tagBox[0]) - m && bx0 < double(a.tagBox[1]) + m &&
           by1 > double(a.tagBox[2]) - m && by0 < double(a.tagBox[3]) + m;
}

// Domain [-w, 1 + w]^2 with n base cells per unit length; `box`: refine in
// the unit square only.
template <class Amr>
Out run(double w, int n, int levels, bool box) {
    const int N = int(std::lround((1 + 2 * w) * n));
    AmrConfig a;
    a.blockC = BC;
    a.maxLevels = levels;
    a.tagThreshold = Real(0.02);
    a.regridEvery = 2;
    a.subcycle = true;
    if (box) {
        a.tagBox[0] = a.tagBox[2] = 0;
        a.tagBox[1] = a.tagBox[3] = 1;
    }
    const Real x0 = Real(-w), L = Real(1 + 2 * w);
    Amr amr(N, N, x0, x0, L, L, a);
    const auto open = [](Grid& g, unsigned sides) {
        if (sides & SideLeft) fillTransmissiveLeft(g);
        if (sides & SideRight) fillTransmissiveRight(g);
        if (sides & SideBottom) fillTransmissiveBottom(g);
        if (sides & SideTop) fillTransmissiveTop(g);
    };
    amr.fillPhysicalGhosts = [open](Grid& g, double) {
        open(g, SideLeft | SideRight | SideBottom | SideTop);
    };
    amr.fillPatchPhysical = [open](Grid& g, double, unsigned sides) {
        open(g, sides);
    };
    amr.init(blast);

    Out o;
    double t = 0;
    while (t < T_END * (1 - 1e-9)) {
        const Real dt =
            std::min(amr.maxStableDtAll(Real(0.4)), Real(T_END - t));
        amr.step(dt, t);
        t += double(dt);
        ++o.steps;
        std::size_t np = 0;
        if constexpr (requires { amr.snapshot(); }) {
            for (int l = 1; l < levels; ++l) np += amr.patchCount(l);
            if (box && o.steps % 4 == 0) {
                const TreeState s = amr.snapshot();
                for (int l = 1; l < levels; ++l)
                    for (const auto& p : s.levels[std::size_t(l - 1)])
                        // tags are dilated by 2 cells, and a patch needs
                        // its parents around it
                        if (!nearBox(a, double(x0), double(x0),
                                     double(L) / N / (1 << (l - 1)), p.bi,
                                     p.bj, 4))
                            ++o.outside;
            }
        } else {
            np = amr.patches.size();
            if (box)
                for (const auto& p : amr.patches)
                    if (!nearBox(a, double(x0), double(x0), double(L) / N,
                                 p.bi, p.bj, 4))
                        ++o.outside;
        }
        o.patchSteps += double(np);
        o.maxFine = std::max(o.maxFine, np);
    }
    // base cells of the unit square, averaged down to h = 1/32
    const auto& b = [&]() -> const Grid& {
        if constexpr (requires { amr.base; }) return amr.base;
        else return amr.coarse;
    }();
    const int off = int(std::lround(w * n)), f = n / 32;
    for (int j = 0; j < 32; ++j)
        for (int i = 0; i < 32; ++i) {
            double p = 0;
            for (int b2 = 0; b2 < f; ++b2)
                for (int a2 = 0; a2 < f; ++a2)
                    p += double(toPrim(b.at(NG + off + i * f + a2,
                                            NG + off + j * f + b2)).p);
            o.p.push_back(p / (f * f));
        }
    return o;
}

double gap(const Out& a, const Out& b) {
    double e = 0;
    for (std::size_t k = 0; k < a.p.size(); ++k)
        e += std::fabs(a.p[k] - b.p[k]);
    return e / double(a.p.size());
}

template <class Amr>
bool suite(const char* name, bool deep) {
    const Out ref = run<Amr>(1.0, 64, 2, false);
    const Out small = run<Amr>(0.0, 64, 2, false);
    const Out buf = run<Amr>(0.5, 64, 2, true);
    const Out all = run<Amr>(0.5, 64, 2, false);
    const double eS = gap(small, ref), eB = gap(buf, ref), eA = gap(all, ref);
    std::printf("%s, blast in the unit square, t = %.1f, mean |p - p_ref| "
                "(reference: domain 3 times as wide)\n"
                "  unit square alone:                 %.2e  (%.0f "
                "patch-steps)\n"
                "  buffer of 0.5, refined in the box: %.2e  (%.0f "
                "patch-steps, up to %zu patches, %zu away from the box)\n"
                "  buffer of 0.5, refined everywhere: %.2e  (%.0f "
                "patch-steps)\n",
                name, T_END, eS, small.patchSteps, eB, buf.patchSteps,
                buf.maxFine, buf.outside, eA, all.patchSteps);
    bool ok = buf.outside == 0 && buf.maxFine > 0 && eB < eS / 3 &&
              buf.patchSteps < Real(0.8) * all.patchSteps;
    if (deep) {
        // base twice as coarse, 3 levels: the buffer costs a quarter
        const Out d = run<Amr>(0.5, 32, 3, true);
        const double eD = gap(d, ref);
        std::printf("  the same on a base twice as coarse, 3 levels:  %.2e  "
                    "(up to %zu patches, %zu away from the box)\n",
                    eD, d.maxFine, d.outside);
        ok = ok && d.outside == 0 && d.maxFine > 0 && eD < eS / 3;
    }
    return ok;
}

} // namespace

int main() {
    bool ok = suite<AmrML>("AmrML", true);
    ok = suite<Amr2>("Amr2", false) && ok;
    std::printf("gates: no patch away from the box, error under a third of "
                "the unit square alone, under 80%% of the patch-steps of a "
                "buffer refined everywhere\n%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
