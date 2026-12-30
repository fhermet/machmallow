// GPU port of the unsplit MUSCL-Hancock + HLLC step. Conserved state is a
// float4 (rho, mx, my, E), primitive is a float4 (rho, u, v, p) — same
// memory layout as the C++ Cons struct.
//
// Each kernel exists in two forms: the plain one operating on a single
// grid, and a `_pool` variant where gid.z selects a patch slot inside
// pooled buffers (all AMR patches advanced in one dispatch).

#include <metal_stdlib>
using namespace metal;

constant float GAMMA = 1.4f;
constant float RHO_FLOOR = 1e-10f;
constant float P_FLOOR = 1e-10f;
constant int NG = 3;

struct Params {
    int tx, ty;   // total cells including ghosts
    int nx, ny;   // interior cells
    float dx, dy, dt;
    int stride;   // cells per pool slot (0 for plain kernels)
    float mu, kT; // dynamic viscosity and heat conductivity (0 = Euler)
    float gx, gy; // gravity (half-dt in the predictor + split in the update)
    float g1, g2; // two-gas gammas (species kernels only)
    int rks;            // WENO/RK3: stage index (0, 1, 2)
    float rka, rkb, rkw; // q = rka*u0 + rkb*(q + dt L); flux weight
    float rA, rEa, rq, rTign; // single-step reaction (source kernels)
    int wkind[8];  // thermal options of the walls of the staircase bodies:
    float wval[8]; // mask value 3 + k -> option k (1: T, 2: heat flux)
    // two gases with their own properties (trOn; cf. GasTransport on the
    // CPU): viscosities, mu / Pr and gas constants, T = p / (rho R)
    int trOn;
    float mu1, mu2, mp1, mp2, r1, r2;
};

// ---- physics ------------------------------------------------------------

inline float4 toPrim(float4 q) {
    const float rho = max(q.x, RHO_FLOOR);
    const float u = q.y / rho;
    const float v = q.z / rho;
    const float p =
        max((GAMMA - 1.0f) * (q.w - 0.5f * rho * (u * u + v * v)), P_FLOOR);
    return float4(rho, u, v, p);
}

inline float4 toCons(float4 w) {
    const float ke = 0.5f * w.x * (w.y * w.y + w.z * w.z);
    return float4(w.x, w.x * w.y, w.x * w.z, w.w / (GAMMA - 1.0f) + ke);
}

inline float soundSpeed(float4 w) { return sqrt(GAMMA * w.w / w.x); }

inline float4 fluxX(float4 w) {
    const float4 q = toCons(w);
    return float4(q.y, q.y * w.y + w.w, q.z * w.y, (q.w + w.w) * w.y);
}

inline float4 fluxY(float4 w) {
    const float4 q = toCons(w);
    return float4(q.z, q.y * w.z, q.z * w.z + w.w, (q.w + w.w) * w.z);
}

// ---- numerics -----------------------------------------------------------

// Component-wise MC limited slope.
inline float4 limitedSlope(float4 qm, float4 q0, float4 qp) {
    const float4 dm = q0 - qm;
    const float4 dp = qp - q0;
    const float4 c = 0.5f * (dm + dp);
    const float4 lim = 2.0f * min(abs(dm), abs(dp));
    const float4 s = copysign(min(abs(c), lim), c);
    return select(s, float4(0.0f), dm * dp <= 0.0f);
}

inline float4 hllcSideFluxX(float4 w, float S, float Ss) {
    const float4 q = toCons(w);
    const float4 f = fluxX(w);
    const float coef = w.x * (S - w.y) / (S - Ss);
    const float4 qs = float4(
        coef, coef * Ss, coef * w.z,
        coef * (q.w / w.x + (Ss - w.y) * (Ss + w.w / (w.x * (S - w.y)))));
    return f + S * (qs - q);
}

inline float4 hllcFluxX(float4 L, float4 R) {
    const float cL = soundSpeed(L);
    const float cR = soundSpeed(R);

    const float rhoBar = 0.5f * (L.x + R.x);
    const float cBar = 0.5f * (cL + cR);
    const float pPvrs =
        0.5f * (L.w + R.w) - 0.5f * (R.y - L.y) * rhoBar * cBar;
    const float pStar = max(0.0f, pPvrs);

    const float qfL = pStar <= L.w
        ? 1.0f
        : sqrt(1.0f + (GAMMA + 1.0f) / (2.0f * GAMMA) * (pStar / L.w - 1.0f));
    const float qfR = pStar <= R.w
        ? 1.0f
        : sqrt(1.0f + (GAMMA + 1.0f) / (2.0f * GAMMA) * (pStar / R.w - 1.0f));
    const float SL = L.y - cL * qfL;
    const float SR = R.y + cR * qfR;

    const float Ss =
        (R.w - L.w + L.x * L.y * (SL - L.y) - R.x * R.y * (SR - R.y)) /
        (L.x * (SL - L.y) - R.x * (SR - R.y));

    if (SL >= 0.0f) return fluxX(L);
    if (Ss >= 0.0f) return hllcSideFluxX(L, SL, Ss);
    if (SR >= 0.0f) return hllcSideFluxX(R, SR, Ss);
    return fluxX(R);
}

inline float4 hllcFluxY(float4 L, float4 R) {
    const float4 f =
        hllcFluxX(float4(L.x, L.z, L.y, L.w), float4(R.x, R.z, R.y, R.w));
    return float4(f.x, f.z, f.y, f.w);
}

// Exact slip-wall pressure for fluid primitive W (x=rho,y=u,z=v,w=p) whose
// velocity INTO the wall is `un`. Solves Toro's f_W(p*) = un by Newton —
// correct for sub- AND supersonic normal inflow (mirror-state HLLC leaks at
// supersonic walls). Mirrors wallPressure() in numerics/Hllc.hpp.
inline float wallPressure(float4 W, float un) {
    const float c = soundSpeed(W);
    const float A = 2.0f / ((GAMMA + 1.0f) * W.x);
    const float B = (GAMMA - 1.0f) / (GAMMA + 1.0f) * W.w;
    const float m = (GAMMA - 1.0f) / (2.0f * GAMMA);
    float p = max(P_FLOOR, W.w + un * W.x * c); // acoustic guess
    for (int it = 0; it < 30; ++it) {
        float f, df;
        if (p > W.w) {
            const float s = sqrt(A / (p + B));
            f = (p - W.w) * s;
            df = s * (1.0f - 0.5f * (p - W.w) / (p + B));
        } else {
            f = 2.0f * c / (GAMMA - 1.0f) * (pow(p / W.w, m) - 1.0f);
            df = 1.0f / (W.x * c) *
                 pow(p / W.w, -(GAMMA + 1.0f) / (2.0f * GAMMA));
        }
        const float step = (f - un) / df;
        p = max(P_FLOOR, p - step);
        if (fabs(step) < 1e-6f * (p + P_FLOOR)) break;
    }
    return p;
}
inline float4 wallFluxX(float4 W, float un) {
    return float4(0.0f, wallPressure(W, un), 0.0f, 0.0f);
}
inline float4 wallFluxY(float4 W, float un) {
    return float4(0.0f, 0.0f, wallPressure(W, un), 0.0f);
}

// No-slip ghost of a fluid primitive (flip both velocities, keep rho/p →
// adiabatic). Used by the viscous flux at fluid/solid faces (mirrors the
// CPU NS() in addViscousFluxes).
inline float4 nsGhost(float4 w) { return float4(w.x, -w.y, -w.z, w.w); }

// Mask 1 = body with an adiabatic wall, 3 + k = body whose wall has the
// thermal option k (mirrors the CPU maskBody / GH of addViscousFluxes).
inline bool isBody(uchar m) { return m == 1 || m >= 3; }
// Ghost of the fluid state w in a body cell of mask m, across a face of
// normal spacing h: its temperature gives the wall its value.
inline float4 bodyGhost(float4 w, uchar m, float h, constant Params& P) {
    float p = w.w;
    if (m >= 3) {
        const int k = int(m) - 3;
        const float T = w.w / w.x;
        if (P.wkind[k] == 1) p = w.x * (2.0f * P.wval[k] - T);
        else if (P.wkind[k] == 2) p = w.x * (T + P.wval[k] * h / P.kT);
    }
    return float4(w.x, -w.y, -w.z, p);
}

// Central viscous flux (Stokes + Fourier) through an x face (i+1/2, j) from
// its 6-cell stencil (w00 | w10 normal, w0p/w0m/w1p/w1m transverse), as
// the vector ADDED to the convective flux (mirrors the CPU
// addViscousFluxes). One arithmetic for every path -> lock-step.
// `mu`, `kT`: viscosity and conductivity of the face; `T00`, `T10`: the
// temperatures of its two cells.
inline float4 viscCoreXT(float4 w00, float4 w10, float4 w0p, float4 w0m,
                         float4 w1p, float4 w1m, constant Params& P,
                         float mu, float kT, float T00, float T10) {
    const float ux = (w10.y - w00.y) / P.dx;
    const float vx = (w10.z - w00.z) / P.dx;
    const float Tx = (T10 - T00) / P.dx;
    const float uy = ((w0p.y + w1p.y) - (w0m.y + w1m.y)) / (4.0f * P.dy);
    const float vy = ((w0p.z + w1p.z) - (w0m.z + w1m.z)) / (4.0f * P.dy);
    const float txx = mu * ((4.0f / 3.0f) * ux - (2.0f / 3.0f) * vy);
    const float txy = mu * (uy + vx);
    const float ub = 0.5f * (w00.y + w10.y);
    const float vb = 0.5f * (w00.z + w10.z);
    return float4(0.0f, -txx, -txy, -(ub * txx + vb * txy + kT * Tx));
}
inline float4 viscCoreX(float4 w00, float4 w10, float4 w0p, float4 w0m,
                        float4 w1p, float4 w1m, constant Params& P,
                        float kT) {
    // (written out, not through viscCoreXT: the compiler then rounds as
    // it did before the gases had their own properties)
    const float ux = (w10.y - w00.y) / P.dx;
    const float vx = (w10.z - w00.z) / P.dx;
    const float Tx = (w10.w / w10.x - w00.w / w00.x) / P.dx;
    const float uy = ((w0p.y + w1p.y) - (w0m.y + w1m.y)) / (4.0f * P.dy);
    const float vy = ((w0p.z + w1p.z) - (w0m.z + w1m.z)) / (4.0f * P.dy);
    const float txx = P.mu * ((4.0f / 3.0f) * ux - (2.0f / 3.0f) * vy);
    const float txy = P.mu * (uy + vx);
    const float ub = 0.5f * (w00.y + w10.y);
    const float vb = 0.5f * (w00.z + w10.z);
    return float4(0.0f, -txx, -txy, -(ub * txx + vb * txy + kT * Tx));
}

// Same for a y face (i, j+1/2): w00 | w01 normal, wp0/wm0/wp1/wm1
// transverse.
inline float4 viscCoreYT(float4 w00, float4 w01, float4 wp0, float4 wm0,
                         float4 wp1, float4 wm1, constant Params& P,
                         float mu, float kT, float T00, float T01) {
    const float uy = (w01.y - w00.y) / P.dy;
    const float vy = (w01.z - w00.z) / P.dy;
    const float Ty = (T01 - T00) / P.dy;
    const float ux = ((wp0.y + wp1.y) - (wm0.y + wm1.y)) / (4.0f * P.dx);
    const float vx = ((wp0.z + wp1.z) - (wm0.z + wm1.z)) / (4.0f * P.dx);
    const float txy = mu * (uy + vx);
    const float tyy = mu * ((4.0f / 3.0f) * vy - (2.0f / 3.0f) * ux);
    const float ub = 0.5f * (w00.y + w01.y);
    const float vb = 0.5f * (w00.z + w01.z);
    return float4(0.0f, -txy, -tyy, -(ub * txy + vb * tyy + kT * Ty));
}
inline float4 viscCoreY(float4 w00, float4 w01, float4 wp0, float4 wm0,
                        float4 wp1, float4 wm1, constant Params& P,
                        float kT) {
    const float uy = (w01.y - w00.y) / P.dy;
    const float vy = (w01.z - w00.z) / P.dy;
    const float Ty = (w01.w / w01.x - w00.w / w00.x) / P.dy;
    const float ux = ((wp0.y + wp1.y) - (wm0.y + wm1.y)) / (4.0f * P.dx);
    const float vx = ((wp0.z + wp1.z) - (wm0.z + wm1.z)) / (4.0f * P.dx);
    const float txy = P.mu * (uy + vx);
    const float tyy = P.mu * ((4.0f / 3.0f) * vy - (2.0f / 3.0f) * ux);
    const float ub = 0.5f * (w00.y + w01.y);
    const float vb = 0.5f * (w00.z + w01.z);
    return float4(0.0f, -txy, -tyy, -(ub * txy + vb * tyy + kT * Ty));
}

// Viscous flux through the x face (i+1/2, j) of cell `id`, from t^n cell
// values. A solid neighbour becomes a no-slip ghost (mirror of the face's
// fluid cell) so the wall is adherent; a solid/solid face carries none.
// Mask 1 = body; mask 2 = ghost cell of a tight wall of the domain, whose
// own values are read (mirrors the CPU addViscousFluxes).
inline float4 viscFluxX(device const float4* q, device const uchar* solid,
                        constant Params& P, int id) {
    const bool sl = isBody(solid[id]), sr = isBody(solid[id + 1]);
    if (sl && sr) return float4(0.0f);
    const float4 f00 = toPrim(q[id]);
    const float4 f10 = toPrim(q[id + 1]);
    const float4 refF = sl ? f10 : f00;
    return viscCoreX(
        sl ? bodyGhost(f10, solid[id], P.dx, P) : f00,
        sr ? bodyGhost(f00, solid[id + 1], P.dx, P) : f10,
        isBody(solid[id + P.tx]) ? nsGhost(refF) : toPrim(q[id + P.tx]),
        isBody(solid[id - P.tx]) ? nsGhost(refF) : toPrim(q[id - P.tx]),
        isBody(solid[id + P.tx + 1]) ? nsGhost(refF) : toPrim(q[id + P.tx + 1]),
        isBody(solid[id - P.tx + 1]) ? nsGhost(refF) : toPrim(q[id - P.tx + 1]), P,
        P.kT);
}

inline float4 viscFluxY(device const float4* q, device const uchar* solid,
                        constant Params& P, int id) {
    const bool sb = isBody(solid[id]), st = isBody(solid[id + P.tx]);
    if (sb && st) return float4(0.0f);
    const float4 f00 = toPrim(q[id]);
    const float4 f01 = toPrim(q[id + P.tx]);
    const float4 refF = sb ? f01 : f00;
    return viscCoreY(
        sb ? bodyGhost(f01, solid[id], P.dy, P) : f00,
        st ? bodyGhost(f00, solid[id + P.tx], P.dy, P) : f01,
        isBody(solid[id + 1]) ? nsGhost(refF) : toPrim(q[id + 1]),
        isBody(solid[id - 1]) ? nsGhost(refF) : toPrim(q[id - 1]),
        isBody(solid[id + P.tx + 1]) ? nsGhost(refF) : toPrim(q[id + P.tx + 1]),
        isBody(solid[id + P.tx - 1]) ? nsGhost(refF) : toPrim(q[id + P.tx - 1]), P,
        P.kT);
}

// ---- kernel bodies --------------------------------------------------------

inline void predictorBody(device const float4* q, device float4* xL,
                          device float4* xR, device float4* yB,
                          device float4* yT, device const uchar* solid,
                          constant Params& P, int base, int i, int j) {
    const int id = base + j * P.tx + i;
    if (solid[id] != 0) return; // solid cell: not reconstructed

    const float4 q0 = q[id];
    // solid neighbours -> mirror state (reflective wall) for the slope
    const float4 qxl = solid[id - 1]
        ? float4(q0.x, -q0.y, q0.z, q0.w) : q[id - 1];
    const float4 qxr = solid[id + 1]
        ? float4(q0.x, -q0.y, q0.z, q0.w) : q[id + 1];
    const float4 qyb = solid[id - P.tx]
        ? float4(q0.x, q0.y, -q0.z, q0.w) : q[id - P.tx];
    const float4 qyt = solid[id + P.tx]
        ? float4(q0.x, q0.y, -q0.z, q0.w) : q[id + P.tx];
    const float4 dqx = limitedSlope(qxl, q0, qxr);
    const float4 dqy = limitedSlope(qyb, q0, qyt);

    const float4 xl = q0 - 0.5f * dqx;
    const float4 xr = q0 + 0.5f * dqx;
    const float4 yb = q0 - 0.5f * dqy;
    const float4 yt = q0 + 0.5f * dqy;

    const float hx = 0.5f * P.dt / P.dx;
    const float hy = 0.5f * P.dt / P.dy;
    float4 adv = hx * (fluxX(toPrim(xl)) - fluxX(toPrim(xr))) +
                 hy * (fluxY(toPrim(yb)) - fluxY(toPrim(yt)));
    if (P.gx != 0.0f || P.gy != 0.0f) {
        // half-dt gravity in the predictor (well balanced; mirrors the CPU)
        const float rho = max(q0.x, RHO_FLOOR);
        adv += (0.5f * P.dt) *
               float4(0.0f, rho * P.gx, rho * P.gy,
                      P.gx * q0.y + P.gy * q0.z);
    }
    if (P.mu > 0.0f && i >= NG - 1 && i <= NG + P.nx && j >= NG - 1 &&
        j <= NG + P.ny) {
        // half-dt viscous divergence on the ghost ring + interior (the
        // faces the update uses; mirrors the CPU)
        const float4 dv =
            (1.0f / P.dx) * (viscFluxX(q, solid, P, id - 1) -
                             viscFluxX(q, solid, P, id)) +
            (1.0f / P.dy) * (viscFluxY(q, solid, P, id - P.tx) -
                             viscFluxY(q, solid, P, id));
        adv += (0.5f * P.dt) * dv;
    }

    float4 fxl = xl + adv, fxr = xr + adv;
    float4 fyb = yb + adv, fyt = yt + adv;
    // Positivity fallback to first order (mirrors the CPU path).
    const auto bad = [](float4 c) {
        if (c.x <= RHO_FLOOR) return true;
        const float ke = 0.5f * (c.y * c.y + c.z * c.z) / c.x;
        return c.w - ke <= 0.0f;
    };
    if (bad(fxl) || bad(fxr) || bad(fyb) || bad(fyt)) {
        fxl = fxr = fyb = fyt = q0;
    }
    xL[id] = fxl;
    xR[id] = fxr;
    yB[id] = fyb;
    yT[id] = fyt;
}

inline void fluxXBody(device const float4* xL, device const float4* xR,
                      device const float4* q, device float4* Fx,
                      device const uchar* solid, constant Params& P,
                      int base, int i, int j) {
    const int id = base + j * P.tx + i;
    const bool sl = solid[id] != 0, sr = solid[id + 1] != 0;
    if (sl && sr) { Fx[id] = float4(0.0f); return; }
    float4 F;
    if (sr) { const float4 w = toPrim(xR[id]); F = wallFluxX(w, w.y); }
    else if (sl) { const float4 w = toPrim(xL[id + 1]); F = wallFluxX(w, -w.y); }
    else F = hllcFluxX(toPrim(xR[id]), toPrim(xL[id + 1]));
    if (P.mu > 0.0f) F += viscFluxX(q, solid, P, id);
    Fx[id] = F;
}

inline void fluxYBody(device const float4* yB, device const float4* yT,
                      device const float4* q, device float4* Fy,
                      device const uchar* solid, constant Params& P,
                      int base, int i, int j) {
    const int id = base + j * P.tx + i;
    const bool sb = solid[id] != 0, st = solid[id + P.tx] != 0;
    if (sb && st) { Fy[id] = float4(0.0f); return; }
    float4 F;
    if (st) { const float4 w = toPrim(yT[id]); F = wallFluxY(w, w.z); }
    else if (sb) { const float4 w = toPrim(yB[id + P.tx]); F = wallFluxY(w, -w.z); }
    else F = hllcFluxY(toPrim(yT[id]), toPrim(yB[id + P.tx]));
    if (P.mu > 0.0f) F += viscFluxY(q, solid, P, id);
    Fy[id] = F;
}

inline void updateBody(device float4* q, device const float4* Fx,
                       device const float4* Fy, device const uchar* solid,
                       constant Params& P, int base, int i, int j) {
    const int id = base + j * P.tx + i;
    if (solid[id] != 0) return; // solid cell: frozen
    float4 qn = q[id] + (P.dt / P.dx) * (Fx[id - 1] - Fx[id]) +
                (P.dt / P.dy) * (Fy[id - P.tx] - Fy[id]);
    if (P.gx != 0.0f || P.gy != 0.0f) {
        // gravity split source; same arithmetic order as the CPU path
        const float rho = max(qn.x, RHO_FLOOR);
        const float mx0 = qn.y, my0 = qn.z;
        qn.y += P.dt * rho * P.gx;
        qn.z += P.dt * rho * P.gy;
        qn.w += 0.5f * P.dt *
                (P.gx * (mx0 + qn.y) + P.gy * (my0 + qn.z));
    }
    q[id] = qn;
}

// Max wave speed per direction + min density (viscous dt limit):
// simdgroup reduction, then one atomic per simdgroup. Positive float bit
// patterns compare like uints.
inline void waveBody(device const float4* q, device atomic_uint* smax,
                     constant Params& P, int base, int i, int j) {
    const float4 w = toPrim(q[base + j * P.tx + i]);
    const float c = soundSpeed(w);

    const float sx = simd_max(fabs(w.y) + c);
    const float sy = simd_max(fabs(w.z) + c);
    const float rmn = simd_min(w.x);
    if (simd_is_first()) {
        atomic_fetch_max_explicit(&smax[0], as_type<uint>(sx),
                                  memory_order_relaxed);
        atomic_fetch_max_explicit(&smax[1], as_type<uint>(sy),
                                  memory_order_relaxed);
        atomic_fetch_min_explicit(&smax[2], as_type<uint>(rmn),
                                  memory_order_relaxed);
    }
}

// ---- plain kernels (one grid) ---------------------------------------------

kernel void predictor(device const float4* q [[buffer(0)]],
                      device float4* xL [[buffer(1)]],
                      device float4* xR [[buffer(2)]],
                      device float4* yB [[buffer(3)]],
                      device float4* yT [[buffer(4)]],
                      device const uchar* solid [[buffer(5)]],
                      constant Params& P [[buffer(6)]],
                      uint2 g [[thread_position_in_grid]])
{
    predictorBody(q, xL, xR, yB, yT, solid, P, 0, int(g.x) + 1,
                  int(g.y) + 1);
}

kernel void flux_x(device const float4* xL [[buffer(0)]],
                   device const float4* xR [[buffer(1)]],
                   device const float4* q [[buffer(2)]],
                   device float4* Fx [[buffer(3)]],
                   device const uchar* solid [[buffer(4)]],
                   constant Params& P [[buffer(5)]],
                   uint2 g [[thread_position_in_grid]])
{
    fluxXBody(xL, xR, q, Fx, solid, P, 0, int(g.x) + NG - 1, int(g.y) + NG);
}

kernel void flux_y(device const float4* yB [[buffer(0)]],
                   device const float4* yT [[buffer(1)]],
                   device const float4* q [[buffer(2)]],
                   device float4* Fy [[buffer(3)]],
                   device const uchar* solid [[buffer(4)]],
                   constant Params& P [[buffer(5)]],
                   uint2 g [[thread_position_in_grid]])
{
    fluxYBody(yB, yT, q, Fy, solid, P, 0, int(g.x) + NG, int(g.y) + NG - 1);
}

kernel void update_cons(device float4* q [[buffer(0)]],
                        device const float4* Fx [[buffer(1)]],
                        device const float4* Fy [[buffer(2)]],
                        device const uchar* solid [[buffer(3)]],
                        constant Params& P [[buffer(4)]],
                        uint2 g [[thread_position_in_grid]])
{
    updateBody(q, Fx, Fy, solid, P, 0, int(g.x) + NG, int(g.y) + NG);
}

kernel void wave_speed(device const float4* q [[buffer(0)]],
                       device atomic_uint* smax [[buffer(1)]],
                       constant Params& P [[buffer(2)]],
                       uint2 g [[thread_position_in_grid]])
{
    waveBody(q, smax, P, 0, int(g.x) + NG, int(g.y) + NG);
}

// ---- pool kernels (all AMR patches in one dispatch) -----------------------

kernel void predictor_pool(device const float4* q [[buffer(0)]],
                           device float4* xL [[buffer(1)]],
                           device float4* xR [[buffer(2)]],
                           device float4* yB [[buffer(3)]],
                           device float4* yT [[buffer(4)]],
                           device const uchar* solid [[buffer(5)]],
                           constant Params& P [[buffer(6)]],
                           device const uint* slots [[buffer(7)]],
                           uint3 g [[thread_position_in_grid]])
{
    predictorBody(q, xL, xR, yB, yT, solid, P, int(slots[g.z]) * P.stride,
                  int(g.x) + 1, int(g.y) + 1);
}

kernel void flux_x_pool(device const float4* xL [[buffer(0)]],
                        device const float4* xR [[buffer(1)]],
                        device const float4* q [[buffer(2)]],
                        device float4* Fx [[buffer(3)]],
                        device const uchar* solid [[buffer(4)]],
                        constant Params& P [[buffer(5)]],
                        device const uint* slots [[buffer(6)]],
                        uint3 g [[thread_position_in_grid]])
{
    fluxXBody(xL, xR, q, Fx, solid, P, int(slots[g.z]) * P.stride,
              int(g.x) + NG - 1, int(g.y) + NG);
}

kernel void flux_y_pool(device const float4* yB [[buffer(0)]],
                        device const float4* yT [[buffer(1)]],
                        device const float4* q [[buffer(2)]],
                        device float4* Fy [[buffer(3)]],
                        device const uchar* solid [[buffer(4)]],
                        constant Params& P [[buffer(5)]],
                        device const uint* slots [[buffer(6)]],
                        uint3 g [[thread_position_in_grid]])
{
    fluxYBody(yB, yT, q, Fy, solid, P, int(slots[g.z]) * P.stride,
              int(g.x) + NG, int(g.y) + NG - 1);
}

kernel void update_pool(device float4* q [[buffer(0)]],
                        device const float4* Fx [[buffer(1)]],
                        device const float4* Fy [[buffer(2)]],
                        device const uchar* solid [[buffer(3)]],
                        constant Params& P [[buffer(4)]],
                        device const uint* slots [[buffer(5)]],
                        uint3 g [[thread_position_in_grid]])
{
    updateBody(q, Fx, Fy, solid, P, int(slots[g.z]) * P.stride,
               int(g.x) + NG, int(g.y) + NG);
}

kernel void wave_pool(device const float4* q [[buffer(0)]],
                      device atomic_uint* smax [[buffer(1)]],
                      constant Params& P [[buffer(2)]],
                      device const uint* slots [[buffer(3)]],
                      uint3 g [[thread_position_in_grid]])
{
    waveBody(q, smax, P, int(slots[g.z]) * P.stride, int(g.x) + NG,
             int(g.y) + NG);
}

// ---- two-gas kernels (species transport, mirrors Muscl2DSpecies.hpp) ------
//
// Cell scalars ride in a float2 buffer s = (phi, Gamma); the predictor
// emits packed face buffers fX = (yxL, yxR, gxL, gxR) and
// fY = (yyB, yyT, gyB, gyT); the flux kernels emit packed scalar fluxes
// sFx = (Fpx, Ssx, Fgx, 0). Reconstruction is PRIMITIVE + Gamma with the
// face Gamma advanced by half dt (see the CPU file for the why).

inline float4 toPrimG(float4 q, float G) {
    const float rho = max(q.x, RHO_FLOOR);
    const float u = q.y / rho;
    const float v = q.z / rho;
    const float p = max((q.w - 0.5f * rho * (u * u + v * v)) / G, P_FLOOR);
    return float4(rho, u, v, p);
}
inline float4 toConsG(float4 w, float G) {
    const float ke = 0.5f * w.x * (w.y * w.y + w.z * w.z);
    return float4(w.x, w.x * w.y, w.x * w.z, w.w * G + ke);
}

// Viscous flux of the two-gas path (no immersed bodies there): the
// temperature p / rho takes the pressure of each cell's own Gamma, and the
// conductivity of the face is mu (1 + Gamma) / Pr at the mean Gamma of its
// two cells, written from P.kT as the CPU heatConductivityG does.
inline float kTofG(constant Params& P, float Ga, float Gb) {
    return P.kT * ((GAMMA - 1.0f) / GAMMA) * (1.0f + 0.5f * (Ga + Gb));
}
inline float4 primSc(device const float4* q, device const float2* sc, int c) {
    return toPrimG(q[c], sc[c].y);
}
// Gases with their own properties (P.trOn, mirrors the CPU GasTransport):
// mass fraction of gas 2, then R, mu and k = (1 + Gamma) R mu / Pr of a cell.
inline float trY(device const float4* q, device const float2* sc, int c) {
    return clamp(sc[c].x / max(q[c].x, RHO_FLOOR), 0.0f, 1.0f);
}
inline float trR(constant Params& P, float Y) {
    return P.r1 + Y * (P.r2 - P.r1);
}
inline float trMu(constant Params& P, float Y) {
    return P.mu1 + Y * (P.mu2 - P.mu1);
}
inline float trK(constant Params& P, float Y, float G) {
    return (1.0f + G) * trR(P, Y) * (P.mp1 + Y * (P.mp2 - P.mp1));
}
// the same with the properties of each gas (P.trOn)
inline float4 viscFluxXGT(device const float4* q,
        device const float2* sc, constant Params& P, int id) {
    const float4 a = primSc(q, sc, id), b = primSc(q, sc, id + 1);
    const float Ya = trY(q, sc, id), Yb = trY(q, sc, id + 1);
    return viscCoreXT(
        a, b, primSc(q, sc, id + P.tx), primSc(q, sc, id - P.tx),
        primSc(q, sc, id + P.tx + 1), primSc(q, sc, id - P.tx + 1), P,
        0.5f * (trMu(P, Ya) + trMu(P, Yb)),
        0.5f * (trK(P, Ya, sc[id].y) + trK(P, Yb, sc[id + 1].y)),
        a.w / (a.x * trR(P, Ya)), b.w / (b.x * trR(P, Yb)));
}
inline float4 viscFluxXG(device const float4* q, device const float2* sc,
                         constant Params& P, int id) {
    if (P.trOn != 0) return viscFluxXGT(q, sc, P, id);
    return viscCoreX(primSc(q, sc, id), primSc(q, sc, id + 1),
                     primSc(q, sc, id + P.tx), primSc(q, sc, id - P.tx),
                     primSc(q, sc, id + P.tx + 1),
                     primSc(q, sc, id - P.tx + 1), P,
                     kTofG(P, sc[id].y, sc[id + 1].y));
}
// the same with the properties of each gas (P.trOn)
inline float4 viscFluxYGT(device const float4* q,
        device const float2* sc, constant Params& P, int id) {
    const float4 a = primSc(q, sc, id), b = primSc(q, sc, id + P.tx);
    const float Ya = trY(q, sc, id), Yb = trY(q, sc, id + P.tx);
    return viscCoreYT(
        a, b, primSc(q, sc, id + 1), primSc(q, sc, id - 1),
        primSc(q, sc, id + P.tx + 1), primSc(q, sc, id + P.tx - 1), P,
        0.5f * (trMu(P, Ya) + trMu(P, Yb)),
        0.5f * (trK(P, Ya, sc[id].y) + trK(P, Yb, sc[id + P.tx].y)),
        a.w / (a.x * trR(P, Ya)), b.w / (b.x * trR(P, Yb)));
}
inline float4 viscFluxYG(device const float4* q, device const float2* sc,
                         constant Params& P, int id) {
    if (P.trOn != 0) return viscFluxYGT(q, sc, P, id);
    return viscCoreY(primSc(q, sc, id), primSc(q, sc, id + P.tx),
                     primSc(q, sc, id + 1), primSc(q, sc, id - 1),
                     primSc(q, sc, id + P.tx + 1),
                     primSc(q, sc, id + P.tx - 1), P,
                     kTofG(P, sc[id].y, sc[id + P.tx].y));
}
inline float4 fluxXG(float4 w, float G) {
    const float4 q = toConsG(w, G);
    return float4(q.y, q.y * w.y + w.w, q.z * w.y, (q.w + w.w) * w.y);
}
inline float4 fluxYG(float4 w, float G) {
    const float4 q = toConsG(w, G);
    return float4(q.z, q.y * w.z, q.z * w.z + w.w, (q.w + w.w) * w.z);
}

inline float mcSlope1(float dm, float dp) {
    if (dm * dp <= 0.0f) return 0.0f;
    const float c = 0.5f * (dm + dp);
    return copysign(min(abs(c), 2.0f * min(abs(dm), abs(dp))), c);
}

// HLLC with per-side gamma; also returns the contact speed Ss.
inline float4 hllcFluxXG(float4 L, float gL, float4 R, float gR,
                         thread float& SsOut) {
    const float cL = sqrt(gL * L.w / L.x);
    const float cR = sqrt(gR * R.w / R.x);
    const float GL = 1.0f / (gL - 1.0f), GR = 1.0f / (gR - 1.0f);

    const float rhoBar = 0.5f * (L.x + R.x);
    const float cBar = 0.5f * (cL + cR);
    const float pPvrs =
        0.5f * (L.w + R.w) - 0.5f * (R.y - L.y) * rhoBar * cBar;
    const float pStar = max(0.0f, pPvrs);

    const float qfL = pStar <= L.w
        ? 1.0f
        : sqrt(1.0f + (gL + 1.0f) / (2.0f * gL) * (pStar / L.w - 1.0f));
    const float qfR = pStar <= R.w
        ? 1.0f
        : sqrt(1.0f + (gR + 1.0f) / (2.0f * gR) * (pStar / R.w - 1.0f));
    const float SL = L.y - cL * qfL;
    const float SR = R.y + cR * qfR;
    const float Ss =
        (R.w - L.w + L.x * L.y * (SL - L.y) - R.x * R.y * (SR - R.y)) /
        (L.x * (SL - L.y) - R.x * (SR - R.y));
    SsOut = Ss;

    const auto side = [&](float4 w, float G, float S) {
        const float4 q = toConsG(w, G);
        const float4 f =
            float4(q.y, q.y * w.y + w.w, q.z * w.y, (q.w + w.w) * w.y);
        const float coef = w.x * (S - w.y) / (S - Ss);
        const float4 qs = float4(
            coef, coef * Ss, coef * w.z,
            coef * (q.w / w.x +
                    (Ss - w.y) * (Ss + w.w / (w.x * (S - w.y)))));
        return f + S * (qs - q);
    };
    if (SL >= 0.0f) return fluxXG(L, GL);
    if (Ss >= 0.0f) return side(L, GL, SL);
    if (SR >= 0.0f) return side(R, GR, SR);
    return fluxXG(R, GR);
}

inline void predictorYBody(device const float4* q, device const float2* sc,
                           device float4* xL, device float4* xR,
                           device float4* yB, device float4* yT,
                           device float4* fX, device float4* fY,
                           constant Params& P, int base, int i, int j) {
    const int id = base + j * P.tx + i;
    const int iw = id - 1, ie = id + 1;
    const int js = id - P.tx, jn = id + P.tx;

    const float4 q0 = q[id];
    const float hx = 0.5f * P.dt / P.dx;
    const float hy = 0.5f * P.dt / P.dy;
    const float Gmin = min(1.0f / (P.g1 - 1.0f), 1.0f / (P.g2 - 1.0f));
    const float Gmax = max(1.0f / (P.g1 - 1.0f), 1.0f / (P.g2 - 1.0f));

    const auto Yof = [&](int a) {
        return clamp(sc[a].x / max(q[a].x, RHO_FLOOR), 0.0f, 1.0f);
    };
    const float Y0 = Yof(id);
    const float dYx = mcSlope1(Y0 - Yof(iw), Yof(ie) - Y0);
    const float dYy = mcSlope1(Y0 - Yof(js), Yof(jn) - Y0);
    float4 fxv = clamp(float4(Y0 - 0.5f * dYx, Y0 + 0.5f * dYx, 0.0f, 0.0f),
                       0.0f, 1.0f);
    float4 fyv = clamp(float4(Y0 - 0.5f * dYy, Y0 + 0.5f * dYy, 0.0f, 0.0f),
                       0.0f, 1.0f);

    const float G0 = sc[id].y;
    const float dGx = mcSlope1(G0 - sc[iw].y, sc[ie].y - G0);
    const float dGy = mcSlope1(G0 - sc[js].y, sc[jn].y - G0);
    const float u0c = q0.y / max(q0.x, RHO_FLOOR);
    const float v0c = q0.z / max(q0.x, RHO_FLOOR);
    const float gAdv = hx * u0c * dGx + hy * v0c * dGy;
    fxv.z = clamp(G0 - 0.5f * dGx - gAdv, Gmin, Gmax);
    fxv.w = clamp(G0 + 0.5f * dGx - gAdv, Gmin, Gmax);
    fyv.z = clamp(G0 - 0.5f * dGy - gAdv, Gmin, Gmax);
    fyv.w = clamp(G0 + 0.5f * dGy - gAdv, Gmin, Gmax);

    // primitive slopes; face states rebuilt from face prims + face Gamma
    const float4 w0 = toPrimG(q0, G0);
    const float4 wm = toPrimG(q[iw], sc[iw].y);
    const float4 wp = toPrimG(q[ie], sc[ie].y);
    const float4 wb = toPrimG(q[js], sc[js].y);
    const float4 wt = toPrimG(q[jn], sc[jn].y);
    float4 dwx, dwy;
    for (int c = 0; c < 4; ++c) {
        dwx[c] = mcSlope1(w0[c] - wm[c], wp[c] - w0[c]);
        dwy[c] = mcSlope1(w0[c] - wb[c], wt[c] - w0[c]);
    }
    const auto face = [&](float4 w, float sgn, float4 d) {
        float4 f = w + sgn * 0.5f * d;
        f.x = max(f.x, RHO_FLOOR);
        f.w = max(f.w, P_FLOOR);
        return f;
    };
    const float4 pxl = face(w0, -1.0f, dwx);
    const float4 pxr = face(w0, +1.0f, dwx);
    const float4 pyb = face(w0, -1.0f, dwy);
    const float4 pyt = face(w0, +1.0f, dwy);

    float4 adv = hx * (fluxXG(pxl, fxv.z) - fluxXG(pxr, fxv.w)) +
                 hy * (fluxYG(pyb, fyv.z) - fluxYG(pyt, fyv.w));
    if (P.mu > 0.0f && i >= NG - 1 && i <= NG + P.nx && j >= NG - 1 &&
        j <= NG + P.ny) { // half-dt viscous divergence (mirrors the CPU)
        const float4 dv =
            (1.0f / P.dx) * (viscFluxXG(q, sc, P, id - 1) -
                             viscFluxXG(q, sc, P, id)) +
            (1.0f / P.dy) * (viscFluxYG(q, sc, P, id - P.tx) -
                             viscFluxYG(q, sc, P, id));
        adv += (0.5f * P.dt) * dv;
    }
    float4 fxl = toConsG(pxl, fxv.z) + adv;
    float4 fxr = toConsG(pxr, fxv.w) + adv;
    float4 fyb = toConsG(pyb, fyv.z) + adv;
    float4 fyt = toConsG(pyt, fyv.w) + adv;

    const auto bad = [](float4 c) {
        if (c.x <= RHO_FLOOR) return true;
        const float ke = 0.5f * (c.y * c.y + c.z * c.z) / c.x;
        return c.w - ke <= 0.0f;
    };
    if (bad(fxl) || bad(fxr) || bad(fyb) || bad(fyt)) {
        fxl = fxr = fyb = fyt = q0;
        fxv = float4(Y0, Y0, G0, G0);
        fyv = float4(Y0, Y0, G0, G0);
    }
    xL[id] = fxl;
    xR[id] = fxr;
    yB[id] = fyb;
    yT[id] = fyt;
    fX[id] = fxv;
    fY[id] = fyv;
}

// wallPressure for a gas of ratio `gam` (mirrors the CPU wallPressureG).
inline float wallPressureG(float4 W, float un, float gam) {
    const float c = sqrt(gam * W.w / W.x);
    const float A = 2.0f / ((gam + 1.0f) * W.x);
    const float B = (gam - 1.0f) / (gam + 1.0f) * W.w;
    const float m = (gam - 1.0f) / (2.0f * gam);
    float p = max(P_FLOOR, W.w + un * W.x * c);
    for (int it = 0; it < 30; ++it) {
        float f, df;
        if (p > W.w) {
            const float s = sqrt(A / (p + B));
            f = (p - W.w) * s;
            df = s * (1.0f - 0.5f * (p - W.w) / (p + B));
        } else {
            f = 2.0f * c / (gam - 1.0f) * (pow(p / W.w, m) - 1.0f);
            df = 1.0f / (W.x * c) * pow(p / W.w, -(gam + 1.0f) / (2.0f * gam));
        }
        const float step = (f - un) / df;
        p = max(P_FLOOR, p - step);
        if (fabs(step) < 1e-6f * (p + P_FLOOR)) break;
    }
    return p;
}

// `wall`: mask whose value 2 marks the ghost cells of a tight wall of the
// domain; their faces get the wall flux of the interior face state (no
// mass, species or energy; contact at rest), as in the CPU step2DY.
inline void fluxXYBody(device const float4* xL, device const float4* xR,
                       device const float4* fX, device const float4* q,
                       device float4* Fx, device float4* sFx,
                       device const uchar* wall, device const float2* sc,
                       constant Params& P, int base, int i, int j) {
    const int id = base + j * P.tx + i;
    const int idp = id + 1;
    const float GL = fX[id].w, GR = fX[idp].z;
    const bool wl = wall[id] == 2, wr = wall[idp] == 2;
    if (wl != wr) {
        const float G = wr ? GL : GR;
        const float4 w = toPrimG(wr ? xR[id] : xL[idp], G);
        float4 F = float4(0.0f, wallPressureG(w, wr ? w.y : -w.y,
                                              1.0f + 1.0f / G), 0.0f, 0.0f);
        if (P.mu > 0.0f) F += viscFluxXG(q, sc, P, id);
        Fx[id] = F;
        sFx[id] = float4(0.0f);
        return;
    }
    float ss = 0.0f;
    float4 F = hllcFluxXG(toPrimG(xR[id], GL), 1.0f + 1.0f / GL,
                          toPrimG(xL[idp], GR), 1.0f + 1.0f / GR, ss);
    if (P.mu > 0.0f) F += viscFluxXG(q, sc, P, id);
    Fx[id] = F;
    sFx[id] = float4(F.x * (F.x > 0.0f ? fX[id].y : fX[idp].x), ss,
                     ss * (ss > 0.0f ? GL : GR), 0.0f);
}

inline void fluxYYBody(device const float4* yB, device const float4* yT,
                       device const float4* fY, device const float4* q,
                       device float4* Fy, device float4* sFy,
                       device const uchar* wall, device const float2* sc,
                       constant Params& P, int base, int i, int j) {
    const int id = base + j * P.tx + i;
    const int idp = id + P.tx;
    const float GB = fY[id].w, GT = fY[idp].z;
    const bool wl = wall[id] == 2, wr = wall[idp] == 2;
    if (wl != wr) {
        const float G = wr ? GB : GT;
        const float4 w = toPrimG(wr ? yT[id] : yB[idp], G);
        float4 F = float4(0.0f, 0.0f, wallPressureG(w, wr ? w.z : -w.z,
                                                    1.0f + 1.0f / G), 0.0f);
        if (P.mu > 0.0f) F += viscFluxYG(q, sc, P, id);
        Fy[id] = F;
        sFy[id] = float4(0.0f);
        return;
    }
    const float4 L = toPrimG(yT[id], GB);
    const float4 R = toPrimG(yB[idp], GT);
    float ss = 0.0f;
    const float4 fr = hllcFluxXG(float4(L.x, L.z, L.y, L.w),
                                 1.0f + 1.0f / GB,
                                 float4(R.x, R.z, R.y, R.w),
                                 1.0f + 1.0f / GT, ss);
    float4 F = float4(fr.x, fr.z, fr.y, fr.w);
    if (P.mu > 0.0f) F += viscFluxYG(q, sc, P, id);
    Fy[id] = F;
    sFy[id] = float4(F.x * (F.x > 0.0f ? fY[id].y : fY[idp].x), ss,
                     ss * (ss > 0.0f ? GB : GT), 0.0f);
}

inline void updateYBody(device float4* q, device float2* sc,
                        device const float4* Fx, device const float4* Fy,
                        device const float4* sFx, device const float4* sFy,
                        constant Params& P, int base, int i, int j) {
    const int id = base + j * P.tx + i;
    const int iw = id - 1, js = id - P.tx;
    const float lx = P.dt / P.dx, ly = P.dt / P.dy;
    const float Gmin = min(1.0f / (P.g1 - 1.0f), 1.0f / (P.g2 - 1.0f));
    const float Gmax = max(1.0f / (P.g1 - 1.0f), 1.0f / (P.g2 - 1.0f));

    q[id] = q[id] + lx * (Fx[iw] - Fx[id]) + ly * (Fy[js] - Fy[id]);
    float2 sv = sc[id];
    sv.x += lx * (sFx[iw].x - sFx[id].x) + ly * (sFy[js].x - sFy[id].x);
    sv.y = clamp(sv.y -
                     lx * (sFx[id].z - sFx[iw].z -
                           sv.y * (sFx[id].y - sFx[iw].y)) -
                     ly * (sFy[id].z - sFy[js].z -
                           sv.y * (sFy[id].y - sFy[js].y)),
                 Gmin, Gmax);
    sc[id] = sv;
}

inline void waveYBody(device const float4* q, device const float2* sc,
                      device atomic_uint* smax, constant Params& P,
                      int base, int i, int j) {
    const int id = base + j * P.tx + i;
    const float4 w = toPrimG(q[id], sc[id].y);
    const float c = sqrt((1.0f + 1.0f / sc[id].y) * w.w / w.x);

    const float sx = simd_max(fabs(w.y) + c);
    const float sy = simd_max(fabs(w.z) + c);
    const float rmn = simd_min(w.x);
    if (simd_is_first()) {
        atomic_fetch_max_explicit(&smax[0], as_type<uint>(sx),
                                  memory_order_relaxed);
        atomic_fetch_max_explicit(&smax[1], as_type<uint>(sy),
                                  memory_order_relaxed);
        atomic_fetch_min_explicit(&smax[2], as_type<uint>(rmn),
                                  memory_order_relaxed);
    }
}

// ---- plain species kernels -------------------------------------------------

kernel void predictor_y(device const float4* q [[buffer(0)]],
                        device const float2* sc [[buffer(1)]],
                        device float4* xL [[buffer(2)]],
                        device float4* xR [[buffer(3)]],
                        device float4* yB [[buffer(4)]],
                        device float4* yT [[buffer(5)]],
                        device float4* fX [[buffer(6)]],
                        device float4* fY [[buffer(7)]],
                        constant Params& P [[buffer(8)]],
                        uint2 g [[thread_position_in_grid]])
{
    predictorYBody(q, sc, xL, xR, yB, yT, fX, fY, P, 0, int(g.x) + 1,
                   int(g.y) + 1);
}

kernel void flux_x_y(device const float4* xL [[buffer(0)]],
                     device const float4* xR [[buffer(1)]],
                     device const float4* fX [[buffer(2)]],
                     device const float4* q [[buffer(3)]],
                     device float4* Fx [[buffer(4)]],
                     device float4* sFx [[buffer(5)]],
                     device const uchar* wall [[buffer(6)]],
                     device const float2* sc [[buffer(7)]],
                     constant Params& P [[buffer(8)]],
                     uint2 g [[thread_position_in_grid]])
{
    fluxXYBody(xL, xR, fX, q, Fx, sFx, wall, sc, P, 0, int(g.x) + NG - 1,
               int(g.y) + NG);
}

kernel void flux_y_y(device const float4* yB [[buffer(0)]],
                     device const float4* yT [[buffer(1)]],
                     device const float4* fY [[buffer(2)]],
                     device const float4* q [[buffer(3)]],
                     device float4* Fy [[buffer(4)]],
                     device float4* sFy [[buffer(5)]],
                     device const uchar* wall [[buffer(6)]],
                     device const float2* sc [[buffer(7)]],
                     constant Params& P [[buffer(8)]],
                     uint2 g [[thread_position_in_grid]])
{
    fluxYYBody(yB, yT, fY, q, Fy, sFy, wall, sc, P, 0, int(g.x) + NG,
               int(g.y) + NG - 1);
}

kernel void update_y(device float4* q [[buffer(0)]],
                     device float2* sc [[buffer(1)]],
                     device const float4* Fx [[buffer(2)]],
                     device const float4* Fy [[buffer(3)]],
                     device const float4* sFx [[buffer(4)]],
                     device const float4* sFy [[buffer(5)]],
                     constant Params& P [[buffer(6)]],
                     uint2 g [[thread_position_in_grid]])
{
    updateYBody(q, sc, Fx, Fy, sFx, sFy, P, 0, int(g.x) + NG,
                int(g.y) + NG);
}

kernel void wave_y(device const float4* q [[buffer(0)]],
                   device const float2* sc [[buffer(1)]],
                   device atomic_uint* smax [[buffer(2)]],
                   constant Params& P [[buffer(3)]],
                   uint2 g [[thread_position_in_grid]])
{
    waveYBody(q, sc, smax, P, 0, int(g.x) + NG, int(g.y) + NG);
}

// ---- pool species kernels ---------------------------------------------------

kernel void predictor_y_pool(device const float4* q [[buffer(0)]],
                             device const float2* sc [[buffer(1)]],
                             device float4* xL [[buffer(2)]],
                             device float4* xR [[buffer(3)]],
                             device float4* yB [[buffer(4)]],
                             device float4* yT [[buffer(5)]],
                             device float4* fX [[buffer(6)]],
                             device float4* fY [[buffer(7)]],
                             constant Params& P [[buffer(8)]],
                             device const uint* slots [[buffer(9)]],
                             uint3 g [[thread_position_in_grid]])
{
    predictorYBody(q, sc, xL, xR, yB, yT, fX, fY, P,
                   int(slots[g.z]) * P.stride, int(g.x) + 1, int(g.y) + 1);
}

kernel void flux_x_y_pool(device const float4* xL [[buffer(0)]],
                          device const float4* xR [[buffer(1)]],
                          device const float4* fX [[buffer(2)]],
                          device const float4* q [[buffer(3)]],
                          device float4* Fx [[buffer(4)]],
                          device float4* sFx [[buffer(5)]],
                          device const uchar* wall [[buffer(6)]],
                          device const float2* sc [[buffer(7)]],
                          constant Params& P [[buffer(8)]],
                          device const uint* slots [[buffer(9)]],
                          uint3 g [[thread_position_in_grid]])
{
    fluxXYBody(xL, xR, fX, q, Fx, sFx, wall, sc, P, int(slots[g.z]) * P.stride,
               int(g.x) + NG - 1, int(g.y) + NG);
}

kernel void flux_y_y_pool(device const float4* yB [[buffer(0)]],
                          device const float4* yT [[buffer(1)]],
                          device const float4* fY [[buffer(2)]],
                          device const float4* q [[buffer(3)]],
                          device float4* Fy [[buffer(4)]],
                          device float4* sFy [[buffer(5)]],
                          device const uchar* wall [[buffer(6)]],
                          device const float2* sc [[buffer(7)]],
                          constant Params& P [[buffer(8)]],
                          device const uint* slots [[buffer(9)]],
                          uint3 g [[thread_position_in_grid]])
{
    fluxYYBody(yB, yT, fY, q, Fy, sFy, wall, sc, P, int(slots[g.z]) * P.stride,
               int(g.x) + NG, int(g.y) + NG - 1);
}

kernel void update_y_pool(device float4* q [[buffer(0)]],
                          device float2* sc [[buffer(1)]],
                          device const float4* Fx [[buffer(2)]],
                          device const float4* Fy [[buffer(3)]],
                          device const float4* sFx [[buffer(4)]],
                          device const float4* sFy [[buffer(5)]],
                          constant Params& P [[buffer(6)]],
                          device const uint* slots [[buffer(7)]],
                          uint3 g [[thread_position_in_grid]])
{
    updateYBody(q, sc, Fx, Fy, sFx, sFy, P, int(slots[g.z]) * P.stride,
                int(g.x) + NG, int(g.y) + NG);
}

kernel void wave_y_pool(device const float4* q [[buffer(0)]],
                        device const float2* sc [[buffer(1)]],
                        device atomic_uint* smax [[buffer(2)]],
                        constant Params& P [[buffer(3)]],
                        device const uint* slots [[buffer(4)]],
                        uint3 g [[thread_position_in_grid]])
{
    waveYBody(q, sc, smax, P, int(slots[g.z]) * P.stride, int(g.x) + NG,
              int(g.y) + NG);
}

// ---- WENO5 + SSP-RK3 kernels (mirrors solver/Weno2D.hpp) ------------------
//
// WENO5 (Jiang-Shu) reconstruction of the primitive face states fed to
// HLLC (LLF splitting smeared contacts/shear; see the CPU file).
// The flux kernels also accumulate the RK-weighted flux sum (zeroed at
// stage 0) that the CPU refluxing reads; rk_update captures u0 at
// stage 0 and applies q = rka*u0 + rkb*(q + dt L).

inline float weno5rec(float v0, float v1, float v2, float v3, float v4) {
    const float EPS = 1e-6f;
    const float q0 = (2.0f * v0 - 7.0f * v1 + 11.0f * v2) / 6.0f;
    const float q1 = (-v1 + 5.0f * v2 + 2.0f * v3) / 6.0f;
    const float q2 = (2.0f * v2 + 5.0f * v3 - v4) / 6.0f;
    const float c13 = 13.0f / 12.0f;
    const float b0 = c13 * (v0 - 2.0f * v1 + v2) * (v0 - 2.0f * v1 + v2) +
                     0.25f * (v0 - 4.0f * v1 + 3.0f * v2) *
                         (v0 - 4.0f * v1 + 3.0f * v2);
    const float b1 = c13 * (v1 - 2.0f * v2 + v3) * (v1 - 2.0f * v2 + v3) +
                     0.25f * (v1 - v3) * (v1 - v3);
    const float b2 = c13 * (v2 - 2.0f * v3 + v4) * (v2 - 2.0f * v3 + v4) +
                     0.25f * (3.0f * v2 - 4.0f * v3 + v4) *
                         (3.0f * v2 - 4.0f * v3 + v4);
    const float w0 = 0.1f / ((EPS + b0) * (EPS + b0));
    const float w1 = 0.6f / ((EPS + b1) * (EPS + b1));
    const float w2 = 0.3f / ((EPS + b2) * (EPS + b2));
    return (w0 * q0 + w1 * q1 + w2 * q2) / (w0 + w1 + w2);
}

// `wall`: 2 in the ghost cells of a tight wall of the domain; their faces
// get the wall flux of the reconstructed interior state (cf. wenoFluxes).
inline void wenoFluxBody(device const float4* q, device float4* F,
                         device float4* FA, device const uchar* wall,
                         constant Params& P, int base,
                         int i, int j, int str, bool xDir) {
    const int id = base + j * P.tx + i;
    float4 w[6];
    for (int k = 0; k < 6; ++k)
        w[k] = toPrim(q[id + (k - 2) * str]);
    float4 L, R;
    for (int m = 0; m < 4; ++m) {
        L[m] = weno5rec(w[0][m], w[1][m], w[2][m], w[3][m], w[4][m]);
        R[m] = weno5rec(w[5][m], w[4][m], w[3][m], w[2][m], w[1][m]);
    }
    L.x = max(L.x, RHO_FLOOR); L.w = max(L.w, P_FLOOR);
    R.x = max(R.x, RHO_FLOOR); R.w = max(R.w, P_FLOOR);
    const bool wl = wall[id] == 2, wr = wall[id + str] == 2;
    float4 out;
    if (wl != wr) {
        const float4 W = wr ? L : R;
        const float un = xDir ? W.y : W.z;
        out = xDir ? wallFluxX(W, wr ? un : -un) : wallFluxY(W, wr ? un : -un);
    } else {
        out = xDir ? hllcFluxX(L, R) : hllcFluxY(L, R);
    }

    // viscous flux: same 2nd-order central stencil as the MUSCL path
    // (Stokes stress + Fourier heat flux), evaluated from this stage's
    // cell values; subtracted from the convective face flux
    if (P.mu > 0.0f) {
        const float c43 = 4.0f / 3.0f, c23 = 2.0f / 3.0f;
        if (xDir) {
            const float4 w00 = toPrim(q[id]);
            const float4 w10 = toPrim(q[id + 1]);
            const float4 w0p = toPrim(q[id + P.tx]);
            const float4 w0m = toPrim(q[id - P.tx]);
            const float4 w1p = toPrim(q[id + P.tx + 1]);
            const float4 w1m = toPrim(q[id - P.tx + 1]);
            const float ux = (w10.y - w00.y) / P.dx;
            const float vx = (w10.z - w00.z) / P.dx;
            const float Tx = (w10.w / w10.x - w00.w / w00.x) / P.dx;
            const float uy =
                ((w0p.y + w1p.y) - (w0m.y + w1m.y)) / (4.0f * P.dy);
            const float vy =
                ((w0p.z + w1p.z) - (w0m.z + w1m.z)) / (4.0f * P.dy);
            const float txx = P.mu * (c43 * ux - c23 * vy);
            const float txy = P.mu * (uy + vx);
            const float ub = 0.5f * (w00.y + w10.y);
            const float vb = 0.5f * (w00.z + w10.z);
            out.y -= txx;
            out.z -= txy;
            out.w -= ub * txx + vb * txy + P.kT * Tx;
        } else {
            const float4 w00 = toPrim(q[id]);
            const float4 w01 = toPrim(q[id + P.tx]);
            const float4 wp0 = toPrim(q[id + 1]);
            const float4 wm0 = toPrim(q[id - 1]);
            const float4 wp1 = toPrim(q[id + P.tx + 1]);
            const float4 wm1 = toPrim(q[id + P.tx - 1]);
            const float uy = (w01.y - w00.y) / P.dy;
            const float vy = (w01.z - w00.z) / P.dy;
            const float Ty = (w01.w / w01.x - w00.w / w00.x) / P.dy;
            const float ux =
                ((wp0.y + wp1.y) - (wm0.y + wm1.y)) / (4.0f * P.dx);
            const float vx =
                ((wp0.z + wp1.z) - (wm0.z + wm1.z)) / (4.0f * P.dx);
            const float txy = P.mu * (uy + vx);
            const float tyy = P.mu * (c43 * vy - c23 * ux);
            const float ub = 0.5f * (w00.y + w01.y);
            const float vb = 0.5f * (w00.z + w01.z);
            out.y -= txy;
            out.z -= tyy;
            out.w -= ub * txy + vb * tyy + P.kT * Ty;
        }
    }
    F[id] = out;
    FA[id] = (P.rks == 0 ? float4(0.0f) : FA[id]) + P.rkw * out;
}

inline void rkUpdateBody(device float4* q, device float4* u0,
                         device const float4* Fx, device const float4* Fy,
                         constant Params& P, int base, int i, int j) {
    const int id = base + j * P.tx + i;
    const float4 qc = q[id];
    if (P.rks == 0) u0[id] = qc;
    const float4 adv = qc +
                       (P.dt / P.dx) * (Fx[id - 1] - Fx[id]) +
                       (P.dt / P.dy) * (Fy[id - P.tx] - Fy[id]);
    // adv + a (u0 - adv), not a u0 + b adv: the fp32 weights of the last
    // stage sum to 1 + 3e-8, a mass gain of that much per step
    q[id] = adv + P.rka * (u0[id] - adv);
}

kernel void weno_flux_x(device const float4* q [[buffer(0)]],
                        device float4* Fx [[buffer(1)]],
                        device float4* FxA [[buffer(2)]],
                        device const uchar* wall [[buffer(3)]],
                        constant Params& P [[buffer(4)]],
                        uint2 g [[thread_position_in_grid]])
{
    wenoFluxBody(q, Fx, FxA, wall, P, 0, int(g.x) + NG - 1, int(g.y) + NG, 1,
                 true);
}

kernel void weno_flux_y(device const float4* q [[buffer(0)]],
                        device float4* Fy [[buffer(1)]],
                        device float4* FyA [[buffer(2)]],
                        device const uchar* wall [[buffer(3)]],
                        constant Params& P [[buffer(4)]],
                        uint2 g [[thread_position_in_grid]])
{
    wenoFluxBody(q, Fy, FyA, wall, P, 0, int(g.x) + NG, int(g.y) + NG - 1,
                 P.tx, false);
}

kernel void rk_update(device float4* q [[buffer(0)]],
                      device float4* u0 [[buffer(1)]],
                      device const float4* Fx [[buffer(2)]],
                      device const float4* Fy [[buffer(3)]],
                      constant Params& P [[buffer(4)]],
                      uint2 g [[thread_position_in_grid]])
{
    rkUpdateBody(q, u0, Fx, Fy, P, 0, int(g.x) + NG, int(g.y) + NG);
}

kernel void weno_flux_x_pool(device const float4* q [[buffer(0)]],
                             device float4* Fx [[buffer(1)]],
                             device float4* FxA [[buffer(2)]],
                             device const uchar* wall [[buffer(3)]],
                             constant Params& P [[buffer(4)]],
                             device const uint* slots [[buffer(5)]],
                             uint3 g [[thread_position_in_grid]])
{
    wenoFluxBody(q, Fx, FxA, wall, P, int(slots[g.z]) * P.stride,
                 int(g.x) + NG - 1, int(g.y) + NG, 1, true);
}

kernel void weno_flux_y_pool(device const float4* q [[buffer(0)]],
                             device float4* Fy [[buffer(1)]],
                             device float4* FyA [[buffer(2)]],
                             device const uchar* wall [[buffer(3)]],
                             constant Params& P [[buffer(4)]],
                             device const uint* slots [[buffer(5)]],
                             uint3 g [[thread_position_in_grid]])
{
    wenoFluxBody(q, Fy, FyA, wall, P, int(slots[g.z]) * P.stride,
                 int(g.x) + NG, int(g.y) + NG - 1, P.tx, false);
}

kernel void rk_update_pool(device float4* q [[buffer(0)]],
                           device float4* u0 [[buffer(1)]],
                           device const float4* Fx [[buffer(2)]],
                           device const float4* Fy [[buffer(3)]],
                           constant Params& P [[buffer(4)]],
                           device const uint* slots [[buffer(5)]],
                           uint3 g [[thread_position_in_grid]])
{
    rkUpdateBody(q, u0, Fx, Fy, P, int(slots[g.z]) * P.stride,
                 int(g.x) + NG, int(g.y) + NG);
}

// ---- two-gas WENO5 kernels (mirrors Weno2D.hpp wenoFluxesY) ----------------
//
// Reconstruct (rho,u,v,p) + Y + Gamma at each face, close with per-side
// gamma HLLC; species mass flux = HLLC mass flux upwinded by Y; Gamma
// rides quasi-conservatively on the contact speed. The flux kernel
// outputs the instantaneous conserved flux F and packed scalar flux
// sF = (Fp, Ss, Fg, 0), and accumulates the RK-weighted conserved flux
// (FA) and species mass flux (sFA, in .x) for the CPU refluxing.

inline void wenoFluxYBody(device const float4* q, device const float2* sc,
                          device float4* F, device float4* FA,
                          device float4* sF, device float4* sFA,
                          device const uchar* wall,
                          constant Params& P, int base, int i, int j,
                          int str, bool xDir) {
    const int id = base + j * P.tx + i;
    const float Gmin = min(1.0f / (P.g1 - 1.0f), 1.0f / (P.g2 - 1.0f));
    const float Gmax = max(1.0f / (P.g1 - 1.0f), 1.0f / (P.g2 - 1.0f));
    float4 w[6];
    float Yc[6], Gc[6];
    for (int k = 0; k < 6; ++k) {
        const int c = id + (k - 2) * str;
        Gc[k] = sc[c].y;
        w[k] = toPrimG(q[c], Gc[k]);
        Yc[k] = clamp(sc[c].x / max(q[c].x, RHO_FLOOR), 0.0f, 1.0f);
    }
    float4 L, R;
    for (int m = 0; m < 4; ++m) {
        L[m] = weno5rec(w[0][m], w[1][m], w[2][m], w[3][m], w[4][m]);
        R[m] = weno5rec(w[5][m], w[4][m], w[3][m], w[2][m], w[1][m]);
    }
    L.x = max(L.x, RHO_FLOOR); L.w = max(L.w, P_FLOOR);
    R.x = max(R.x, RHO_FLOOR); R.w = max(R.w, P_FLOOR);
    const float YL = clamp(weno5rec(Yc[0], Yc[1], Yc[2], Yc[3], Yc[4]),
                           0.0f, 1.0f);
    const float YR = clamp(weno5rec(Yc[5], Yc[4], Yc[3], Yc[2], Yc[1]),
                           0.0f, 1.0f);
    const float GL = clamp(weno5rec(Gc[0], Gc[1], Gc[2], Gc[3], Gc[4]),
                           Gmin, Gmax);
    const float GR = clamp(weno5rec(Gc[5], Gc[4], Gc[3], Gc[2], Gc[1]),
                           Gmin, Gmax);
    float ss = 0.0f;
    float4 f;
    // tight wall of the domain (mask value 2 on one side): its pressure
    // only, with the gamma of the interior face state (CPU wenoFluxesY)
    const bool wl = wall[id] == 2, wr = wall[id + str] == 2;
    if (wl != wr) {
        const float4 W = wr ? L : R;
        const float un = xDir ? W.y : W.z;
        const float ps = wallPressureG(W, wr ? un : -un,
                                       1.0f + 1.0f / (wr ? GL : GR));
        f = xDir ? float4(0.0f, ps, 0.0f, 0.0f) : float4(0.0f, 0.0f, ps, 0.0f);
    } else if (xDir) {
        f = hllcFluxXG(L, 1.0f + 1.0f / GL, R, 1.0f + 1.0f / GR, ss);
    } else {
        const float4 Lr = float4(L.x, L.z, L.y, L.w);
        const float4 Rr = float4(R.x, R.z, R.y, R.w);
        const float4 fr =
            hllcFluxXG(Lr, 1.0f + 1.0f / GL, Rr, 1.0f + 1.0f / GR, ss);
        f = float4(fr.x, fr.z, fr.y, fr.w);
    }
    const float Fp = f.x * (f.x > 0.0f ? YL : YR);
    const float Fg = ss * (ss > 0.0f ? GL : GR);
    // viscous flux of the one-gas scheme (after the species flux, which
    // follows the convective mass flux only)
    if (P.mu > 0.0f)
        f += xDir ? viscFluxXG(q, sc, P, id) : viscFluxYG(q, sc, P, id);
    F[id] = f;
    sF[id] = float4(Fp, ss, Fg, 0.0f);
    FA[id] = (P.rks == 0 ? float4(0.0f) : FA[id]) + P.rkw * f;
    // (.y, .z: contact speed and Gamma flux, for the reflux of Gamma)
    sFA[id] = (P.rks == 0 ? float4(0.0f) : sFA[id]) +
              P.rkw * float4(Fp, ss, Fg, 0.0f);
}

inline void rkUpdateYBody(device float4* q, device float2* sc,
                          device float4* u0, device float2* s0,
                          device const float4* Fx, device const float4* Fy,
                          device const float4* sFx,
                          device const float4* sFy, constant Params& P,
                          int base, int i, int j) {
    const int id = base + j * P.tx + i;
    const int iw = id - 1, js = id - P.tx;
    const float lx = P.dt / P.dx, ly = P.dt / P.dy;
    // bounds of Gamma wider than the two gases (GammaBounds, TwoGas.hpp):
    // clamping a cell to their range cuts the small overshoot of the WENO
    // profile, Gamma and not the energy, and the pressure is off
    const float Ga = min(1.0f / (P.g1 - 1.0f), 1.0f / (P.g2 - 1.0f));
    const float Gb = max(1.0f / (P.g1 - 1.0f), 1.0f / (P.g2 - 1.0f));
    const float Gmin = max(Ga - 0.5f * (Gb - Ga), 0.5f * Ga);
    const float Gmax = Gb + 0.5f * (Gb - Ga);
    if (P.rks == 0) { u0[id] = q[id]; s0[id] = sc[id]; }
    const float4 adv = q[id] + lx * (Fx[iw] - Fx[id]) +
                       ly * (Fy[js] - Fy[id]);
    // adv + a (u0 - adv), not a u0 + b adv: the fp32 weights of the last
    // stage sum to 1 + 3e-8, a mass gain of that much per step
    q[id] = adv + P.rka * (u0[id] - adv);
    const float2 sv = sc[id];
    const float phiAdv = sv.x + lx * (sFx[iw].x - sFx[id].x) +
                         ly * (sFy[js].x - sFy[id].x);
    const float GmAdv =
        sv.y - lx * (sFx[id].z - sFx[iw].z -
                     sv.y * (sFx[id].y - sFx[iw].y)) -
        ly * (sFy[id].z - sFy[js].z - sv.y * (sFy[id].y - sFy[js].y));
    sc[id] = float2(phiAdv + P.rka * (s0[id].x - phiAdv),
                    clamp(GmAdv + P.rka * (s0[id].y - GmAdv), Gmin, Gmax));
}

kernel void weno_flux_x_y(device const float4* q [[buffer(0)]],
                          device const float2* sc [[buffer(1)]],
                          device float4* Fx [[buffer(2)]],
                          device float4* FxA [[buffer(3)]],
                          device float4* sFx [[buffer(4)]],
                          device float4* sFxA [[buffer(5)]],
                          device const uchar* wall [[buffer(6)]],
                          constant Params& P [[buffer(7)]],
                          uint2 g [[thread_position_in_grid]])
{
    wenoFluxYBody(q, sc, Fx, FxA, sFx, sFxA, wall, P, 0, int(g.x) + NG - 1,
                  int(g.y) + NG, 1, true);
}

kernel void weno_flux_y_y(device const float4* q [[buffer(0)]],
                          device const float2* sc [[buffer(1)]],
                          device float4* Fy [[buffer(2)]],
                          device float4* FyA [[buffer(3)]],
                          device float4* sFy [[buffer(4)]],
                          device float4* sFyA [[buffer(5)]],
                          device const uchar* wall [[buffer(6)]],
                          constant Params& P [[buffer(7)]],
                          uint2 g [[thread_position_in_grid]])
{
    wenoFluxYBody(q, sc, Fy, FyA, sFy, sFyA, wall, P, 0, int(g.x) + NG,
                  int(g.y) + NG - 1, P.tx, false);
}

kernel void rk_update_y(device float4* q [[buffer(0)]],
                        device float2* sc [[buffer(1)]],
                        device float4* u0 [[buffer(2)]],
                        device float2* s0 [[buffer(3)]],
                        device const float4* Fx [[buffer(4)]],
                        device const float4* Fy [[buffer(5)]],
                        device const float4* sFx [[buffer(6)]],
                        device const float4* sFy [[buffer(7)]],
                        constant Params& P [[buffer(8)]],
                        uint2 g [[thread_position_in_grid]])
{
    rkUpdateYBody(q, sc, u0, s0, Fx, Fy, sFx, sFy, P, 0, int(g.x) + NG,
                  int(g.y) + NG);
}

kernel void weno_flux_x_y_pool(device const float4* q [[buffer(0)]],
                               device const float2* sc [[buffer(1)]],
                               device float4* Fx [[buffer(2)]],
                               device float4* FxA [[buffer(3)]],
                               device float4* sFx [[buffer(4)]],
                               device float4* sFxA [[buffer(5)]],
                               device const uchar* wall [[buffer(6)]],
                               constant Params& P [[buffer(7)]],
                               device const uint* slots [[buffer(8)]],
                               uint3 g [[thread_position_in_grid]])
{
    wenoFluxYBody(q, sc, Fx, FxA, sFx, sFxA, wall, P,
                  int(slots[g.z]) * P.stride, int(g.x) + NG - 1,
                  int(g.y) + NG, 1, true);
}

kernel void weno_flux_y_y_pool(device const float4* q [[buffer(0)]],
                               device const float2* sc [[buffer(1)]],
                               device float4* Fy [[buffer(2)]],
                               device float4* FyA [[buffer(3)]],
                               device float4* sFy [[buffer(4)]],
                               device float4* sFyA [[buffer(5)]],
                               device const uchar* wall [[buffer(6)]],
                               constant Params& P [[buffer(7)]],
                               device const uint* slots [[buffer(8)]],
                               uint3 g [[thread_position_in_grid]])
{
    wenoFluxYBody(q, sc, Fy, FyA, sFy, sFyA, wall, P,
                  int(slots[g.z]) * P.stride, int(g.x) + NG,
                  int(g.y) + NG - 1, P.tx, false);
}

kernel void rk_update_y_pool(device float4* q [[buffer(0)]],
                             device float2* sc [[buffer(1)]],
                             device float4* u0 [[buffer(2)]],
                             device float2* s0 [[buffer(3)]],
                             device const float4* Fx [[buffer(4)]],
                             device const float4* Fy [[buffer(5)]],
                             device const float4* sFx [[buffer(6)]],
                             device const float4* sFy [[buffer(7)]],
                             constant Params& P [[buffer(8)]],
                             device const uint* slots [[buffer(9)]],
                             uint3 g [[thread_position_in_grid]])
{
    rkUpdateYBody(q, sc, u0, s0, Fx, Fy, sFx, sFy, P,
                  int(slots[g.z]) * P.stride, int(g.x) + NG,
                  int(g.y) + NG);
}

// ---- reaction source (v1.5, mirrors physics/Reaction.hpp react()) ---------
// Per-cell constant-volume Strang half-step: progress lambda rides on
// sc.x = rho*lambda; internal energy is slaved to progress (e = e0 +
// q*(lambda-lambda0)), so we integrate lambda alone with an adaptive
// sub-cycled RK4 and set the energy algebraically. g1 == g2 (single gas).

inline float reactRate(float l, float e0, float lam0,
                       constant Params& P) {
    if (l >= 1.0f) return 0.0f;
    const float T = (P.g1 - 1.0f) * (e0 + P.rq * (l - lam0));
    if (T <= P.rTign) return 0.0f;
    return P.rA * (1.0f - l) * exp(-P.rEa / max(T, 1e-30f));
}

inline void reactBody(device float4* q, device float2* sc,
                      constant Params& P, int base, int i, int j) {
    const int id = base + j * P.tx + i;
    float4 c = q[id];
    const float rho = max(c.x, RHO_FLOOR);
    const float ke = 0.5f * (c.y * c.y + c.z * c.z) / rho;
    const float e0 = (c.w - ke) / rho;
    const float lam0 = clamp(sc[id].x / rho, 0.0f, 1.0f);
    float lam = lam0;
    float t = 0.0f;
    int guard = 0;
    while (t < P.dt && ++guard < 100000) {
        const float rate = reactRate(lam, e0, lam0, P);
        float h = P.dt - t;
        if (rate > 0.0f) h = min(h, 0.05f / rate);
        const float k1 = reactRate(lam, e0, lam0, P);
        const float k2 = reactRate(lam + 0.5f * h * k1, e0, lam0, P);
        const float k3 = reactRate(lam + 0.5f * h * k2, e0, lam0, P);
        const float k4 = reactRate(lam + h * k3, e0, lam0, P);
        lam = clamp(lam + h / 6.0f * (k1 + 2 * k2 + 2 * k3 + k4), 0.0f,
                    1.0f);
        t += h;
    }
    c.w = rho * (e0 + P.rq * (lam - lam0)) + ke;
    q[id] = c;
    sc[id].x = rho * lam;
}

kernel void react(device float4* q [[buffer(0)]],
                  device float2* sc [[buffer(1)]],
                  constant Params& P [[buffer(2)]],
                  uint2 g [[thread_position_in_grid]])
{
    reactBody(q, sc, P, 0, int(g.x) + NG, int(g.y) + NG);
}

kernel void react_pool(device float4* q [[buffer(0)]],
                       device float2* sc [[buffer(1)]],
                       constant Params& P [[buffer(2)]],
                       device const uint* slots [[buffer(3)]],
                       uint3 g [[thread_position_in_grid]])
{
    reactBody(q, sc, P, int(slots[g.z]) * P.stride, int(g.x) + NG,
              int(g.y) + NG);
}
