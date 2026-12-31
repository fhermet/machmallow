// GPU port of the 1st-order cut-cell (embedded-boundary) step: aperture-
// weighted HLLC face fluxes + slip-wall EB flux -> conservative divergence D^c,
// hybrid divergence + flux redistribution (FRD), positivity-floored update.
//
// The FRD is written in GATHER form: instead of a cut cell scattering its
// excess into its 3x3 neighbours (a write-conflict on the GPU), each cell
// gathers what its neighbours shed to it. Mathematically identical to the CPU
// scatter (cutCellHybridD), no atomics. Physics is copied verbatim from
// euler2d.metal so the GPU matches the CPU cut-cell oracle bit-for-bit.

#include <metal_stdlib>
using namespace metal;

constant float GAMMA = 1.4f;
constant float RHO_FLOOR = 1e-10f;
constant float P_FLOOR = 1e-10f;
constant float TINY = 1e-9f;
constant float SPEED_CAP = 50.0f;
constant int NG = 3;

struct CCP {
    int tx, ty, nx, ny;
    float dx, dy, dt;
    int stride;    // cells per pool slot (0 for plain kernels)
    float mu, kT;  // dynamic viscosity + heat conductivity (0 = inviscid)
    uint tight;    // plain grid: its sides that are tight walls (mm::Side)
};

// Per-cell embedded-boundary moments (matches C++ mm::gpu CCMom).
struct CCMom {
    float vol;                 // fluid volume fraction kappa
    float apXhi, apYhi;        // hi-face apertures (lo = neighbour's hi)
    float ebArea, ebnx, ebny;  // EB face length + normal (solid -> fluid)
    float pad0, pad1;          // EB centroid offset from the cell centre
    float wkind, wval;         // thermal option of the wall (1: T, 2: flux)
};

// ---- physics (verbatim from euler2d.metal) ------------------------------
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
inline float wallPressure(float4 W, float un);
// Slip-wall face fluxes (wall normal +x / +y), un = fluid velocity into the
// wall: what a face of a TIGHT wall of the domain gets (cf. cutCellDcO2).
inline float4 wallFluxX(float4 W, float un) {
    return float4(0.0f, wallPressure(W, un), 0.0f, 0.0f);
}
inline float4 wallFluxY(float4 W, float un) {
    return float4(0.0f, 0.0f, wallPressure(W, un), 0.0f);
}
inline float wallPressure(float4 W, float un) {
    const float c = soundSpeed(W);
    const float A = 2.0f / ((GAMMA + 1.0f) * W.x);
    const float B = (GAMMA - 1.0f) / (GAMMA + 1.0f) * W.w;
    const float m = (GAMMA - 1.0f) / (2.0f * GAMMA);
    float p = max(P_FLOOR, W.w + un * W.x * c);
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
// slip-wall EB flux; (nox,noy) is the OUTWARD-from-fluid normal = -n_EB.
inline float4 ebWallFlux(float4 w, float nox, float noy) {
    const float un = w.y * nox + w.z * noy;
    const float ps = wallPressure(w, un);
    return float4(0.0f, ps * nox, ps * noy, 0.0f);
}
// positivity-preserving state (mirrors CPU floorState).
inline float4 floorState(float4 q) {
    float4 w = toPrim(q);
    const bool bad = !(w.x >= RHO_FLOOR) || !isfinite(w.w) ||
                     !isfinite(w.y) || !isfinite(w.z) ||
                     sqrt(w.y * w.y + w.z * w.z) > SPEED_CAP;
    if (bad) return toCons(float4(RHO_FLOOR, 0.0f, 0.0f, P_FLOOR));
    if (w.w < P_FLOOR) { w.w = P_FLOOR; return toCons(w); }
    return q;
}

// ---- kernel bodies (base = slot offset; 0 for a single grid) -------------

// (S, D^nc) for a cell from its 3x3 fluid neighbourhood.
inline void neighAvg(device const CCMom* geo, device const float4* Dc,
                     int id, int tx, thread float& S, thread float4& Dnc) {
    S = 0.0f;
    float4 w = float4(0.0f);
    for (int dj = -1; dj <= 1; ++dj)
        for (int di = -1; di <= 1; ++di) {
            const int nb = id + dj * tx + di;
            const float k = geo[nb].vol;
            if (k > TINY) { S += k; w += k * Dc[nb]; }
        }
    Dnc = w / S;
}

inline void ccFluxXBody(device const float4* q, device const CCMom* geo,
                        device float4* Fx, constant CCP& P, int base,
                        int i, int j) {
    const int id = base + j * P.tx + i;
    const float a = geo[id].apXhi;
    if (a <= TINY) { Fx[id] = float4(0.0f); return; }
    Fx[id] = (a * P.dy) * hllcFluxX(toPrim(q[id]), toPrim(q[id + 1]));
}
inline void ccFluxYBody(device const float4* q, device const CCMom* geo,
                        device float4* Fy, constant CCP& P, int base,
                        int i, int j) {
    const int id = base + j * P.tx + i;
    const float a = geo[id].apYhi;
    if (a <= TINY) { Fy[id] = float4(0.0f); return; }
    Fy[id] = (a * P.dx) * hllcFluxY(toPrim(q[id]), toPrim(q[id + P.tx]));
}
inline void ccDcBody(device const float4* q, device const CCMom* geo,
                     device const float4* Fx, device const float4* Fy,
                     device float4* Dc, constant CCP& P, int base,
                     int i, int j) {
    const int id = base + j * P.tx + i;
    const float kc = geo[id].vol;
    if (kc <= TINY) { Dc[id] = float4(0.0f); return; }
    float4 dU = (Fx[id - 1] - Fx[id]) + (Fy[id - P.tx] - Fy[id]);
    const CCMom m = geo[id];
    if (kc < 1.0f - TINY && m.ebArea > TINY) {
        const float4 w = toPrim(q[id]);
        dU -= m.ebArea * ebWallFlux(w, -m.ebnx, -m.ebny);
    }
    Dc[id] = (1.0f / (kc * P.dx * P.dy)) * dU;
}
inline void ccHybridBody(device const CCMom* geo, device const float4* Dc,
                         device float4* D, constant CCP& P, int base,
                         int i, int j) {
    const int id = base + j * P.tx + i;
    const float kc = geo[id].vol;
    if (kc <= TINY) { D[id] = float4(0.0f); return; }
    float Sc; float4 Dncc;
    neighAvg(geo, Dc, id, P.tx, Sc, Dncc);
    float4 Dv = kc * Dc[id] + (1.0f - kc) * Dncc;
    for (int dj = -1; dj <= 1; ++dj)
        for (int di = -1; di <= 1; ++di) {
            const int nb = id + dj * P.tx + di;
            const float kn = geo[nb].vol;
            if (kn <= TINY || kn >= 1.0f - TINY) continue;
            float Sn; float4 Dncn;
            neighAvg(geo, Dc, nb, P.tx, Sn, Dncn);
            Dv += (kn * (1.0f - kn) / Sn) * (Dc[nb] - Dncn);
        }
    D[id] = Dv;
}
inline void ccUpdateBody(device float4* q, device const CCMom* geo,
                         device const float4* D, constant CCP& P, int base,
                         int i, int j) {
    const int id = base + j * P.tx + i;
    if (geo[id].vol <= TINY) return; // covered: frozen
    q[id] = floorState(q[id] + P.dt * D[id]);
}

// ---- 2nd-order bodies (least-squares gradients + reconstruction) ---------
// Linear reconstruction of a primitive state at offset (ox,oy) from the cell.
inline float4 recon(float4 w, float4 gdx, float4 gdy, float ox, float oy) {
    return w + gdx * ox + gdy * oy;
}

// Least-squares primitive gradients over the fluid 3x3 neighbourhood, Barth-
// Jespersen limited (matches the CPU lsqGradients). Uniform grid, so the
// neighbour offset is exactly (di*dx, dj*dy).
// The fluid fraction is read through a float view of the geometry buffer
// (vol[id * vs + vo]): CCMom has it at (10, 0), the moving-geometry record
// MVMom at (16, 0) for t^n and (16, 1) for t^{n+1}.
// No-slip wall shear probe distance (mirror of solver/CutCell2D.hpp).
inline float wallProbeDistance(float ox, float oy, float nx, float ny,
                               float dx) {
    return max(-(ox * nx + oy * ny), 0.5f * dx);
}
// Barth-Jespersen factor of the excursion d between the bounds `up` (>= tol)
// and `dn` (<= -tol), tolerance included.
inline float bjLim(float d, float up, float dn, float tol) {
    if (d > tol) return min(1.0f, up / d);
    if (d < -tol) return min(1.0f, dn / d);
    return 1.0f;
}
inline void ccGradBody(device const float4* q, device const float* vol, int vs,
                       int vo, device float4* Gdx, device float4* Gdy,
                       int tx, float dx, float dy, int base, int i, int j) {
    const int id = base + j * tx + i;
    if (vol[id * vs + vo] <= TINY) { Gdx[id] = float4(0.0f);
        Gdy[id] = float4(0.0f); return; }
    const float4 wc = toPrim(q[id]);
    float Sxx = 0.0f, Sxy = 0.0f, Syy = 0.0f;
    float4 bx = float4(0.0f), by = float4(0.0f);
    float4 wlo = wc, whi = wc;
    for (int dj = -1; dj <= 1; ++dj)
        for (int di = -1; di <= 1; ++di) {
            if (di == 0 && dj == 0) continue;
            const int nb = id + dj * tx + di;
            if (vol[nb * vs + vo] <= TINY) continue;
            const float dxk = float(di) * dx, dyk = float(dj) * dy;
            const float w = 1.0f / (dxk * dxk + dyk * dyk);
            Sxx += w * dxk * dxk; Sxy += w * dxk * dyk; Syy += w * dyk * dyk;
            const float4 wk = toPrim(q[nb]);
            const float4 dW = wk - wc;
            bx += w * dxk * dW; by += w * dyk * dW;
            wlo = min(wlo, wk); whi = max(whi, wk);
        }
    const float det = Sxx * Syy - Sxy * Sxy;
    float4 gdx = float4(0.0f), gdy = float4(0.0f);
    if (det > 1e-30f) {
        for (int c = 0; c < 4; ++c) {
            const float gx = (Syy * bx[c] - Sxy * by[c]) / det;
            const float gy = (Sxx * by[c] - Sxy * bx[c]) / det;
            // tolerance of a few tens of ulp: an exact bound flips the
            // limiter on rounding (cf. lsqGradients)
            // + 2 % of the local variation, capped (cf. lsqGradients)
            const float scale =
                (c == 1 || c == 2)
                    ? fabs(wc.y) + fabs(wc.z) + sqrt(GAMMA * wc.w / wc.x)
                    : min(whi[c], wlo[c]);
            const float tol = 2e-6f * scale +
                              0.02f * min(whi[c] - wlo[c], 0.25f * scale);
            // direction by direction, then the diagonals (cf. lsqGradients)
            const float up = whi[c] - wc[c] + tol, dn = wlo[c] - wc[c] - tol;
            const bool xm = vol[(id - 1) * vs + vo] > TINY;
            const bool xp = vol[(id + 1) * vs + vo] > TINY;
            const bool ym = vol[(id - tx) * vs + vo] > TINY;
            const bool yp = vol[(id + tx) * vs + vo] > TINY;
            const float ex = gx * dx, ey = gy * dy;
            float px = 1.0f, py = 1.0f;
            if (xp || !xm) px = min(px, bjLim(ex, up, dn, tol));
            if (xm || !xp) px = min(px, bjLim(-ex, up, dn, tol));
            if (yp || !ym) py = min(py, bjLim(ey, up, dn, tol));
            if (ym || !yp) py = min(py, bjLim(-ey, up, dn, tol));
            float pd = 1.0f;
            for (int dj = -1; dj <= 1; dj += 2)
                for (int di = -1; di <= 1; di += 2)
                    if (vol[(id + dj * tx + di) * vs + vo] > TINY)
                        pd = min(pd, bjLim(px * ex * float(di) +
                                           py * ey * float(dj), up, dn, tol));
            gdx[c] = (px * pd) * gx; gdy[c] = (py * pd) * gy;
        }
    }
    Gdx[id] = gdx; Gdy[id] = gdy;
}

// 2nd-order aperture-weighted x/y face fluxes: reconstruct L/R to the face
// centre. Boundary faces use constant reconstruction (ox=0), matching the CPU
// (else an interior gradient against a zero-gradient ghost leaks at the wall).
// sides: the grid edges that are PHYSICAL domain sides (bits as mm::Side:
// left 1, right 2, bottom 4, top 8) — constant reconstruction (ox=0) there.
// All four for a single grid; an AMR patch passes only its true domain sides,
// its other edges being sibling seams / coarse-fine (2nd order via exchanged
// gradient ghosts), as cutCellDcO2's physSides on the CPU. The same bits 4
// higher: the sides that are tight walls (wall flux on their faces).
inline void ccFluxXo2Body(device const float4* q, device const CCMom* geo,
                          device const float4* Gdx, device const float4* Gdy,
                          device float4* Fx, constant CCP& P, int base,
                          int i, int j, uint sides) {
    const int id = base + j * P.tx + i;
    const float a = geo[id].apXhi;
    if (a <= TINY) { Fx[id] = float4(0.0f); return; }
    const bool bnd = (i < NG && (sides & 1u) != 0u) ||
                     (i + 1 >= NG + P.nx && (sides & 2u) != 0u);
    const float ox = bnd ? 0.0f : 0.5f * P.dx;
    const float4 wL = recon(toPrim(q[id]), Gdx[id], Gdy[id], ox, 0.0f);
    const float4 wR = recon(toPrim(q[id + 1]), Gdx[id + 1], Gdy[id + 1], -ox,
                            0.0f);
    const uint tg = sides >> 4;
    float4 f = (a * P.dy) *
               ((i < NG && (tg & 1u) != 0u)
                    ? wallFluxX(wR, -wR.y)
                    : (i + 1 >= NG + P.nx && (tg & 2u) != 0u)
                          ? wallFluxX(wL, wL.y)
                          : hllcFluxX(wL, wR));
    if (P.mu > 0.0f) { // Stokes + Fourier x-face flux
        const float4 a0 = toPrim(q[id]), a1 = toPrim(q[id + 1]);
        const float ux = (a1.y - a0.y) / P.dx;              // normal (central)
        const float vx = (a1.z - a0.z) / P.dx;
        const float uy = 0.5f * (Gdy[id].y + Gdy[id + 1].y); // tangential
        const float vy = 0.5f * (Gdy[id].z + Gdy[id + 1].z);
        const float txx = P.mu * (4.0f / 3.0f * ux - 2.0f / 3.0f * vy);
        const float txy = P.mu * (uy + vx);
        const float ub = 0.5f * (a0.y + a1.y), vb = 0.5f * (a0.z + a1.z);
        const float Tx = (a1.w / a1.x - a0.w / a0.x) / P.dx;
        f -= (a * P.dy) *
             float4(0.0f, txx, txy, ub * txx + vb * txy + P.kT * Tx);
    }
    Fx[id] = f;
}
inline void ccFluxYo2Body(device const float4* q, device const CCMom* geo,
                          device const float4* Gdx, device const float4* Gdy,
                          device float4* Fy, constant CCP& P, int base,
                          int i, int j, uint sides) {
    const int id = base + j * P.tx + i;
    const float a = geo[id].apYhi;
    if (a <= TINY) { Fy[id] = float4(0.0f); return; }
    const bool bnd = (j < NG && (sides & 4u) != 0u) ||
                     (j + 1 >= NG + P.ny && (sides & 8u) != 0u);
    const float oy = bnd ? 0.0f : 0.5f * P.dy;
    const float4 wB = recon(toPrim(q[id]), Gdx[id], Gdy[id], 0.0f, oy);
    const float4 wT = recon(toPrim(q[id + P.tx]), Gdx[id + P.tx],
                            Gdy[id + P.tx], 0.0f, -oy);
    const uint tg = sides >> 4;
    float4 f = (a * P.dx) *
               ((j < NG && (tg & 4u) != 0u)
                    ? wallFluxY(wT, -wT.z)
                    : (j + 1 >= NG + P.ny && (tg & 8u) != 0u)
                          ? wallFluxY(wB, wB.z)
                          : hllcFluxY(wB, wT));
    if (P.mu > 0.0f) { // Stokes + Fourier y-face flux
        const float4 a0 = toPrim(q[id]), a1 = toPrim(q[id + P.tx]);
        const float uy = (a1.y - a0.y) / P.dy;              // normal (central)
        const float vy = (a1.z - a0.z) / P.dy;
        const float ux = 0.5f * (Gdx[id].y + Gdx[id + P.tx].y); // tangential
        const float vx = 0.5f * (Gdx[id].z + Gdx[id + P.tx].z);
        const float txy = P.mu * (uy + vx);
        const float tyy = P.mu * (4.0f / 3.0f * vy - 2.0f / 3.0f * ux);
        const float ub = 0.5f * (a0.y + a1.y), vb = 0.5f * (a0.z + a1.z);
        const float Ty = (a1.w / a1.x - a0.w / a0.x) / P.dy;
        f -= (a * P.dx) *
             float4(0.0f, txy, tyy, ub * txy + vb * tyy + P.kT * Ty);
    }
    Fy[id] = f;
}

// 2nd-order conservative divergence: same face-flux balance as ccDcBody, but
// the EB wall flux is reconstructed to the boundary centroid (offset pad0,pad1
// = centroid - cell centre, filled by setGeometry).
inline void ccDcO2Body(device const float4* q, device const CCMom* geo,
                       device const float4* Gdx, device const float4* Gdy,
                       device const float4* Fx, device const float4* Fy,
                       device float4* Dc, constant CCP& P, int base,
                       int i, int j) {
    const int id = base + j * P.tx + i;
    const float kc = geo[id].vol;
    if (kc <= TINY) { Dc[id] = float4(0.0f); return; }
    float4 dU = (Fx[id - 1] - Fx[id]) + (Fy[id - P.tx] - Fy[id]);
    const CCMom m = geo[id];
    if (kc < 1.0f - TINY && m.ebArea > TINY) {
        const float4 w = recon(toPrim(q[id]), Gdx[id], Gdy[id], m.pad0, m.pad1);
        float4 feb = ebWallFlux(w, -m.ebnx, -m.ebny);
        if (P.mu > 0.0f) { // no-slip EB traction, velocity at the probe point
            const float dn = wallProbeDistance(m.pad0, m.pad1, m.ebnx, m.ebny,
                                               P.dx);
            const float4 wp = recon(toPrim(q[id]), Gdx[id], Gdy[id],
                                    m.pad0 + dn * m.ebnx, m.pad1 + dn * m.ebny);
            const float un = wp.y * m.ebnx + wp.z * m.ebny;
            feb.y += P.mu * (wp.y - un * m.ebnx) / dn;
            feb.z += P.mu * (wp.z - un * m.ebny) / dn;
            // thermal option of the wall (mirrors the CPU cutCellDcO2)
            if (m.wkind == 1.0f) feb.w += P.kT * (wp.w / wp.x - m.wval) / dn;
            else if (m.wkind == 2.0f) feb.w -= m.wval;
        }
        dU -= m.ebArea * feb;
    }
    Dc[id] = (1.0f / (kc * P.dx * P.dy)) * dU;
}

// SSP-RK2 combine: q^{n+1} = 0.5 q^n + 0.5 (q1 + dt D(q1)); q holds q1.
inline void ccRk2Body(device float4* q, device const float4* qn,
                      device const CCMom* geo, device const float4* D,
                      constant CCP& P, int base, int i, int j) {
    const int id = base + j * P.tx + i;
    if (geo[id].vol <= TINY) return;
    q[id] = floorState(0.5f * qn[id] + 0.5f * (q[id] + P.dt * D[id]));
}

// ---- plain kernels (one grid) -------------------------------------------
kernel void cc_flux_x(device const float4* q [[buffer(0)]],
                      device const CCMom* geo [[buffer(1)]],
                      device float4* Fx [[buffer(2)]],
                      constant CCP& P [[buffer(3)]],
                      uint2 g [[thread_position_in_grid]]) {
    ccFluxXBody(q, geo, Fx, P, 0, int(g.x) + NG - 1, int(g.y) + NG);
}
kernel void cc_flux_y(device const float4* q [[buffer(0)]],
                      device const CCMom* geo [[buffer(1)]],
                      device float4* Fy [[buffer(2)]],
                      constant CCP& P [[buffer(3)]],
                      uint2 g [[thread_position_in_grid]]) {
    ccFluxYBody(q, geo, Fy, P, 0, int(g.x) + NG, int(g.y) + NG - 1);
}
kernel void cc_dc(device const float4* q [[buffer(0)]],
                  device const CCMom* geo [[buffer(1)]],
                  device const float4* Fx [[buffer(2)]],
                  device const float4* Fy [[buffer(3)]],
                  device float4* Dc [[buffer(4)]],
                  constant CCP& P [[buffer(5)]],
                  uint2 g [[thread_position_in_grid]]) {
    ccDcBody(q, geo, Fx, Fy, Dc, P, 0, int(g.x) + NG, int(g.y) + NG);
}
kernel void cc_hybrid(device const CCMom* geo [[buffer(0)]],
                      device const float4* Dc [[buffer(1)]],
                      device float4* D [[buffer(2)]],
                      constant CCP& P [[buffer(3)]],
                      uint2 g [[thread_position_in_grid]]) {
    ccHybridBody(geo, Dc, D, P, 0, int(g.x) + NG, int(g.y) + NG);
}
kernel void cc_update(device float4* q [[buffer(0)]],
                      device const CCMom* geo [[buffer(1)]],
                      device const float4* D [[buffer(2)]],
                      constant CCP& P [[buffer(3)]],
                      uint2 g [[thread_position_in_grid]]) {
    ccUpdateBody(q, geo, D, P, 0, int(g.x) + NG, int(g.y) + NG);
}

// ---- pool kernels (all AMR patches in one dispatch; gid.z = slot) -------
kernel void cc_flux_x_pool(device const float4* q [[buffer(0)]],
                           device const CCMom* geo [[buffer(1)]],
                           device float4* Fx [[buffer(2)]],
                           constant CCP& P [[buffer(3)]],
                           device const uint* slots [[buffer(4)]],
                           uint3 g [[thread_position_in_grid]]) {
    ccFluxXBody(q, geo, Fx, P, int(slots[g.z]) * P.stride,
                int(g.x) + NG - 1, int(g.y) + NG);
}
kernel void cc_flux_y_pool(device const float4* q [[buffer(0)]],
                           device const CCMom* geo [[buffer(1)]],
                           device float4* Fy [[buffer(2)]],
                           constant CCP& P [[buffer(3)]],
                           device const uint* slots [[buffer(4)]],
                           uint3 g [[thread_position_in_grid]]) {
    ccFluxYBody(q, geo, Fy, P, int(slots[g.z]) * P.stride,
                int(g.x) + NG, int(g.y) + NG - 1);
}
kernel void cc_dc_pool(device const float4* q [[buffer(0)]],
                       device const CCMom* geo [[buffer(1)]],
                       device const float4* Fx [[buffer(2)]],
                       device const float4* Fy [[buffer(3)]],
                       device float4* Dc [[buffer(4)]],
                       constant CCP& P [[buffer(5)]],
                       device const uint* slots [[buffer(6)]],
                       uint3 g [[thread_position_in_grid]]) {
    ccDcBody(q, geo, Fx, Fy, Dc, P, int(slots[g.z]) * P.stride,
             int(g.x) + NG, int(g.y) + NG);
}
kernel void cc_hybrid_pool(device const CCMom* geo [[buffer(0)]],
                           device const float4* Dc [[buffer(1)]],
                           device float4* D [[buffer(2)]],
                           constant CCP& P [[buffer(3)]],
                           device const uint* slots [[buffer(4)]],
                           uint3 g [[thread_position_in_grid]]) {
    ccHybridBody(geo, Dc, D, P, int(slots[g.z]) * P.stride,
                 int(g.x) + NG, int(g.y) + NG);
}
kernel void cc_update_pool(device float4* q [[buffer(0)]],
                           device const CCMom* geo [[buffer(1)]],
                           device const float4* D [[buffer(2)]],
                           constant CCP& P [[buffer(3)]],
                           device const uint* slots [[buffer(4)]],
                           uint3 g [[thread_position_in_grid]]) {
    ccUpdateBody(q, geo, D, P, int(slots[g.z]) * P.stride,
                 int(g.x) + NG, int(g.y) + NG);
}

// ---- 2nd-order plain kernels (one grid) ---------------------------------
kernel void cc_grad(device const float4* q [[buffer(0)]],
                    device const float* geo [[buffer(1)]],
                    device float4* Gdx [[buffer(2)]],
                    device float4* Gdy [[buffer(3)]],
                    constant CCP& P [[buffer(4)]],
                    uint2 g [[thread_position_in_grid]]) {
    ccGradBody(q, geo, 10, 0, Gdx, Gdy, P.tx, P.dx, P.dy, 0, int(g.x) + NG,
               int(g.y) + NG);
}
kernel void cc_flux_x_o2(device const float4* q [[buffer(0)]],
                         device const CCMom* geo [[buffer(1)]],
                         device const float4* Gdx [[buffer(2)]],
                         device const float4* Gdy [[buffer(3)]],
                         device float4* Fx [[buffer(4)]],
                         constant CCP& P [[buffer(5)]],
                         uint2 g [[thread_position_in_grid]]) {
    ccFluxXo2Body(q, geo, Gdx, Gdy, Fx, P, 0, int(g.x) + NG - 1,
                  int(g.y) + NG, 15u | (P.tight << 4));
}
kernel void cc_flux_y_o2(device const float4* q [[buffer(0)]],
                         device const CCMom* geo [[buffer(1)]],
                         device const float4* Gdx [[buffer(2)]],
                         device const float4* Gdy [[buffer(3)]],
                         device float4* Fy [[buffer(4)]],
                         constant CCP& P [[buffer(5)]],
                         uint2 g [[thread_position_in_grid]]) {
    ccFluxYo2Body(q, geo, Gdx, Gdy, Fy, P, 0, int(g.x) + NG,
                  int(g.y) + NG - 1, 15u | (P.tight << 4));
}
kernel void cc_dc_o2(device const float4* q [[buffer(0)]],
                     device const CCMom* geo [[buffer(1)]],
                     device const float4* Gdx [[buffer(2)]],
                     device const float4* Gdy [[buffer(3)]],
                     device const float4* Fx [[buffer(4)]],
                     device const float4* Fy [[buffer(5)]],
                     device float4* Dc [[buffer(6)]],
                     constant CCP& P [[buffer(7)]],
                     uint2 g [[thread_position_in_grid]]) {
    ccDcO2Body(q, geo, Gdx, Gdy, Fx, Fy, Dc, P, 0, int(g.x) + NG,
               int(g.y) + NG);
}
kernel void cc_rk2(device float4* q [[buffer(0)]],
                   device const float4* qn [[buffer(1)]],
                   device const CCMom* geo [[buffer(2)]],
                   device const float4* D [[buffer(3)]],
                   constant CCP& P [[buffer(4)]],
                   uint2 g [[thread_position_in_grid]]) {
    ccRk2Body(q, qn, geo, D, P, 0, int(g.x) + NG, int(g.y) + NG);
}

// ---- 2nd-order pool kernels (composite AMR; gid.z = slot) ---------------
kernel void cc_grad_pool(device const float4* q [[buffer(0)]],
                         device const float* geo [[buffer(1)]],
                         device float4* Gdx [[buffer(2)]],
                         device float4* Gdy [[buffer(3)]],
                         constant CCP& P [[buffer(4)]],
                         device const uint* slots [[buffer(5)]],
                         uint3 g [[thread_position_in_grid]]) {
    ccGradBody(q, geo, 10, 0, Gdx, Gdy, P.tx, P.dx, P.dy,
               int(slots[g.z]) * P.stride, int(g.x) + NG, int(g.y) + NG);
}
kernel void cc_flux_x_o2_pool(device const float4* q [[buffer(0)]],
                              device const CCMom* geo [[buffer(1)]],
                              device const float4* Gdx [[buffer(2)]],
                              device const float4* Gdy [[buffer(3)]],
                              device float4* Fx [[buffer(4)]],
                              constant CCP& P [[buffer(5)]],
                              device const uint* slots [[buffer(6)]],
                              device const uint* sides [[buffer(7)]],
                              uint3 g [[thread_position_in_grid]]) {
    ccFluxXo2Body(q, geo, Gdx, Gdy, Fx, P, int(slots[g.z]) * P.stride,
                  int(g.x) + NG - 1, int(g.y) + NG, sides[slots[g.z]]);
}
kernel void cc_flux_y_o2_pool(device const float4* q [[buffer(0)]],
                              device const CCMom* geo [[buffer(1)]],
                              device const float4* Gdx [[buffer(2)]],
                              device const float4* Gdy [[buffer(3)]],
                              device float4* Fy [[buffer(4)]],
                              constant CCP& P [[buffer(5)]],
                              device const uint* slots [[buffer(6)]],
                              device const uint* sides [[buffer(7)]],
                              uint3 g [[thread_position_in_grid]]) {
    ccFluxYo2Body(q, geo, Gdx, Gdy, Fy, P, int(slots[g.z]) * P.stride,
                  int(g.x) + NG, int(g.y) + NG - 1, sides[slots[g.z]]);
}
kernel void cc_dc_o2_pool(device const float4* q [[buffer(0)]],
                          device const CCMom* geo [[buffer(1)]],
                          device const float4* Gdx [[buffer(2)]],
                          device const float4* Gdy [[buffer(3)]],
                          device const float4* Fx [[buffer(4)]],
                          device const float4* Fy [[buffer(5)]],
                          device float4* Dc [[buffer(6)]],
                          constant CCP& P [[buffer(7)]],
                          device const uint* slots [[buffer(8)]],
                          uint3 g [[thread_position_in_grid]]) {
    ccDcO2Body(q, geo, Gdx, Gdy, Fx, Fy, Dc, P, int(slots[g.z]) * P.stride,
               int(g.x) + NG, int(g.y) + NG);
}
kernel void cc_rk2_pool(device float4* q [[buffer(0)]],
                        device const float4* qn [[buffer(1)]],
                        device const CCMom* geo [[buffer(2)]],
                        device const float4* D [[buffer(3)]],
                        constant CCP& P [[buffer(4)]],
                        device const uint* slots [[buffer(5)]],
                        uint3 g [[thread_position_in_grid]]) {
    ccRk2Body(q, qn, geo, D, P, int(slots[g.z]) * P.stride,
              int(g.x) + NG, int(g.y) + NG);
}

// ==== moving cut cells (prescribed rigid translation) ========================
// GPU mirror of solver/CutCellMoving.hpp (moving::rate / conservative /
// hybrid / apply). The CPU packs one MVMom per cell and per (sub)step: fluid
// fractions at t^n and t^{n+1}, the time-averaged apertures already closed
// where a neighbour never holds fluid, the EB vector from their closure, the
// wall velocity, the EB centroids of both geometries and the ownership mask.
// Cells the body uncovers are given a state on the CPU beforehand, and the
// content of the cells it covers is handed over on the CPU (`extra`).

struct MVMom {
    float k0, k1;              // fluid fraction at t^n / t^{n+1}
    float ax, ay;              // averaged hi-face apertures (sanitized)
    float ebA, nox, noy;       // closure EB area + outward-from-fluid normal
    float wx, wy;              // wall velocity
    float cx0, cy0, cx1, cy1;  // EB centroid - cell centre, on g0 / g1
    int flags;                 // MV_* bits
    float pad0, pad1;          // pad0 != 0: injecting cell, no gradient;
                               // pad1: value of the thermal option of the wall
};
constant int MV_OWN = 1;     // interior or sibling-owned ghost
constant int MV_ALIVE = 2;   // holds fluid at t^n or t^{n+1}
constant int MV_CUT0 = 4;    // cut by the EB on g0 (wall state at centroid)
constant int MV_CUT1 = 8;    // cut by the EB on g1
constant int MV_CONSTX = 16; // hi x-face on a physical boundary
constant int MV_CONSTY = 32; // hi y-face on a physical boundary
constant int MV_WALLX = 64;  // hi x-face on a tight wall of the domain
constant int MV_WALLY = 128; // hi y-face on a tight wall of the domain
constant int MV_HEATT = 256; // wall held at the temperature pad1
constant int MV_HEATQ = 512; // wall giving the heat flux pad1
// Flags of each cell in a buffer of their own (4 bytes against the 64 of the
// record), with MV_UNIT where the record is the one of a whole fluid cell
// that nothing touches: k0 = k1 = ax = ay = 1 and every other field 0. The
// kernels then take these values without reading the record (most cells of
// a run; the record is what they read most), bit for bit the same.
constant int MV_UNIT = 1 << 20;
inline float mvK0(device const MVMom* M, device const uint* Mf, int c) {
    return (Mf[c] & uint(MV_UNIT)) ? 1.0f : M[c].k0;
}
inline float mvK1(device const MVMom* M, device const uint* Mf, int c) {
    return (Mf[c] & uint(MV_UNIT)) ? 1.0f : M[c].k1;
}
inline float mvAx(device const MVMom* M, device const uint* Mf, int c) {
    return (Mf[c] & uint(MV_UNIT)) ? 1.0f : M[c].ax;
}
inline float mvAy(device const MVMom* M, device const uint* Mf, int c) {
    return (Mf[c] & uint(MV_UNIT)) ? 1.0f : M[c].ay;
}
inline MVMom mvLoad(device const MVMom* M, device const uint* Mf, int c) {
    const int f = int(Mf[c]);
    if (!(f & MV_UNIT)) return M[c];
    MVMom m;
    m.k0 = 1.0f; m.k1 = 1.0f; m.ax = 1.0f; m.ay = 1.0f;
    m.ebA = 0.0f; m.nox = 0.0f; m.noy = 0.0f; m.wx = 0.0f; m.wy = 0.0f;
    m.cx0 = 0.0f; m.cy0 = 0.0f; m.cx1 = 0.0f; m.cy1 = 0.0f;
    m.flags = f & ~MV_UNIT; m.pad0 = 0.0f; m.pad1 = 0.0f;
    return m;
}
// (k0 or k1 through the float view of the record, for the gradients)
inline float mvVol(device const float* M, device const uint* Mf, int c,
                   int vo) {
    return (Mf[c] & uint(MV_UNIT)) ? 1.0f : M[c * 16 + vo];
}

struct MVP {
    int tx, ty, nx, ny;
    float dx, dy, dt;
    int stride;   // cells per pool slot (0 for plain kernels)
    int stage;    // 0: state on g0, 1: predicted state on g1
    int avg;      // mv_dc: 1 -> use 0.5 (dUa + dUb)
    float mu, kT; // dynamic viscosity + heat conductivity (0 = inviscid)
    // two gases: guard on Gamma, and 0.5 (2nd order) or 0 for the face
    // values of Y and Gamma
    float gLo, gHi, sHalf;
    // two gases with their own properties (trOn; cf. GasTransport on the
    // CPU): viscosities, mu / Pr and gas constants, T = p / (rho R)
    int trOn;
    float mu1, mu2, mp1, mp2, r1, r2;
};
// mass fraction of gas 2 of a cell (S = (phi, Gamma)), then R, mu and
// k = (1 + Gamma) R mu / Pr
inline float mvTrY(device const float4* q, device const float4* S, int c) {
    return clamp(S[c].x / max(q[c].x, RHO_FLOOR), 0.0f, 1.0f);
}
inline float mvTrR(constant MVP& P, float Y) {
    return P.r1 + Y * (P.r2 - P.r1);
}
inline float mvTrMu(constant MVP& P, float Y) {
    return P.mu1 + Y * (P.mu2 - P.mu1);
}
inline float mvTrK(constant MVP& P, float Y, float G) {
    return (1.0f + G) * mvTrR(P, Y) * (P.mp1 + Y * (P.mp2 - P.mp1));
}

// Moving-wall flux: no mass, wall pressure from the Riemann problem on the
// normal velocity RELATIVE to the wall, work p* w.n.
inline float4 ebMovingWallFlux(float4 w, float nox, float noy, float wx,
                               float wy) {
    const float un = (w.y - wx) * nox + (w.z - wy) * noy;
    const float ps = wallPressure(w, un);
    return float4(0.0f, ps * nox, ps * noy, ps * (wx * nox + wy * noy));
}

// WENO5 away from the bodies (mirror of moving::wenoFace / wenoStates): the
// face between the cell `id` and the next along the stride `st` takes its
// two states from the WENO5 reconstruction of the primitive variables when
// its six cells are whole fluid cells at t^n and at t^{n+1}. Compiled only
// in the library built with MV_WENO (CutCell2DGpu::setWeno), which gives
// the flux kernels of `scheme = weno5`: the kernels of the 2nd-order scheme
// are those of a source without these lines, bit for bit.
#ifdef MV_WENO
inline float mvWeno5(float v0, float v1, float v2, float v3, float v4) {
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
inline bool mvWenoFace(device const MVMom* M,
                       device const uint* Mf, int id, int st) {
    const float full = 1.0f - 1e-6f;
    for (int k = -2; k <= 3; ++k) {
        const int c = id + k * st;
        if (mvK0(M, Mf, c) < full || mvK1(M, Mf, c) < full) return false;
    }
    return true;
}
// (w[k]: primitive states of the six cells, k = 2 the lower cell of the face)
inline void mvWenoLR(thread float4* w, thread float4& L, thread float4& R) {
    for (int m = 0; m < 4; ++m) {
        L[m] = mvWeno5(w[0][m], w[1][m], w[2][m], w[3][m], w[4][m]);
        R[m] = mvWeno5(w[5][m], w[4][m], w[3][m], w[2][m], w[1][m]);
    }
    L.x = max(L.x, RHO_FLOOR); L.w = max(L.w, P_FLOOR);
    R.x = max(R.x, RHO_FLOOR); R.w = max(R.w, P_FLOOR);
}
#endif
inline void mvFluxXBody(device const float4* q, device const MVMom* M,
                        device const uint* Mf,
                        device const float4* Gdx, device const float4* Gdy,
                        device float4* Fx, constant MVP& P, int base, int i,
                        int j) {
    const int id = base + j * P.tx + i;
    const float a = mvAx(M, Mf, id);
    if (a <= TINY) { Fx[id] = float4(0.0f); return; }
    const float ox = (int(Mf[id]) & MV_CONSTX) ? 0.0f : 0.5f * P.dx;
#ifdef MV_WENO
    float4 wL, wR;
    if (!(int(Mf[id]) & MV_CONSTX) && mvWenoFace(M, Mf, id, 1)) {
        float4 w[6];
        for (int k = 0; k < 6; ++k) w[k] = toPrim(q[id + k - 2]);
        mvWenoLR(w, wL, wR);
    } else {
        wL = recon(toPrim(q[id]), Gdx[id], Gdy[id], ox, 0.0f);
        wR = recon(toPrim(q[id + 1]), Gdx[id + 1], Gdy[id + 1], -ox, 0.0f);
    }
#else
    const float4 wL = recon(toPrim(q[id]), Gdx[id], Gdy[id], ox, 0.0f);
    const float4 wR = recon(toPrim(q[id + 1]), Gdx[id + 1], Gdy[id + 1], -ox,
                            0.0f);
#endif
    float4 f = (a * P.dy) *
               ((int(Mf[id]) & MV_WALLX)
                    ? (i < NG ? wallFluxX(wR, -wR.y) : wallFluxX(wL, wL.y))
                    : hllcFluxX(wL, wR));
    if (P.mu > 0.0f) { // Stokes + Fourier (as ccFluxXo2Body)
        const float4 a0 = toPrim(q[id]), a1 = toPrim(q[id + 1]);
        const float ux = (a1.y - a0.y) / P.dx;
        const float vx = (a1.z - a0.z) / P.dx;
        const float uy = 0.5f * (Gdy[id].y + Gdy[id + 1].y);
        const float vy = 0.5f * (Gdy[id].z + Gdy[id + 1].z);
        const float txx = P.mu * (4.0f / 3.0f * ux - 2.0f / 3.0f * vy);
        const float txy = P.mu * (uy + vx);
        const float ub = 0.5f * (a0.y + a1.y), vb = 0.5f * (a0.z + a1.z);
        const float Tx = (a1.w / a1.x - a0.w / a0.x) / P.dx;
        f -= (a * P.dy) *
             float4(0.0f, txx, txy, ub * txx + vb * txy + P.kT * Tx);
    }
    Fx[id] = f;
}
inline void mvFluxYBody(device const float4* q, device const MVMom* M,
                        device const uint* Mf,
                        device const float4* Gdx, device const float4* Gdy,
                        device float4* Fy, constant MVP& P, int base, int i,
                        int j) {
    const int id = base + j * P.tx + i;
    const float a = mvAy(M, Mf, id);
    if (a <= TINY) { Fy[id] = float4(0.0f); return; }
    const float oy = (int(Mf[id]) & MV_CONSTY) ? 0.0f : 0.5f * P.dy;
#ifdef MV_WENO
    float4 wB, wT;
    if (!(int(Mf[id]) & MV_CONSTY) && mvWenoFace(M, Mf, id, P.tx)) {
        float4 w[6];
        for (int k = 0; k < 6; ++k) w[k] = toPrim(q[id + (k - 2) * P.tx]);
        mvWenoLR(w, wB, wT);
    } else {
        wB = recon(toPrim(q[id]), Gdx[id], Gdy[id], 0.0f, oy);
        wT = recon(toPrim(q[id + P.tx]), Gdx[id + P.tx], Gdy[id + P.tx],
                   0.0f, -oy);
    }
#else
    const float4 wB = recon(toPrim(q[id]), Gdx[id], Gdy[id], 0.0f, oy);
    const float4 wT = recon(toPrim(q[id + P.tx]), Gdx[id + P.tx],
                            Gdy[id + P.tx], 0.0f, -oy);
#endif
    float4 f = (a * P.dx) *
               ((int(Mf[id]) & MV_WALLY)
                    ? (j < NG ? wallFluxY(wT, -wT.z) : wallFluxY(wB, wB.z))
                    : hllcFluxY(wB, wT));
    if (P.mu > 0.0f) {
        const float4 a0 = toPrim(q[id]), a1 = toPrim(q[id + P.tx]);
        const float uy = (a1.y - a0.y) / P.dy;
        const float vy = (a1.z - a0.z) / P.dy;
        const float ux = 0.5f * (Gdx[id].y + Gdx[id + P.tx].y);
        const float vx = 0.5f * (Gdx[id].z + Gdx[id + P.tx].z);
        const float txy = P.mu * (uy + vx);
        const float tyy = P.mu * (4.0f / 3.0f * vy - 2.0f / 3.0f * ux);
        const float ub = 0.5f * (a0.y + a1.y), vb = 0.5f * (a0.z + a1.z);
        const float Ty = (a1.w / a1.x - a0.w / a0.x) / P.dy;
        f -= (a * P.dx) *
             float4(0.0f, txy, tyy, ub * txy + vb * tyy + P.kT * Ty);
    }
    Fy[id] = f;
}
// Extensive rate dU (not divided by the volume): face balance + moving wall.
inline void mvDuBody(device const float4* q, device const MVMom* M,
                     device const uint* Mf,
                     device const float4* Gdx, device const float4* Gdy,
                     device const float4* Fx, device const float4* Fy,
                     device float4* dU, constant MVP& P, int base, int i,
                     int j) {
    const int id = base + j * P.tx + i;
    const MVMom m = mvLoad(M, Mf, id);
    if (!(m.flags & MV_ALIVE)) { dU[id] = float4(0.0f); return; }
    float4 d = (Fx[id - 1] - Fx[id]) + (Fy[id - P.tx] - Fy[id]);
    if (m.ebA > 0.0f) {
        const bool cut = (m.flags & (P.stage == 0 ? MV_CUT0 : MV_CUT1)) != 0;
        float4 w = toPrim(q[id]);
        if (cut)
            w = recon(w, Gdx[id], Gdy[id], P.stage == 0 ? m.cx0 : m.cx1,
                      P.stage == 0 ? m.cy0 : m.cy1);
        float4 fw = ebMovingWallFlux(w, m.nox, m.noy, m.wx, m.wy);
        if (P.mu > 0.0f) { // no-slip traction RELATIVE to the wall + its work
            // velocity at the probe point (cf. wallProbeDistance)
            const float cx = P.stage == 0 ? m.cx0 : m.cx1;
            const float cy = P.stage == 0 ? m.cy0 : m.cy1;
            const float dn = cut ? wallProbeDistance(cx, cy, -m.nox, -m.noy,
                                                     P.dx)
                                 : 0.5f * P.dx;
            float4 wp = w;
            if (cut)
                wp = recon(toPrim(q[id]), Gdx[id], Gdy[id], cx - dn * m.nox,
                           cy - dn * m.noy);
            const float ru = wp.y - m.wx, rv = wp.z - m.wy;
            const float rn = ru * m.nox + rv * m.noy;
            const float tx = P.mu * (ru - rn * m.nox) / dn;
            const float ty = P.mu * (rv - rn * m.noy) / dn;
            fw += float4(0.0f, tx, ty, tx * m.wx + ty * m.wy);
            // thermal option of the wall (mirrors the CPU moving::rate)
            if (m.flags & MV_HEATT) fw.w += P.kT * (wp.w / wp.x - m.pad1) / dn;
            else if (m.flags & MV_HEATQ) fw.w -= m.pad1;
        }
        d -= m.ebA * fw;
    }
    dU[id] = d;
}
// Conservative rate D^c = (M1 / (kappa1 V) - U_ref) / dt on the cells holding
// fluid at t^{n+1}; M1 = kappa0 V U_ref + dt dU. Covered cells: 0 (CPU).
inline void mvDcBody(device const float4* q, device const MVMom* M,
                     device const uint* Mf,
                     device const float4* dUa, device const float4* dUb,
                     device float4* Dc, constant MVP& P, int base, int i,
                     int j) {
    const int id = base + j * P.tx + i;
    const MVMom m = mvLoad(M, Mf, id);
    if (!(m.flags & MV_ALIVE) || m.k1 <= TINY) { Dc[id] = float4(0.0f); return; }
    const float4 d = P.avg ? 0.5f * (dUa[id] + dUb[id]) : dUa[id];
    // cancellation-free form of (M1/(kappa1 V) - U)/dt (cf. the CPU)
    const float V = P.dx * P.dy;
    const float k0e = m.k0 > TINY ? m.k0 : 0.0f;
    Dc[id] = (1.0f / (m.k1 * V)) * d + ((k0e - m.k1) / (m.k1 * P.dt)) * q[id];
}
// (S, D^nc) over the owned 3x3 neighbours holding fluid at t^{n+1}.
inline void mvNeighAvg(device const MVMom* M,
                       device const uint* Mf, device const float4* Dc, int id,
                       int tx, thread float& S, thread float4& Dnc) {
    S = 0.0f;
    float4 w = float4(0.0f);
    for (int dj = -1; dj <= 1; ++dj)
        for (int di = -1; di <= 1; ++di) {
            const int nb = id + dj * tx + di;
            const float k = mvK1(M, Mf, nb);
            if ((int(Mf[nb]) & MV_OWN) && k > TINY) { S += k; w += k * Dc[nb]; }
        }
    Dnc = w / S;
}
// Hybrid divergence + redistribution in GATHER form (cf. ccHybridBody): a
// cell collects what its owned cut neighbours shed to it.
inline void mvHybridBody(device const MVMom* M,
                         device const uint* Mf, device const float4* Dc,
                         device float4* D, constant MVP& P, int base, int i,
                         int j) {
    const int id = base + j * P.tx + i;
    const float kc = mvK1(M, Mf, id);
    if (kc <= TINY) { D[id] = float4(0.0f); return; }
    float Sc; float4 Dncc;
    mvNeighAvg(M, Mf, Dc, id, P.tx, Sc, Dncc);
    float4 Dv = kc * Dc[id] + (1.0f - kc) * Dncc;
    for (int dj = -1; dj <= 1; ++dj)
        for (int di = -1; di <= 1; ++di) {
            const int nb = id + dj * P.tx + di;
            const float kn = mvK1(M, Mf, nb);
            if (!(int(Mf[nb]) & MV_OWN) || kn <= TINY || kn >= 1.0f - TINY)
                continue;
            float Sn; float4 Dncn;
            mvNeighAvg(M, Mf, Dc, nb, P.tx, Sn, Dncn);
            Dv += (kn * (1.0f - kn) / Sn) * (Dc[nb] - Dncn);
        }
    D[id] = Dv;
}
inline void mvApplyBody(device float4* q, device const MVMom* M,
                        device const uint* Mf,
                        device const float4* D, device const float4* extra,
                        constant MVP& P, int base, int i, int j) {
    const int id = base + j * P.tx + i;
    if (mvK1(M, Mf, id) <= TINY) return; // covered at t^{n+1}: left as is
    q[id] = floorState(q[id] + P.dt * D[id] + extra[id]);
}

// ---- moving kernels: plain (one grid) and pool (gid.z = slot) ------------
kernel void mv_grad(device const float4* q [[buffer(0)]],
                    device const float* M [[buffer(1)]],
                    device float4* Gdx [[buffer(2)]],
                    device float4* Gdy [[buffer(3)]],
                    constant MVP& P [[buffer(4)]],
                    uint2 g [[thread_position_in_grid]]) {
    ccGradBody(q, M, 16, P.stage, Gdx, Gdy, P.tx, P.dx, P.dy, 0,
               int(g.x) + NG, int(g.y) + NG);
    const int id = (int(g.y) + NG) * P.tx + int(g.x) + NG;
    if (M[id * 16 + 14] != 0.0f) { // injecting cell: no slope
        Gdx[id] = float4(0.0f); Gdy[id] = float4(0.0f);
    }
}
kernel void mv_flux_x(device const float4* q [[buffer(0)]],
                      device const MVMom* M [[buffer(1)]],
                      device const uint* Mf [[buffer(14)]],
                      device const float4* Gdx [[buffer(2)]],
                      device const float4* Gdy [[buffer(3)]],
                      device float4* Fx [[buffer(4)]],
                      constant MVP& P [[buffer(5)]],
                      uint2 g [[thread_position_in_grid]]) {
    mvFluxXBody(q, M, Mf, Gdx, Gdy, Fx, P, 0, int(g.x) + NG - 1, int(g.y) + NG);
}
kernel void mv_flux_y(device const float4* q [[buffer(0)]],
                      device const MVMom* M [[buffer(1)]],
                      device const uint* Mf [[buffer(14)]],
                      device const float4* Gdx [[buffer(2)]],
                      device const float4* Gdy [[buffer(3)]],
                      device float4* Fy [[buffer(4)]],
                      constant MVP& P [[buffer(5)]],
                      uint2 g [[thread_position_in_grid]]) {
    mvFluxYBody(q, M, Mf, Gdx, Gdy, Fy, P, 0, int(g.x) + NG, int(g.y) + NG - 1);
}
kernel void mv_du(device const float4* q [[buffer(0)]],
                  device const MVMom* M [[buffer(1)]],
                  device const uint* Mf [[buffer(14)]],
                  device const float4* Gdx [[buffer(2)]],
                  device const float4* Gdy [[buffer(3)]],
                  device const float4* Fx [[buffer(4)]],
                  device const float4* Fy [[buffer(5)]],
                  device float4* dU [[buffer(6)]],
                  constant MVP& P [[buffer(7)]],
                  uint2 g [[thread_position_in_grid]]) {
    mvDuBody(q, M, Mf, Gdx, Gdy, Fx, Fy, dU, P, 0, int(g.x) + NG,
             int(g.y) + NG);
}
kernel void mv_dc(device const float4* q [[buffer(0)]],
                  device const MVMom* M [[buffer(1)]],
                  device const uint* Mf [[buffer(14)]],
                  device const float4* dUa [[buffer(2)]],
                  device const float4* dUb [[buffer(3)]],
                  device float4* Dc [[buffer(4)]],
                  constant MVP& P [[buffer(5)]],
                  uint2 g [[thread_position_in_grid]]) {
    mvDcBody(q, M, Mf, dUa, dUb, Dc, P, 0, int(g.x) + NG, int(g.y) + NG);
}
kernel void mv_hybrid(device const MVMom* M [[buffer(0)]],
                      device const uint* Mf [[buffer(14)]],
                      device const float4* Dc [[buffer(1)]],
                      device float4* D [[buffer(2)]],
                      constant MVP& P [[buffer(3)]],
                      uint2 g [[thread_position_in_grid]]) {
    mvHybridBody(M, Mf, Dc, D, P, 0, int(g.x) + NG, int(g.y) + NG);
}
kernel void mv_apply(device float4* q [[buffer(0)]],
                     device const MVMom* M [[buffer(1)]],
                     device const uint* Mf [[buffer(14)]],
                     device const float4* D [[buffer(2)]],
                     device const float4* extra [[buffer(3)]],
                     constant MVP& P [[buffer(4)]],
                     uint2 g [[thread_position_in_grid]]) {
    mvApplyBody(q, M, Mf, D, extra, P, 0, int(g.x) + NG, int(g.y) + NG);
}

// Ghost exchange on the GPU: f[dst] = f[src] for a list of (dst, src) cell
// pairs (sibling-owned ghosts, periodic images), built by the CPU when the
// hierarchy changes. dst are ghosts, src interior cells: no overlap.
kernel void mv_copy(device float4* f [[buffer(0)]],
                    device const uint* map [[buffer(1)]],
                    uint g [[thread_position_in_grid]]) {
    f[map[2 * g]] = f[map[2 * g + 1]];
}

// State ghosts on the GPU (between the two stages of a step).
// mv_put: f[idx[g]] = val[g] — the coarse-fine ghosts, prolonged by the CPU
// before the step (they only depend on the parent level).
kernel void mv_put(device float4* f [[buffer(0)]],
                   device const uint* idx [[buffer(1)]],
                   device const float4* val [[buffer(2)]],
                   uint g [[thread_position_in_grid]]) {
    f[idx[g]] = val[g];
}
// mv_copy_s: f[dst] = +-f[src] per component (bit c of `sgn` flips component
// c) — the physical boundary conditions that copy cells (transmissive,
// reflective, periodic), as triples (dst, src, sgn).
kernel void mv_copy_s(device float4* f [[buffer(0)]],
                      device const uint* map [[buffer(1)]],
                      uint g [[thread_position_in_grid]]) {
    float4 v = f[map[3 * g + 1]];
    const uint s = map[3 * g + 2];
    if (s & 1u) v.x = -v.x;
    if (s & 2u) v.y = -v.y;
    if (s & 4u) v.z = -v.z;
    if (s & 8u) v.w = -v.w;
    f[map[3 * g]] = v;
}

kernel void mv_grad_pool(device const float4* q [[buffer(0)]],
                         device const float* M [[buffer(1)]],
                         device float4* Gdx [[buffer(2)]],
                         device float4* Gdy [[buffer(3)]],
                         constant MVP& P [[buffer(4)]],
                         device const uint* slots [[buffer(5)]],
                         uint3 g [[thread_position_in_grid]]) {
    ccGradBody(q, M, 16, P.stage, Gdx, Gdy, P.tx, P.dx, P.dy,
               int(slots[g.z]) * P.stride, int(g.x) + NG, int(g.y) + NG);
    const int id = int(slots[g.z]) * P.stride + (int(g.y) + NG) * P.tx +
                   int(g.x) + NG;
    if (M[id * 16 + 14] != 0.0f) { // injecting cell: no slope
        Gdx[id] = float4(0.0f); Gdy[id] = float4(0.0f);
    }
}
kernel void mv_flux_x_pool(device const float4* q [[buffer(0)]],
                           device const MVMom* M [[buffer(1)]],
                           device const uint* Mf [[buffer(14)]],
                           device const float4* Gdx [[buffer(2)]],
                           device const float4* Gdy [[buffer(3)]],
                           device float4* Fx [[buffer(4)]],
                           constant MVP& P [[buffer(5)]],
                           device const uint* slots [[buffer(6)]],
                           uint3 g [[thread_position_in_grid]]) {
    mvFluxXBody(q, M, Mf, Gdx, Gdy, Fx, P, int(slots[g.z]) * P.stride,
                int(g.x) + NG - 1, int(g.y) + NG);
}
kernel void mv_flux_y_pool(device const float4* q [[buffer(0)]],
                           device const MVMom* M [[buffer(1)]],
                           device const uint* Mf [[buffer(14)]],
                           device const float4* Gdx [[buffer(2)]],
                           device const float4* Gdy [[buffer(3)]],
                           device float4* Fy [[buffer(4)]],
                           constant MVP& P [[buffer(5)]],
                           device const uint* slots [[buffer(6)]],
                           uint3 g [[thread_position_in_grid]]) {
    mvFluxYBody(q, M, Mf, Gdx, Gdy, Fy, P, int(slots[g.z]) * P.stride,
                int(g.x) + NG, int(g.y) + NG - 1);
}
kernel void mv_du_pool(device const float4* q [[buffer(0)]],
                       device const MVMom* M [[buffer(1)]],
                       device const uint* Mf [[buffer(14)]],
                       device const float4* Gdx [[buffer(2)]],
                       device const float4* Gdy [[buffer(3)]],
                       device const float4* Fx [[buffer(4)]],
                       device const float4* Fy [[buffer(5)]],
                       device float4* dU [[buffer(6)]],
                       constant MVP& P [[buffer(7)]],
                       device const uint* slots [[buffer(8)]],
                       uint3 g [[thread_position_in_grid]]) {
    mvDuBody(q, M, Mf, Gdx, Gdy, Fx, Fy, dU, P, int(slots[g.z]) * P.stride,
             int(g.x) + NG, int(g.y) + NG);
}
kernel void mv_dc_pool(device const float4* q [[buffer(0)]],
                       device const MVMom* M [[buffer(1)]],
                       device const uint* Mf [[buffer(14)]],
                       device const float4* dUa [[buffer(2)]],
                       device const float4* dUb [[buffer(3)]],
                       device float4* Dc [[buffer(4)]],
                       constant MVP& P [[buffer(5)]],
                       device const uint* slots [[buffer(6)]],
                       uint3 g [[thread_position_in_grid]]) {
    mvDcBody(q, M, Mf, dUa, dUb, Dc, P, int(slots[g.z]) * P.stride,
             int(g.x) + NG, int(g.y) + NG);
}
kernel void mv_hybrid_pool(device const MVMom* M [[buffer(0)]],
                           device const uint* Mf [[buffer(14)]],
                           device const float4* Dc [[buffer(1)]],
                           device float4* D [[buffer(2)]],
                           constant MVP& P [[buffer(3)]],
                           device const uint* slots [[buffer(4)]],
                           uint3 g [[thread_position_in_grid]]) {
    mvHybridBody(M, Mf, Dc, D, P, int(slots[g.z]) * P.stride, int(g.x) + NG,
                 int(g.y) + NG);
}
kernel void mv_apply_pool(device float4* q [[buffer(0)]],
                          device const MVMom* M [[buffer(1)]],
                          device const uint* Mf [[buffer(14)]],
                          device const float4* D [[buffer(2)]],
                          device const float4* extra [[buffer(3)]],
                          constant MVP& P [[buffer(4)]],
                          device const uint* slots [[buffer(5)]],
                          uint3 g [[thread_position_in_grid]]) {
    mvApplyBody(q, M, Mf, D, extra, P, int(slots[g.z]) * P.stride,
                int(g.x) + NG,
                int(g.y) + NG);
}

// ==== two gases on the moving cut cells ======================================
// GPU mirror of solver/CutCellSpecies.hpp (moving::rateG / conservativeS /
// applyG). The scalars of a cell ride in a float4, S = (phi, Gamma, 0, 0),
// so their rate, D^c, redistribution and ghost exchanges go through the
// kernels of the state (mv_dc, mv_hybrid, mv_copy...). A face carries
// FS = (species flux, aperture * length * contact speed, face Gamma, 0).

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
inline float4 fluxXG(float4 w, float G) {
    const float4 q = toConsG(w, G);
    return float4(q.y, q.y * w.y + w.w, q.z * w.y, (q.w + w.w) * w.y);
}
inline float mcSlope1(float dm, float dp) {
    if (dm * dp <= 0.0f) return 0.0f;
    const float c = 0.5f * (dm + dp);
    return copysign(min(abs(c), 2.0f * min(abs(dm), abs(dp))), c);
}
inline float4 hllcSideFluxXG(float4 w, float G, float S, float Ss) {
    const float4 q = toConsG(w, G);
    const float4 f =
        float4(q.y, q.y * w.y + w.w, q.z * w.y, (q.w + w.w) * w.y);
    const float coef = w.x * (S - w.y) / (S - Ss);
    const float4 qs = float4(
        coef, coef * Ss, coef * w.z,
        coef * (q.w / w.x + (Ss - w.y) * (Ss + w.w / (w.x * (S - w.y)))));
    return f + S * (qs - q);
}
// HLLC with one gamma per side; SsOut: contact speed (physics/TwoGas.hpp).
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
    if (SL >= 0.0f) return fluxXG(L, GL);
    if (Ss >= 0.0f) return hllcSideFluxXG(L, GL, SL, Ss);
    if (SR >= 0.0f) return hllcSideFluxXG(R, GR, SR, Ss);
    return fluxXG(R, GR);
}
inline float4 hllcFluxYG(float4 L, float gL, float4 R, float gR,
                         thread float& SsOut) {
    const float4 f = hllcFluxXG(float4(L.x, L.z, L.y, L.w), gL,
                                float4(R.x, R.z, R.y, R.w), gR, SsOut);
    return float4(f.x, f.z, f.y, f.w);
}
// wallPressure for a gas of ratio `gam` (wallPressureG on the CPU).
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
inline float4 ebMovingWallFluxG(float4 w, float nox, float noy, float wx,
                                float wy, float gam) {
    const float un = (w.y - wx) * nox + (w.z - wy) * noy;
    const float ps = wallPressureG(w, un, gam);
    return float4(0.0f, ps * nox, ps * noy, ps * (wx * nox + wy * noy));
}
inline float4 floorStateG(float4 q, float G) {
    float4 w = toPrimG(q, G);
    const bool bad = !(q.x >= RHO_FLOOR) || !isfinite(w.w) ||
                     !isfinite(w.y) || !isfinite(w.z) ||
                     sqrt(w.y * w.y + w.z * w.z) > SPEED_CAP;
    if (bad) return toConsG(float4(RHO_FLOOR, 0.0f, 0.0f, P_FLOOR), G);
    const float ke = 0.5f * w.x * (w.y * w.y + w.z * w.z);
    if ((q.w - ke) / G < P_FLOOR) { w.w = P_FLOOR; return toConsG(w, G); }
    return q;
}

// ccGradBody on the primitives of each cell's own Gamma (S[..].y).
inline void mvGradGBody(device const float4* q, device const float* vol,
                        device const uint* Mf,
                        int vo, device const float4* S, device float4* Gdx,
                        device float4* Gdy, int tx, float dx, float dy,
                        int base, int i, int j) {
    const int vs = 16;
    const int id = base + j * tx + i;
    if (mvVol(vol, Mf, id, vo) <= TINY) { Gdx[id] = float4(0.0f);
        Gdy[id] = float4(0.0f); return; }
    const float4 wc = toPrimG(q[id], S[id].y);
    float Sxx = 0.0f, Sxy = 0.0f, Syy = 0.0f;
    float4 bx = float4(0.0f), by = float4(0.0f);
    float4 wlo = wc, whi = wc;
    for (int dj = -1; dj <= 1; ++dj)
        for (int di = -1; di <= 1; ++di) {
            if (di == 0 && dj == 0) continue;
            const int nb = id + dj * tx + di;
            if (mvVol(vol, Mf, nb, vo) <= TINY) continue;
            const float dxk = float(di) * dx, dyk = float(dj) * dy;
            const float w = 1.0f / (dxk * dxk + dyk * dyk);
            Sxx += w * dxk * dxk; Sxy += w * dxk * dyk; Syy += w * dyk * dyk;
            const float4 wk = toPrimG(q[nb], S[nb].y);
            const float4 dW = wk - wc;
            bx += w * dxk * dW; by += w * dyk * dW;
            wlo = min(wlo, wk); whi = max(whi, wk);
        }
    const float det = Sxx * Syy - Sxy * Sxy;
    float4 gdx = float4(0.0f), gdy = float4(0.0f);
    if (det > 1e-30f) {
        for (int c = 0; c < 4; ++c) {
            const float gx = (Syy * bx[c] - Sxy * by[c]) / det;
            const float gy = (Sxx * by[c] - Sxy * bx[c]) / det;
            // (tolerances: cf. ccGradBody; the velocity scale keeps the
            // sound speed of GAMMA, as lsqGradients does)
            const float scale =
                (c == 1 || c == 2)
                    ? fabs(wc.y) + fabs(wc.z) + sqrt(GAMMA * wc.w / wc.x)
                    : min(whi[c], wlo[c]);
            const float tol = 2e-6f * scale +
                              0.02f * min(whi[c] - wlo[c], 0.25f * scale);
            // direction by direction, then the diagonals (cf. lsqGradients)
            const float up = whi[c] - wc[c] + tol, dn = wlo[c] - wc[c] - tol;
            const bool xm = mvVol(vol, Mf, (id - 1), vo) > TINY;
            const bool xp = mvVol(vol, Mf, (id + 1), vo) > TINY;
            const bool ym = mvVol(vol, Mf, (id - tx), vo) > TINY;
            const bool yp = mvVol(vol, Mf, (id + tx), vo) > TINY;
            const float ex = gx * dx, ey = gy * dy;
            float px = 1.0f, py = 1.0f;
            if (xp || !xm) px = min(px, bjLim(ex, up, dn, tol));
            if (xm || !xp) px = min(px, bjLim(-ex, up, dn, tol));
            if (yp || !ym) py = min(py, bjLim(ey, up, dn, tol));
            if (ym || !yp) py = min(py, bjLim(-ey, up, dn, tol));
            float pd = 1.0f;
            for (int dj = -1; dj <= 1; dj += 2)
                for (int di = -1; di <= 1; di += 2)
                    if (mvVol(vol, Mf, (id + dj * tx + di), vo) > TINY)
                        pd = min(pd, bjLim(px * ex * float(di) +
                                           py * ey * float(dj), up, dn, tol));
            gdx[c] = (px * pd) * gx; gdy[c] = (py * pd) * gy;
        }
    }
    Gdx[id] = gdx; Gdy[id] = gdy;
}

inline float mvY(device const float4* q, device const float4* S, int id) {
    return clamp(S[id].x / max(q[id].x, RHO_FLOOR), -0.5f, 1.5f);
}
// MC slopes of (Y, Gamma) along the stride `st`, over the fluid cells of the
// stage geometry (none next to a wall).
inline float2 mvSlopeYG(device const float4* q, device const float4* S,
                        device const MVMom* M,
                        device const uint* Mf, int id, int st, int stage) {
    const float kc = stage == 0 ? mvK0(M, Mf, id) : mvK1(M, Mf, id);
    const float km = stage == 0 ? mvK0(M, Mf, id - st) : mvK1(M, Mf, id - st);
    const float kp = stage == 0 ? mvK0(M, Mf, id + st) : mvK1(M, Mf, id + st);
    if (kc <= TINY || km <= TINY || kp <= TINY) return float2(0.0f);
    const float yc = mvY(q, S, id), gc = S[id].y;
    return float2(mcSlope1(yc - mvY(q, S, id - st), mvY(q, S, id + st) - yc),
                  mcSlope1(gc - S[id - st].y, S[id + st].y - gc));
}
// One face between the cell `id` and the next along the stride `st`
// (1: x-face, P.tx: y-face); `al` = aperture * length.
inline void mvFaceG(device const float4* q, device const MVMom* M,
                    device const uint* Mf,
                    device const float4* Gdx, device const float4* Gdy,
                    device const float4* S, device float4* F,
                    device float4* FS, constant MVP& P, int id, int st,
                    float al, bool cst, int tw) {
    const bool x = st == 1;
    const float o = cst ? 0.0f : 0.5f * (x ? P.dx : P.dy);
    const float h = cst ? 0.0f : P.sHalf;
    const float2 sL = mvSlopeYG(q, S, M, Mf, id, st, P.stage);
    const float2 sR = mvSlopeYG(q, S, M, Mf, id + st, st, P.stage);
#ifndef MV_WENO
    const float YL = mvY(q, S, id) + h * sL.x;
    const float YR = mvY(q, S, id + st) - h * sR.x;
    const float GL = clamp(S[id].y + h * sL.y, P.gLo, P.gHi);
    const float GR = clamp(S[id + st].y - h * sR.y, P.gLo, P.gHi);
    const float4 wL = recon(toPrimG(q[id], S[id].y), Gdx[id], Gdy[id],
                            x ? o : 0.0f, x ? 0.0f : o);
    const float4 wR = recon(toPrimG(q[id + st], S[id + st].y), Gdx[id + st],
                            Gdy[id + st], x ? -o : 0.0f, x ? 0.0f : -o);
#else
    float YL = mvY(q, S, id) + h * sL.x;
    float YR = mvY(q, S, id + st) - h * sR.x;
    float GL = clamp(S[id].y + h * sL.y, P.gLo, P.gHi);
    float GR = clamp(S[id + st].y - h * sR.y, P.gLo, P.gHi);
    float4 wL = recon(toPrimG(q[id], S[id].y), Gdx[id], Gdy[id],
                      x ? o : 0.0f, x ? 0.0f : o);
    float4 wR = recon(toPrimG(q[id + st], S[id + st].y), Gdx[id + st],
                      Gdy[id + st], x ? -o : 0.0f, x ? 0.0f : -o);
    if (!cst && tw == 0 && mvWenoFace(M, Mf, id, st)) {
        // WENO5 away from the bodies: states, Y and Gamma of the face
        float4 w[6];
        float Yc[6], Gc[6];
        for (int k = 0; k < 6; ++k) {
            const int c = id + (k - 2) * st;
            w[k] = toPrimG(q[c], S[c].y);
            Yc[k] = mvY(q, S, c);
            Gc[k] = S[c].y;
        }
        mvWenoLR(w, wL, wR);
        YL = clamp(mvWeno5(Yc[0], Yc[1], Yc[2], Yc[3], Yc[4]), -0.5f, 1.5f);
        YR = clamp(mvWeno5(Yc[5], Yc[4], Yc[3], Yc[2], Yc[1]), -0.5f, 1.5f);
        GL = clamp(mvWeno5(Gc[0], Gc[1], Gc[2], Gc[3], Gc[4]), P.gLo, P.gHi);
        GR = clamp(mvWeno5(Gc[5], Gc[4], Gc[3], Gc[2], Gc[1]), P.gLo, P.gHi);
    }
#endif
    float ss = 0.0f;
    float4 f;
    if (tw != 0) { // tight wall of the domain: ghost below (-1) or above
        const float4 w = tw > 0 ? wL : wR;
        const float un = x ? w.y : w.z;
        const float ps = al * wallPressureG(w, tw > 0 ? un : -un,
                                            1.0f + 1.0f / (tw > 0 ? GL : GR));
        f = x ? float4(0.0f, ps, 0.0f, 0.0f) : float4(0.0f, 0.0f, ps, 0.0f);
    } else {
        f = al *
            (x ? hllcFluxXG(wL, 1.0f + 1.0f / GL, wR, 1.0f + 1.0f / GR, ss)
               : hllcFluxYG(wL, 1.0f + 1.0f / GL, wR, 1.0f + 1.0f / GR, ss));
    }
    const float fp = f.x * (f.x > 0.0f ? YL : YR);
    if (P.mu > 0.0f) { // Stokes + Fourier with the Gamma of each cell and the
                       // conductivity of the gas (mirrors moving::rateG)
        const float4 a0 = toPrimG(q[id], S[id].y);
        const float4 a1 = toPrimG(q[id + st], S[id + st].y);
        float kT = P.kT * ((GAMMA - 1.0f) / GAMMA) *
                   (1.0f + 0.5f * (S[id].y + S[id + st].y));
        float mf = P.mu, T0 = a0.w / a0.x, T1 = a1.w / a1.x;
        if (P.trOn != 0) { // the properties of each gas (mirrors rateG)
            const float Ya = mvTrY(q, S, id), Yb = mvTrY(q, S, id + st);
            kT = 0.5f * (mvTrK(P, Ya, S[id].y) + mvTrK(P, Yb, S[id + st].y));
            mf = 0.5f * (mvTrMu(P, Ya) + mvTrMu(P, Yb));
            T0 = a0.w / (a0.x * mvTrR(P, Ya));
            T1 = a1.w / (a1.x * mvTrR(P, Yb));
        }
        const float ub = 0.5f * (a0.y + a1.y), vb = 0.5f * (a0.z + a1.z);
        if (x) {
            const float ux = (a1.y - a0.y) / P.dx;
            const float vx = (a1.z - a0.z) / P.dx;
            const float uy = 0.5f * (Gdy[id].y + Gdy[id + st].y);
            const float vy = 0.5f * (Gdy[id].z + Gdy[id + st].z);
            const float txx = mf * (4.0f / 3.0f * ux - 2.0f / 3.0f * vy);
            const float txy = mf * (uy + vx);
            const float Tx = (T1 - T0) / P.dx;
            f -= al * float4(0.0f, txx, txy, ub * txx + vb * txy + kT * Tx);
        } else {
            const float uy = (a1.y - a0.y) / P.dy;
            const float vy = (a1.z - a0.z) / P.dy;
            const float ux = 0.5f * (Gdx[id].y + Gdx[id + st].y);
            const float vx = 0.5f * (Gdx[id].z + Gdx[id + st].z);
            const float txy = mf * (uy + vx);
            const float tyy = mf * (4.0f / 3.0f * vy - 2.0f / 3.0f * ux);
            const float Ty = (T1 - T0) / P.dy;
            f -= al * float4(0.0f, txy, tyy, ub * txy + vb * tyy + kT * Ty);
        }
    }
    F[id] = f;
    // .w: s Gf, which the reflux of Gamma takes from the registers (the
    // average over the two stages of a product is not the product of the
    // averages of .y and .z)
    const float Gf = ss > 0.0f ? GL : GR;
    FS[id] = float4(fp, al * ss, Gf, al * ss * Gf);
}
inline void mvFluxXGBody(device const float4* q, device const MVMom* M,
                         device const uint* Mf,
                         device const float4* Gdx, device const float4* Gdy,
                         device const float4* S, device float4* Fx,
                         device float4* FSx, constant MVP& P, int base, int i,
                         int j) {
    const int id = base + j * P.tx + i;
    const float a = mvAx(M, Mf, id);
    if (a <= TINY) { Fx[id] = float4(0.0f); FSx[id] = float4(0.0f); return; }
    mvFaceG(q, M, Mf, Gdx, Gdy, S, Fx, FSx, P, id, 1, a * P.dy,
            (int(Mf[id]) & MV_CONSTX) != 0,
            (int(Mf[id]) & MV_WALLX) ? (i < NG ? -1 : 1) : 0);
}
inline void mvFluxYGBody(device const float4* q, device const MVMom* M,
                         device const uint* Mf,
                         device const float4* Gdx, device const float4* Gdy,
                         device const float4* S, device float4* Fy,
                         device float4* FSy, constant MVP& P, int base, int i,
                         int j) {
    const int id = base + j * P.tx + i;
    const float a = mvAy(M, Mf, id);
    if (a <= TINY) { Fy[id] = float4(0.0f); FSy[id] = float4(0.0f); return; }
    mvFaceG(q, M, Mf, Gdx, Gdy, S, Fy, FSy, P, id, P.tx, a * P.dx,
            (int(Mf[id]) & MV_CONSTY) != 0,
            (int(Mf[id]) & MV_WALLY) ? (j < NG ? -1 : 1) : 0);
}
// Extensive rates of the state (dU) and of the scalars (dS): face balance,
// moving wall, and Gamma times the volume the wall frees (the sums are
// taken in the order of moving::rateG).
inline void mvDuGBody(device const float4* q, device const MVMom* M,
                      device const uint* Mf,
                      device const float4* Gdx, device const float4* Gdy,
                      device const float4* S, device const float4* Fx,
                      device const float4* Fy, device const float4* FSx,
                      device const float4* FSy, device float4* dU,
                      device float4* dS, constant MVP& P, int base, int i,
                      int j) {
    const int id = base + j * P.tx + i;
    const MVMom m = mvLoad(M, Mf, id);
    if (!(m.flags & MV_ALIVE)) {
        dU[id] = float4(0.0f); dS[id] = float4(0.0f); return;
    }
    const float G = S[id].y;
    float4 d = ((Fx[id - 1] - Fx[id]) + Fy[id - P.tx]) - Fy[id];
    const float4 a = FSx[id - 1], b = FSx[id];
    const float4 c = FSy[id - P.tx], e = FSy[id];
    const float dp = ((a.x - b.x) + c.x) - e.x;
    float dg = ((a.y * (a.z - G) - b.y * (b.z - G)) + c.y * (c.z - G)) -
               e.y * (e.z - G);
    if (m.ebA > 0.0f) {
        const bool cut = (m.flags & (P.stage == 0 ? MV_CUT0 : MV_CUT1)) != 0;
        float4 w = toPrimG(q[id], G);
        if (cut)
            w = recon(w, Gdx[id], Gdy[id], P.stage == 0 ? m.cx0 : m.cx1,
                      P.stage == 0 ? m.cy0 : m.cy1);
        float4 fw = ebMovingWallFluxG(w, m.nox, m.noy, m.wx, m.wy,
                                      1.0f + 1.0f / G);
        if (P.mu > 0.0f) { // no-slip traction, its work, thermal option
            const float cx = P.stage == 0 ? m.cx0 : m.cx1;
            const float cy = P.stage == 0 ? m.cy0 : m.cy1;
            const float dn = cut ? wallProbeDistance(cx, cy, -m.nox, -m.noy,
                                                     P.dx)
                                 : 0.5f * P.dx;
            float4 wp = w;
            if (cut)
                wp = recon(toPrimG(q[id], G), Gdx[id], Gdy[id],
                           cx - dn * m.nox, cy - dn * m.noy);
            const float ru = wp.y - m.wx, rv = wp.z - m.wy;
            const float rn = ru * m.nox + rv * m.noy;
            const float Yw = P.trOn != 0 ? mvTrY(q, S, id) : 0.0f;
            const float mw = P.trOn != 0 ? mvTrMu(P, Yw) : P.mu;
            const float tx = mw * (ru - rn * m.nox) / dn;
            const float ty = mw * (rv - rn * m.noy) / dn;
            fw += float4(0.0f, tx, ty, tx * m.wx + ty * m.wy);
            if ((m.flags & MV_HEATT) && P.trOn != 0)
                fw.w += mvTrK(P, Yw, G) *
                        (wp.w / (wp.x * mvTrR(P, Yw)) - m.pad1) / dn;
            else if (m.flags & MV_HEATT)
                fw.w += P.kT * ((GAMMA - 1.0f) / GAMMA) * (1.0f + G) *
                        (wp.w / wp.x - m.pad1) / dn;
            else if (m.flags & MV_HEATQ) fw.w -= m.pad1;
        }
        d -= m.ebA * fw;
        dg += G * m.ebA * (m.wx * m.nox + m.wy * m.noy);
    }
    dU[id] = d;
    dS[id] = float4(dp, dg, 0.0f, 0.0f);
}
// mvDcBody for the state and for the scalars in ONE pass (one reading of the
// moments instead of two).
inline void mvDcGBody(device const float4* q, device const float4* S,
                      device const MVMom* M,
                      device const uint* Mf, device const float4* dUa,
                      device const float4* dUb, device const float4* dSa,
                      device const float4* dSb, device float4* Dc,
                      device float4* DcS, constant MVP& P, int base, int i,
                      int j) {
    const int id = base + j * P.tx + i;
    const MVMom m = mvLoad(M, Mf, id);
    if (!(m.flags & MV_ALIVE) || m.k1 <= TINY) {
        Dc[id] = float4(0.0f);
        DcS[id] = float4(0.0f);
        return;
    }
    const float4 d = P.avg ? 0.5f * (dUa[id] + dUb[id]) : dUa[id];
    const float4 ds = P.avg ? 0.5f * (dSa[id] + dSb[id]) : dSa[id];
    const float V = P.dx * P.dy;
    const float k0e = m.k0 > TINY ? m.k0 : 0.0f;
    Dc[id] = (1.0f / (m.k1 * V)) * d + ((k0e - m.k1) / (m.k1 * P.dt)) * q[id];
    DcS[id] =
        (1.0f / (m.k1 * V)) * ds + ((k0e - m.k1) / (m.k1 * P.dt)) * S[id];
}
// mvHybridBody for the state and for the scalars, then mvApplyGBody, in ONE
// pass: the same operations in the same order, without the two buffers of
// D in between and with one reading of the moments instead of three.
inline void mvNeighAvg2(device const MVMom* M,
                        device const uint* Mf, device const float4* Dc,
                        device const float4* DcS, int id, int tx,
                        thread float& S, thread float4& Dnc,
                        thread float4& DncS) {
    S = 0.0f;
    float4 w = float4(0.0f), ws = float4(0.0f);
    for (int dj = -1; dj <= 1; ++dj)
        for (int di = -1; di <= 1; ++di) {
            const int nb = id + dj * tx + di;
            const float k = mvK1(M, Mf, nb);
            if ((int(Mf[nb]) & MV_OWN) && k > TINY) {
                S += k;
                w += k * Dc[nb];
                ws += k * DcS[nb];
            }
        }
    Dnc = w / S;
    DncS = ws / S;
}
inline void mvHApplyGBody(device float4* q, device float4* S,
                          device const MVMom* M,
                          device const uint* Mf, device const float4* Dc,
                          device const float4* extra,
                          device const float4* DcS,
                          device const float4* extraS, constant MVP& P,
                          int base, int i, int j) {
    const int id = base + j * P.tx + i;
    const float kc = mvK1(M, Mf, id);
    if (kc <= TINY) return; // covered at t^{n+1}: left as is
    float Sc; float4 Dncc, DncSc;
    mvNeighAvg2(M, Mf, Dc, DcS, id, P.tx, Sc, Dncc, DncSc);
    float4 Dv = kc * Dc[id] + (1.0f - kc) * Dncc;
    float4 DvS = kc * DcS[id] + (1.0f - kc) * DncSc;
    for (int dj = -1; dj <= 1; ++dj)
        for (int di = -1; di <= 1; ++di) {
            const int nb = id + dj * P.tx + di;
            const float kn = mvK1(M, Mf, nb);
            if (!(int(Mf[nb]) & MV_OWN) || kn <= TINY || kn >= 1.0f - TINY)
                continue;
            float Sn; float4 Dncn, DncSn;
            mvNeighAvg2(M, Mf, Dc, DcS, nb, P.tx, Sn, Dncn, DncSn);
            Dv += (kn * (1.0f - kn) / Sn) * (Dc[nb] - Dncn);
            DvS += (kn * (1.0f - kn) / Sn) * (DcS[nb] - DncSn);
        }
    const float4 s0 = S[id];
    const float G = clamp(s0.y + P.dt * DvS.y + extraS[id].y, P.gLo, P.gHi);
    S[id] = float4(s0.x + P.dt * DvS.x + extraS[id].x, G, 0.0f, 0.0f);
    q[id] = floorStateG(q[id] + P.dt * Dv + extra[id], G);
}

// ---- two-gas kernels: plain (one grid) and pool (gid.z = slot) -----------
kernel void mv_dc_g(device const float4* q [[buffer(0)]],
                    device const float4* S [[buffer(1)]],
                    device const MVMom* M [[buffer(2)]],
                    device const uint* Mf [[buffer(14)]],
                    device const float4* dUa [[buffer(3)]],
                    device const float4* dUb [[buffer(4)]],
                    device const float4* dSa [[buffer(5)]],
                    device const float4* dSb [[buffer(6)]],
                    device float4* Dc [[buffer(7)]],
                    device float4* DcS [[buffer(8)]],
                    constant MVP& P [[buffer(9)]],
                    uint2 g [[thread_position_in_grid]]) {
    mvDcGBody(q, S, M, Mf, dUa, dUb, dSa, dSb, Dc, DcS, P, 0, int(g.x) + NG,
              int(g.y) + NG);
}
kernel void mv_dc_g_pool(device const float4* q [[buffer(0)]],
                         device const float4* S [[buffer(1)]],
                         device const MVMom* M [[buffer(2)]],
                         device const uint* Mf [[buffer(14)]],
                         device const float4* dUa [[buffer(3)]],
                         device const float4* dUb [[buffer(4)]],
                         device const float4* dSa [[buffer(5)]],
                         device const float4* dSb [[buffer(6)]],
                         device float4* Dc [[buffer(7)]],
                         device float4* DcS [[buffer(8)]],
                         constant MVP& P [[buffer(9)]],
                         device const uint* slots [[buffer(10)]],
                         uint3 g [[thread_position_in_grid]]) {
    mvDcGBody(q, S, M, Mf, dUa, dUb, dSa, dSb, Dc, DcS, P,
              int(slots[g.z]) * P.stride, int(g.x) + NG, int(g.y) + NG);
}
kernel void mv_happly_g(device float4* q [[buffer(0)]],
                        device float4* S [[buffer(1)]],
                        device const MVMom* M [[buffer(2)]],
                        device const uint* Mf [[buffer(14)]],
                        device const float4* Dc [[buffer(3)]],
                        device const float4* extra [[buffer(4)]],
                        device const float4* DcS [[buffer(5)]],
                        device const float4* extraS [[buffer(6)]],
                        constant MVP& P [[buffer(7)]],
                        uint2 g [[thread_position_in_grid]]) {
    mvHApplyGBody(q, S, M, Mf, Dc, extra, DcS, extraS, P, 0, int(g.x) + NG,
                  int(g.y) + NG);
}
kernel void mv_happly_g_pool(device float4* q [[buffer(0)]],
                             device float4* S [[buffer(1)]],
                             device const MVMom* M [[buffer(2)]],
                             device const uint* Mf [[buffer(14)]],
                             device const float4* Dc [[buffer(3)]],
                             device const float4* extra [[buffer(4)]],
                             device const float4* DcS [[buffer(5)]],
                             device const float4* extraS [[buffer(6)]],
                             constant MVP& P [[buffer(7)]],
                             device const uint* slots [[buffer(8)]],
                             uint3 g [[thread_position_in_grid]]) {
    mvHApplyGBody(q, S, M, Mf, Dc, extra, DcS, extraS, P,
                  int(slots[g.z]) * P.stride, int(g.x) + NG, int(g.y) + NG);
}
kernel void mv_grad_g(device const float4* q [[buffer(0)]],
                      device const float* M [[buffer(1)]],
                      device const uint* Mf [[buffer(14)]],
                      device const float4* S [[buffer(2)]],
                      device float4* Gdx [[buffer(3)]],
                      device float4* Gdy [[buffer(4)]],
                      constant MVP& P [[buffer(5)]],
                      uint2 g [[thread_position_in_grid]]) {
    mvGradGBody(q, M, Mf, P.stage, S, Gdx, Gdy, P.tx, P.dx, P.dy, 0,
                int(g.x) + NG, int(g.y) + NG);
    const int id = (int(g.y) + NG) * P.tx + int(g.x) + NG;
    // injecting cell: no slope
    if (!(Mf[id] & uint(MV_UNIT)) && M[id * 16 + 14] != 0.0f) {
        Gdx[id] = float4(0.0f); Gdy[id] = float4(0.0f);
    }
}
kernel void mv_flux_x_g(device const float4* q [[buffer(0)]],
                        device const MVMom* M [[buffer(1)]],
                        device const uint* Mf [[buffer(14)]],
                        device const float4* Gdx [[buffer(2)]],
                        device const float4* Gdy [[buffer(3)]],
                        device const float4* S [[buffer(4)]],
                        device float4* Fx [[buffer(5)]],
                        device float4* FSx [[buffer(6)]],
                        constant MVP& P [[buffer(7)]],
                        uint2 g [[thread_position_in_grid]]) {
    mvFluxXGBody(q, M, Mf, Gdx, Gdy, S, Fx, FSx, P, 0, int(g.x) + NG - 1,
                 int(g.y) + NG);
}
kernel void mv_flux_y_g(device const float4* q [[buffer(0)]],
                        device const MVMom* M [[buffer(1)]],
                        device const uint* Mf [[buffer(14)]],
                        device const float4* Gdx [[buffer(2)]],
                        device const float4* Gdy [[buffer(3)]],
                        device const float4* S [[buffer(4)]],
                        device float4* Fy [[buffer(5)]],
                        device float4* FSy [[buffer(6)]],
                        constant MVP& P [[buffer(7)]],
                        uint2 g [[thread_position_in_grid]]) {
    mvFluxYGBody(q, M, Mf, Gdx, Gdy, S, Fy, FSy, P, 0, int(g.x) + NG,
                 int(g.y) + NG - 1);
}
kernel void mv_du_g(device const float4* q [[buffer(0)]],
                    device const MVMom* M [[buffer(1)]],
                    device const uint* Mf [[buffer(14)]],
                    device const float4* Gdx [[buffer(2)]],
                    device const float4* Gdy [[buffer(3)]],
                    device const float4* S [[buffer(4)]],
                    device const float4* Fx [[buffer(5)]],
                    device const float4* Fy [[buffer(6)]],
                    device const float4* FSx [[buffer(7)]],
                    device const float4* FSy [[buffer(8)]],
                    device float4* dU [[buffer(9)]],
                    device float4* dS [[buffer(10)]],
                    constant MVP& P [[buffer(11)]],
                    uint2 g [[thread_position_in_grid]]) {
    mvDuGBody(q, M, Mf, Gdx, Gdy, S, Fx, Fy, FSx, FSy, dU, dS, P, 0,
              int(g.x) + NG, int(g.y) + NG);
}

kernel void mv_grad_g_pool(device const float4* q [[buffer(0)]],
                           device const float* M [[buffer(1)]],
                           device const uint* Mf [[buffer(14)]],
                           device const float4* S [[buffer(2)]],
                           device float4* Gdx [[buffer(3)]],
                           device float4* Gdy [[buffer(4)]],
                           constant MVP& P [[buffer(5)]],
                           device const uint* slots [[buffer(6)]],
                           uint3 g [[thread_position_in_grid]]) {
    const int base = int(slots[g.z]) * P.stride;
    mvGradGBody(q, M, Mf, P.stage, S, Gdx, Gdy, P.tx, P.dx, P.dy, base,
                int(g.x) + NG, int(g.y) + NG);
    const int id = base + (int(g.y) + NG) * P.tx + int(g.x) + NG;
    // injecting cell: no slope
    if (!(Mf[id] & uint(MV_UNIT)) && M[id * 16 + 14] != 0.0f) {
        Gdx[id] = float4(0.0f); Gdy[id] = float4(0.0f);
    }
}
kernel void mv_flux_x_g_pool(device const float4* q [[buffer(0)]],
                             device const MVMom* M [[buffer(1)]],
                             device const uint* Mf [[buffer(14)]],
                             device const float4* Gdx [[buffer(2)]],
                             device const float4* Gdy [[buffer(3)]],
                             device const float4* S [[buffer(4)]],
                             device float4* Fx [[buffer(5)]],
                             device float4* FSx [[buffer(6)]],
                             constant MVP& P [[buffer(7)]],
                             device const uint* slots [[buffer(8)]],
                             uint3 g [[thread_position_in_grid]]) {
    mvFluxXGBody(q, M, Mf, Gdx, Gdy, S, Fx, FSx, P, int(slots[g.z]) * P.stride,
                 int(g.x) + NG - 1, int(g.y) + NG);
}
kernel void mv_flux_y_g_pool(device const float4* q [[buffer(0)]],
                             device const MVMom* M [[buffer(1)]],
                             device const uint* Mf [[buffer(14)]],
                             device const float4* Gdx [[buffer(2)]],
                             device const float4* Gdy [[buffer(3)]],
                             device const float4* S [[buffer(4)]],
                             device float4* Fy [[buffer(5)]],
                             device float4* FSy [[buffer(6)]],
                             constant MVP& P [[buffer(7)]],
                             device const uint* slots [[buffer(8)]],
                             uint3 g [[thread_position_in_grid]]) {
    mvFluxYGBody(q, M, Mf, Gdx, Gdy, S, Fy, FSy, P, int(slots[g.z]) * P.stride,
                 int(g.x) + NG, int(g.y) + NG - 1);
}
kernel void mv_du_g_pool(device const float4* q [[buffer(0)]],
                         device const MVMom* M [[buffer(1)]],
                         device const uint* Mf [[buffer(14)]],
                         device const float4* Gdx [[buffer(2)]],
                         device const float4* Gdy [[buffer(3)]],
                         device const float4* S [[buffer(4)]],
                         device const float4* Fx [[buffer(5)]],
                         device const float4* Fy [[buffer(6)]],
                         device const float4* FSx [[buffer(7)]],
                         device const float4* FSy [[buffer(8)]],
                         device float4* dU [[buffer(9)]],
                         device float4* dS [[buffer(10)]],
                         constant MVP& P [[buffer(11)]],
                         device const uint* slots [[buffer(12)]],
                         uint3 g [[thread_position_in_grid]]) {
    mvDuGBody(q, M, Mf, Gdx, Gdy, S, Fx, Fy, FSx, FSy, dU, dS, P,
              int(slots[g.z]) * P.stride, int(g.x) + NG, int(g.y) + NG);
}

// ---- injection through pieces of a moving body --------------------------
// Mirror of moving::injectWith / injectGWith (CPU): correction of the rate
// dU of the few injecting cells, right after mv_du. The CPU packs one MVInj
// per injecting cell and per step (packInject): absolute index of the cell,
// injecting vector (length L, unit normal), what is left of the wall (length
// rl, unit normal; rl = 0: nothing) and the rotation of the injected
// velocity. The wall term mv_du put on the whole EB is taken back, the
// remaining wall is put again with the same state, and the piece gets the
// HLLC flux between the cell and the injected state, in the frame of the
// wall. A cell appears once in the list (the CPU falls back otherwise).
struct MVInj {
    uint cell;
    float L, nix, niy;
    float rl, nrx, nry;
    float cr, sr;
    float p0, p1, p2;
};
struct MVInjP {
    float ir, iu, iv, ip;   // injected state (primitive, frame of the wall)
    float Yinj, Ginj;       // two gases: its mass fraction and its Gamma
    float Ylo, Yhi;         // guard on the mass fraction of the cell
    int stage, o2, p0, p1;
};
inline float4 mvInjLab(float4 f, float wx, float wy) {
    return float4(f.x, f.y + wx * f.x, f.z + wy * f.x,
                  f.w + wx * f.y + wy * f.z +
                      0.5f * (wx * wx + wy * wy) * f.x);
}
inline float4 mvInjState(MVInj c, constant MVInjP& IP) {
    if (c.sr == 0.0f && c.cr == 1.0f)
        return float4(IP.ir, IP.iu, IP.iv, IP.ip);
    return float4(IP.ir, c.cr * IP.iu - c.sr * IP.iv,
                  c.sr * IP.iu + c.cr * IP.iv, IP.ip);
}
kernel void mv_inject(device const float4* q [[buffer(0)]],
                      device const MVMom* M [[buffer(1)]],
                      device const uint* Mf [[buffer(14)]],
                      device const float4* Gdx [[buffer(2)]],
                      device const float4* Gdy [[buffer(3)]],
                      device float4* dU [[buffer(4)]],
                      device const MVInj* cells [[buffer(5)]],
                      constant MVInjP& IP [[buffer(6)]],
                      uint g [[thread_position_in_grid]]) {
    const MVInj c = cells[g];
    const int id = int(c.cell);
    const MVMom m = mvLoad(M, Mf, id);
    const float4 wc = toPrim(q[id]);
    float4 d = float4(0.0f);
    if (m.ebA > 0.0f) {
        const bool cut = (m.flags & (IP.stage == 0 ? MV_CUT0 : MV_CUT1)) != 0;
        float4 w = wc;
        if (cut && IP.o2 != 0)
            w = recon(wc, Gdx[id], Gdy[id], IP.stage == 0 ? m.cx0 : m.cx1,
                      IP.stage == 0 ? m.cy0 : m.cy1);
        d = m.ebA * ebMovingWallFlux(w, m.nox, m.noy, m.wx, m.wy);
        if (c.rl > 0.0f)
            d = d - c.rl * ebMovingWallFlux(w, c.nrx, c.nry, m.wx, m.wy);
    }
    const float4 rel = float4(wc.x, wc.y - m.wx, wc.z - m.wy, wc.w);
    const float4 ij = mvInjState(c, IP);
    const float nx = c.nix, ny = c.niy;
    const float4 f0 = hllcFluxX(
        float4(rel.x, rel.y * nx + rel.z * ny, rel.z * nx - rel.y * ny, rel.w),
        float4(ij.x, ij.y * nx + ij.z * ny, ij.z * nx - ij.y * ny, ij.w));
    const float4 f = float4(f0.x, f0.y * nx - f0.z * ny,
                            f0.y * ny + f0.z * nx, f0.w);
    dU[id] = dU[id] + d - c.L * mvInjLab(f, m.wx, m.wy);
}
kernel void mv_inject_g(device const float4* q [[buffer(0)]],
                        device const MVMom* M [[buffer(1)]],
                        device const uint* Mf [[buffer(14)]],
                        device const float4* Gdx [[buffer(2)]],
                        device const float4* Gdy [[buffer(3)]],
                        device const float4* S [[buffer(4)]],
                        device float4* dU [[buffer(5)]],
                        device float4* dS [[buffer(6)]],
                        device const MVInj* cells [[buffer(7)]],
                        constant MVInjP& IP [[buffer(8)]],
                        uint g [[thread_position_in_grid]]) {
    const MVInj c = cells[g];
    const int id = int(c.cell);
    const MVMom m = mvLoad(M, Mf, id);
    const float4 qc = q[id];
    const float Gc = S[id].y, gc = 1.0f + 1.0f / Gc;
    const float4 wc = toPrimG(qc, Gc);
    float4 d = float4(0.0f);
    if (m.ebA > 0.0f) {
        const bool cut = (m.flags & (IP.stage == 0 ? MV_CUT0 : MV_CUT1)) != 0;
        float4 w = wc;
        if (cut && IP.o2 != 0)
            w = recon(wc, Gdx[id], Gdy[id], IP.stage == 0 ? m.cx0 : m.cx1,
                      IP.stage == 0 ? m.cy0 : m.cy1);
        d = m.ebA * ebMovingWallFluxG(w, m.nox, m.noy, m.wx, m.wy, gc);
        if (c.rl > 0.0f)
            d = d - c.rl * ebMovingWallFluxG(w, c.nrx, c.nry, m.wx, m.wy, gc);
    }
    const float4 rel = float4(wc.x, wc.y - m.wx, wc.z - m.wy, wc.w);
    const float4 ij = mvInjState(c, IP);
    const float nx = c.nix, ny = c.niy;
    float ss = 0.0f;
    const float4 f0 = hllcFluxXG(
        float4(rel.x, rel.y * nx + rel.z * ny, rel.z * nx - rel.y * ny, rel.w),
        gc,
        float4(ij.x, ij.y * nx + ij.z * ny, ij.z * nx - ij.y * ny, ij.w),
        1.0f + 1.0f / IP.Ginj, ss);
    const float4 f = float4(f0.x, f0.y * nx - f0.z * ny,
                            f0.y * ny + f0.z * nx, f0.w);
    dU[id] = dU[id] + d - c.L * mvInjLab(f, m.wx, m.wy);
    const float Yc = clamp(S[id].x / max(qc.x, RHO_FLOOR), IP.Ylo, IP.Yhi);
    float4 s = dS[id];
    s.x -= c.L * f.x * (f.x > 0.0f ? Yc : IP.Yinj);
    s.y -= c.L * ss * ((ss > 0.0f ? Gc : IP.Ginj) - Gc);
    dS[id] = s;
}
