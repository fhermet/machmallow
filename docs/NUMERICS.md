# Numerical methods

Details of the implemented equations and schemes. See
[`docs/ARCHITECTURE.md`](ARCHITECTURE.md) for the code organization and
[`ROADMAP.md`](../ROADMAP.md) for validation results.

Everything is **2D**, **float32**, on a Cartesian grid (square cells).

---

## 1. Equations

Conservative form of the compressible Navier–Stokes equations:

$$\partial_t \mathbf{U} + \partial_x \mathbf{F} + \partial_y \mathbf{G}
= \partial_x \mathbf{F}_v + \partial_y \mathbf{G}_v + \mathbf{S}$$

with $\mathbf{U} = (\rho,\ \rho u,\ \rho v,\ E)^\top$, the Euler fluxes

$$\mathbf{F} = \begin{pmatrix}\rho u\\ \rho u^2 + p\\ \rho u v\\ (E+p)u\end{pmatrix},\quad
\mathbf{G} = \begin{pmatrix}\rho v\\ \rho u v\\ \rho v^2 + p\\ (E+p)v\end{pmatrix},$$

and the ideal-gas equation of state

$$E = \frac{p}{\gamma-1} + \tfrac12\rho(u^2+v^2),\qquad T = \frac{p}{\rho}\ (R=1).$$

`Euler.hpp` defines `Prim {rho,u,v,p}`, `Cons {rho,mx,my,E}`, the conversions
and `fluxX`/`fluxY`. $\mathbf{F}_v,\mathbf{G}_v$ (viscous) and $\mathbf{S}$
(sources: gravity, reaction) are detailed below.

---

## 2. Finite volumes

We store the **cell averages** $\mathbf{U}_{ij}$. The conservative update over
a step $\Delta t$:

$$\mathbf{U}_{ij}^{n+1} = \mathbf{U}_{ij}^{n}
- \frac{\Delta t}{\Delta x}\big(\hat{\mathbf F}_{i+\frac12,j} - \hat{\mathbf F}_{i-\frac12,j}\big)
- \frac{\Delta t}{\Delta y}\big(\hat{\mathbf G}_{i,j+\frac12} - \hat{\mathbf G}_{i,j-\frac12}\big)$$

The numerical face fluxes $\hat{\mathbf F}$ come from a Riemann solver (HLLC)
applied to the states reconstructed on either side of the face. The 2D
treatment is **directional** (midpoint face flux, independently in x and y).

---

## 3. HLLC Riemann solver (`numerics/Hllc.hpp`)

HLLC models the Riemann fan with **three waves** (left, contact, right) and
restores the contact wave that HLL smears out (essential for contact
discontinuities and shear layers).

```mermaid
flowchart LR
    L["left state W_L"] -. "S_L" .-> star
    star["star zones<br/>(contact S*)"] -. "S_R" .-> R["right state W_R"]
```

Wave-speed estimation (Toro, pressure-based):

$$S_L = u_L - c_L\,q_L,\quad S_R = u_R + c_R\,q_R,$$

$$S_* = \frac{p_R - p_L + \rho_L u_L (S_L - u_L) - \rho_R u_R (S_R - u_R)}
{\rho_L (S_L - u_L) - \rho_R (S_R - u_R)},$$

where $q_K$ is 1 in a rarefaction and
$\sqrt{1+\frac{\gamma+1}{2\gamma}(p^*/p_K-1)}$ in a shock ($p^*$: estimated
star pressure). The selected flux depends on the signs:

$$\hat{\mathbf F} = \begin{cases}
\mathbf F(W_L) & 0 \le S_L\\
\mathbf F_L^* & S_L \le 0 \le S_*\\
\mathbf F_R^* & S_* \le 0 \le S_R\\
\mathbf F(W_R) & S_R \le 0
\end{cases}$$

with $\mathbf F_K^* = \mathbf F(W_K) + S_K(\mathbf U_K^* - \mathbf U_K)$.

---

## 4. MUSCL-Hancock + HLLC (`solver/Muscl2D.hpp`, default)

A **2nd-order** scheme in space and time, in three steps:

1. **Reconstruction**: per-cell TVD limited slope (`Limiter.hpp`),
   $\Delta\mathbf U_{ij}$, yielding left/right face states.
2. **Hancock predictor**: advance these states by a **half-step** with the
   local equation (evaluating the fluxes on the reconstructed faces), giving
   the time-centered states $\mathbf U^{n+1/2}$. **Positivity** safeguard: if a
   face becomes non-physical (ρ ≤ 0 or internal energy ≤ 0), the cell falls
   back to first order.
3. **Corrector**: HLLC flux between neighboring faces, then conservative
   update.

This is the default scheme (`scheme = muscl`), the fastest.

---

## 5. WENO5 + SSP-RK3 (`solver/Weno2D.hpp`)

`scheme = weno5`: **WENO5 (Jiang-Shu)** reconstruction of the face states
(nonlinear weights over 5 points, reaching order 5 in smooth regions,
degrading cleanly near discontinuities) + HLLC flux, integrated by **SSP-RK3**
(3 stages):

$$\mathbf U^{(1)} = \mathbf U^n + \Delta t\,L(\mathbf U^n)$$
$$\mathbf U^{(2)} = \tfrac34 \mathbf U^n + \tfrac14\big(\mathbf U^{(1)} + \Delta t\,L(\mathbf U^{(1)})\big)$$
$$\mathbf U^{n+1} = \tfrac13 \mathbf U^n + \tfrac23\big(\mathbf U^{(2)} + \Delta t\,L(\mathbf U^{(2)})\big)$$

Requires `NG = 3` ghost rows (wide stencil).

Each stage is coded $\mathbf A + a\,(\mathbf U^n - \mathbf A)$ with
$\mathbf A = \mathbf U^{(k)} + \Delta t\,L(\mathbf U^{(k)})$, not
$a\,\mathbf U^n + b\,\mathbf A$: in fp32 the weights $\tfrac13$ and
$\tfrac23$ sum to $1 + 3\cdot10^{-8}$, and the second form added that
fraction of the mass at every step (measured: +1.5e-4 over 5000 steps on a
closed Couette flow, 4e-7 with the first form; held by test 5 of `bc_wall`).

> In 2D, the realized order is capped near 2 by the midpoint face flux (1-point
> quadrature); order 5 only appears on grid-aligned smooth flow. WENO mainly
> keeps a **much smaller error constant** (vortex ~6× less dissipated than
> MUSCL).

**Around bodies** (`solver/CutCellMoving.hpp`, `moving::wenoFace` /
`wenoStates`): on the moving cut-cell path (bodies that move, or two gases)
`scheme = weno5` keeps the two-stage scheme of that path — predictor, then
the average of the two rates on the time-averaged apertures — and only
changes the two states of the faces **away from the bodies**: a face whose
six cells along its normal are whole fluid cells at $t^n$ and at $t^{n+1}$
takes the WENO5 reconstruction of the primitive variables (and of $Y$,
$\Gamma$ with two gases) instead of the limited least-squares gradients.
The faces next to a body, the wall fluxes, the redistribution and the
viscous flux are untouched, so conservation and the free stream are those
of the 2nd-order scheme. The time integration being of order 2, so is the
formal order; the gain is the error constant: on a vortex carried next to a
body moving with the flow, L1(ρ) 2.29e-4 against 3.19e-3 at 64 cells and
5.01e-5 against 6.97e-4 at 128 (`weno_bodies`). On the GPU the flux kernels
of that scheme come from a second library, compiled from the same source
with `MV_WENO`: the kernels of the 2nd-order scheme stay bit for bit what
they were.

At a coarse-fine interface the uncovered coarse cell is refluxed for the
state and the species mass, and for $\Gamma$ too: $\Gamma$ is advected (a
face of contact flux $s$ and face value $\Gamma_f$ gives
$\mp s\,(\Gamma_f - \Gamma)$ to its two cells), so the registers hold
$s\,\Gamma_f$ and $s$, and the coarse face is replaced by the fine ones
with the $\Gamma$ of the start of the coarse step. Without it the energy
is corrected and $\Gamma$ is not, and the pressure of an interface in a
uniform flow is off wherever its profile reaches the edge of the refined
band (7.8e-5 on 3 levels in WENO5, 1.3e-6 with it).

---

## 6. Viscous terms (`addViscousFluxes`)

Compressible Navier–Stokes, Stokes hypothesis (zero bulk viscosity,
$\lambda = -\tfrac23\mu$), Fourier conduction:

$$\tau_{xx} = \mu\big(\tfrac43 u_x - \tfrac23 v_y\big),\quad
\tau_{yy} = \mu\big(\tfrac43 v_y - \tfrac23 u_x\big),\quad
\tau_{xy} = \mu(u_y + v_x),$$

$$\mathbf F_v = \big(0,\ \tau_{xx},\ \tau_{xy},\ u\tau_{xx}+v\tau_{xy} + \kappa\,T_x\big)^\top,$$

with conductivity $\kappa = \dfrac{\mu\,\gamma}{(\gamma-1)\,\mathrm{Pr}}$
(Pr = 0.72). With two gases (same $\mu$, Pr and gas constant, $T = p/\rho$)
the pressure of each cell comes from its own $\Gamma = 1/(\gamma-1)$ and a
face takes $\kappa = \mu\,(1+\Gamma_f)/\mathrm{Pr}$ at the mean $\Gamma_f$
of its two cells; the viscous time-step limit uses the larger $\gamma$. With `[species] mu1, mu2, pr1, pr2, r1, r2` each gas has its own viscosity, Prandtl number and gas constant: $T = p/(\rho R)$ with $R(Y) = (1-Y)\,r_1 + Y\,r_2$, $\mu$ and $\mu/\mathrm{Pr}$ mass-weighted in a cell, $\kappa = R\,(1+\Gamma)\,\mu/\mathrm{Pr}$, means of the two cells on a face, and the time-step limit takes the diffusivity $\max(\tfrac43\mu,\ \kappa/(R\,\Gamma))/\rho$ of each cell (MUSCL, WENO5 and the two-gas cut-cell balance, where the wall shear and the heat of a wall take the properties of the gas of the cell). The two-gas cut-cell balance does the same on its faces, and its no-slip walls take the conductivity of the gas of the cell for their thermal option. Face gradients use **2nd-order central differences** (2-point
normal, 4-point average for transverse) — hence a viscous operator of **order
2** regardless of the inviscid scheme (verified by MMS, see §11). In the
MUSCL-Hancock steps the t^n viscous divergence also enters the predictor
(half dt), like the sources: otherwise a viscous equilibrium carries an O(dt)
splitting error (the MMS error moved +14 % between CFL 0.4 and 0.2).

---

## 6b. Immersed bodies (solid mask)

A `solid` mask (1 = solid) removes cells from the flow on the Cartesian grid
(ghost-cell method, no cut cells). Solid cells are neither reconstructed nor
updated; at each **fluid↔solid** face a **slip wall** is imposed.

With viscosity (`mu > 0`) the wall becomes **adherent (no-slip)**: in
`addViscousFluxes`, a solid neighbor is replaced by a no-slip ghost (both
velocity components mirrored, ρ/p preserved → adiabatic), so the wall shear
zeroes the tangential velocity (the slip convective flux provides the
pressure). Validated by the Blasius boundary layer on an immersed plate (gate
`immersed_noslip`, profile RMS 0.7 %, Cf 3 %), and ported to GPU (same no-slip
ghosts in the Metal kernels; viscous CPU↔GPU lock-step verified,
`immersed_gpu`).

**Walls of the domain with options** (`noslip [speed U] [T TW | flux Q]`).
A side of the domain is a wall through its ghost cells. Ghost $g$ and its
mirror cell $i$, a distance $d$ apart, have the same pressure and
$u_{n,g} = -u_{n,i}$; then

- moving wall: $u_{t,g} = 2U - u_{t,i}$ (the mean is the wall velocity);
- isothermal wall: $T_g = 2T_W - T_i$, $\rho_g = p_i / T_g$;
- imposed heat flux $Q$ let in: $T_g = T_i + Q\,d/\kappa$.

($T_g$ is kept above $0.2\,T_i$.) Gate `bc_wall`: exact Couette and
conduction solutions, order 1.9 on the temperature.

Such a ghost is not the mirror of its cell (other tangential velocity,
other density). Left to the Riemann solver, the wall face then lets mass
through: under shear the half-step predictor heats the ghost cells of an
isothermal wall ($2\mu u'^2$) and the pressures on the two sides of the
face differ; next to a moving lid the kinetic energies differ. The leak is
steady and falls as $h^2$ (measured: +0.8 % of the mass at $t = 40$ on a
Couette flow with 16 cells). So these walls are **tight**: their ghost
cells carry the value 2 in the solid mask (`wallAt` hook of the AMR
classes); the step gives the wall face the wall flux of the interior
state, $(0, p^*, 0, 0)$, as for an immersed body (mask 1), and the viscous
flux reads the ghost values as those of fluid cells. Mass drift of the
same flow: 2e-6, constant in time. Same arithmetic in the Metal kernels
(`bc_wall_gpu`). WENO5 takes the same mask (the wall flux of the
reconstructed interior state); the cut-cell schemes take the tight walls
side by side (bits of the side mask their fluxes already receive, `MV_WALL*`
flags for moving bodies). Without a predictor these two only leaked while
the flow settles (−1.3e-5 on the same flow; 4e-7 and 5e-7 once tight). The
two-gas MUSCL step takes the mask too: the wall pressure is solved with the
$\gamma = 1 + 1/\Gamma$ of the interior face state, and the fluxes of the mass
of gas 2 and of $\Gamma$ are zero there (contact at rest); 2e-6 on the same
flow for 8e-3 as ghost-cell walls. The two-gas WENO5 fluxes do the same
(and carry the viscous flux of the one-gas scheme), and the two-gas cut-cell
balance takes the tight sides like the one-gas one.

The (convective) wall flux is *not* the HLLC of the mirror state: for a flow
that is **normal-supersonic** (un > c), HLLC's PVRS wave-speed estimate keeps
$S_L = u_L - c_L\,q > 0$ and **upwinds the entire incoming flux** — the wall
leaks and a supersonic body becomes nearly transparent (the bow shock forms
then drains). We therefore impose the **exact wall-pressure flux**

$$\mathbf F_{\text{wall}} = (0,\ p^\*,\ 0,\ 0)^\top,$$

where $p^\*$ solves $f_W(p^\*) = u_n$ (Toro's pressure function: shock branch
if $u_n>0$, rarefaction otherwise), by Newton — exact in sub- **and**
supersonic. The wall transports neither mass nor energy (slip: the tangential
convective flux vanishes since the normal velocity is zero). Verified exactly
on the aligned shock reflection at Ms=2 (subsonic post-shock) **and Ms=3**
(supersonic post-shock, M1≈1.36) — see [`VALIDATION.md`](VALIDATION.md). On an
oblique face (curved body) the boundary is **staircased**: AMR (`Amr2`, 2
levels) refines it automatically — fluid cells touching a solid are tagged —
in addition to shocks. The AMR chain is mask-aware end to end: per-patch mask,
**restriction** on fluid daughters only, **refluxing** that spares solid
cells, **prolongation** as a constant staircase touching a solid.
**Multi-level** (`AmrML`, arbitrary depth): the same chain at every level, via
a geometric query `solidAt(position)` (the parent of a fine level is a patch,
not the base) — validated at 3 levels (`immersed_amr`). Everything is a no-op
without `[solid]` (the non-solid AMR gates are unchanged), on GPU too
(`AmrGpuML`, per-slot pool mask; 3-level lock-step verified). The **GPU**
(`AmrGpu` hybrid) reproduces this chain exactly: mask in the Metal kernels
(including `wallPressure` ported to MSL), per-slot pool mask, CPU↔GPU
lock-step verified (`immersed_gpu`, discrepancy ~1e-3). Removing the staircase
via cut-cells remains (see roadmap).

---

## 6c. Open boundaries (`numerics/CharBC.hpp`)

The boundary conditions are ghost-cell fills. For an open side the ghost
state is the one the waves leave at the boundary: the boundary is taken as
the interface of a Riemann problem between the interior cell $i$ and an
exterior medium $e$, in the frame of the outward normal ($u_n > 0$: the gas
leaves). Its two acoustic waves are taken as isentropic (two-rarefaction
solution), which gives, with $z = (\gamma-1)/(2\gamma)$,

$$
\frac{p_b}{p_i} = \left[\frac{c_i + c_e + \tfrac{\gamma-1}{2}\,(u_{n,i} - u_{n,e})}
{c_i + c_e\,(p_i/p_e)^{z}}\right]^{1/z},
\qquad
u_{n,b} = u_{n,i} - \frac{2 c_i}{\gamma-1}\left[\left(\frac{p_b}{p_i}\right)^{z} - 1\right].
$$

Density, tangential velocity and gas come from the side the gas comes from:
the interior on its isentrope if $u_{n,b} \ge 0$, the exterior on its own
otherwise. The form is exact for expansions and for equal states (a uniform
flow goes through to rounding), second order in the jump for compressions.
An outgoing simple wave leaves the incoming invariant at its exterior
value: $p_b = p_i$, $u_{n,b} = u_{n,i}$, nothing is sent back. With that
state in the ghosts the Riemann solver of the scheme finds a single wave of
the incoming family at the boundary face.

- `farfield NAME`: $e$ is the state `NAME`. Supersonic outflow
  ($u_{n,i} \ge c_i$): the interior state; supersonic inflow
  ($u_{n,e} \le -c_e$): `NAME`.
- `outflow P`: $e$ is at rest at the pressure $P$ on the isentrope of the
  interior gas ($c_e = c_i (P/p_i)^z$), and the gas at the boundary is
  always the interior one.
- `backpressure` (pressure replaced in the interior state) and `reservoir`
  (stagnation state, pressure from the interior) live in the same file;
  their formulas are unchanged.

With two gases the interior cell gives its own $\gamma = 1 + 1/\Gamma$, and
the ghosts take the composition of the gas at the boundary
(`CaseDef::fillGhostSidesSpecies`). When the two sides hold different gases
the acoustic relations use the interior $\gamma$ (exact when the gases are
the same).

**Subsonic inlets** (`inlet NAME`, `massflow NAME`). Three quantities are
imposed and one comes from the interior: the outgoing acoustic relation,
taken as isentropic in the interior gas,
$u_{n,b} + 2c_b/(\gamma-1) = u_{n,i} + 2c_i/(\gamma-1)$,
$p_b = p_i (c_b/c_i)^{2\gamma/(\gamma-1)}$. Both impose the tangential
velocity and the temperature $T = p/\rho$ of `NAME`, hence
$\rho_b = p_b/T$. `inlet` imposes $u_{n,b}$; `massflow` imposes
$\rho_b u_{n,b}$, the root of $u_n + \dot m T/p_b(u_n) = 0$ (Newton, 6
steps). They hold a velocity or a flux: an acoustic wave is reflected.

**Relaxation in time** (`outflow P relax T`). With an exterior at rest a
stream that keeps leaving is pushed back: the steady state has
$p_i - P \approx \rho c\,u_n/2$. No boundary state that depends on the
interior state alone can both let the waves out and hold $P$ under a
stream, so the side keeps a memory: the normal velocity $u_{ref}$ of its
exterior medium, one value per base cell along the side, which follows the
interior,

$$ \frac{d u_{ref}}{dt} = \frac{u_{n,i} - u_{ref}}{T}, $$

advanced after each base step (exact exponential over the step), and used
as $u_{n,e}$ in the formula above. A wave shorter than $T$ sees a fixed
exterior and leaves; over long times $u_{ref} \to u_{n,i}$ and the pressure
next to the side relaxes to $P$ at the rate $1/(2T)$: the low-pass
behaviour of the NSCBC outflow, in ghost-cell form. The memory is the only
state of a case outside the grids; it is saved in the checkpoints.

These conditions are local and one-dimensional: see the limits in
[the case format](CASE_FORMAT.md) (tail of a 2D wave, sustained stream
through `outflow`, exterior not at the ambient pressure, vortex crossing
the side).

---

## 7. Two-gas (`physics/TwoGas.hpp`, `solver/Muscl2DSpecies.hpp`)

A two-ideal-gas model with different $\gamma$. We transport the mass fraction
via $\varphi = \rho Y$ (conservative) and the closure $\Gamma = 1/(\gamma-1)$
**quasi-conservatively**, advected by the HLLC **contact velocity $S_*$** —
which avoids pressure oscillations at material interfaces. Pressure is closed
on the local $\Gamma$.

---

## 8. Reaction (`physics/Reaction.hpp`)

Single-step Arrhenius kinetics on the progress variable $\lambda$:

$$\frac{d\lambda}{dt} = A\,(1-\lambda)\,e^{-E_a/T}\quad (T \ge T_{ign}),$$

integrated by **adaptive subcycled RK4**. Energy is **slaved** to the heat
release, $e = e_0 + q(\lambda - \lambda_0)$ (exact, since
$de/dt = q\,d\lambda/dt$) — hence integrating $\lambda$ alone, conservative
and insensitive to clamping. Coupling to the hydrodynamics by **Strang
splitting**:
$R(\tfrac{\Delta t}{2})\cdot \mathcal H(\Delta t)\cdot R(\tfrac{\Delta t}{2})$.

---

## 9. Time step (`maxStableDt`)

Advective (CFL) limit and, when viscous, an explicit diffusion limit:

$$\Delta t = C\!\cdot\!\min\!\Big(\frac{\Delta x}{|u|+c},\ \frac{\Delta y}{|v|+c}\Big),
\qquad
\Delta t_v = \frac{C/2}{\nu_{\mathrm{eff}}\big(\Delta x^{-2}+\Delta y^{-2}\big)},$$

$$\nu_{\mathrm{eff}} = \frac{\mu}{\rho}\,\max\!\Big(\tfrac43,\ \frac{\gamma}{\mathrm{Pr}}\Big),
\qquad c = \sqrt{\gamma p/\rho},$$

and $\Delta t \leftarrow \min(\Delta t, \Delta t_v)$. In subcycled AMR each
level takes its own step (the fine one at $\Delta t/2$ relative to the coarse).

---

## 10. AMR — algorithms (Berger-Colella)

```mermaid
flowchart TD
    Tag["tag: cells where |grad rho| / |grad v| exceeds the threshold"]
    Tag --> Cluster["clustering into patches (blocks of blockC, ratio 2)"]
    Cluster --> Nest["nesting: a level-l+1 patch is covered by l"]
    Nest --> Adv["recursive subcycled advance"]
    Adv --> Ghost["fine ghosts: θ-blended prolongation from the coarse<br/>(physical BCs at the fine level)"]
    Ghost --> Restrict["restriction fine → coarse (conservative average)"]
    Restrict --> Reflux["refluxing: flux correction at the l / l+1 interface"]
```

- **Tagging / regridding** every `regrid_every` steps (criteria: density
  gradient, velocity jump); square patches of `blockC` cells, refinement
  ratio 2; **nesting** guaranteed.
- **Recursive subcycling**: advance level $l$ by $\Delta t_l$, then level
  $l{+}1$ by two $\Delta t_l/2$.
- Patch **ghosts**: **θ-blended** prolongation in time from the coarse level;
  **physical edge BCs are set at the fine level** (`fillPatchPhysical`) —
  otherwise conservation breaks as soon as a wave touches the boundary.
- **Restriction**: conservative fine → coarse average.
- **Refluxing**: at the coarse/fine interface, the coarse flux is replaced by
  the sum of the fine fluxes — restores conservation to machine precision.

---

## 11. Verification

| Tool | What it checks |
|---|---|
| `convergence` | smooth Euler order: entropy wave (~5 WENO), vortex (~2); Sod (~1, discontinuity) |
| `mms` | order of the **Navier–Stokes** operator via manufactured solutions: viscous order 2 (MUSCL 2.02, WENO5 1.95), + gravity source; error CFL-independent (sources and viscous flux inside the Hancock predictor) |
| `casedef_test` | equivalence of the declarative system to the historical presets |
| lock-step `mlgpu_amr`, `dmr_amr`… | GPU **bit-identical** to the CPU |

Conservation gates are calibrated on the measured **fp32 rounding floor**
(~1e-8/step per active patch), not on an ideal value.
