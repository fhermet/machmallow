# machmallow — vision and roadmap

## Vision

machmallow is a **personal compressible-CFD laboratory on Apple Silicon**,
with four inseparable facets:

1. **Understand by building** — every numerical method is implemented from
   scratch, readable end to end (a mini-AMReX);
2. **Prove with references** — nothing lands without a quantitative validation
   gate (exact solutions, theory, conservation);
3. **Exploit and show** — study the physics of compressible instabilities with
   a native Mac experience (zero-copy, real-time);
4. **Usable as an industrial tool** — simple and practical: a case file is
   enough, pre-flight catches errors before the run, the log tracks
   convergence, the output is directly exploitable. Target usage: set up a
   case and get a reliable result without reading the code.

Guiding rule: **one addition = a case file that drives it + a gate that locks
it in + a UX on par with the rest.** Everything goes through the declarative
system and CI.

## Achieved (v1.0 — foundations, complete)

2D float32 Euler/Navier–Stokes solver, MUSCL-Hancock + HLLC with positivity,
multi-level block-structured hybrid CPU/GPU AMR (Berger-Colella subcycling,
refluxing, nesting, periodic), gravity, 100% declarative cases (regions,
moving RH fronts, analytic BCs), complete tooling (pre-flight, preview, CSV
log with residuals, 2-level checkpoint, macOS CI) and validation: Sod/Toro
T2-T5 vs exact Riemann, acoustics (TVD order 4/3), isentropic vortex (2.35),
Sedov (0.490), viscous erf layer, free fall, conservation at the fp32 floor,
CPU/GPU lock-steps everywhere. Details: git log.

Off-milestone addition — **no-slip walls**: declarative `noslip` BC (mirror
with both momentum components reversed, adiabatic wall), validated by the
**Blasius boundary layer** on a flat plate (driver `blasius` +
`cases/blasius.ini`): profile RMS 1.4%, δ99 −2%, Cf +7% vs theory at
Re_x ≈ 2700. Lesson: a clean compressible Blasius requires a pinned free
stream on top (ZPG) and a tall domain (~14 δ99) — a transmissive top lets the
layer's displacement accelerate the flow (Ue +16%) and thin the BL; you also
need a high enough Re_x (δ ≪ x) for the asymptotic regime. A true
characteristic non-reflecting BC remains in the backlog.

## Milestones

### "Industrial tool" thread *(transverse, a little at each milestone)*
- [x] ~~User guide (set up a case in 10 minutes, read the log, exploit the
  output)~~ — done: `docs/GUIDE.md` (step-by-step tutorial, shock/bubble
  example validated by `--check`). Code architecture doc split out into
  `docs/ARCHITECTURE.md` (Mermaid diagrams).
- [~] Bundled post-processing: started — `tools/plot_convergence.py` (order
  curves), `tools/plot_benchmark.py` (GPU gain vs size), and
  `tools/schlieren_video.py`: plotting fields in **numerical schlieren**
  (|∇ρ|) from the `.vthb` files, composited from the finest AMR level without
  ParaView (bilinear cell→point numpy compositing, ~1 s/frame,
  anti-staircase), black/white background palettes, auto tracking camera
  (DMR), annotated pedagogical overlay (LaTeX style) and MP4 export via
  ffmpeg. Frame-per-step output on the solver side via `[output] every = K`.
  **κ-aware body rendering** (`--solid-case CASE.ini`): reads the `[solid]`
  regions and draws immersed bodies at their EXACT (anti-aliased, sub-pixel)
  boundary — the render analogue of the cut-cell fluid fraction κ, instead of
  the cell-quantized mask (circle + half-plane). Remaining: log plotting.
  Without depending on ParaView for daily use. **Hero Short pipeline**
  (`tools/hero.py`): 9:16/16:9, seamless loop (period auto-detect + crossfade
  for aperiodic wakes), `--fit cover|contain` (crop-to-fill vs fit-the-whole-
  wake for very long domains), branded title (letter-spaced wordmark + soft
  glow, width auto-fit), brand watermark, adjustable fps, and an **AMR reveal
  end-card** (`--reveal-frame`: an `--amr-boxes` still held with a caption —
  the mesh blocks tracking shock & wake, as in the DMR short). Drives the
  Mach-2 cylinder hero (`cases/cylinder_hero.ini`): deep AMR (5 levels, finest
  1/400) over a stretched domain so the wake vortex street develops; body
  drawn smooth via the kappa-aware `--solid-case` mask.
  **V&V figure dossier** (`vv/`): `vv/generate.py` runs the V&V drivers and
  turns their output into committed comparison figures (computed vs
  exact/theory) + one illustrated fiche per case (`vv/cases/`) — now covering
  **every CI case** (17 fiches): order of accuracy, MMS, 0D reactor, WENO5
  suite, multi-species, analytic (Toro/Sedov/RT), conservation, Sod (1D/2D/AMR),
  CJ detonation, Blasius, oblique-shock wedge, immersed boundaries, double Mach
  reflection, Haas–Sturtevant shock–bubble (vs experiment), and the AMR/GPU
  infrastructure.
- [~] Systematically actionable error messages (file:line, suggested fix) —
  started: GPU slot-pool exhaustion (AmrGpuML) now reported by a clear error
  (patch count, KB/patch, pool MB, and the levers: `amr.levels`,
  `tag_threshold`, `amr.max_patches`) instead of an abort by an `assert`
  disabled under `-DNDEBUG`. Configurable pool cap (`amr.max_patches`), by
  default sized to the device memory (~1/8 of the working set). Remaining:
  generalize this style to all gates. Point probes; multi-level checkpoint
  (resume any run: done, cf. "Multi-level checkpoint" below).
- [x] ~~**Verification by manufactured solutions (MMS)**~~ — done. The
  convergence study (`convergence`) covered the smooth EULER order (entropy
  wave, isentropic vortex); no gate verified the order of the VISCOUS
  operator. MMS fills that in: a smooth periodic steady manufactured solution
  (sinusoidal ρ, u, v, p), source term S = div(F_Euler) − div(F_viscous)
  computed **in double** by 4th-order finite differences (h=1e-3) on the
  analytic fields ("exact" to ~1e-12 relative to the scheme under test),
  injected into the single-grid step `step2D(mu)`. We let it relax to steady
  state and measure the order of the L1 error (density) vs h over N=16→128.
  - [x] driver `mms.cpp` + manufactured source (4th-order FD, double)
  - [x] measurement via steady-solution error (fp32-robust — the truncation
    measurement `(U−U0)/dt` was fp32-noisy)
  - [x] **viscous operator (mu=0.01), BOTH schemes: MUSCL 2.10, WENO5 1.97**
    (gate >1.8, PASS) — verifies full Navier–Stokes at order 2; the central
    viscous flux (shared by both schemes) caps the order at 2, as expected.
  - [x] **gravity source** (split, MUSCL): order 2.10 (PASS). Since density
    has no gravity source, its order 2 confirms that the gravity coupling
    (momentum/energy → velocity/pressure → density via the fluxes) is
    consistent (a sign bug or a work-term bug would break the steady state and
    the order).
  - [x] steady inviscid (mu=0) *informative*: ~1 for both schemes (MUSCL 1.08,
    WENO5 1.01). Without physical viscosity, the steady-state error is set by
    the **numerical viscosity** of the face fluxes (1st order here) — this is
    NOT the transient design order (MUSCL ~2, WENO5 ~4-5), which is verified by
    `convergence` (advection of an exact solution). Not gated.
  - [x] **reaction source**: no MMS — already verified more rigorously by
    `reactor` (function `react()` vs exact analytic solutions: isothermal err
    8e-8, adiabatic equilibrium) and the reaction↔hydro Strang coupling by
    `detonation` (CJ to 0.8%).
  - [x] driver `mms` added to the CI CPU suite (Euler+viscous ×2 schemes +
    gravity)
  - [x] **Revisited (source/predictor coupling).** A CFL sweep showed the
    "steady inviscid ~1" was not numerical viscosity: the source was added
    *after* `step2D`, outside the Hancock predictor, which shifts the face
    states of an equilibrium by −dt/2·S → O(dt) error (error ∝ CFL, order 1).
    The same split hit gravity (CPU and GPU): a fluid at rest drifted
    (+1e-4 energy over `rt.ini`'s run at CFL 0.4). Fix: sources enter the
    predictor as a half-dt term (`step2D(..., src)`, `predictorBody`), and
    `stepWeno2D(..., src)` adds the source in every RK stage. Hydrostatic drift
    → 5e-7 (fp32 floor), inviscid MMS order 1.0 → 1.95. The driver now measures
    at T=0.5 (no steady state needed: the manufactured field is exact at all
    t; the forced inviscid steady state is not even attracting), reads the
    order on the finest pair, stops WENO5 at N=64 (fp32 stagnation above), and
    gates the CFL sensitivity (inviscid < 5 %). The old viscous 2.10 was
    flattered by the split error (~60 % of the error at N=128): now 1.95.
  - [x] **Viscous flux in the predictor** (CPU `step2D` / `step2DY`, GPU
    `predictorBody` / `predictorYBody`): the t^n viscous face fluxes are
    computed once over the interior + ghost-ring faces, their divergence
    enters the predictor (half dt) and the same fluxes go to the corrector.
    WENO5 and cut cells (method of lines) were already consistent. Viscous MMS
    CFL sensitivity +14 % → −0.7 %, now gated (< 5 %); viscous order 2.02.
    Other viscous gates barely move (Blasius Cf +7.0 % → +6.8 %, immersed
    viscous lock-step 4.2e-4 → 2.5e-4).

### v1.1 — See and measure *(demo + lab)*
The project gains its eyes and its scientific instrumentation.
- [x] ~~Real-time Metal rendering~~ — done: `[render] live = true` —
  programmatic Cocoa window (no Xcode) + fragment shader sampling the
  SIMULATION buffers per pixel (descending the hierarchy from finest to base
  via the block→slot tables, zero copy), viridis colormap, patch outlines,
  pause (space) and clean quit (q/close). ~15% overhead on KH, results
  bit-identical to the headless run. Clean degradation in headless (CI).
  Extension: schlieren mode, chosen field.
- [x] ~~RT growth rate vs linear theory~~ — done: Fourier amplitude of the
  seeded mode at the interface (immune to the harmonics that pollute the
  global energy), LSQ fit over the linear window → **σ = 1.440 vs √(Agk) =
  1.447 (0.5%)**, gate ±15% in `analytic_suite`. Documented finding: KH as a
  vortex sheet is NOT gateable (ill-posed, σ ∝ k — the finest resolved scale
  wins; the y-uniform seed projects poorly onto the localized eigenmode) — a
  clean KH gate would require a tanh profile + Michalke's eigenvalues
  (backlog).
- **v1.1 exit: REACHED** — live demo (KH/RT/bubble) + RT growth gate in CI.

### v1.2 — Mixture physics *(lab)*
From "different densities" to "different gases".
- [x] ~~Two-gas core (uniform CPU grid)~~ — done: φ = ρY conservative (HLLC
  mass flux × upwind Y — Y exactly constant where uniform), Γ = 1/(γ−1)
  advected quasi-conservatively by the contact velocity S* (the EOS reads this
  Γ: consistent E/Γ mixing weights), two-γ HLLC, exact Riemann generalized to
  per-side γ. `species_suite`: interface advection |p−1| 1.0% (startup) /
  0.6% (sustained), two-γ Sod to 1.2e-3 of exact, species mass at the fp32
  floor. PRIMITIVE reconstruction (ρ,u,v,p)+Γ with Γ faces advanced by the
  half-step (the E/Γ desync was half the residual); the remainder comes from
  the E mixing of the HLLC star states — definitive fix = Abgrall-Karni
  double-flux (optional, later).
- [x] ~~Multi-species AMR plumbing (CPU)~~ — done: φ/Γ in AmrML (sibling
  ghosts + θ-blended prolongation, restriction, φ refluxing with
  back-out/fine-apply, species dt); single-gas bit-unchanged. Gate: two-γ Sod
  on 3-level subcycled AMR, L1 3.1e-3 vs exact, species mass 4.4e-5 (relative
  fp32 floor — φ carries ~9× less mass than ρ). Bug caught: physical scalar
  ghosts overwrote all 4 sides (including interior ones) → per-side masked
  version.
- [x] ~~Multi-species GPU~~ — done: two-γ Metal kernels mirroring `step2DY`
  (primitive + half-dt advected face Γ reconstruction, per-side-γ HLLC,
  upwinded φ flux, quasi-conservative Γ transport), scalars (φ, Γ) as a float2
  per cell in the slot pool, full AmrGpuML plumbing (θ-blended ghosts,
  restriction, φ reflux). Gate: two-γ Sod 3 levels GPU in full CPU lock-step —
  L1 2.62e-3 vs exact (= CPU to 1e-7), species mass 2.0e-6, CPU/GPU
  discrepancy 1.6e-4 (fp32), identical patches.
- [x] ~~Two-gas CaseDef + showcase cases~~ — done: `[species]` section
  (gamma1/gamma2), `gas = 2` per state, RH states computed with the upstream
  gas's γ, inflow/analytic closed on the right Γ, new `sinex` region (cosine
  interface). `bubble.ini` becomes the real He bubble (γ 1.667 in air, Haas &
  Sturtevant) and `rm.ini` adds air/SF6 Richtmyer-Meshkov (γ 1.09, single
  periodic mode). The two-gas cases go through AmrML/AmrGpuML at any depth (the
  2-level classes lack the species fields).
- [x] ~~Two-gas diagnostics & output~~ — done: `species_mass` column in the
  CSV log (conserved at the fp32 floor on a closed boundary), `Y` field in the
  .vti/.vthb and pressure closed on the local Γ (the old output closed on
  γ=1.4 everywhere: p wrong by ~20% in helium).
- [x] ~~Quantitative Haas & Sturtevant gate~~ — done: `hs_suite` replays the
  experiment (Mach 1.22 shock in air, He+28% air cylinder, γ 1.645, ρ/ρ_air
  0.182) and measures the interface velocities on the axis (Y=0.5 crossings,
  LSQ slopes over the regime windows measured by the experiment). Results vs
  H&S 1987: V_upstream +6.7%, V_downstream +5.6%, jet −0.7% (gates ±10%;
  Quirk & Karni 1996: +4.7/+0.7/−1.3%). bubble.ini aligned with the
  experiment (Mach 1.22, contaminated He). Lesson: the upstream interface
  ACCELERATES toward the jet — the experiment's "initial velocity" is measured
  just after the shock passes, not over a late window.
- [x] ~~RM case fixed~~ — the mushroom is nonlinear (ka > 1): shock close to
  the interface, t_end 8 (final ka 1.75, roll-up), left BC transmissive (an
  analytic BC re-injects the reflected shock). Bug fixed along the way: the
  base scalar ghosts were transmissive even on periodic axes (now wrapped).
- [ ] Optional Abgrall-Karni double-flux if the 0.6% bother us (v1.2 backlog).
- **v1.2 exit: REACHED** — He bubble (Haas & Sturtevant) and air/SF6
  Richtmyer-Meshkov driven by case file, interface gate (no p oscillation) +
  quantitative characteristic-velocity gate (`hs_suite`) in CI.

### v1.3 — High order *(pedago + lab)*
Lift the TVD limit quantified by the analytic suite (order 4/3 at smooth
extrema).
- [x] ~~NG = 3~~ — done: 3 ghost layers everywhere (WENO5 stencil), all suites
  bit-identical, checkpoint v2.
- [x] ~~WENO5 core + RK3-SSP (uniform grid, CPU)~~ — done: FD-WENO5 Jiang-Shu,
  local Lax-Friedrichs component splitting, conserved face fluxes for the
  upcoming refluxing. `weno_suite`: entropy wave at order 3.02 (= RK3 cap
  exactly, 4.84 on the coarse pair where spatial dominates, spatial-only ~4
  pre-asymptotically), vortex order 3.55 and dissipation 5.5× lower than MUSCL
  at 64², bounded Sod with no over/undershoot (contact +19% vs HLLC — LLF
  diffuses the contact, expected).
- [x] ~~WENO5 in the AMR (CPU)~~ — done: `cfg.weno`, 3 synchronous RK stages
  per level with ghosts refilled at stage times (θ = (k+c)/n), fluxes
  accumulated with weights (1/6, 1/6, 2/3) consumed by the existing refluxing.
  Brutal gate: an all-refined periodic 2-level hierarchy = uniform grid
  **bit-for-bit** (0 diff over 40 steps). 3-level Sod: L1 1.47× MUSCL on the
  same hierarchy (2nd-order prolongation folds the WENO stencils at the c-f
  interfaces — known; the high-order benefit is in the smooth interior),
  conservation 2.6e-6.
- [x] ~~WENO5 Metal kernels + `scheme = weno5`~~ — done: WENO flux kernels
  (integrated RK accumulation, zeroed at stage 0) + RK update (u⁰ capture at
  stage 0), 3 GPU round-trips per level step (CPU ghosts between stages). Gate:
  3-level Sod GPU in full CPU lock-step — L1 identical to 5 figures
  (4.5784e-3), discrepancy 4e-4, identical patches. `scheme = weno5` in the
  .ini (single-gas, inviscid, ML classes at any depth); a 4-level WENO KH runs
  live. Lesson: the RK combination a·u⁰+b·(q+dtL) doesn't telescope as cleanly
  in fp32 as the incremental MUSCL update — mass drift ~1e-5 on a closed
  domain (vs ~1e-8), that's the formulation floor, not a leak (the weighted
  reflux is conservative).
- [x] ~~LLF → HLLC faces~~ — the user was right: Lax-Friedrichs splitting
  dissipates ∝ |u|+c on ALL waves, including the shear (∝ |u|) that HLLC
  resolves near-exactly — the WENO KH was VISIBLY more diffused than MUSCL
  despite the formal order. Fix: WENO5 reconstruction of the primitive face
  states + HLLC. Re-measurements: Sod now beats MUSCL (1.29e-3 vs 1.46e-3),
  vortex 6× less dissipated, KH +14-19% enstrophy retained during roll-up.
  Lessons: (a) the measured 2D order (~2.2) reveals the dim-by-dim face
  quadrature that LLF masked — the value is the CONSTANT; (b) the entropy
  wave's e64 = RK3 temporal floor (identical across variants to 5 figures) —
  each order measurement must know which ceiling it is hitting.
- [x] ~~Viscous WENO5 (Navier–Stokes)~~ — done: the Stokes + Fourier flux
  (2nd-order central differences, factored operator shared with MUSCL) adds to
  the HLLC face fluxes at each RK stage, CPU + Metal + AMR. `scheme = weno5`
  now accepts `mu > 0`. Gates: erf shear layer vs exact solution at order 2.15
  (`weno_suite`), CPU/GPU parity 4.4e-4 on a refined 2-level hierarchy
  (`mlgpu_amr` gate 5); a 3-level viscous KH runs end to end. Note: with a
  smooth u=0/v the viscous operator is identical to MUSCL, so the residual
  discrepancy (~1.5×) is just the RK3-vs-Hancock temporal constant — the proof
  of correctness is the order-2 vs exact.
- [x] ~~Two-gas WENO5 (crosses v1.2 + v1.3)~~ — done: WENO5 reconstruction of
  the face states (ρ,u,v,p) + Y + Γ, per-side-γ HLLC, upwinded species flux,
  quasi-conservative Γ on the contact velocity; method-of-lines so no
  half-step term (face-p and face-Γ synchronous by construction). CPU (core +
  AMR) and GPU (Metal kernels + pool). `scheme = weno5` now accepts
  `[species]`. Gates: uniform two-γ Sod L1 1.49e-3, 3-level AMR L1 4.09e-3
  (between MUSCL 3.1e-3 and single-gas WENO 4.27e-3), GPU in full CPU lock-step
  (L1 = CPU to 4 figures, species mass 4.4e-6). Bug caught: the wave kernel was
  missing in `enableWenoSpecies` (crash of `gpu.maxStableDtAll`), invisible
  because the gate drove `dt` from the CPU → the gate now also exercises the
  GPU reduction.
- **v1.3 exit: REACHED** — vortex at order ≥3 and 6× less dissipated than
  MUSCL, KH/RM interfaces visibly finer at equal resolution; WENO5 + HLLC
  (Euler, Navier–Stokes AND two-gas) from the case file (`scheme = weno5`) all
  the way to the GPU, in CPU lock-step.

### v1.4 — The third dimension *(demo + pedago)*
The big undertaking, run like the multi-level one: reference CPU → validation
gates → GPU.
- [ ] 3D extension of the core (Grid, scheme, AMR, pool, CaseDef, rendering).
- **Exit**: a 3D AMR case ~100M effective cells on the M4, visualized in real
  time.

### v1.5 — Reactive flows (combustion) *(lab + pedago)*
Natural extension of the multi-species work (v1.2): add a reaction source term
+ heat release. Stays strictly 2D (orthogonal to the dimension). Deliberately
simple model — **single-step Arrhenius reaction** + progress variable λ +
heat of reaction q ("reactive Euler"); NO detailed multi-species chemistry
(out of scope, CHEMKIN-style). The source term reuses the earlier gravity one
(split source) and the variable-Γ EOS.
- [x] ~~Stiff reaction integrator (per-cell ODE)~~ — done: `Reaction.hpp`
  (single-step Arrhenius) + `react()` adaptive subcycled RK4. Energy slaved to
  the progress (e = e0 + q·Δλ exact), so conservative by construction and with
  no clamp inconsistency. Driver `reactor` (0D reactor), gates: exact
  isothermal (err 8e-8), adiabatic equilibrium (T = T0+(γ-1)q exact, energy to
  5e-7), stiff (A=1e4, coarse dt → bounded and converged: the subcycling
  handles the stiffness). Remaining: Strang splitting to COUPLE to the flow
  (the stiffness risk itself is lifted).
- [x] ~~Strang splitting + heat/λ coupling (1D)~~ — done:
  R(dt/2)·A(dt)·R(dt/2), A = `step2DY` reused with γ1=γ2 (λ carried by φ=ρλ,
  constant Γ), R = `reactGrid` (constant-volume per-cell reaction: heat into
  E, λ advanced). Driver `detonation`.
- [x] ~~1D Chapman-Jouguet detonation~~ — done: exact D_CJ solved numerically
  (Rankine-Hugoniot with heat + CJ tangency; strong limit → √(2(γ²−1)q)
  verified). Closed tube (reflecting wall, hot ignition): the overdriven
  detonation **relaxes toward CJ** via the Taylor rarefaction — speed measured
  +5.6% → +2.5% → +1.4% over successive windows, **+1.3% established** vs
  D_CJ=4.68. Lessons: (a) a transmissive boundary = infinite reservoir →
  permanent overdrive, you need a reflecting wall; (b) Ea too large / A too
  small → the reaction zone decouples from the shock (detonability failure) —
  you need a fast enough, weakly T-stiff reaction (Ea=8, ~10-cell zone).
- [x] ~~AMR (CPU): reaction in the multi-level hierarchy~~ — done:
  `reactLevel_` brackets each level's hyperbolic step (per-level Strang, a
  local source so no interaction with reflux/restrict), `cfg.react` (implies
  species, γ1=γ2). Gate: CJ detonation on 3-level AMR, refinement (tagged on
  the density jump) follows the moving front, D_CJ preserved to **+0.8%** (vs
  +1.3% uniform).
- [x] ~~GPU: reaction on the GPU (per-cell source kernel)~~ — done: Metal
  kernel `react`/`react_pool` (adaptive subcycled RK4 per thread, energy
  slaved to λ), `Euler2DGpu::encodeReact` + per-level reaction in AmrGpuML
  (Strang around the hyperbolic step). Gate: CJ detonation on 3-level GPU AMR =
  **+0.8% (identical to the CPU to the figure)** — perfect lock-step.
- [x] ~~Declarative `[reaction]` + 2D detonation cell~~ — done: `[reaction]`
  section (A, Ea, q, Tign, gamma) in CaseDef; the λ progress reuses the species
  scalar (`gas = 2` = ignited zone, λ=1). `cases/detonation.ini`: 2D channel
  detonation (closed tube, transverse perturbation, AMR-refined) that runs live
  via `run`. The CJ physics is locked in by the `detonation` driver (0.8% on
  CPU and GPU AMR).
- **Staged validation** (no-slip methodology): 0D reactor ✓ (exact isothermal,
  adiabatic equilibrium, stiffness) → 1D CJ detonation ✓ (D_CJ to 1.3%
  uniform, +0.8% on 3-level AMR) → the 2D detonation cell remains.
- [x] ~~Deflagration (viscous reactive path)~~ — done: `step2DY` carries the
  Stokes+Fourier flux (mu > 0, shared operator) + viscous dt + `species + mu`
  allowed. The flame propagates by CONDUCTION (driver `deflagration` — manual
  study, out of CI since dt ~ dx²/ν over a long propagation; +
  `cases/deflagration.ini`): subsonic (Mach 0.17), 3× faster than with
  numerical diffusion alone (mu=0). Small q so that compression alone cannot
  ignite (T_burnt > Tign by a little) → conduction leads. Lesson: T_burnt =
  1+(γ-1)q must exceed Tign or the flame dies; Zeldovich's √(α) is fragile
  (numerical-diffusion floor at mu=0, quench at high mu on a thin margin) —
  gated as "conduction-driven" rather than strict scaling.
- [x] ~~Viscous branch of the GPU species kernels~~ — done: Stokes+Fourier
  flux in `flux_x_y`/`flux_y_y` (+ pool), `q` wired to the kernels. The
  deflagration runs on GPU (CPU lock-step to 1%); `cases/deflagration.ini`
  goes through the hybrid backend + live.
- **v1.5 exit: REACHED** — Chapman-Jouguet detonation at the theoretical speed
  (uniform +1.3%, AMR CPU/GPU +0.8% in lock-step), 2D detonation cell driven
  by case file and AMR-refined, live. Optional remaining: multi-step chemistry
  (out of scope), quantitative cellular structure.
- Effort: CPU core + CJ gate ~1-2 sessions; full GPU/AMR integration ≈ the
  size of the multi-species milestone.

### v1.6 — Immersed bodies *(lab + demo)*
Geometries in the flow without meshing the solid: a **solid mask** on the
Cartesian grid (ghost-cell / reflective-wall method — no cut cells, hence no
small-cell problem). Fluid↔solid faces get a reflective-wall flux (mirrored
normal velocity, slip). First brick laid:
- [x] **mask-aware `step2D`** — optional `const uint8_t* solid` parameter
  (default `nullptr` → unchanged path, `convergence`/`sod1d`/`mms` regressions
  intact): solid cells ignored (predictor/update/gravity), slopes mirror-
  reconstructed when touching a solid, fluid↔solid face flux = reflective wall
  (`mx→−mx` / `my→−my`). **Inviscid** MVP (no-slip with `mu>0` deferred; the
  viscous fluxes still ignore the mask).
- [x] **`immersed` gate** — a plane shock reflecting off an aligned immersed
  wall, two regimes: Ms=2 (subsonic post-shock) → **14.95 vs 15.0 exact
  (0.33%)**; Ms=3 (**supersonic** post-shock toward the wall, M1≈1.36) →
  **51.68 vs 51.67 (0.02%)**. Aligned face ⇒ exact verification. Added to the
  CI CPU suite.
- [x] **exact wall flux** (`wallPressure`/`wallFluxX/Y` in `Hllc`) — the
  mirror wall + HLLC **leaks in supersonic** (the PVRS estimate keeps
  `SL = uL − cL·q > 0` and upwinds the entire incoming flux: a supersonic body
  became ~transparent). Replaced by the exact wall-pressure flux
  `(0, p*, 0, 0)`, `p*` solved by Newton on `f_W(p*) = u_n` (Toro) — correct in
  sub- AND supersonic. This is what unblocks bow shocks (without it the arc
  formed then drained through the wall).
- [x] **visual demos** — `cases/wc_step.ini` (Woodward & Colella 1984 Mach 3
  step: bow shock, Mach reflection, triple point, slip line, corner
  rarefaction) and `cases/cylinder_bowshock.ini` (Mach 2 cylinder: staircased
  detached arc, shoulder rarefaction, wake). Stagnation ρ consistent (step
  6.27, cylinder 4.36).
- [x] **declarative mask** in the case file — `[solid]` section
  `region.N = rect|circle|halfplane|band|sinex …` (same geometric grammar as
  `[ic]`, without state or motion; `CaseDef::solidAt`). Threaded through the
  MUSCL step of the `Amr2` base grid; guard in `run.cpp` (backend cpu, muscl
  single-gas, refinement disabled → base grid only). `immersed_case` gate:
  `cases/shock_wall.ini` replays the shock reflection through the declarative
  path → **14.95 vs 15.0 exact (0.33%)**, added to the CI CPU suite.
- [x] **AMR integration** (`Amr2`, 2 levels) — per-patch mask
  (`buildPatchSolid_`), mask-aware patch step, **restriction** on fluid
  daughter cells only (solid coarse cells frozen), **refluxing** that never
  corrects a solid cell, **prolongation** as a constant staircase touching a
  solid, and **boundary tagging** of the body (fluid cells touching it →
  staircase refinement). All a no-op without `[solid]` (non-solid gates
  `dmr_amr`/`casedef_test`/`ml_amr` intact). `immersed_amr` gate: refined shock
  reflection (4 patches), wall pressure **14.98 / 15.00 subcycled** vs 15.0
  exact (0.14 / 0.03%) and consistent with the base grid (0.19%); tests
  single-rate AND subcycled. `cylinder_bowshock`/`wc_step` demos refined
  (boundary + shocks).
- [x] **GPU port** (`AmrGpu` hybrid, lock-step) — solid mask in the Metal
  kernels (`predictor`/`flux_x`/`flux_y`/`update` + `_pool` variants: solid
  cells frozen, mirror slopes, **exact wall flux `wallPressure` in MSL**),
  per-slot mask (`smaskP_`) + coarse mask (`Euler2DGpu`), and mask-aware CPU
  AMR chain (restriction, reflux, prolongation, tagging) identical to `Amr2`.
  `AmrGpuML` gets a zero mask (shared inviscid kernels). `immersed_gpu` gate:
  CPU↔GPU lock-step on a Mach 2 cylinder (single **5.9e-4** + subcycled
  **1.1e-3** vs gate 1e-2, identical patches). Demos in `backend=hybrid` (~5×:
  cylinder 56→10 s, step 116→23 s). Non-solids intact (`dmr_gpu` 9.8e-6,
  `mlgpu_amr`).
- [x] **quantitative validation — θ-β-M oblique shock**: immersed wedge (15°
  ramp, Mach 2.5) → measured shock angle **β = 38.3° vs 36.9° exact** (θ-β-M
  relation, staircase bias of 1.4° that decreases with resolution:
  6.1°→1.7°→1.4°). `immersed_wedge` gate (CI CPU) + `cases/wedge.ini` demo
  (reflection on the top wall, inlet-like). The cylinder's detached arc vs
  Billig's correlation remains (qualitative for now).
- [x] **solid multi-level** (`AmrML`/`AmrGpuML`, depth > 2).
- [x] **forces (drag / lift by ∫ wall pressure)** — `wallForce`
  (`solver/Forces.hpp`) integrates p·n over the fluid/solid faces. Validated in
  `immersed_wedge`: the wedge's wall C_p **2.447 vs 2.468 exact (0.8%, oblique
  shock)** and **lift of a symmetric cylinder = 0** (|F_y/F_x| < 1e-3). Viscous
  friction not included (pressure drag).
- [x] **viscous no-slip** (mask-aware viscous flux) — a solid neighbor becomes
  a no-slip ghost (both velocities reversed, ρ/p preserved → adiabatic); the
  wall shear makes the wall adherent (the convective flux provides the
  pressure). `immersed_noslip` gate: Blasius boundary layer on an **immersed
  plate** → profile **RMS 0.7%** vs f', Cf **3%** vs 0.664/√Re_x. **Ported to
  GPU** (mask-aware viscous flux in the Metal kernels): viscous CPU↔GPU
  lock-step verified (`immersed_gpu`, discrepancy 4e-4) — `mu > 0` + solid runs
  in `hybrid`.
- [x] **solid multi-level** (depth > 2) — mask threaded through `AmrML` (CPU,
  arbitrary depth): per-patch + base, restriction (fluid daughters), refluxing
  (solid cells spared), prolongation (constant staircase), boundary tagging —
  at every level, via a geometric query `solidAt(position)` (a level's parent
  can be a patch, not the base). `immersed_amr` gate extended: shock reflection
  at **3 levels** → wall 15.03 vs 15.0 exact (0.21%, 16 patches). No-op without
  `[solid]` (ml_amr / species / weno intact). **Ported to GPU** (`AmrGpuML`,
  per-slot pool mask + base mask, geometric queries for the plumbing): CPU↔GPU
  lock-step at **3 levels** verified (`immersed_gpu`, discrepancy 7.5e-4).
  Solids now run in `hybrid` at arbitrary depth.
- [~] cut-cells (remove the staircase) — the only remaining item of the facet.
  **Phase 1 done** (`feature/cutcell-geometry`, gate `cutcell_geom`): the EB
  moment engine `src/geometry/CutCell.hpp` — exact volume fractions, face
  apertures and the divergence-closed embedded-boundary face (area + normal)
  for analytic circle/half-plane (cylinder/wedge). Fluid area exact at every
  resolution; EB perimeter converges O(dx²) to the exact interface.
  **Phase 2 done** (`feature/cutcell-euler`, gate `cutcell_euler`): inviscid
  1st-order cut-cell FV (`src/solver/CutCell2D.hpp`) — aperture-weighted HLLC
  faces + exact slip-wall EB flux, hybrid **flux redistribution** so the step
  is set by the full cells. Validated: uniform-at-rest preserved (well-
  balanced), mass/energy conserved to the fp32 floor with full-cell dt, and a
  Mach-2 bow shock whose stagnation pressure matches the Rayleigh pitot value
  to 0.4 %. Known limit: tangent slivers with a starved neighbourhood fall back
  to a positivity floor — a proper fix is state redistribution / an extended
  merging neighbourhood (a later phase).
  **Phase 3 done** (`feature/cutcell-o2`, gate `cutcell_o2`): 2nd order —
  least-squares primitive gradients (Barth-Jespersen limited for shocks),
  reconstructed to the face centres and the EB centroid, advanced with SSP-RK2.
  Validated: least-squares gradients reproduce a linear field exactly on the
  irregular cut-cell stencils, and a smooth entropy blob sliding along a 45°
  wall converges at **order 2.1** (design order, unlimited). Conservation and
  the Mach-2 bow shock still pass with the 2nd-order path.
  **Phase 4 done** (`feature/cutcell-viscous`, gate `cutcell_viscous`): viscous
  Navier–Stokes on cut cells — aperture-weighted Stokes/Fourier face fluxes +
  a **no-slip embedded-boundary traction** (tangential shear over the normal
  distance to the wall, adiabatic). Validated on planar **Couette** with the
  lower wall carried by the EB: the steady profile matches the exact linear
  solution to **<1 %** (0.28 % at 96², converging). The wall-shear model is
  ~1st order (order ~1.4); a fluid-centroid / full-stress EB model would lift
  it.
  **Phase 5 done** (`feature/cutcell-amr`, gate `cutcell_amr`, standalone
  2-level demonstrator): (5a) with exact moments a coarse cut cell's fluid
  volume equals the sum of its four fine children's (7.7e-12) → volume-weighted
  restriction is conservative (integral preserved to 5e-16); (5b) a 2-level
  advance (base + a patch containing the body) with flux-register **refluxing**
  keeps the composite mass at the float32 floor — **9e-8 with reflux vs 1.1e-3
  without (12000× better)**.
  **Phase 5c** (`feature/cutcell-run`, then `feature/cutcell-run-amr`): cut cells
  are reachable from the declarative case system — `solid_method = cutcell` in an
  INI runs the 2nd-order (viscous-capable) cut-cell solver through `./build/run`
  (`cases/cylinder_cutcell.ini`: exact-boundary Mach-2 bow shock, one
  circle/half-plane [solid]). **Now threaded through the full AMR on both
  backends** (not just the base grid): the `run` dispatch routes `cutcell` to
  `Amr2`/`AmrML` (cpu) and `AmrGpuCut`/`AmrGpuMLCut` (hybrid/Metal) by
  `amr.levels`, sets `momentFn` + `cfg.cutCell`/`cutCellO2`, and honours `mu`
  (viscous). The EB band auto-refines; `.vthb` hierarchy output. Verified end to
  end: cpu 2-level, GPU 2-level (open-domain drift 4e-6), GPU 3-level + viscous.
  **Phase 5d (increment 1)** (`feature/cutcell-amr-prod`, gate
  `cutcell_amr_prod`): cut cells wired into the **production `Amr2`** (2 levels,
  single-rate, CPU) — per-patch analytic geometry built at `makePatch_`,
  aperture-weighted flux-recording advance (`cutCellStepFluxed`) on the base
  grid and every patch, **cut-aware reflux** (`dt/(κV)`·(Σ fine − coarse) with
  extensive fluxes, reducing to the uniform `(dt/dx)F` when κ=1) and
  **κ-weighted restriction**, all behind `cfg.cutCell` + `Amr2::momentFn` (the
  staircase path is untouched). Gate: composite mass drift **6.7e-8 with reflux
  vs 1.2e-4 without (1800× better)** for a body contained in one refined patch.
  **Phase 5e (increment 2)** (`feature/cutcell-amr-frd`, gate
  `cutcell_amr_prod`): **cross-patch flux redistribution**. `cutCellStepFluxed`
  is split into `cutCellDc` (conservative divergence + recorded fluxes) and
  `cutCellHybridD` (hybrid divergence + redistribution); the fine patches now
  advance as a **composite** — Dc ghosts are filled from same-level siblings,
  and the redistribution that lands in a patch's ghost cells is **scattered**
  into the sibling that owns them (reads ghosts, writes interiors, so it is
  order-independent). A body **spanning a 4×4 block of patches** (cut cells on
  the internal sibling seams) now conserves to **9.1e-8** (was ~1.3e-5 without
  the scatter).
  **Phase 5f (increment 3)** (`feature/cutcell-amr-regrid`, gate
  `cutcell_amr_prod` gate 3): **regrid-driven EB-band refinement**. `regrid()`
  now tags the embedded-boundary band (coarse cut cells 0<κ<1; the existing ±2
  dilation extends it into the surrounding fluid without over-refining the solid
  interior), so refinement follows the body automatically instead of a pinned
  patch. Gate: the body block is auto-refined and the EB-driven set conserves to
  **9.2e-8**. (Flow-tag-driven *dynamic* regrid rides the general `Amr2` float32
  conservation floor, ~few×1e-6 — a tiny/absent body drifts the same way — so it
  is not cut-cell specific.)
  **Phase 5g (increment 4)** (`feature/cutcell-amr-subcycle`, gate
  `cutcell_amr_prod` gate 4): **Berger-Colella subcycling**. The base grid takes
  one dtC, each patch two dtF = dtC/2 substeps with time-interpolated coarse
  ghosts (the θ = ½ blend of tⁿ/tⁿ⁺¹). The reflux is split — `cutRefluxBackout_`
  removes the single coarse flux (×dtC), `cutRefluxFineApply_` applies each
  substep's fine flux (×dtF, twice = dtC) — and the composite cross-patch FRD
  runs per substep. Gate: composite mass drift **2.1e-8** subcycled.
  **Phase 5h (increment 5)** (`feature/cutcell-amr-ml`, gate `cutcell_amr_ml`):
  cut cells ported to **`AmrML` — arbitrary depth + recursive subcycling**. Per-
  patch geometry at every level, composite cross-patch FRD per level (Dc ghosts
  from siblings + scatter), cut-aware `refluxBackOut_`/`refluxFineApply_` (the
  reflux into a cut cell passes the increment through the same hybrid
  redistribution as the advance), κ-restriction and EB-band tagging — all behind
  `cfg.cutCell` + `AmrML::momentFn` (staircase/WENO/species paths untouched).
  Gates use a body **large enough to straddle the coarse-fine seams at every
  level** (the demanding cross-level case): composite mass drift **9.7e-8
  (2-level), 6.0e-9 (2-level subcycled), 1.2e-7 (3-level), 4.1e-9 (3-level
  subcycled)** — the fp32 floor, i.e. cut cells are conservative *across*
  coarse-fine boundaries, not only when nested. Resolution note: on a very
  coarse base (few cells across the body) with 3 levels a degenerate patch
  topology can raise the drift to ~2e-5 — an under-resolution artifact
  (base 48 → 1.2e-7 vs base 32 → 2.2e-5), not a scheme defect.
  **Phase 5i (increment 6, GPU)** (`feature/cutcell-gpu`, gate `cutcell_gpu`):
  the 1st-order cut-cell operator ported to **Metal** (`shaders/cutcell.metal` +
  `CutCell2DGpu`) — aperture-weighted HLLC face fluxes, slip-wall EB flux,
  conservative divergence, hybrid divergence + **flux redistribution in GATHER
  form** (each cell collects what its neighbours shed, no atomics — the GPU
  idiom for the CPU scatter), positivity floor. Physics copied verbatim from
  `euler2d.metal` so the GPU matches the CPU oracle. Gate: GPU vs CPU
  `cutCellStepFluxed` in **lock-step over 100 steps → worst relative ρ diff
  2.98e-6** (fp32 reassociation of the gather-vs-scatter FRD sum). Also the
  **`_pool` kernels** (all patches batched in one dispatch, `gid.z → slot`, the
  layout AmrGpu uses) with a pooled `CutCell2DGpu` path: a pooled patch matches
  the plain single-grid run **bit-exact (0.0e+00)**, no cross-slot bleed. Plus a
  **phase-split** step (`dcPhase`/`hybridPhase`/`updatePhase`, single grid and
  pool) so a composite caller can interleave the CPU cross-patch passes (Dc
  ghost fill / redistribution scatter) between GPU phases — validated bit-exact
  vs the monolithic step.
  **Phase 5j (increment 7, GPU)** (`feature/cutcell-gpu-amr`, gate
  `cutcell_gpu_amr`): the hybrid **`AmrGpuCut`** class — two-level cut-cell AMR
  with the coarse level and the patch pool both living in shared Metal buffers
  (a `CutCell2DGpu` each). Per step the GPU advances the coarse grid (monolithic
  cut step) and the patches as a **composite** via the phase-split pool
  (`dcPhasePool` → CPU fills each patch's Dc ghosts from same-level siblings →
  `hybridPhasePool` → `updatePhasePool`); the CPU orchestrates cut-aware reflux
  (`cutRefluxBackout_`/`cutRefluxFineApply_`), κ-restriction, EB-band tagging and
  slot management in place (unified memory, zero copies). Key simplification: the
  gather-form FRD makes the CPU **D-scatter unnecessary** — exchanging the Dc
  ghosts alone reproduces the cross-patch coupling (a patch's interior D equals
  the monolithic single-grid divergence over the tiled region), mathematically
  identical to the Amr2 scatter path. Gate (body spanning a 4×4 patch block,
  reflective box): GPU vs CPU (`Amr2` cut) **lock-step over 200 steps → worst
  relative ρ diff 4.4e-6 single-rate, 3.6e-6 subcycled**, and the GPU composite
  mass conserves to **1.1e-7** (fp32 floor).
  **Phase 5k (increment 8, GPU)** (`feature/cutcell-gpu-amr`, gate `cutcell_gpu`
  gate 4): the **2nd-order** single-grid cut-cell operator on Metal —
  least-squares primitive gradients (Barth-Jespersen limited, `cc_grad`),
  reconstructed to the face centres (`cc_flux_x/y_o2`, constant at grid
  boundaries) and to the **EB centroid** (`cc_dc_o2`, offset stashed in the
  `CCMom` pads by `setGeometry`), advanced with **SSP-RK2** (`cc_rk2` + a saved
  tⁿ buffer); `CutCell2DGpu::enableO2`/`divO2`/`rk2Stage1`/`rk2Stage2`. Gate: GPU
  vs the CPU `stepCutCell` oracle (which already showed design order 2.1) in
  lock-step over 100 steps → worst relative ρ diff **1.0e-3** (the LSQ + limiter
  in fp32 vs the CPU double path).
  **Phase 5l (increment 9, GPU)** (`feature/cutcell-gpu-amr`, gate
  `cutcell_gpu_ml`): the hybrid **`AmrGpuMLCut`** class — **arbitrary-depth**
  cut-cell AMR on GPU (the GPU analogue of `AmrML` cut, as `AmrGpuCut` is to
  `Amr2`). The base and every level live in shared Metal buffers (a
  `CutCell2DGpu` for the base, one pooled `CutCell2DGpu` per level); the CPU
  drives the recursive Berger-Colella subcycling (`advanceTree_`), the
  per-level composite (`dcPhasePool` → CPU D^c-ghost exchange from siblings →
  `hybridPhasePool` → `updatePhasePool`), cut-aware reflux (the hybrid-
  redistribution `cutRefluxCorr_`, `refluxBackOut_`/`refluxFineApply_`),
  κ-restriction, EB-band tagging + nesting-correct regrid and per-level slot
  pools — all ported from `AmrML`, dropping WENO/species/react/solid (cut is
  inviscid single-gas). As in `AmrGpuCut`, the gather-form FRD makes the CPU
  D-scatter unnecessary. Gates (body straddling the coarse-fine seams at every
  level, reflective box): GPU vs CPU (`AmrML` cut) lock-step over 120 steps →
  worst relative ρ diff **3.6e-6 / 3.2e-6 / 3.4e-6 / 4.3e-6** (2-level, 2-level
  subcycled, 3-level, 3-level subcycled), GPU composite mass conserved to
  **1.0e-7 / 1.3e-8 / 1.2e-7 / 5.7e-9** — the fp32 floor across the hierarchy.
  This completes the cut × AMR × GPU matrix at 1st order.
  **Phase 5m (2nd-order AMR cut, CPU)** (`feature/cutcell-amr-o2`, gate
  `cutcell_amr_o2`): the `Amr2` cut path can now run **2nd order** (`cfg.cutCellO2`),
  the high-order-core + cut-boundary design in AMR. `cutCellDcO2` (least-squares
  gradients + reconstruction to face centres / EB centroid, recording extensive
  fluxes) reuses the existing composite/FRD (`cutCellHybridD`), advanced with
  **SSP-RK2** — full cells reduce to 2nd-order MUSCL-HLLC, only cut cells get the
  aperture / EB / FRD treatment. Two subtleties made it correct: RK2 reflux uses
  the **time-averaged** extensive fluxes 0.5·(F₁+F₂) (conservative), and the
  **gradients are exchanged across sibling seams** (`fillPatchGradGhosts_` +
  `cutCellDcO2(physSides)`) so reconstruction is 2nd order at seams and drops to
  constant only at true physical walls (no leak). Gate: (1) composite mass
  conserved **2.3e-7** (RK2 + averaged reflux, body over a 4×4 patch block);
  (2) isentropic vortex on an all-refined 2-level hierarchy (composite exercised
  at **every** sibling seam) → order **1.93** with O2 vs **0.80** without. The
  1st-order path is untouched (`cutcell_amr_prod`/`cutcell_amr_ml` intact).
  Extended to **subcycling** (base RK2 over dtC, each patch two dtF=dtC/2 RK2
  substeps with time-interpolated coarse ghosts; back the averaged coarse flux
  out once, apply each substep's averaged fine flux) — drift **1.9e-8** — and to
  **`AmrML` (arbitrary depth)**: the RK2 threads through the recursive
  `advanceTree_`, refilling stage-2 ghosts at the parent-interpolation fraction
  of the substep's end (`advanceCutLevelO2_`), with the same seam gradient
  exchange and averaged-flux reflux. Gates 4/5: `AmrML` O2 **3 levels
  single-rate 3.2e-8, subcycled 2.0e-8**.
  **Phase 5n (2nd-order AMR cut, GPU)** (`feature/cutcell-gpu-o2`, gates
  `cutcell_gpu_amr`/`cutcell_gpu_ml`): the 2nd-order composite on GPU, closing
  the matrix. Pooled O2 kernels (`cc_grad_pool`, `cc_flux_x/y_o2_pool`,
  `cc_dc_o2_pool`, `cc_rk2_pool`) + phase-split pool methods in `CutCell2DGpu`
  (`enableO2Pool`/`gradPhasePool`/`dcO2PhasePool`/`rk2Stage1Pool`/`rk2Stage2Pool`
  + `poolGdx/poolGdy` for the CPU seam gradient exchange). `AmrGpuCut` and
  `AmrGpuMLCut` orchestrate the RK2: coarse in single-grid O2, patches as a
  composite (`gradPhasePool` → CPU gradient-ghost exchange → `dcO2PhasePool` →
  CPU D^c-ghost exchange → `hybridPhasePool`), reflux with the time-averaged
  fluxes. The pool flux kernels use `ox=hx` at edges (`edgeConst=false`) so
  seams are 2nd order via the exchanged gradients; the plain kernels keep
  `ox=0` at physical walls for the coarse grid. `setPoolGeometry` gained the
  patch origin to fill the EB-centroid offset. Gates: `AmrGpuCut` vs `Amr2` O2
  → **3.5e-4 single-rate, 1.1e-3 subcycled**; `AmrGpuMLCut` vs `AmrML` O2 (3
  levels) → **4.8e-4 single-rate, 6.1e-4 subcycled**; GPU mass at the fp32 floor
  (1e-7…1e-8). The larger lock-step (vs 1st order's ~4e-6) is the fp32 LSQ +
  Barth-Jespersen limiter against the CPU double path (matches the single-grid
  O2 gate). **The cut × AMR × GPU × order matrix is complete** (1st + 2nd order,
  CPU + GPU, 2-level + arbitrary depth, single-rate + subcycled).
  **Phase 5o (viscous cut cells, GPU)** (`feature/cutcell-gpu-viscous`, gate
  `cutcell_gpu_viscous`): the Navier–Stokes viscous flux on the GPU cut path —
  aperture-weighted Stokes/Fourier face fluxes (normal derivative central,
  tangential from the LSQ gradients) + the no-slip **embedded-boundary traction**
  (tangential shear over the wall-normal distance to the EB centroid, adiabatic),
  the GPU port of the CPU `cutCellDiv` viscous branch. Rides on the 2nd-order
  (gradient) path: `mu`/`kT` threaded through `CCP`/`Params`, viscous terms in
  the `cc_*_o2` bodies, `CutCell2DGpu::setViscosity`. Gate (planar Couette, a
  no-slip wall carried by the immersed boundary, wall moving at U on top): GPU
  vs CPU `stepCutCell(mu)` in lock-step **1.2e-3**, and the GPU steady profile
  within **0.88%** of the exact linear Couette solution.
  **Phase 5p (viscous cut cells in the AMR, GPU)** (`feature/cutcell-amr-viscous`,
  gate `cutcell_amr_viscous`): the viscous flux threaded through the whole
  cut-cell AMR. `cutCellDcO2` gained the `mu>0` branch (so the CPU `Amr2`/`AmrML`
  O2 oracles are viscous); the viscous stress rides in the recorded extensive
  fluxes, so the averaged-flux reflux stays conservative with **no separate
  viscous reflux** (the viscous flux carries zero mass, and momentum/energy
  refluxing is the same machinery). `AmrGpuCut`/`AmrGpuMLCut` push `mu`/`kT` onto
  the coarse grid + every level's pool when O2 is enabled. Gate: GPU vs CPU
  (`Amr2`/`AmrML` O2, mu>0) lock-step **1.2e-5 (2-level), 1.3e-5 (3-level)**,
  composite mass at the fp32 floor **5.7e-7**. Also fixed `AmrGpuCut::totalMass`
  to be κ-weighted (it summed plain ρ·area, over-counting cut/covered cells — a
  latent measurement bug, exposed by this gate). **Cut cells are now viscous
  everywhere: single-grid + AMR, CPU + GPU, at 2nd order.**
  **Phase 5q (V&V: surface pressure)** (`feature/cutcell-vv`, gate `cutcell_cp`):
  a quantitative V&V of the cut-cell payoff on a Mach-2 cylinder — surface Cp(θ)
  extracted from the exact slip-wall pressure at the EB centroid (cut) vs the
  fluid cells adjacent to the mask (staircase). Two gates: the cut stagnation Cp
  matches the exact **Rayleigh pitot** (normal-shock stagnation pressure) to
  **0.88 %** (gate 3 %), and the windward Cp(θ) is **7.3× smoother** (RMS residual
  from the trend) than staircase, which oscillates cell-to-cell (gate 3×). Dumps
  `out/cutcell_cp_{cut,staircase}.csv`; `out/cutcell_cp.png` overlays both vs the
  modified-Newtonian reference. This is the quantitative counterpart to the
  "clean surface" the cut cells were built for.
- [~] **moving cut cells** (prescribed rigid motion; target: a train entering a
  tunnel). Scope: imposed translation (possibly time-dependent), rotation kept
  possible in the interfaces, no fluid-coupled motion. Approach: extend the
  existing hybrid flux redistribution to a time-varying κ — conservative
  balance on κ·V·U with the moving-wall flux (wall pressure + work p·w·n),
  swept volume taken as the exact Δκ (free-stream preservation), covered /
  uncovered cells handled by the same redistribution. Increments, each with
  its gate: (1) polygon geometry + union of bodies; (2) single-grid CPU, 1st
  order, gate on the exact piston solution + conservation; (3) 2nd order;
  (4) `AmrML` (geometry per substep, EB band following the body, reflux with
  varying κ); (5) Metal port in lock-step, `AmrGpuMLCut`; (6) `.ini` grammar +
  tunnel-entry case; (7) viscous moving wall.
  **Increment 1 done** (`feature/cutcell-moving-geometry`, gate `cutcell_poly`,
  CI CPU): `cutcell::polygonMoments` — exact moments of a simple (possibly
  concave) polygon: Sutherland-Hodgman volume, face apertures by line/polygon
  intersection, EB centroid by clipping the boundary to the cell — and
  `cutcell::unionMoments` (touching, non-overlapping bodies). Gate: fluid area
  exact to **≤3e-9** at every resolution for an oblique, a concave and an
  aligned polygon; polygon vs analytic half-plane moments **identical**;
  ramp+box+ramp union = single trapezoid to **6e-8**; area conserved to
  **2e-10** over a 200-position sub-cell translation sweep; fluid at rest
  stays at rest (**8e-7**). `solid_method = cutcell` now accepts any set of
  `circle`/`halfplane`/`rect`/`triangle` regions (was: exactly one circle or
  half-plane); `cases/train_tunnel_cutcell.ini` (static train, train frame)
  matches the quasi-1D nose/tail wave amplitudes to **4e-4** of p0 on
  `AmrGpuCut`. Two robustness fixes that polygons made necessary (a curved
  boundary hid them): **(a) one face, one coordinate** — `cutcell::build` now
  derives every face from a base `Lattice` (origin + GLOBAL index × spacing, in
  double) instead of each cell's fp32 centre ± h, so two cells sharing a face —
  same grid, sibling patches or two AMR levels — agree bit for bit on its
  aperture (before: an aligned edge could be seen closed by one cell and open
  by its neighbour → unbalanced wall force, blow-up in 20 steps); the four AMR
  classes pass their base lattice. **(b) aligned edges** — a polygon edge on a
  cell face closes the face and the adjacent full cell is nudged one ulp below
  κ = 1 so the solver applies the wall flux (exact wall, exact perimeter);
  vertices within an absolute 1e-9 of the body size of a face line are snapped
  onto it (level-independent decision), farther away they leave a genuine thin
  fluid layer, checked stable down to κ = 1e-8 at 1st and 2nd order (hand
  study, not a gate). All 15
  existing `cutcell_*` gates unchanged (PASS).
  **Increment 2 done** (`feature/cutcell-moving-solver`, gate `cutcell_piston`,
  CI CPU): the single-grid 1st-order moving solver. Geometry of a step
  (`cutcell::buildMoving`): κ at tⁿ and tⁿ⁺¹ plus **time-averaged apertures**,
  EXACT on the faces the body moves across (area of the polygon inside the
  parallelogram the face sweeps in the body frame; Simpson on faces sliding
  along themselves, which the GCL does not involve) — the discrete geometric
  conservation law Δκ·V = dt·w·S_EB then holds identically, with no correction
  term. Solver (`solver/CutCellMoving.hpp`, `stepCutCellMoving`): extensive
  balance with the moving-wall flux (0, p*n, p*w·n) — p* from the exact wall
  Riemann problem on the velocity relative to the wall — then the static
  scheme's hybrid redistribution on the rate Dᶜ = (M1/(κ1·V) − U_ref)/dt;
  uncovered cells take U_ref from their fluid neighbours, covered cells hand
  their whole content over. Restricted to interior neighbours, so a single
  grid is exactly conservative. Gates: a uniform flow moving with the body
  stays uniform to **2.4e-6** (oblique motion and aligned box, 150 steps);
  in a closed box, mass drift **7e-9** and energy gain = wall work to
  **1.5e-8** over 300 steps; **piston** at 0.25 c0 and 1.0 c0 against the exact
  shock + centred fan: plateau pressures within **1e-4 / 2e-4 of the jump**,
  L1(ρ) order **0.79 / 0.83**, and the pressure ripple left by the wall
  sweeping the cells only **0.04% / 0.02%** of the jump at nx = 800 (the
  staircase alternative would jump a whole cell at a time).
  **Increment 3 done** (`feature/cutcell-moving-o2`, gate `cutcell_moving_o2`,
  CI CPU): 2nd order, `stepCutCellMovingO2`. The solver is split into
  `moving::extend` / `rate` / `update`; the 2nd-order step reconstructs with
  the static scheme's LSQ gradients (on the tⁿ geometry for Uⁿ, on tⁿ⁺¹ for the
  prediction; wall state at that geometry's EB centroid) and integrates in two
  stages on the extensive balance, M1 = κ0·V·Uⁿ + dt/2·[dU(Uⁿ) + dU(U*)], both
  stages seeing the same time-averaged apertures — conservation and the GCL are
  untouched, and the redistribution is applied once to the final balance.
  Uncovered cells are filled by LINEAR extrapolation from their neighbours
  (order 1.77 → 1.85 on the blob test vs a plain mean). Gates: free stream
  **2.8e-6**, closed box mass **1.2e-8** / energy **1.9e-8**; entropy blob
  crossed by an oblique body moving with the flow: L1 order **1.85** (1st-order
  scheme 0.82), error **20× lower** at N = 128; smoothly withdrawn piston vs
  the exact simple wave: order **1.87** (0.93), error **30× lower** at
  nx = 400; shock piston with the limiter: L1(ρ) **3× lower** than 1st order,
  plateaus at **4e-5** of the jump, wall ripple **0.02%**. Known limit: the
  order stays below 2 near a wall (2.0–2.2 with the body away from the wave) —
  cut-cell states are taken at the cell centre rather than the fluid centroid
  and the redistribution is 1st order, as in the static scheme. Not yet: AMR
  (4), GPU (5), `.ini` grammar (6).

  **Increment 4 done** (`feature/cutcell-moving-amr`, gate `cutcell_moving_amr`,
  CI CPU): the moving scheme inside `AmrML` (CPU reference). New hook
  `AmrML::bodiesAt(t)` (body polygons at time t; replaces `momentFn`); every
  level rebuilds its `MovingGeometry` over each of its own (sub)steps, all
  levels receiving the same end polygon for a given time. The update is split
  into `moving::conservative` / `hybrid` / `apply` with an ownership mask so a
  level runs it as a composite: Dᶜ and gradient ghosts filled from siblings,
  the redistributed part of D and the content of freshly covered cells
  scattered into the sibling that owns the cell, nothing sent to coarse-fine or
  physical ghosts. Flux registers hold the extensive fluxes (stage average at
  2nd order), so reflux and the κ-weighted restriction are reused unchanged,
  with the geometry at the end of the step. The EB band is tagged where the
  boundary is now AND where it will be at the next regrid (look-ahead
  `regridEvery·dt`), so the body never reaches a coarse-fine seam. Gates: one
  level vs the single-grid solver **9.5e-7**; free stream on 3 subcycled
  levels, body crossing seams, regrid every 2 steps **2.0e-6**; closed box,
  3 levels, flow tagging (40–250 finest patches): mass drift **1.3e-8** over
  108 steps; entropy blob, base 32 + 1 level: L1(ρ) **2.69e-4** = uniform 64
  (2.69e-4) with 2432 cells instead of 4096 (uniform 32: 7.9e-4); shock piston,
  base 200 + 1 level: L1(ρ) **2.74e-3** = uniform 400, plateaus at **4e-5** of
  the jump. Not supported in this path: viscous wall (7), species, WENO, a body
  crossing a periodic seam.

  **Found on the way, fixed (`fix/amr-subcycle-ghost-interp`, gates
  `amr_uniform` CI CPU + `amr_uniform_gpu` CI GPU).** With `subcycle` +
  `reflux`, the fine ghosts of the 2nd substep (and of the later RK stages)
  were time-interpolated towards the LIVE coarse state, from which the reflux
  back-out had already removed the coarse flux (and to which the first fine
  flux had been added): the ghosts were off by O(dt·F/dx) along every
  coarse-fine seam and a uniform flow was not preserved. This was the upstream
  "precursor" seen on the train case with `tag_threshold = 0.02`. All six AMR
  classes (`Amr2`, `AmrML`, `AmrGpu`, `AmrGpuCut`, `AmrGpuML`, `AmrGpuMLCut`)
  now interpolate between the parent state at the start of its step and a copy
  taken at its end BEFORE any reflux (two-gas scalars included); CPU-side
  only, no Metal kernel touched. Gate: a density blob carried by a uniform
  flow at uniform pressure on periodic subcycled hierarchies, max deviation of
  (u, v, p) — before **2.2e-2 to 3.9e-2** on every class, after **4e-7 to
  1.5e-5** (`Amr2`, `AmrML` MUSCL / WENO5 / two-gas, `AmrGpu`, `AmrGpuML`
  MUSCL / WENO5; CPU/GPU lock-step gap ≤ 7e-6). Whole CI (CPU + GPU) and every
  `cutcell_*` gate unchanged: 47/47 PASS. `cases/train_tunnel.ini` rerun with
  `tag_threshold = 0.02`: upstream pressure exactly 1.0000 at t = 3, ~190
  patches (no runaway).

  **Increment 5 done** (`feature/cutcell-moving-gpu`, gate
  `cutcell_moving_gpu`, CI GPU): Metal port, `AmrGpuMLCut::bodiesAt`, checked
  against `AmrML` in lock-step. Seven new kernels in `cutcell.metal` (plain +
  pool): `mv_grad` (the static LSQ body, now reading the fluid fraction through
  a float view so it serves κ0 and κ1), `mv_flux_x/y`, `mv_du` (extensive rate
  + moving-wall flux), `mv_dc`, `mv_hybrid` (redistribution in gather form
  with the ownership mask — no scatter between siblings needed) and
  `mv_apply`. The CPU packs one 64-byte `MVMom` per cell and per (sub)step
  (`CutCell2DGpu::packMoving`: κ0, κ1, averaged apertures already closed, EB
  vector from their closure, wall velocity, both EB centroids, flags) and
  keeps what is sparse or geometric: `buildMoving`, ghosts, extension of the
  uncovered cells (`moving::extendWith`), hand-over of the covered ones
  (`moving::handOver`), sibling exchange of Dᶜ / gradients / `extra`. Unlike
  the static pool kernels, patch faces on a physical boundary use constant
  reconstruction, as on the CPU. Gates (GPU value | CPU/GPU gap): free stream,
  3 subcycled levels, O2 **1.6e-6** | 1.2e-6; closed box, 3 levels, flow
  tagging: mass drift **1.8e-8** over 108 steps | 3.6e-6, identical
  hierarchies; entropy blob, 2 levels: L1(ρ) O1 1.1590e-3 (CPU 1.1590e-3),
  O2 **2.6883e-4** (CPU 2.6882e-4) | 5e-7; shock piston, 2 levels: plateaus
  at **4e-5** of the jump | 2e-4. Also fixed here, on CPU and GPU: the
  conservative rate was coded as (M1/(κ1V) − U)/dt, which cancels κVU against
  itself and costs ε·U per cell and per step in fp32 even far from any body —
  invisible on power-of-two cell sizes, a steady mass drift otherwise (piston,
  h = 0.025: 6e-7 over 210 steps). Now Dᶜ = dU/(κ1V) + (κ0−κ1)/(κ1dt)·U,
  algebraically identical: **1.2e-8** on the same run. Known cost: the geometry of every patch is
  rebuilt on the CPU at every substep (polygon clipping) — to be measured on
  the tunnel case (6) before optimising (rebuild only the cells near a body).

  **Increment 6 done** (`feature/cutcell-moving-case`, gate
  `cutcell_moving_case`, CI GPU, plus `run cases/piston_moving.ini`): the
  declarative path. `[solid] velocity.N = u v` (and `ramp.N = T`, a C² start
  from rest) turn a region into a body in prescribed translation;
  `CaseDef::bodiesAt(t)` feeds `AmrML` / `AmrGpuMLCut` from `run.cpp`, which
  also limits dt to half a cell of wall travel and repaints the covered cells
  after every step (the flow tagging, the diagnostics and the output read
  them; without it the run depended on the output cadence). New cases
  `cases/piston_moving.ini` and `cases/train_tunnel_entry.ini` (train entering
  a tunnel in the ground frame: static rock + moving train, 6 regions).
  Gate: ramp law and rejected inputs; piston plateaus at **3.7e-5 / 4.3e-5**
  of the jump; tunnel entry at half resolution: pressure untouched (**0**)
  ahead of the first sound wave; across the moving nose, in the train frame,
  mass flow rate equal to **1.5e-5** between the section ahead and the
  annulus, and total enthalpy to **3.4e-4** of the kinetic energy gained;
  the wave ahead is a simple wave to **3e-4** of its rise. The
  plateau itself (dp/p0 = 0.0218 at half resolution, 0.0212 at full) sits 10 %
  below the ideal quasi-1D value 0.0237, which assumes the annulus exhausts at
  ambient pressure: here it sits at −0.3 % (2D portal, tail of the train close
  to it) — a property of the configuration, not of the scheme, hence not
  gated. Also specific to 2D planar: the train is a slab, so the air its nose
  displaces in front of the portal drives most of the wave into the tunnel
  before the nose enters (+1.8 % already when it reaches the portal).
  Fixed on the way: (1) the union of touching bodies added fluid fractions
  already rounded to fp32, leaving ~1e-8 of fluid in cells two bodies cover
  together; static, that is harmless, but a moving junction dragged cells of
  pure rounding noise (ρ = 0.18 in a Mach 0.25 flow, dt collapsing). The
  union is now summed in double and rounded once (`polygonsMoments`).
  (2) `AmrML` on a single level never built its cut geometry (`totalMass` is
  now the fluid mass when cut cells are on). (3) Cost of the per-substep
  geometry, on the tunnel case (77k base cells + 25 patches): 198 → 29 ms per
  base step (allocation-free fast path for cells no edge crosses, cells away
  from every swept edge keep their moments, t^n geometry reused from the
  previous step, rows in parallel), all gates bit-identical. The full case
  runs in 64 s (2151 steps, 2.8 Mcell-steps/s); what remains is CPU work
  proportional to the number of cells at every substep (packing, masks) and
  the GPU round trips — far from the 150 Mcell-steps/s of the static path.

  **Increment 7 done** (`feature/cutcell-moving-viscous`, gate
  `cutcell_moving_viscous`, CI CPU; viscous lock-step added to
  `cutcell_moving_gpu`): viscous flow around a moving body. `moving::rate`
  takes `mu`: Stokes + Fourier face fluxes through the averaged apertures, and
  a NO-SLIP adiabatic wall — traction mu (u − w)_t / d_n on the gas, relative
  to the wall velocity, plus the work of that traction, τ·w. Same kernels on
  Metal (`mv_flux_x/y`, `mv_du`; `mu`, `kT` in `MVP`). `run.cpp` accepts
  `mu > 0` with `velocity.N`. Gate, on Rayleigh's problem (wall sliding at
  0.05 c0, exact erfc profile, wall off the grid lines): free stream with
  μ > 0 **1.0e-6**; L1(u)/W at N = 32 / 64 / 128: sliding 7.0e-3 / 3.9e-3 /
  **1.9e-3**, sliding + advancing 7.0e-3 / 3.4e-3 / **2.0e-3**, sliding +
  retreating 6.1e-3 / 3.3e-3 / **1.8e-3** — the motion (cells covered and
  uncovered inside the boundary layer) costs nothing, and the order (~1) is
  that of the static wall shear; wall at rest: the moving path gives the
  static scheme back (2e-5, rounding); closed channel: dE = w·dPx to
  **1.5e-7** of the total energy at wall speeds 0.05 and 0.35 c0 (the work
  term); base 32 + 1 level: 3.8e-3 with 272 cells vs 1024. GPU: lock-step
  **2.4e-7** over the first 3 steps, L1 within 3 %.
  Found on the way, fixed: `AmrGpuMLCut` / `AmrGpuCut::maxStableDtAll`
  ignored the diffusion limit (static viscous cut cells on `hybrid` could be
  run above their stable step; CPU 5.0e-3 vs GPU 1.1e-2 on the gate).

  **Wall shear and noise along no-slip walls, fixed**
  (`fix/cutcell-wall-shear`; gates `cutcell_moving_viscous`,
  `cutcell_moving_gpu`, `cutcell_viscous` re-baselined). The first-order
  no-slip wall and the "noise along the wall" reported with increment 7 were
  four separate defects of the cut-cell scheme, static path included:
  1. **Wall shear.** The traction divided the velocity extrapolated TO the
     wall by the centre-to-wall distance, which shifts the wall by up to half
     a cell (measured on Rayleigh: u_cut/u_next = 0.484 against the 0.481 this
     predicts, exact 0.317). It now takes the velocity at a probe point inside
     the fluid, at the distance it divides by (`wallProbeDistance`; CPU static
     O1/O2, `moving::rate`, kernels `cc_dc_o2`, `mv_du`).
  2. **Limiter.** Barth–Jespersen with an exact bound flips between 0 and 1
     on the last bit wherever a field is invariant along one direction: this
     was the noise (±1–2 % of the wall speed), not an instability of the
     wall. It now has a tolerance of a few tens of ulp — relative to the
     smaller bound for ρ and p (positivity next to a vacuum, checked on the
     Mach 2 cylinder start-up), to the signal speed for the velocities.
  3. **Base-grid gradient ghosts** stayed zero: the viscous tangential
     derivatives were halved on every face of the domain boundary. Now the
     periodic image, otherwise the nearest interior cell (same fallback for
     patch ghosts without a sibling, viscous runs only).
  4. **Base-grid redistribution, periodic in x**: the edge columns averaged
     over ghosts holding D^c = 0 and lost what they shed there. The ghost
     columns now hold their periodic image (static and moving paths, CPU and
     GPU). Non-periodic edges are unchanged (nothing shed across them).
  Rayleigh, L1(u)/W at N = 128, before → after: sliding 1.9e-3 → **3.1e-5**
  (order 2.2), advancing 2.0e-3 → **1.3e-4** (2.1), retreating 1.8e-3 →
  **1.4e-4** (1.9); variation along the wall **0** (new check); moving path
  vs static path 2e-5 → 1.7e-6. `cutcell_viscous`: 2.7e-3 → 8.6e-4 at N = 96,
  order 1.53 → 1.84. CPU/GPU lock-step: viscous Rayleigh over the WHOLE run
  1.9e-4 → **6e-7**, shock piston 2.9e-4 → **3.5e-6** (the limiter flips were
  what separated the two). Thresholds tightened accordingly. Whole CI + every
  `cutcell_*` gate: 50/50 PASS.

  **Throughput of the moving path** (`perf/cutcell-moving-throughput`; gates
  `cutcell_poly` CI CPU, `cutcell_moving_case` CI GPU). Profile of
  `train_tunnel_entry.ini` (960×80, 2 levels, 5.4 Mcell-steps/s): 55 % in GPU
  synchronisations (4 command buffers per level stage, ~0.3 ms each whatever
  the grid size), 30 % in the CPU geometry of the step. Three changes, results
  bit for bit unchanged (output files compared):
  - **One command buffer per level stage.** The ghost exchanges of the
    gradients and of D^c run on the GPU (kernel `mv_copy` on index maps built
    when the hierarchy changes), U^n is restored by a blit, and the stage is
    flushed only where the CPU has work: extension of uncovered cells,
    hand-over of covered ones — known beforehand from the geometry, ~6 % of
    the stages. 4 synchronisations per stage → **1.14**.
  - **No geometry where nothing moves.** A unit (base grid, patch) the swept
    box of the bodies does not reach keeps its packed geometry: no build, no
    pack (34 % of the units on the tunnel case). Elsewhere `buildMoving`
    recomputes only the window the bodies sweep and copies the rest from the
    known t^n geometry, and the pack is rewritten only where a body is or
    just was.
  - **No allocation per cell** in the polygon clipping (per-thread scratch).
  `train_tunnel_entry.ini`, 2151 steps: 33.1 s → **14.6 s** (5.4 → 12.2
  Mcell-steps/s); at double resolution 9.4 → 15.7. Gates: windowed build ==
  full build bit for bit over 192 steps; on the tunnel case, GPU
  synchronisations per level stage < 1.5 and share of units advanced without
  geometry > 20 % (counters, deterministic — not timings). `AmrML` (CPU
  reference) only gets the windowed build.

  **State ghosts between the two stages on the GPU**
  (`perf/cutcell-moving-gpu-ghosts`; gate `cutcell_moving_case` CI GPU). The
  predictor's ghosts were filled by the CPU, which cut every 2nd-order level
  step into two command buffers. They are now filled by three GPU passes, in
  the order of the CPU fill: sibling-owned ghosts (kernel `mv_copy`),
  coarse-fine ghosts (`mv_put`: they only depend on the parent level, so the
  CPU prolongs them BEFORE the step), physical conditions (`mv_copy_s`, copy
  with component signs). The physical conditions are opaque callbacks: the
  maps are derived by probing them on grids of tags, which sorts each ghost
  into copy of a cell (transmissive, reflective, no-slip, periodic; chains
  resolved to the source cell) or value independent of the content (inflow,
  analytic: evaluated by the CPU before the step). A probe cannot prove a
  condition is a copy for every state (a back pressure is one when
  supersonic — the first version of the gate caught exactly that), so the
  caller vouches for it: `AmrGpuMLCut::ghostsCopyOrData`, set by `run` from
  `CaseDef::ghostsCopyOrData()` (false with back pressure, reservoir, or a
  reflective wall under gravity: the CPU fill is kept). The stage-1 flux
  registers are saved by a blit. A level step is then ONE synchronisation
  for its two stages, unless cells are uncovered or covered: 1.14
  synchronisations per stage → **0.64**. Results bit for bit unchanged
  (output files of the tunnel case compared).
  Gates (`cutcell_moving_case`): GPU fill == CPU fill bit for bit on 3
  subcycled levels with inflow / reflective / no-slip / transmissive sides
  (0 cell differs out of 7232 after 50 steps); with a back-pressure side the
  fill stays on the CPU; tunnel case: synchronisations per stage < 0.8, no
  CPU fill. `train_tunnel_entry.ini`: 14.6 s → **13.0 s** (12.2 → 13.7
  Mcell-steps/s), double resolution 15.7 → 17.7: a modest gain. Where the rest
  goes (sampling): 46 % waiting for the GPU, 24 % geometry of the cells
  along the bodies, 10 % CPU copies.

  **What the GPU wait is made of** (measured afterwards from the command
  buffers' GPU timestamps; nothing changed in the code). It is NOT the number
  of small dispatches, as first written here. Per synchronisation, base grid
  (83k cells): 1.56 ms, of which 1.04 ms of GPU execution and 0.52 ms of
  latency (start + wake-up); patches: 0.38 ms, of which 0.13 ms of execution.
  The base grid is real compute: 14 passes per step at ~74 µs each (fluxes
  186 µs per stage, gradients 130, update 133, divergence 69), against a
  fixed cost of ~10 µs per pass (seen on the patches). Over the run: ~3.3 s
  of GPU execution and ~2.6 s of latency out of 13 s. Tried and dropped: one
  compute encoder for all the passes of a batch (no gain), busy-waiting
  instead of `waitUntilCompleted` (slower, 15.9 s). Merging passes would
  save ~4 % and could change the bits (fp contraction across merged
  kernels). The largest item left is the CPU geometry (~24 %): every cell of
  the bodies' bounding box is rebuilt each step, including the fully covered
  interior, where only the cells near the moving edges change. Throughput
  work stopped here.

  **CPU side of a moving run on many patches** (`perf/cutcell-moving-cpu`;
  no new gate: results bit for bit unchanged, covered by the lock-step gates
  of the moving path). Profile of the two-gas viscous rocket
  (`rocket_exhaust.ini`, 320×400, 2 levels, up to 736 patches, 7.2
  Mcell-steps/s): 38 % waiting for the GPU, the rest on ONE core — geometry
  of the step 14 %, coarse-fine ghosts 9.5 %, time step 4 %, loads on the
  bodies 3.6 %, and ~12 % in Objective-C calls asking Metal for the address
  of a shared buffer at every ghost cell. Three changes:
  - **Buffer addresses read once per fill** (`refreshBases_`, used by
    `parentVal_`), and the coarse-fine fill of the patches in parallel (the
    ghosts of a patch read interior cells of its siblings and the parent
    level only; the physical conditions stay in sequence).
  - **Geometry of the patches in parallel**: build, injection cells,
    ownership map and pack of each unit of a level are independent.
  - **Time step and loads in parallel.** The time step is a maximum: exact
    in any order. The loads are sums: the wall terms are collected grid by
    grid in parallel, then added in the order of the sequential sweep
    (`bodydetail::WallTerm`), so the trajectory of a free body keeps its
    bits. Flux average and zeroing of `extra` per patch in parallel too.
  Measured (output files and trajectory log compared byte for byte, 2 and 3
  levels): `rocket_exhaust.ini` 418.6 s → **292.1 s** (7.2 → 10.4
  Mcell-steps/s); the first 0.6 time units on 2 levels 39.2 → 29.0 s, the
  first 0.3 on 3 levels 108.9 → 65.5 s. What is left on the main thread:
  49 % waiting for the GPU (two thirds of it behind the mid-stage
  synchronisations of the injection and of the covered and uncovered
  cells), 18 % in the CPU part of the level step, 9 % geometry of the base
  grid. Ceiling without rewriting the kernels: ~20 Mcell-steps/s. Tried and
  dropped (no measurable gain): the per-patch copies of U^n and of the
  time-interpolation states in parallel.

  **Injection of a moving body on the GPU** (`perf/cutcell-inject-gpu`; gate
  `cutcell_inject_moving_gpu` extended, CI GPU). The correction of the
  injecting cells was done by the CPU between the GPU rate and the update:
  one synchronisation per stage on every level where something blows.
  Measured first on the rocket up to t = 1.5 (5647 steps, 110.0 s): 22588
  of these synchronisations, 39.6 s of waiting, of which 29.1 s are the GPU
  computing the rate (work that stays) and ~10 s the price of cutting the
  batch — the gain to expect was therefore ~10 %, not the 39.6 s.
  - Kernels `mv_inject` / `mv_inject_g` (one and two gases), mirror of
    `moving::injectWith` / `injectGWith`, over the list of injecting cells
    of the level. The CPU packs one record per cell and per step
    (`packInject`: injecting vector, what is left of the wall, rotation of
    the injected velocity, in the double-precision arithmetic of the CPU
    code); everything else is read in the geometry record already there.
    One list for both stages.
  - The CPU correction stays as the reference (`injectOnCpu`) and as the
    fallback when a cell is listed twice (two pieces in one cell: the
    kernel would write it from two threads).
  Gate (6 cases, 3 subcycled levels): kernel against the CPU correction of
  the same class 2.5e-6 at worst over the run (gate 1e-5), same hierarchy,
  one synchronisation less per stage (0.50–0.65 against 1.50–1.65);
  lock-step on `AmrML` unchanged (3.6e-6 at worst, gates 1e-5 / 1e-4); two
  gases: `body_species_gpu` (4.7e-7 on the blowing box). Measured:
  `rocket_exhaust.ini` 292.1 s → **273.4 s** (10.4 → 11.1 Mcell-steps/s);
  trajectory at t = 3: y 1.0904087 against 1.0904089, vy 0.7829138 against
  0.7829139. A level step is now one batch, plus one synchronisation when
  cells are covered or uncovered. What limits the throughput next is no
  longer the synchronisations: the GPU itself computes during ~40 % of the
  run, and the CPU waits for it instead of preparing the next step.

  **Rocket with a realistic exhaust, subcycled**
  (`feature/rocket-exhaust-case`; case `cases/rocket_exhaust.ini`, checked
  by `run --check` in CI). The free lift-off of `rocket_twogas.ini` with an
  exhaust that has its own viscosity, Prandtl number and gas constant
  (jet Reynolds number 320 on the nozzle width, cell Reynolds number 10 on
  the fine level). It is the case the throughput entries above were
  measured on, so far run from an untracked file WITHOUT subcycling
  (`amr.subcycle` defaults to false): the base grid, 60 % of the cells
  computed, was taking the small time step of the fine level. Profile up to
  t = 1.5 (102.0 s): base grid 25.0 s of GPU and 12.5 s of geometry, fine
  level 19.9 s and 4.7 s. Measured up to t = 1.5:
  - `amr.subcycle = true`: 71.8 s (−30 %), y 0.246492 against 0.246394;
  - base 160×200 and 3 levels, same fine cell, subcycled: 63.8 s (−37 %),
    y 0.246699, but the far field left unrefined is twice as coarse — not
    kept.
  The case is committed subcycled: 6031 base steps in **208.0 s** against
  12051 in 273.4 s; at t = 3, y 1.09068 against 1.09041 and vy 0.78309
  against 0.78291 (0.025 %). Mcell-steps/s drops (11.1 → 7.3) while the run
  is faster: that figure rewards computing many easy cells, the time to
  reach t_end is the one to compare. Left: the geometry of the base grid
  copies the whole grid at every step where the body only reaches a small
  window (~5 % of the main thread).

  **Geometry of the base grid kept from step to step**
  (`perf/cutcell-base-geometry`; gate `cutcell_poly` extended, CI CPU).
  `buildMoving` already rebuilt only the cells the bodies sweep, but started
  by copying the whole grid three times (g0, g1 and the averaged apertures):
  2.2 ms per step on the 320×400 base of the rocket. The base grid now keeps
  its MovingGeometry: `buildMoving(..., reuse)` takes it over and writes the
  swept window only, `cutcell::commitMoving` brings it back to rest on the
  new geometry at the end of the step (same window). Walls with a thermal
  option, whose marks are not confined to the window, and the first step
  still copy whole grids. Patches keep the previous path (small grids,
  built in parallel). Dropped whenever the base geometry is written from
  elsewhere (initial build, restart).
  Gate: reused against rebuilt over 192 steps, a body at rest next to the
  moving one, without and with a thermal option: 0 difference (moments, wall
  velocity, thermal marks, counts, geometry of the grid), every step but
  the first in place. `rocket_exhaust.ini`: output files and trajectory log
  byte for byte the same (1725 files up to t = 1.5), 208.0 s → **192.5 s**.

  **Rocket at Reynolds 1300** (`feature/rocket-re1300-case`; case
  `cases/rocket_exhaust_re1300.ini`, checked by `run --check` in CI).
  `rocket_exhaust.ini` with the viscosities divided by 4, one more level
  (1280 x 1600 at the finest, cell Reynolds number 20 instead of 10) and
  `scheme = weno5`. Run in both schemes to t = 3:
  - cost: WENO5 4592 base steps in 897 s, up to 3170 patches; MUSCL 797 s,
    up to 2473 patches. WENO5 is 12.5 % dearer, through the 28 % more
    patches its finer structures tag (0 to 3 % on the cases where both
    schemes refine alike). Profile of the 3-level run (sampled): the GPU
    kernels are about 42 % of the wall time, the CPU side is spread
    (geometry of the patches 8 %, ghosts 8 %, regrid 5 %), no single lever;
  - global figures identical: thrust 2.4886 against 2.4881, y 1.0908
    against 1.0909 and vy 0.7834 against 0.7831 at t = 3;
  - the plume differs, unlike at Reynolds 320 where both schemes give the
    same field: at t = 3 the interface of the exhaust is 41 % longer and
    9 % thinner with WENO5, the mean schlieren 23 % higher; pressure peak
    under the nozzle 1.12 against 1.03 at t = 2.4; the correlation of the
    two exhaust fields falls from 0.95 at t = 1.6 to 0.87 at t = 3;
  - reference on 4 levels (`chore/rocket-re1300-reference`; the case with
    `amr.levels = 4`, WENO5, 2560 x 3200 at the finest): 7578 base steps
    in 8546 s (2 h 22), up to 10553 patches; y 1.0912 at t = 3, thrust
    2.488. Mean gap to it of the two 3-level runs, WENO5 against MUSCL:
    exhaust fraction 0.012 / 0.021 at t = 1.6, 0.030 / 0.037 at t = 2.4,
    0.050 / 0.061 at t = 3; pressure 0.013 / 0.027, 0.030 / 0.053, 0.053 /
    0.086; correlation of the plume at t = 3: 0.88 / 0.84; pressure peak
    under the nozzle at t = 2.4: 1.14 for the reference, 1.12 and 1.03.
    WENO5 on 3 levels is the closer at every time, by 1.2 to 2.2;
  - run on 5 levels (`chore/rocket-re1300-five-levels`; `amr.levels = 5`,
    WENO5, 5120 x 6400 at the finest): 15104 base steps in 12 h 40, up to
    27476 patches, 6.9 GB of GPU pools, 7.5 GB wired at most on a machine
    of 16 GB. It needed PR #91 (pools sized to the patches), #92 (area of a
    polygon in a cell) and was the occasion of #93 and #94. Same measures
    as above, all fields sampled on 1280 x 1600 (area average):
    - the motion is converged: y at t = 3 1.0908 / 1.0912 / 1.0914 on 3 /
      4 / 5 levels (MUSCL 3 levels: 1.0909), vy 0.7834 / 0.7836 / 0.7836,
      thrust 2.4048 / 2.4049 / 2.4038;
    - the fields are not, point by point. Mean gap 4 -> 5 levels against
      3 -> 4 (WENO5): exhaust fraction 0.0087 / 0.0116 at t = 1.6, 0.0260 /
      0.0296 at t = 2.4, 0.0473 / 0.0500 at t = 3; pressure 0.0097 / 0.0126,
      0.0258 / 0.0294, 0.0399 / 0.0526. A ratio of 0.75 to 0.95 per level,
      where a converging scheme would give 0.5 or less: the large
      structures agree (correlation of the plume 4 / 5 levels 0.98 at
      t = 1.6, 0.89 at t = 3), the small ones of the shear layers are those
      of an unsteady flow and differ from one grid to the next;
    - the ranking holds against the 5 levels, at every time: gap of the
      exhaust fraction at t = 3 0.047 (4 levels), 0.062 (WENO5 3 levels),
      0.068 (MUSCL 3 levels); pressure 0.040, 0.069, 0.097;
    - interface of the exhaust at t = 3: length 16358 / 23898 / 28207
      (+46 %, +18 %), thickness 14.1 / 7.4 / 5.4 cells of the sampling grid:
      it still follows the cell size; pressure peak under the nozzle at
      t = 2.4: 1.125 / 1.140 / 1.118;
    - exhaust mass in the domain at t = 3, for 1.2517 blown in each run:
      0.788 (MUSCL 3), 0.900 (WENO5 3), 0.928 (4), 0.964 (5); at t = 1.6,
      before the plume reaches the open sides, 0.667 in the four runs for
      0.664 blown. The gap "seen, not explained" below is therefore what
      has left through the open sides, which depends on how far the plume
      has spread: the more diffusive the run, the more has left. It is not
      converged either (+0.028, then +0.036);
    - total mass in the domain (sampled): 27.26 at t = 1.6 and 25.75 at
      t = 3 on 5 levels, within 0.9 % of the three other runs at each time:
      the "mass drift" the runner prints (8e-2 to 1e-1) is the air the
      blast pushes out of an open domain, not a conservation error; the
      figure of the 5-level run is taken from its restart at t = 1.13 and
      does not compare with the others.
    Found on the way, not fixed: a restart keeps the last line of
    `_body.csv` when the run that wrote it was stopped in the middle of it
    (one line of one field, here `1.1`).
  - limits of that conclusion: neither run is converged (unsteady flow,
    the gap to the reference grows with time); the reference is itself
    WENO5 (no MUSCL run on 4 levels); the thickness of the interfaces
    halves with each level (4.9 cells of the 3-level grid against 9.0 at
    t = 1.6), as the model has no diffusion of one gas into the other;
  - seen, not explained: exhaust mass left in the domain at t = 3 (sampled
    integral): 0.79 with MUSCL, 0.90 with WENO5, 0.93 for the reference,
    for the same mass blown. To be confirmed before reading anything in it.

  **Rocket with an over-expanded jet** (`feature/rocket-overexpanded-case`;
  case `cases/rocket_overexpanded.ini`, checked by `run --check` in CI).
  `rocket_exhaust.ini` with the exhaust leaving at half the ambient pressure,
  as an engine at sea level (Mach 4.5 at the exit, 1.6 times the ambient
  temperature). 4785 base steps in 160.3 s; at t = 3, y 1.0154 and vy
  0.7324 (1.0907 and 0.7831 adapted). Checked against what is expected:
  - thrust: the pressure deficit on the exit area takes 0.10 off; measured
    2.394 against 2.484 on average for t > 0.5 (0.091 less), same mass rate
    0.4200 = rho u a;
  - jet: on the axis at t = 2.4 the pressure climbs from 0.50 to 1.43 and
    the density from 0.35 to 0.80 about 1.5 nozzle widths below the exit,
    then both fall back before the deflector. ONE shock cell, not a train:
    at Reynolds 320 and with the deflector 5 widths below, the following
    cells do not form. The adapted jet stays within 5 % of the ambient
    pressure on the same line.

  **Cost of the moving path on many patches** (`perf/moving-path-cost`; no
  new gate: results bit for bit unchanged, covered by the lock-step gates of
  the moving path). Profile of `rocket_exhaust_re1300.ini` (3 levels,
  WENO5, two gases, 2431 patches) over 150 base steps from t = 2, 37.1 s:
  45 % waiting for the GPU; 15 % in the hand-over of the cells the bodies
  cover, of which 11 % sweeping the ghosts of EVERY patch for what a few
  patches near the body hold; 6 % coarse-fine ghost values of the stage and
  3 % copies of U^n, both on one core. On the GPU every kernel costs the
  same whatever it computes (the redistribution as much as the WENO5
  fluxes): the passes are bound by the memory they read, and the 64-byte
  record of the moments is half of it (a kernel without it: 1.35 → 0.68 s).
  Changes:
  - **Hand-over**: only the units where a cell was handed over are swept
    for their ghosts (the others hold zeros); zeroing in parallel.
  - **Stage ghosts and copies of U^n in parallel** (the prolonged values
    read the parent level only).
  - **Fewer GPU passes with two gases**: `mv_dc_g` gives D^c of the state
    and of the scalars in one pass (two before); `mv_happly_g` does both
    redistributions and the update in one pass (three before), the same
    operations in the same order. The fluxes of the first stage are written
    straight into their own buffers (`mvRatePhase(keep)`) instead of being
    copied there.
  - **Flags of the cells in a buffer of their own** (`mvFlags`, 4 bytes),
    with `MV_UNIT` where the record is exactly the one of a whole fluid cell
    that nothing touches: the kernels take its values without reading the
    record (`mvK0`, `mvLoad`, ... in `cutcell.metal`). The record stays
    complete and is read wherever the bit is not set.
  Measured, output files and trajectory log compared byte for byte with
  `main`: the 150 steps 37.1 → **22.4 s**, in order 29.7 (CPU side), 28.0
  (update in one pass), 27.0 (D^c in one pass, no copy of the fluxes), 22.4
  (flags). The whole case to t = 3: 897 → **565 s** (3.1 → 5.0
  Mcell-steps/s), same 4592 steps and 3170 patches, same trajectory file.
  Also compared byte for byte over 60 steps: `piston_moving`,
  `hot_moving_body` (one gas, two gases, two fluids), `rocket_tilt`,
  `rocket_liftoff`, `rocket_twogas` (MUSCL and WENO5), `rocket_overexpanded`,
  `train_tunnel_entry`, `rocket_exhaust`; restart of `rocket_twogas.ini`
  and of `rocket_exhaust_re1300.ini` identical.
  What is left of the 22.4 s: 38 % GPU time (plus 8 % in its 2700
  synchronisations), geometry of the step 8 %, average of the fluxes of the
  registers 6 %, restriction 5.5 %, regrid 5 %. Not done: the one-gas
  kernels keep their separate passes and the one-gas gradient still reads
  the record; the blit of U^n back before the second stage.

  **A wall the case puts on a grid line is on it**
  (`fix/geometry-double-lattice`; gate `casedef_test` 11). Taken up as "the
  moving path takes 27 % more steps than the static one" on
  `ogive_cutcell_weno5.ini`. Neither the path nor its time step: one cell
  bounded the step, at the corner of the flare, with a volume fraction of
  1.5e-5, whose velocity went from 2.28 to 4.53 and density from 0.94 to
  0.45 during the run (flux redistribution ties the state of such a cell
  to the flow by its volume only), the step falling with it. That cell is
  one of a row along the wall y = 0.6: the grids hold their origin and
  cell size in fp32, so the line 60 sits at 60 * Real(0.01) =
  0.59999999, and the vertices went through fp32 too (0.60000002): the
  wall was 3.7e-8 off the line and left a row of slivers. Along every wall
  a case puts on a grid line.
  - the geometry is now built in double from the numbers of the case file:
    `CaseDef::lattice()` (origin, cell size) given to the four cut-cell
    classes (`lattice`, `geoLattice()`), vertices and shapes of `[solid]`
    kept in double (`Region::pd`, `numD_`). No tolerance changed. A driver
    that builds a class itself keeps the lattice of its fp32 grid.
  - gate: rect, triangle and polygon with walls on grid lines, cells of 3
    levels: 0 sliver (volume fraction below 1e-3) on the lattice of the
    case, 956 on the one of the fp32 grid.
  - `ogive_cutcell_weno5.ini`: 1938 base steps in 19.8 s against 2499 in
    27.6 s (-22 % of steps, -28 % of time); density in [1.110, 3.574]
    against [0.942, 4.906], the extremes being those of the slivers. With
    `scheme = muscl` on the static cut cells: 1934 steps against 1971,
    density minimum 1.111 against 0.921.
  - `rocket_exhaust_re1300.ini`, 1500 steps on 3 levels: no gain (t =
    0.96300 against 0.96252, 88.6 s against 88.3 s); altitude within
    4e-5, velocity 1e-5, thrust 1.6e-4, mass 1.5e-6 (relative). Every
    cut-cell case of the runner changes at that level: its geometry is no
    longer the same to the last digits.
  - not done: the state of a sliver that a body does leave (a wall 1e-5
    of a cell off a line, on purpose or by motion) is still only tied to
    the flow by its volume; it still bounds the time step.

  **WENO5 around bodies at rest in one gas**
  (`feature/weno-static-cutcell`; gates `weno_bodies` gate 1b CI CPU,
  `restart_check.sh cases/ogive_cutcell_weno5.ini` hybrid and cpu CI GPU;
  case `cases/ogive_cutcell_weno5.ini`). `scheme = weno5` was refused with
  a cut-cell body at rest in one gas. No new scheme: the runner sends such
  a case through the moving cut-cell path with bodies that do not move, as
  it already did with two gases (`bodyPath` in `run.cpp`): WENO5 on the
  faces whose six cells along the normal are whole fluid cells, the
  2nd-order scheme next to the body.
  - accuracy (`weno_bodies` gate 1b, vortex at rest next to a body at
    rest, exact solution): L1(rho) 1.80e-3 / 1.56e-4 / 3.73e-5 at 32 / 64 /
    128 cells against 7.15e-3 / 2.43e-3 / 4.83e-4, i.e. 15.6 and 12.9 times
    lower at 64 and 128; order 2.06 (time integration of order 2, as for
    the moving body);
  - through the runner: restart of the case identical byte for byte, on
    `hybrid` and on `cpu`;
  - Mach 2 ogive on 3 levels at t = 0.6, against `scheme = muscl` on the
    static cut cells: same shocks, density peak at the nose 3.709 against
    3.724, mean gap on the density 0.005, the waves of the facets of the
    nose carried further; GPU against CPU: mean gap 2.5e-4. 2499 base steps
    in 28 s (1971 steps in 29 s with `muscl`), 272 s on `cpu`;
  - limits: the bodies as polygons (`rect`, `triangle`, `polygon`); a
    `circle` or a `halfplane` region, and staircase bodies, keep
    `scheme = muscl` (refused with a message that says so). The static
    cut-cell scheme itself (`CutCell2D`, `AmrGpuCut`) has no WENO5: a
    2-level single-gas case with `weno5` runs on the multi-level classes.
    Not measured: why the moving path takes 27 % more steps than the
    static one on this case.

  **init no longer refines every edge of every patch**
  (`fix/init-ghost-tagging`; gates `ml_amr` gate 4, `mlgpu_amr`, and
  `cutcell_moving_gpu`, "init on 4 levels"). Taken up as "the pools never
  shrink": after init the 5-level rocket held 17916 slots (4069 MB) for a
  hierarchy of 2644 patches. The pools were not the cause. `init` builds
  the levels one pass at a time, each pass tagging from the patches of the
  one before, whose ghosts were still at zero: every edge of every patch
  showed a jump and was refined, on every level from the third (16458
  patches at init; the first regrid of the run removed them, the slots
  stayed). `AmrML`, `AmrGpuML` and `AmrGpuMLCut` now fill the ghosts (base
  and patches) at the end of each pass.
  - 5-level rocket after 3 steps: 1602 patches and 465 MB of pools
    (2048 slots) against 2644 and 4069 MB; 3 levels over 300 steps: peak
    of 460 patches against 756, 174 MB against 233, trajectory unchanged
    to the 9 digits of the log.
  - gates, patches after init against those a regrid gives once a short
    step has filled the ghosts (ratio, gate < 1.1), and the same numbers
    as the CPU class: Sod on 4 levels, `AmrML`, 28 / 28 (164 / 28, ratio
    5.86, before); DMR on 4 levels, `AmrGpuML`, 38 / 38 (124 / 38, 3.26);
    moving blob on 4 levels, `AmrGpuMLCut`, 134 / 134 (720 / 134, 5.37).
  - `bc_open_gpu` required the CPU and GPU classes to hold the same number
    of patches at every step, while they agree to 1e-6 and not bit for
    bit: a cell next to the tagging threshold can be tagged on one side
    only. It held at the threshold of the gate by chance: on `main`, 4 of
    6 thresholds within 5 % of it fail. With the new initial hierarchy it
    failed (163 patches against 165 at step 104, states within 2.7e-5).
    The gate now measures the gap (patches within 5 %; measured 0, 1.2, 0,
    0 %) and keeps its 1e-4 on the states.
  The pools still never shrink: with the hierarchy of init right, nothing
  measured asks for it (30426 slots for a peak of 27476 patches at 5
  levels, the patches growing all along the run).

  **One set of thresholds on the volume of a cell**
  (`fix/geometry-thresholds`; gate `cutcell_poly`, "box with walls 2e-7
  of a cell off the grid"). "Covered" was a volume at or below 1e-9, written
  out in some fifty places (solvers, AMR classes, forces, backend); the
  counters of a Geometry (`nFull`, `nCovered`, `nCut`) used 1e-6 on both
  sides, and the cells left out of the time step (PR #94) a volume of 0.
  `geometry/CutCell.hpp` now holds `kTiny`, `kTinyD`, `kWenoFull`,
  `kTagMargin`, `isCovered`, `isFull`, and every consumer reads them
  (`TINY` and `WENO_FULL` of the shader mirror them).
  - the counters follow the classes of the solver. Gate: a box whose
    walls are 2e-7 of a cell off the grid; 32 slivers and 98 nearly full
    cells, which the solver works on and the counters called covered and
    full: gap between counters and classes 0 (130 before);
  - the time step leaves out `isCovered` cells, as the scheme freezes them;
  - no result changes: the 150 steps of the 3-level rocket and 60 steps of
    7 cases (`rocket_twogas`, `rocket_tilt`, `cylinder_cutcell`,
    `jet_cutcell`, `ogive_cutcell`, `train_tunnel_cutcell`, `wedge`) are
    identical byte for byte.
  Found, and left as it is: the refinement tags a cell as cut with a
  margin of 1e-6 (`kTagMargin`), which is not the class of the solver. The
  cell along a wall on a grid line is cut for the solver (a volume one ulp
  below 1) and not tagged: such a wall is not refined for itself, an
  oblique one is. Tagging it was tried: `cutcell_inject` goes from 62 to
  100 finest patches on 3 levels and its pressure departure at ignition
  from 0.074 to 0.23 (threshold 0.2). A change of behaviour for every case
  with an aligned wall, to be decided for itself.

  **A long run can be followed, and its body log survives a stop**
  (`fix/run-log-restart`; gate `tools/restart_check.sh`, hardened). Three
  defects of the runner, met on the 5-level run:
  - its output was buffered when redirected to a file: nothing of a run
    in the background showed before its end (0 byte after 8 s, 426 now).
    `stdout` is written a line at a time, and each frame prints a line
    (time, step, patches, wall clock);
  - `_body.csv` was buffered too: a run that was stopped left a last line
    cut in the middle, and the restart kept it when what was left of its
    time read as an earlier one (`1.1` for `1.163...`). The log is written
    a line at a time, and the restart drops a line without its end or its
    13 fields;
  - the restart lost the line of the step of the checkpoint when its
    time, written on 9 digits, had been rounded up: it was compared with
    the exact time, within 1e-12. Found by the hardened gate; compared now
    with the time as the log writes it.
  Gate: `restart_check.sh` compared the last N lines of the body log,
  from a restart that found no log. The restarted run now finds the log a
  stopped run leaves (the lines up to the checkpoint, three more past it,
  and the first 3 characters of a fourth) and the whole file must be the
  one of the run in one go, byte for byte. FAIL with the runner of `main`,
  PASS on the 6 cases of the CI and on `rocket_exhaust_re1300.ini`.

  **The cells a body covers do not bound the time step**
  (`fix/dt-covered-cells`; gate `cutcell_moving_gpu`, "covered cells at
  the floor of density"). The stable step was taken over every cell of
  every grid, those in the bodies included, whose state is whatever was
  left there. With a viscosity, one such cell at the floor of density
  brings mu / rho, hence dt, to zero: this is what turned the cells of
  rounding noise of the 5-level run (fixed at their source in the entry
  below) into a run that stood still without a message. `maxStableDt` and
  `maxStableDtY` take a `skip(i, j)`; `Amr2`, `AmrML`, `AmrGpuCut` and
  `AmrGpuMLCut` give it the cells of zero volume of their geometry.
  Gate: the viscous blob on 2 levels, CPU and GPU; the 68 covered cells
  are given the floor of density and a velocity of 1e3: the stable dt
  stays 7.009806e-3 on both (2.5e-12 before). On the 150 steps of the
  3-level case the output and the trajectory are identical byte for byte:
  the covered cells, repainted with the ambient state at rest, did not
  bound its step.

  **The status of every GPU command buffer is read**
  (`fix/gpu-command-status`; gate `gpu_oom`, by hand, and a CI line). PR
  #91 stopped the run when the GPU gave up a command buffer of the moving
  path; the 27 other waits of the solvers (`Euler2DGpu`, `AmrGpu`,
  `AmrGpuML`, the static cut path, the rest of `CutCell2DGpu`) still
  waited without reading the status, with the same silent wrong state at
  stake. All 29 now go through `MetalContext::wait`, which throws with the
  reason Metal gives.
  - Gate `gpu_oom` (compiled, run by hand: it asks for more memory than
    the machine has): a command buffer filling 4 buffers of 1 MB completes;
    one filling 17 buffers of 1 GB (1.5 times the working set of the
    device, 10.7 GB) is stopped, "Insufficient Memory
    (kIOGPUCommandBufferCallbackErrorOutOfMemory)".
  - CI (CPU suite): no `waitUntilCompleted` outside `MetalContext.hpp`
    (0 counted), so a new command buffer cannot be waited for unchecked.
  No cost: 19.1 to 19.5 s the 150 steps of the 3-level case, against 19.0 to
  19.2 s before (three runs, within the spread between runs).

  **Area of a polygon in a cell, from a corner of the cell**
  (`fix/cut-area-roundoff`; gate `cutcell_poly`, "ogive on cells of
  1/1280"). `polygonBoxArea` and `polygonQuadArea` summed the shoelace
  products of absolute coordinates: they cancel to eps x y, which a cell of
  1/1280 at x, y ~ 2 sees as a few 1e-9 of its area, above the 1e-9 under
  which `roundMoments` covers a cell. On the 5th level of
  `rocket_exhaust_re1300.ini` cells deep in the body kept a volume of
  rounding noise: alive, with no open face, their state drifted (the
  runner repaints them at each step, it drifted again), reached the floor
  of density at step 24, and the viscous limit mu / rho brought dt to
  1e-10: the run stood still at t = 0.0477. Four levels are under the
  threshold (cells 4 times larger), which is why nothing showed before.
  The sums are now taken from a corner of the cell (of the quadrilateral).
  Gate: the ogive on the cells of 5 levels, at its place and carried 100
  units away with its grid: cells with a volume and four closed faces 0 and
  0 (621 and 9046 before), largest change of a volume when carried 1.9e-9
  (3.3e-6 before). The 5-level case then goes past t = 0.0477 (40 steps,
  no cell out of bounds). The volumes change in their last bits, so the
  results of the cases with polygons are no longer those of before bit for
  bit: on the 150 steps of the 3-level case, same hierarchy, trajectory
  within 5e-8 relative, fields within 5e-4 (a turbulent jet amplifies the
  last bit). CPU and GPU share the geometry and stay locked.

  **Pools of the levels sized to their patches** (`fix/cut-pool-capacity`;
  gate `cutcell_moving_gpu`, "pools that grow"). `AmrGpuMLCut` gave the
  pool of each level a slot for every patch the domain could hold: at 5
  levels on `rocket_exhaust_re1300.ini`, 170 500 slots and 36 GB for a
  few thousand patches, on a machine of 16 GB. The GPU then gave up its
  command buffers (out of memory), nothing read their status, and the run
  went on with a wrong state: 5994 patches after 2 steps where 1780 are
  due, in 106 s.
  - The pool of a level starts with `AmrConfig::poolChunk` slots (256) and
    grows by an eighth when it runs out (`growSlots_`,
    `CutCell2DGpu::growPool`: each buffer allocated anew, its slots kept).
    The slots are taken in the same order as before.
  - `amr.max_patches`, which this class ignored, bounds the patches of all
    its levels together and stops the run with the message of `AmrGpuML`.
  - A command buffer of the moving path that fails stops the run with the
    reason Metal gives (`mvCheck_`).
  - `run` prints the slots held, the peak of patches and the memory of the
    pools.
  Gate: the blob on 3 levels with pools that grow at every patch or so
  against pools of the whole domain: same states bit for bit (gap 0), 151
  slots held for a peak of 144 against 320; `max_patches` below the need
  stops the run. Measured: 3 levels, 581 MB of pools (2560 slots for 2433
  patches) where the whole domain took about 2.4 GB, output identical byte
  for byte with `main` and same time (19.0 s the 150 steps); 5 levels, 300
  steps: 4.1 GB (17 916 slots, the peak of 16 458 patches is that of the
  initial regrids, 2644 afterwards). The pools do not shrink. The failure
  of the GPU has no gate: it takes more memory than the machine has.

  **Cost of the moving path, second pass** (`perf/moving-path-cost-2`; no
  new gate: results bit for bit unchanged, covered by the lock-step gates of
  the moving path). Same case and same 150 steps as above. Profile at the
  start: GPU 38 % plus 7 % in its synchronisations, geometry of the step
  8 %, average of the fluxes of the registers 6 %, restriction 5 %, regrid
  5 %, copy of U^n 3 %. Changes:
  - **Average of the fluxes on the sides only** for the patches of a level
    without children: their registers are read there and nowhere else
    (`refluxFineApply_`). 1.36 → 0.61 s.
  - **Restriction in parallel** (each patch writes the parent cells it
    covers). 1.22 → 0.34 s.
  - **Both families of faces in one GPU pass** with two gases
    (`mv_flux_g`): state, gradients and scalars read once instead of twice.
  - **U^n neither copied aside nor copied back** on the patches whose
    ghosts the GPU fills between the stages: the predictor is written
    beside U^n (`mvUpdatePhase(toRef)`) and the two trade their buffers
    (`mvSwapRef`), once after the predictor and once before the final
    update. Every ghost cell of such a patch is in one of the lists of the
    GPU fill, so none keeps a value of the other buffer. The base grid and
    the levels on the CPU fill keep the copies.
  Measured, runs of `main` and of the branch in alternation on the same
  machine state: 31.2 → **27.2 s** (-13 %; that day the machine ran `main`
  in 31 s against 22.4 s the day before, cause not looked for). Output files and
  trajectory log identical byte for byte with `main` on this case and, over
  60 steps, on the eleven cases of the entry above; restarts identical.
  Measured and dropped:
  - the two ghost exchanges of a phase in one pass (gradients in x and y,
    D^c of the state and of the scalars): no gain, the scattered writes
    cost, not the reading of the list;
  - a face computed twice costs 0.4 s per 1800 passes against 1.0 s for the
    pass: computing the four faces of each cell in the kernel of the rate
    would save about one pass in three there. Not done.
  The geometry of the step is near its floor: 318 patches of 2000 are
  rebuilt per step, those along the walls, 80 % of it in `buildMoving`.

  **Bounds of Gamma in WENO5 with two gases** (`fix/weno-gamma-clamp`; gates
  `weno_suite` gate 9 CI CPU, `mlgpu_amr` gate 7 CI GPU). The RK stages of
  the two-gas WENO5 scheme without bodies (`stepWenoY`, `stepLevelWeno_`,
  kernel `rkUpdateY`) clamped the Gamma of a cell to the range of the two
  gases. The WENO profile of an interface overshoots that range by 1e-4:
  the clamp cut Gamma and not the energy, so p = (E - ke) / Gamma was off.
  The bounds are now those of the moving cut cells (`GammaBounds` in
  `TwoGas.hpp`, half the range on each side, which `ScalarBounds` takes
  too): they only stop a runaway value. The face values of the fluxes keep
  the range of the two gases (the same Gamma goes to the energy flux there).
  - interface in a uniform flow, max |p - 1|: 2.0e-5 -> 7.2e-7 on one
    level, 1.9e-5 -> 1.0e-6 on 3 subcycled levels (CPU), 1.2e-6 on the GPU;
    the gates go from 4e-5 to 5e-6;
  - shocks: two-gas Sod on 3 levels L1 2.0506e-3 -> 2.0499e-3, CPU/GPU
    lock-step still 0; `bubble_hero.ini` in WENO5 (Mach 2.5 shock on a
    helium bubble, 3 levels, to t = 0.45) runs 1146 steps against 1145,
    same extrema (rho 0.554 to 6.05, p up to 9.75), and differs from the
    run before by 2.1e-4 on average on the density, which is the CPU/GPU
    scatter of that unstable interface (1.8e-4);
  - with one gamma (reaction cases) the bounds are the same as before.
  Not touched: MUSCL-Hancock with two gases keeps its own 1.4e-2 on the
  same test (the pressure wiggle of `species_suite` gate 1).
  Noticed, not changed: `cases/bubble.ini` declares `[species]` but its
  `bubble` state has no `gas = 2`, so the bubble is light air (Y = 0
  everywhere) and `gamma2` is not used; `bubble_hero.ini` has the key.

  **Reflux of Gamma without bodies** (`fix/gamma-reflux-plain`; gates
  `weno_suite` gate 9 CI CPU, `mlgpu_amr` gate 7 CI GPU). The two-gas
  classes without bodies (`step2DY`, WENO5 + RK3; `AmrML`, `AmrGpuML`)
  refluxed the state and the species mass of the uncovered coarse cells,
  not Gamma: same omission as on the moving cut cells (entry below), same
  fix (`refluxGm_`: -+ lam (Fg - Gamma Ss), Gamma of the start of the coarse
  step; registers Fg and Ss of the schemes, RK-weighted sums in WENO5).
  On the GPU the WENO5 kernel only accumulated the species flux over the
  stages: it now accumulates Ss and Fg as well.
  Measured on a slab of gas 2 in a uniform diagonal flow, max |p - 1|:
  - WENO5: 2.0e-5 on one level; 2.3e-5 / 2.7e-5 / 8.3e-5 on 2 levels, 2
    subcycled levels, 3 subcycled levels before; 1.9e-5 on all three after
    (CPU), 1.9e-5 on the GPU (8.4e-5 before);
  - MUSCL-Hancock: 1.4e-2 on one level and on three, before and after. That
    figure is the scheme's own (the pressure wiggle of `species_suite` gate
    1), far above what the reflux of Gamma moves;
  - CPU/GPU lock-step unchanged: two-gas Sod on 3 levels still 0 in MUSCL
    and in WENO5.
  The 2.0e-5 that remained in WENO5 on one level came from the clamp of
  Gamma at each RK stage: fixed in the entry above.

  **Reflux of Gamma at the coarse-fine interfaces** (`fix/weno-interface-amr`;
  gates `weno_bodies` CI CPU, `body_species_gpu` CI GPU). With two gases on
  the moving cut cells, an interface carried in a uniform flow lost its
  pressure equilibrium on several levels in WENO5: 2.7e-5 on 2 levels,
  7.8e-5 on 3 subcycled levels, against 1.3e-6 on one level.
  - cause, traced step by step: the error is born in the first coarse cell
    outside the refined band, in pure gas. The reflux corrected the state
    of that cell (energy included) and its species mass, but not its Gamma,
    which is advected and not conserved and had no register. Where the fine
    faces carry a Gamma that differs from the one the coarse face used, E
    changes and Gamma does not: p = (E - kinetic) / Gamma is off. The
    2nd-order scheme hid it (its limiter leaves Gamma exactly uniform at
    the edge of the band); the WENO profile has tails of 1.7e-4 on Y there;
  - fix: face registers of Gamma (s Gf and s, s = aperture x length x
    contact speed; `moving::GammaFaces` on the CPU, FS.w on the GPU),
    averaged over the two stages as the fluxes, and the correction
    -+ (s Gf - Gamma s) of the uncovered coarse cell at the back-out and at
    every fine substep (`cutRefluxCorrGm_`, both classes), through the same
    redistribution as the species mass on a cut cell. The Gamma that
    multiplies s is the one of the start of the coarse step: with the live
    value the pressure stayed at 3.5e-6 on 2 subcycled levels and 1.1e-5
    on 3 (each correction moves it, so the s of the coarse face and of the
    fine ones no longer cancel);
  - measured after: 1.0e-6 on 2 levels, 1.1e-6 on 2 subcycled levels,
    1.3e-6 on 3 subcycled levels with the box (CPU), 9.5e-7 on the GPU;
    the gates go back from 2e-4 to 2e-5 (CPU) and 5e-6 (GPU);
  - nothing else moves: `rocket_overexpanded.ini` (2nd order, two gases,
    subcycled) to t = 0.4 gives the same 315 files byte for byte;
    `rocket_twogas_weno5.ini` to t = 3: y 1.09114 against 1.09114, thrust
    2.4855 against 2.4855;
  - the two-gas classes without bodies had the same omission: entry above.

  **WENO5 around bodies** (`feature/weno-bodies`; gates `weno_bodies` CI
  CPU, `cutcell_moving_gpu` and `body_species_gpu` CI GPU; case
  `cases/rocket_twogas_weno5.ini`, checked by `run --check` in CI).
  `scheme = weno5` was refused with any body. It now runs on the moving
  cut-cell path (bodies that move, or two gases), CPU and hybrid: the faces
  whose six cells along the normal are whole fluid cells at t^n and t^{n+1}
  take the WENO5 states (and Y, Gamma with two gases); the faces next to a
  body, the wall, the redistribution, the viscous flux and the two-stage
  time integration are those of the 2nd-order scheme (`moving::wenoFace`,
  `wenoStates`, argument `weno` of `rate` / `rateG`). Staircase bodies and
  the static single-gas cut cells still need `scheme = muscl` (refused with
  a message that says so).
  - accuracy (`weno_bodies` gate 1, vortex next to a body moving with the
    flow, exact solution): L1(rho) 2.32e-3 / 2.29e-4 / 5.01e-5 at 32 / 64 /
    128 cells against 8.94e-3 / 3.19e-3 / 6.97e-4, i.e. 14 times lower at
    64 and 128; order 2.19 between the last two (time integration of order
    2: the gain is the constant, not the order);
  - free stream on 3 subcycled levels 2.6e-6, closed box with a body moving
    through a pressure pulse: mass drift 6.9e-9 over 116 steps;
  - two gases, interface carried with a box: on one level (N = 128)
    pressure and velocity uniform to 1.3e-6, as the 2nd-order scheme
    (9.5e-7). On 3 subcycled levels it was 7.8e-5: fixed by the reflux of
    Gamma (entry below), 1.3e-6 since;
  - GPU: the flux kernels of that scheme are compiled as a second library
    from the same source (`MV_WENO`), so that the 2nd-order kernels are not
    recompiled differently: `rocket_overexpanded.ini` to t = 0.4 gives the
    same 315 files byte for byte as with the shader of `main` (a first
    version with a run-time switch moved 251 of them at rounding level).
    CPU/GPU lock-step in WENO5: closed box 2.1e-6, blob 7.2e-7, two-gas
    interface 1.7e-5 (gates 1e-4), same hierarchy;
  - rockets: `rocket_overexpanded.ini` (viscous, Reynolds 320) in WENO5 runs
    in 159.0 s against 158.3 s and gives the same field (pressure peak on
    the axis 1.455 against 1.432 at t = 2.4, y 1.0151 against 1.0154 at
    t = 3): at a resolved Reynolds number there is nothing finer to
    capture. Without viscosity (`rocket_twogas_weno5.ini`, 226 s) the shear
    layers roll up into finer structures (mean schlieren +35 % and
    interfaces 7 % thinner at t = 2, measured with `amr.subcycle = true`), thrust 2.485 against 2.484, y 1.0911 against
    1.0910 at t = 3; those structures are scheme-dependent (inviscid KH,
    see the lesson below), a finer picture rather than a more exact one.

  **`polygon` solid regions** (`feature/polygon-region`; gates `casedef_test`
  CI CPU, `cutcell_moving_case` CI GPU; case `cases/ogive_cutcell.ini`). A
  body is given by its outline, `region.N = polygon x1 y1 ... xn yn` (≥ 3
  vertices in order, either orientation, concave allowed), instead of an
  assembly of touching rects and triangles. Only the grammar was missing: the
  geometry layer already cut arbitrary polygons, static and moving. Staircase
  and cut-cell paths, static and moving (`velocity.N`). Rejected at parse
  time: fewer than 3 vertices, odd number of coordinates, repeated vertex,
  zero area, an edge folding back, edges crossing or touching.
  Gates: area of a concave arrow 8.7e-9 from the exact one, CW == CCW bit for
  bit, `inside()` consistent with the moments, same volumes as the rect +
  triangle assembly it replaces (6e-8), malformed inputs rejected; a concave
  polygon carried by a uniform flow on 3 subcycled levels leaves it uniform
  (2.1e-6, the level of the existing free-stream gate).
  **Found on the way, not fixed:** where two touching pieces end on the same
  cell face (ramp + box of the train, at the top of their junction), the
  static assembly (`CaseDef::cutCellMoments`, `unionMoments`) counts the
  solid part of that face twice: aperture 0.6 instead of 0.8 in the gate's
  cell. One cell face per such junction, static cut-cell path; the single
  polygon is exact there. Fixing the assembly changes the results of
  `train_tunnel_cutcell.ini`; rewriting such bodies as one polygon avoids it.

  **Injection through a face of a cut-cell body** (`feature/cutcell-wall-injection`;
  gates `cutcell_inject` + `casedef_test` CI CPU, `cutcell_inject_gpu` CI GPU;
  case `cases/jet_cutcell.ini`). `inject.N = EDGE [EDGE ...] STATE` in
  `[solid]`: the named state is blown through edges of a rect / triangle /
  polygon region instead of them being a wall (nozzle outlet, blowing slot).
  - Geometry (`cutcell::buildInjection`): per cut cell, the vector a =
    (length of the edge inside the cell) × outward normal. A piece belongs to
    the cell that carries the EB there — with the snapping tolerance of the
    polygon cut, so an outlet on a grid line and an "aligned" outlet at a
    coordinate fp32 does not hit (a sliver cell of volume ~4e-6) are both
    handled.
  - Scheme (`injectDcO2`, a correction of D^c before the hybrid divergence):
    the wall term of the cell is taken back, the remaining wall (EB vector −
    a) put again with the same reconstructed state, and the piece gets the
    HLLC flux between the cell and the injected state, as on a domain
    `inflow` side. Flux redistribution then treats small cells as usual.
  - CPU first (`AmrML`), then `AmrGpuMLCut`: the few injecting cells are
    corrected by the CPU in the shared buffers, at the points where the
    divergence is synchronised anyway — the same code, no new kernel. `run`
    sends cases with injection to the multi-level classes.
  Gates: sum of the injecting vectors = length × normal (8e-9); in a closed
  box, mass and energy rates equal to those of the injected state once the
  outlet is supersonic (2.6e-7 at worst), edge on a grid line and oblique, 2
  levels and 3 subcycled levels; a state at rest at the ambient pressure
  leaves the gas at rest; grammar (normals whatever the orientation,
  malformed inputs rejected); GPU: same hierarchy as the CPU class, state gap
  < 1e-4 over the first 4 steps, GPU mass rate 2.8e-7 from the injected one.
  Limits: static bodies, single gas, MUSCL, one injected state per case,
  impulsive start (no ramp), viscous wall traction kept on the injecting edge.
  **Found on the way:** (1) the first version sent the injection of an
  "aligned" outlet to the full cell next to the sliver cell that carries the
  wall — near-vacuum and time-step collapse on `jet_cutcell.ini`; fixed by
  the assignment rule above. (2) The CPU/GPU lock-step of a strong aligned
  jet cannot hold at 1e-5 over a run: on a strong discontinuity the limited
  scheme amplifies rounding differences — WITHOUT injection, a symmetric
  high-pressure slab on the CPU alone loses its left-right symmetry by 6e-4
  in 12 steps. Not a defect of the port (the GPU stays symmetric); worth
  knowing when reading lock-step gaps on violent flows.

  **Rocket ignition on its pad** (`feature/rocket-ignition`; case
  `cases/rocket_ignition.ini`; gates `cutcell_inject`, `cutcell_inject_gpu`,
  `casedef_test`). A planar 2D rocket given by its outline (ogive, body,
  boat-tail, nozzle skirt), fixed, whose nozzle exit plane blows a Mach 3 hot
  jet onto a wedge flame deflector on the ground. 6280 steps for t = 2 (6400
  estimated), no floor touched; mass rate 0.42000 for rho un L = 0.42 until
  waves leave the domain.
  - `inject_ramp.N = T [FROM]`: ignition ramp of the injected state (C2
    quintic blend of the primitive variables, from the `[ic]` default state by
    default; `injectRamp`). `run` sets the state of each step at its middle.
    Gate: pressure departure over the first 5 steps 0.077 against 2.7 for the
    impulsive start; mass and energy rates after the ramp at 2e-7.
  - Diagnostics log: with cut cells (`AmrML`, `AmrGpuMLCut`) the integrals are
    weighted by the fluid volume and solid cells are left out of the extrema
    (the log counted cut and solid cells as full cells).
  **Found on the way — wall leak on the hybrid path, fixed.** In
  `AmrGpuMLCut`, fine patches along a domain side reconstructed their boundary
  faces at 2nd order against a zero-gradient ghost (the pool kernels had no
  notion of domain sides; the CPU passes `physSides` to `cutCellDcO2`), so a
  reflective wall leaked under a strong shock: mass rate off by up to 18 %
  when a jet hits a wall in a closed box, CPU exact. Fixed by a per-slot side
  mask (`CutCell2DGpu::setPoolSides`, kernels `cc_flux_x/y_o2_pool`); gate
  "jet onto a wall" in `cutcell_inject_gpu` (GPU mass rate at 2.5e-7). This
  was the "edgeConst" discrepancy between the static CPU and GPU paths;
  smooth-flow lock-step gates did not see it.
  Limits: planar 2D, single gas (gamma = 1.4 for the exhaust too), fixed
  body; next: injection through a moving body, then lift-off.

  **Injection through a MOVING body, rocket lift-off**
  (`feature/moving-injection`; gates `cutcell_inject_moving` CI CPU,
  `cutcell_inject_moving_gpu` CI GPU, `casedef_test`; case
  `cases/rocket_liftoff.ini`). `inject.N` now works with `velocity.N`: the
  injecting edges follow the body and the state is given in ITS frame.
  - Geometry (`cutcell::buildInjectionMoving`): time average over the step of
    the per-cell injecting vector (16 samples of the displacement), kept only
    in cells whose averaged wall faces the way of the piece — a piece on a
    cell face touches two cells, and the one inside the body may be alive too
    when a side wall sweeps it (double count of 12 % found by the gate).
  - Scheme (`moving::injectWith`): correction of the extensive rate of
    `moving::rate` — wall flux of the averaged EB taken back, remaining wall
    put again, HLLC flux between the cell and the injected state computed in
    the frame of the wall and brought back to the grid frame (momentum
    f' + w m, energy f'_E + w.f'_mom + |w|^2 m / 2).
  - `AmrML`, then `AmrGpuMLCut`: the injecting cells are corrected by the CPU
    in the shared buffers after the GPU rate phase (one more synchronisation
    per stage, only on levels where something blows), same code as the CPU
    class (since moved to a GPU kernel, cf. the throughput
    entries). A unit a piece reaches is never skipped as "nothing moves here".
  Gates: closed box, mass rate = rho un L at 8e-7 at worst, body moving away
  from the jet, along it, sideways, oblique body in oblique motion, 2 levels
  and 3 subcycled levels; body at rest on the moving path = static path
  (mass 5e-9); flux in the grid frame against an independent formula (mass,
  both momentum components, energy: 7e-8); GPU: mass rate 6e-7 at worst in 6
  cases, state lock-step 6e-7 over the first 4 steps on the oblique body.
  Lift-off case: mass rate 0.42000 for 0.42 imposed while nothing leaves.
  Limits: prescribed motion (no thrust-driven dynamics), single gas.
  **Found on the way, NOT fixed (moving path, with or without injection):**
  (1) CPU/GPU drift on AXIS-ALIGNED moving bodies. Box off the grid lines,
  speed 0.05, no jet: gap 1.3e-6 in 4 steps on a single grid, 2.5e-5 on 2
  levels, 7e-3 on 3 subcycled levels (oblique body: 5e-7). Not the GPU ghost
  fill (same with `mvCpuGhosts`), not the regrid. Each path stays
  conservative; the lock-step of the gate is therefore on the oblique body.
  FIXED (`fix/moving-aligned-lockstep`). Cause: the Barth-Jespersen
  limiter of `lsqGradients` / `ccGradBody` applies ONE factor to both
  components of the gradient. A cell along an aligned wall is a local
  extremum (no neighbour across the wall), so any lateral slope beyond the
  tolerance (2e-6) cancelled the whole gradient, its wall-normal part
  included, with a factor tol/|d|: rounding in the lateral slope moved it by
  several percent. It was also a defect of the scheme itself, CPU and GPU
  alike: the uniform row under a flat face grew a 4e-4 density oscillation
  in two steps. Fix, on both sides:
  - the tolerance gets a part proportional to the variation over the
    neighbourhood (2 %), capped at 0.5 % of the local scale so the limiter
    stays strict across a strong shock (uncapped: the Mach 2 cylinder gates
    fail; capped at 0.04 %: the drift is back);
  - an injecting cell is reconstructed at 1st order (static and moving
    paths): its upstream neighbour is the injected state, and the one-sided
    slope towards the jet and its shock, which the old limiter happened to
    cancel, drains the cell.
  Lock-step of the aligned box with injection: 1.5e-3 -> 3e-7 over 4 steps,
  5e-2 -> 3e-6 over the run; now gated on every case of
  `cutcell_inject_moving_gpu` (1e-5 / 1e-4). Tunnel gate unchanged (mass
  3.1e-5, enthalpy 9.7e-4).
  Tried and dropped: one factor per direction (lock-step fine, but mass lost
  at the floors in the jet cases and tunnel gate 10 times worse), with or
  without a one-sided minmod bound next to the walls.
  The old limiter made the aligned walls 1st order by accident, and one gate
  case relied on it: a box sliding sideways at Mach 0.85 with its jet. The
  wall cells in the wake of its trailing face, next to the corner the jet
  leaves from, are close to a vacuum (p = 0.04) and end at the floors, even
  with a smooth start. The gates now start the bodies with the quintic ramp
  and that case runs at half speed (0.75 still fails on 2 levels).
  (2) A sharp body started AT ONCE near Mach 1 digs to the density floor at
  its lee corner (mass loss 2e-3, single grid included): use `ramp.N`.
  (3) While the nozzle exit plane leaves its grid line (first 1e-6 of
  travel), the sliver cells it uncovers touch the floors for ~30 steps
  (`rocket_liftoff.ini`, t in [0.051, 0.061]); no visible effect on the mass
  rate.
- **Free bodies: the trajectory driven by the thrust** ✅
  (`feature/thrust-driven-body`; gates `body_dynamics` CI CPU,
  `body_dynamics_gpu` CI GPU, `casedef_test` gate 9; case
  `cases/rocket_free.ini`). `[solid] mass.N = M [x|y]` turns a moving region
  into a free body in translation; `body_gravity`, `hold.N` (on the pad until
  the thrust beats the weight). `amr/BodyForce.hpp` integrates the force on
  each body over the leaf cells: wall pressure (moving-wall flux on the wall
  vector given by the closure of the apertures, 1st order: cell state) and
  the HLLC flux of the injecting pieces in the frame of the body, which also
  gives the mass rate. `cases/BodyDynamics.hpp` integrates the motion, once
  per base step and explicitly: the body moves at v^n during the step, then
  v += dt (F/M + g) from the new state, M -= mdot dt. The classes are
  unchanged (they still see `bodiesAt(t)`); the runner logs the trajectory
  in `<prefix>_body.csv` and the video tool reads it.
  Measured: no force on a closed oblique body at rest, 7e-9 of p x perimeter;
  static thrust and mass rate of a blowing box 5e-8 / 7e-8 from (rho vn² +
  p_e - p_a) L and rho vn L; gravity alone 6e-12; free box and free oblique
  body blowing in a periodic domain, 2 and 3 levels: fluid + body momentum
  closed to 4.4e-3 - 4.7e-3 of the momentum of the body (1.8e-3 - 2.3e-3 at
  half the time step: the explicit coupling), total mass to 5e-7 of the mass
  blown. Hybrid path: CPU/GPU trajectories 3e-9 apart, state 8e-7 over 4
  steps and 6e-6 over the run. `rocket_free.ini` (mass 6, gravity 0.2,
  thrust/weight 2.1): force 2.36 - 2.64 for rho v² L = 2.52, speed 0.78 and
  travel 1.09 at t = 3, 9353 steps in 236 s.
  Known limit: a symmetric body on grid lines must not be left free
  sideways. The lateral force is zero only to rounding, the sign of the
  drift is decided there (CPU and GPU then part: state gap 0.5 after 4
  steps), and as soon as a side wall leaves its grid line the sliver cells
  it uncovers next to the corner of the jet carry a pressure taken from the
  jet side (2.5 - 3 for an ambient 1) which the force integral applies on a
  whole cell face: a lateral force of 0.02 - 0.07 for a thrust of 3.8 over
  the first steps, 1.3 to 1.6 times the momentum the fluid actually receives.
  With an imposed lateral speed of 1e-6 and more the CPU and the GPU agree
  again. The gates free the box along y only and the oblique body in x and
  y. Not done then: rotation, wall state at 2nd order in the force, restart
  (rotation and restart done since).
- **Rotating bodies, prescribed or free** ✅ (`feature/body-rotation`; gates
  `body_rotation` CI CPU, `body_rotation_gpu` CI GPU, `casedef_test` gate
  10; case `cases/rocket_tilt.ini`). `[solid] spin.N = omega` turns region N
  about `center.N` (default: centroid), with `ramp.N`; `inertia.N = I` frees
  the rotation, with or without `mass.N` (a vane: free to turn about a fixed
  centre). The classes and the kernels are unchanged: they already got the
  end-of-step outline vertex for vertex and one wall velocity per cell.
  - Geometry (`cutcell::stepBodies`, `buildMoving`): a body whose outline
    turns over the step also gives its poses at 15 intermediate times. The
    averaged apertures are taken over 8 sub-intervals; in each the body is
    frozen in its middle orientation and translates by the local
    displacement, which the exact formula of the translation averages. The
    error is in (angle of the step) / 64 where a corner goes by, and the
    translation is recovered when the angle tends to 0. The wall velocity of
    a cell is the rigid one at its centre, its normal part then set so that
    the wall sweeps the volume the cell loses (the discrete GCL, which the
    exact averages gave for free): correction 5e-4 on average for a normal
    speed of 0.09, 5e-3 at most.
  - Injection: the pieces follow the chords of their ends with the normal of
    mid-step and their true length (the mass rate stays rho vn L), and the
    injected velocity turns with the body (`InjEdge/InjCell::cr, sr`).
  - Loads (`BodyForce.hpp`): torque about the centre, wall velocity v +
    omega x r where the wall is. The mass blown at r leaves with omega x r:
    `jx, jy, jz` are the momentum and angular momentum it takes away (M v' =
    F - j, (I omega)' = tz - jz; without j the momentum budget of a spinning
    body that blows was off by 3 %, independent of the time step). The
    inertia follows the mass (constant radius of gyration); the centre of
    mass stays fixed in the body.
  Measured: bar spinning about an off-centre pivot, 1 to 3 levels: mass
  drift 1.3e-7; rotation about a pivot 1e6 away against the translation at
  constant speed: gap 5e-7 (1 level), 1.8e-6 (3 levels) — with a smooth
  start 6e-5, because the rotating path follows the law inside the step
  while the translating one moves uniformly over it; spinning bar that
  blows: mass rate to 6e-7; torque on a closed body at rest 2.3e-4 -> 1.8e-5
  (32 -> 64 cells), lever x thrust to 5e-8; free body blowing off its centre
  of mass (64 cells, 2 and 3 levels): momentum closed to 8e-4 / 1.6e-3
  (halved with the time step), angular momentum to 2.7e-3 / 1.7e-3 (4.5e-3
  on 32 cells: it is the truncation error of the scheme, which does not
  conserve the angular momentum taken at the cell centres; it does not move
  with the time step), mass to 7e-7. Hybrid path, 3 subcycled levels:
  CPU/GPU state 5e-7 over 4 steps, 2e-6 over the run, trajectories 9e-8.
  `rocket_tilt.ini` (centre of mass 0.03 off the axis): torque -0.077 at
  lift-off for 0.03 x thrust = -0.079; the spin then settles near -0.035
  rad per unit time, where the pressure the turning walls raise on the gas
  (rho c omega r) balances the torque of the thrust; tilt 5 degrees and
  sideways drift 0.065 at t = 3. 9404 steps in 439 s, against 236 s for
  `rocket_free.ini`: the geometry of a rotating step costs about as much as
  the rest of the step (16 poses, 8 clips per face).
  Not done: several free bodies in contact, a cheaper geometry for the
  rotating steps (restart: done since, cf. "Multi-level checkpoint").
- **Lateral force of a symmetric body that blows, wherever it sits in the
  cells** ✅ (`fix/sliver-cells-jet-corner`; gate 5 of `body_dynamics`).
  Follow-up of the "known limit" of the free bodies above: box that blows,
  shifted by a fraction of a cell in x and y, lateral force / thrust and
  mass rate.
  - BUG, static injection (`cutcell::buildInjection`, since `inject.N`): an
    outlet lying ON a grid line whose side walls are not on one. A piece on
    a cell face touches two cells; the one on the solid side was taken for
    dead, but at each end of the piece it is a sliver along the next wall of
    the body — alive, with a wall of its own — and the end of the piece was
    blown twice: mass rate + h / L (+12 % with 8 cells across the outlet),
    lateral force 8 % of the thrust (asymmetric: the two ends are not cut
    alike), and as much momentum given sideways to the gas. The cell must
    now have its wall FACING the piece (closure of its apertures . n > 0),
    as the moving path already asked. The force integral of the free bodies
    uses that function: it was off the same way while the outlet was on its
    grid line. `rocket_ignition.ini` was not concerned (its nozzle walls
    lean over the cells above the lips, whose face on the exit plane is
    closed): its mass rate is 0.423 for 0.42 before and after.
  - What is left is a 1st-order error of the two cells at the lips of the
    outlet: lateral force 2.2e-3 of the thrust with 8 cells across the
    outlet, 9e-4 with 16, 4e-4 with 32; mass rate to 9e-7. Such a cell holds
    two pieces of fluid that only meet at the corner of the body — the thin
    layer under the outlet, full of jet, and the sliver along the side wall
    — with ONE state: the side wall takes the pressure of the jet over one
    cell face, and the jet leaks through the face of the sliver. The force
    jumps from 0 to that value as soon as a side wall leaves its grid line
    (hence the sign decided by rounding for a body exactly on the grid), and
    changes sign with the position in the cell: it holds the body near its
    grid lines, with 5e-4 of the thrust at the resolution of
    `rocket_free.ini` (32 fine cells across the nozzle).
  - Symmetric box free in x and y (gate case of `body_dynamics_gpu`): the
    CPU and the GPU still leave on opposite sides, lateral speed +-3e-4 for
    an axial 0.65. The state gap of 0.5 noted above compares sliver cells
    that exist on one side only; it says nothing of the flow. Lock-step
    gates keep the box free along its axis.
  - Tried and dropped: wall state of the neighbour for what is left of the
    wall in a lip cell (injection and force integral). The momentum given
    sideways to the gas falls from 4.0e-3 to 3e-4 of the thrust, but the
    force on the body changes sign and does not fall with the cell size
    (-1.2e-3 on 32 cells, -1.7e-3 on 64): not understood, not kept.
  Not done: two states for a cell cut in two by a corner of the body, which
  is what would remove the jump.
  - Study of two cheaper cures (`fix/corner-cell-merging`, prototypes on the
    CPU, not kept). Same probe: box that blows, 8 then 16 cells across the
    outlet, shifted by (ox, oy) cells; lateral force / thrust on each side
    of ox = 0.
    - Redistribution weighted by the CONNECTION of the small cell to each
      neighbour (kappa x apertures along the way, with or without a focus
      on the wall normal) instead of kappa alone: conservative for any
      weights. With 8 cells the jump falls from 1.1e-3 to 1e-4 when the
      outlet is on a grid line, from 2.2e-3 to 2e-4 for oy = 1e-3, from
      1.4e-3 to 7e-4 for oy = 0.3, not at all for oy = 0.7; the momentum
      given sideways to the gas (4e-3) does not move. With 16 cells the
      gain is gone (9e-4 -> 6e-4, 7e-4 -> 6e-4, 3e-4 -> 2e-4). It would
      change every cut-cell kernel and every reflux correction (10 places)
      and all the cut-cell results: not worth it.
    - CLOSING the faces of the corner cell that open on its thin arm (the
      aperture reduced, the closure of the apertures turning the rest into
      a wall seen by the neighbour, as for a wall on a grid line): a change
      of the geometry only. It halves the momentum given to the gas when
      the thin arm is the one along the side wall, but under an edge that
      BLOWS the thin arm is not a dead end: closed, the jet of that cell
      leaves sideways (lateral force 9e-2 of the thrust). It would take the
      injection, the force integral and the GCL of the moving path with it.
      Dropped.
    Both confirm the diagnosis: one state for two pieces of fluid, an
    error of one cell face, first order.
  - What the limit costs in practice: `rocket_free.ini` with the rocket
    free sideways too (`mass.1 = 6`), symmetric and starting on grid lines,
    to t = 3 (9363 steps): it climbs 1.09 (174 fine cells) and drifts
    sideways by 5.4e-4, 0.09 fine cell; lateral speed 5e-4 for an axial
    0.78; lateral force 3e-5 of the thrust (rms) before the lift-off, up to
    1.7e-3 later. The sign is still decided by rounding.
- **Multi-level checkpoint, restart of free bodies** ✅
  (`feature/free-body-restart`; gates `checkpoint_tree` CI CPU,
  `checkpoint_tree_gpu` and `tools/restart_check.sh` CI GPU). `restart` was
  limited to the 2-level classes; the moving and free bodies run on the
  multi-level ones.
  - `amr/TreeState.hpp`: snapshot of a hierarchy between two base steps,
    taken and restored by `AmrML` and `AmrGpuMLCut` (`snapshot`, `restore`
    on an object just constructed: no init). State of every grid with its
    ghosts, patches of each level in order, regrid counters; with moving
    bodies, the geometry of every grid plus the time and look-ahead of the
    last regrid (a grid keeps the end geometry of its last step, which
    cannot be built again from that time).
  - `io/Checkpoint.hpp`: file format v3 (`RunCheckpoint`: hierarchy, time,
    base steps done, frames written, state of the free bodies —
    `BodyDynamics::state`: offset, velocity, angle, spin, mass, inertia,
    held, and the accelerations of the last update that limit the time
    step). Written to a temporary file, then renamed.
  - Runner: `restart` on the multi-level classes; `output.checkpoint_every
    = K` (the same file every K base steps); the gentle start of the first
    10 steps and `output.every` count the steps from the start of the whole
    run; frames numbered on; `_body.csv` continued without the lines past
    the checkpoint.
  - BUG found by the gate, GPU: the ghosts of a NEW patch held what the
    last patch of its pool slot had left, until their first fill. Never
    read before that fill (lock-step gates unchanged), but the content of
    the buffers depended on the history of the pool: 264 values out of
    1e5 differed after a restart. A new patch now starts from zeroed
    ghosts, as on the CPU.
  - Gates: 22 + 22 steps against 44 (restart between two regrids), numbers
    that differ between the two final snapshots: 0, CPU (free body that
    blows and turns, bar spinning at a prescribed rate, body at rest that
    blows, blast without body in MUSCL and WENO5; 3 levels) and GPU (the
    three with bodies); hierarchy changed after the restart. Sensitivity
    checked by hand: without the regrid counters every case fails (266 to
    32059 values), without the saved geometry the spinning bar fails (7737
    values). Through the runner (`tools/restart_check.sh`): final
    checkpoint files identical byte for byte and same end of `_body.csv`
    for `rocket_tilt.ini` (cpu and hybrid, 30 + 30 steps),
    `rocket_liftoff.ini` (30 + 30) and `rocket_free.ini` (150 + 150, past
    the lift-off).
  (Two gases, `AmrGpuML` and the diagnostics log at a restart: done, next
  entry.)
- **Checkpoint of `AmrGpuML` and of the two gases** ✅
  (`feature/gpuml-checkpoint`; gates `checkpoint_tree`, `checkpoint_tree_gpu`
  extended, `tools/restart_check.sh` on three cases CI GPU). Every class
  the runner selects now restarts.
  - `TreeState` carries the scalar pair (phi, Gamma) of every cell, ghosts
    included (two gases, and the reaction that rides on them); file format
    v4. `AmrGpuML::snapshot / restore` (slot pool, dispatch lists and
    block -> slot table rebuilt; solid masks rebuilt from the case);
    `AmrML` saves its two-gas fields.
  - Same defect as `AmrGpuMLCut` in `AmrGpuML::makePatch_`: a new patch
    kept in its ghosts (state and scalars) what the last patch of its pool
    slot had left. Zeroed now.
  - Runner, 2-level classes: the gentle start of the first 10 steps was
    applied again after a restart (the step counter of the checkpoint was
    not used): a restarted run could not match the run in one go.
  - Gates: 22 + 22 steps against 44 on 3 subcycled levels, time step taken
    from the state, 0 value differing, on `AmrML` and `AmrGpuML`: blast in
    MUSCL and WENO5, blast on a bubble of another gas in MUSCL and WENO5,
    blast that burns, blast next to a solid mask. Sensitivity checked by
    hand: without the scalars the three two-gas cases fail (2004 to 44997
    values).
  - `AmrGpu` (2-level hybrid class) with `subcycle = true`: its time step
    comes from wave speeds measured inside the previous step; after a
    restart they were measured again on the loaded state and the first
    time step differed in its last digits (`train_tunnel.ini`: 3.69567e-3
    against 3.69568e-3 after 14 steps). The class now hands that cache to
    the checkpoint (`waveCache`, 2-level format v5; v2 files are still
    read, and reduced again).
  - Diagnostics log (`[diagnostics]`): it started again from nothing at a
    restart. It now goes on: lines up to the restart time kept, those of a
    previous run past the checkpoint dropped, `step` counted from the
    start of the whole run, `wall_s` added to that of the last line kept,
    no second "initial state" line. `tools/restart_check.sh` compares the
    end of the log too (all columns but the wall-clock ones).
  - Through the runner, all the cases of `cases/` (14 + 14 steps against
    28, then 20 + 20 against 40; final checkpoints byte for byte, end of
    the logs): 33 identical out of 33;
    `train_tunnel.ini` also over 60 + 60 steps. CI GPU runs
    `rocket_tilt.ini`, `bubble.ini` and `train_tunnel.ini`.
- **Two gases with cut-cell bodies, fixed or moving (CPU)** ✅
  (`feature/two-gas-moving-bodies`; gate `body_species`, CI CPU; case
  `cases/rocket_twogas.ini`). A body can now sit, move and blow in a
  mixture of two gases: the exhaust of a rocket is no longer air.
  - `solver/CutCellSpecies.hpp`: the two-gas model (phi = rho Y conserved,
    pressure closed on an advected Gamma) on the moving cut-cell balance,
    Euler. phi follows the mass everywhere (HLLC mass flux times the
    upwinded Y, nothing through a wall, the composition of the jet through
    an injecting piece, same redistribution, same hand-over of the covered
    cells, cut-aware reflux, kappa-weighted restriction). Gamma is carried
    as the balance of kappa Gamma it is equivalent to and goes through
    every linear operation the energy goes through, so E = p Gamma +
    kinetic keeps its p. Wall pressure, HLLC and least-squares gradients
    take the Gamma of each cell; Y and Gamma are reconstructed with MC
    slopes over the fluid cells. `bodyLoads` (force on a free body) too.
  - `AmrML`: the moving path takes `cfg.species` (one level to N,
    subcycling, regrid, checkpoint); `injectY` = composition of what is
    blown. Runner: `[species]` + `solid_method = cutcell` (bodies at rest
    go through the same path), the gas blown is the `gas` of the injected
    state; `backend = cpu`, no `mu`, no `[reaction]`.
  - Two things found on the way. (1) The Gamma equation is not a balance,
    and written as a plain rate R / (kappa V) the two stages of the
    2nd-order step did not see the volume change of a swept cell as the
    energy does; and a covered cell handed its energy over but not its
    Gamma. (2) Clipping Gamma between the two gases broke the pressure:
    the redistribution of the small cells is not monotone (for the density
    either), a small cell next to an interface ends a little outside the
    two gases, and clipped there E and Gamma no longer match — 5 to 8 % on
    the pressure of a uniform flow. Gamma and Y are now only guarded (half
    the gap between the gases beyond each), face values included: a
    clipped face value fed the excursion instead of carrying it away.
  - Gates (`body_species`): two gases of the same gamma against the single
    gas, moving box blowing a supersonic jet on 3 subcycled levels, max
    |dU| 5.7e-6, species mass in = mass in to 4e-7; uniform composition
    kept to 7e-7; piston in gas 2 (gamma 5/3) whose shock goes through the
    interface into gas 1, L1(rho) against the exact solution 7.3e-3 on 200
    cells, 4.4e-3 on 400, pressure on the piston to 4e-5 (air would give
    4.5 % less); interface carried with a box it goes through, 3 subcycled
    levels: pressure and velocity uniform to 2e-6, species mass drift
    2e-7; box blowing gas 2 (gamma 1.25) in gas 1, moving or at rest:
    species mass in = rho vn L t to 2e-7.
  - Limit, measured: Y leaves [0, 1] in small cells next to an interface,
    by 6e-2 at most in these gates (-6.1e-2 for the carried interface,
    +2.7e-2 at the lips of the jet). The species mass is exact and the
    pressure is not affected (it closes on Gamma); the output clips Y.
  - `rocket_twogas.ini` (rocket of `rocket_free.ini`, exhaust of gamma
    1.25, 160 x 200 on 2 levels, CPU, 150 s): at t = 3 the rocket is at
    1.093 with a speed of 0.783 (single gas, twice finer: 1.089 and
    0.777); at t = 1 the species mass in the domain is the fluid mass
    gained, 0.41163. Restart identical byte for byte (20 + 20 steps).
  - Not done: the viscous wall and the reaction with two gases around a
    body, circle / half-plane regions with two gases (static cut path).
    (The GPU port: done, next entry.)
- **Two gases with cut-cell bodies on the GPU** ✅
  (`feature/two-gas-bodies-gpu`; gate `body_species_gpu`, CI GPU, plus
  `tools/restart_check.sh cases/rocket_twogas.ini`). `backend = hybrid`
  now takes `[species]` with cut-cell bodies: `AmrGpuMLCut` mirrors the
  two-gas moving path of `AmrML`.
  - The scalars of a cell ride in a float4 of their own, {phi, Gamma, 0,
    0}, next to the state. Their rate, D^c, redistribution and ghost
    exchanges then go through the kernels of the state (`mv_dc`,
    `mv_hybrid`, `mv_copy`...); five new kernels (`mv_grad_g`,
    `mv_flux_x_g`, `mv_flux_y_g`, `mv_du_g`, `mv_apply_g` in
    `shaders/cutcell.metal`) do what depends on the gas: gradients on the
    primitives of each cell's Gamma, HLLC with one gamma per side and the
    face values of Y and Gamma, wall pressure, the balance of kappa Gamma,
    the guarded update. No synchronisation added: a stage is still one
    command buffer.
  - CPU side of the hybrid class, in the shared buffers and with the code
    of `AmrML` (`extendGWith`, `injectGWith`, `handOver`): cells the body
    uncovers, what is left in the cells it covers, the injecting cells;
    ghosts, prolongation (the limited slopes of the state, component by
    component), kappa-weighted restriction, cut-aware reflux of phi,
    checkpoint. Between the two stages the ghosts of the scalars are
    filled on the GPU as those of the state are; their physical ghosts
    are always copies (transmissive, periodic image), found by running
    the fill on cell indices. `bodyLoads` reads Gamma in either layout.
  - Gates (`body_species_gpu`, `AmrGpuMLCut` against `AmrML` step for
    step, 3 subcycled levels): moving box blowing gas 2 (gamma 1.25) in
    gas 1, state 3.6e-7 and scalars 2.0e-7 over the first 4 steps, 3.9e-6
    and 1.3e-5 over 39, same hierarchy, species mass in equal to the CPU's
    to 1e-8; interface carried with a box it goes through, 2.4e-6, the
    pressure uniform to 8e-7 on the GPU too, and the same on one level
    (7e-7; there the leaves reach the periodic sides); free box driven by
    its jet of gas 2 over a layer of gas 2 sliding along the floor,
    trajectories to 3e-9, fields to 2.6e-6, and the ghosts filled on the
    GPU give the bits of the CPU fill (0 value differing in 45 steps).
    Sensitivity checked by hand: without the wall term of the Gamma
    balance in the kernel the fields part by 0.18 in 4 steps (pressure
    error 0.49); without the physical copies of the scalar ghosts, 707673
    values differ on the patches, and the one-level run parts by 1.2e-2
    for those of the base grid (which the 3-level cases do not see: their
    leaves at the sides are fine patches).
  - `rocket_twogas.ini` is now on `backend = hybrid`, at the resolution of
    `rocket_free.ini` (320 x 400, 2 levels): 9139 steps in 296 s (7.7
    Mcell-steps/s), rocket at 1.0910 with a speed of 0.7814 at t = 3
    (single gas, same grid: 1.0890 and 0.7776). At half that resolution:
    46 s on the GPU against 151 s on the CPU (6.9 against 2.1
    Mcell-steps/s), same trajectory (1.092563, 0.782914 on both).
    Restart identical byte for byte on both backends (20 + 20 steps).
  - Limits unchanged: Euler only (no `mu`, no `[reaction]`), `rect` /
    `triangle` / `polygon` regions, Y a little outside [0, 1] in small
    cells next to an interface.
- **Boundary conditions, lot 1: open sides built from the waves** ✅
  (`feature/bc-characteristic`; gates `bc_open`, CI CPU, `bc_open_gpu` and
  gate 4 of `body_species_gpu`, CI GPU; case `cases/open_blast.ini`).
  First lot of a wider work on the boundary conditions (next: GPU kernel
  for these sides, subsonic inlets with imposed mass flow, isothermal and
  moving walls).
  - `numerics/CharBC.hpp`: one place for the ghost states that depend on
    the interior state, in the frame of the outward normal and for any
    gamma. The boundary is the interface of a Riemann problem with an
    exterior medium (two-rarefaction solution, written so that equal
    states give exactly the interior one); density, shear and gas come
    from the side the gas comes from. Two new types on it: `outflow P`
    (exterior at rest at the pressure P, on the isentrope of the interior)
    and `farfield NAME` (exterior in a named state, entering or leaving
    flow cell by cell). `reservoir` and `backpressure` moved there with
    their formulas: `nozzle.ini` gives the same 68863 output files, byte
    for byte.
  - Two gases: these sides close the pressure on the Gamma of the interior
    cell and set the composition of their ghosts (interior gas leaving,
    the `gas` of NAME entering): `CaseDef::fillGhostSidesSpecies`, called
    by `AmrML`, `AmrGpuML` and `AmrGpuMLCut` after their own fills
    (`fillSpeciesPhysical`). `reservoir` and `backpressure` go through it
    too (they used the default gamma whatever the gas).
  - Hybrid classes: these ghosts are filled on the CPU, in the shared
    buffers (as those of `reservoir` and `backpressure` already were).
    `rocket_twogas.ini` at half resolution with three `outflow` sides: 53
    s against 48 s.
  - Measured (`bc_open`, the older types run the same tests for the
    record):
    1. acoustic pulse leaving at normal incidence, what comes back over
       its amplitude: 6.2e-5 for `outflow` and `farfield` (8e-4 for a
       pulse of 41% in pressure; 1e-5 on 3 subcycled levels, the fine
       patches filling their own ghosts), `transmissive` 3.4e-4, `inflow`
       3.8e-5, `backpressure` 0.84. A transmissive side was already
       nearly non-reflecting at normal incidence: that was not its
       defect (see 4).
    2. the exterior medium sending a wave in (L1 error on the density,
       against the exact solution): expansion 8.1e-4, shock 1.5e-3, as
       when the exterior is inside a domain twice as long (7.0e-4,
       1.6e-3); `inflow`, which pins the ghosts, gives 1.2e-2 on the
       shock.
    3. uniform oblique flow through four `farfield` sides, 200 steps:
       unchanged (0 subsonic, 6e-8 supersonic).
    4. blast leaving a square, against the same in a domain 5 times as
       large. At t = 2.4 the open sides are back to the ambient pressure
       (1.4e-3 from the reference, which still holds a tail of -1.2e-3);
       `transmissive` stays 1.1e-2 under it for good: nothing tells it
       what the ambient pressure is. At t = 1.2 every type is 1.1e-2
       off: the tail of the 2D wave (pressure under the ambient one
       behind the front) is outside the domain, no local condition
       carries it.
    5. two gases: pulse in a gas of gamma 1.25, 1.1e-4 (2.2 if the side
       closes on the default gamma); interfaces entering and leaving
       through `farfield` sides, final composition exact, density 2e-4.
  - GPU (`bc_open_gpu`): `AmrGpuML` against `AmrML` on a blast leaving
    through `outflow` and `farfield` sides, 3 subcycled levels, 2.0e-6
    with one gas, 3.2e-6 / 5.3e-5 (state / scalars) with two (gate 1e-4;
    1.4 without the species fill on the GPU class). `AmrGpuMLCut` against
    `AmrML`, two gases and a box (gate 4 of `body_species_gpu`): 3.4e-6 /
    4.0e-6 with `farfield` sides, 3.0e-6 / 8.6e-6 with `outflow` sides
    (0.7 and 0.3 without the species fill).
  - Limits. (a) `outflow` takes the exterior at rest: a stream that keeps
    leaving through it is pushed back until the pressure next to the side
    drives it out. On `rocket_twogas.ini` (half resolution, t = 3) the
    strip along the left side, where the wall jet leaves, is at 1.12
    against 1.04 with `transmissive`. The rocket does not see it by then
    (height 1.09256301 against 1.09256309, same speed to 8 digits), so
    the rocket cases keep their transmissive sides: the open sides bring
    nothing to them over this duration, and a relaxation in time towards
    the ambient pressure (NSCBC) would be the right tool for the jet.
    (b) An interface crossing a `farfield` side sends back a pressure
    wave of 3e-5 (1e-6 with `transmissive`). (c) Different gases on the
    two sides of an entering flow: acoustic relations on the interior
    gamma. (d) Bodies cutting a side: not looked at.
  - Seen on the way, not touched: on `AmrML` without bodies a sharp
    two-gas interface carried at uniform pressure leaves a pressure blip
    of 1e-2 at the start (test 5 of `bc_open` measures it to compare; the
    moving cut-cell path keeps 1e-6 on the same kind of interface).
- **Boundary conditions: relaxation in time of the outflow sides** ✅
  (`feature/bc-relax`; test 6 of `bc_open`, CI CPU; test 3 of
  `bc_open_gpu` and `tools/restart_check.sh cases/open_jet.ini`, CI GPU;
  case `cases/open_jet.ini`). `outflow P relax T`: an outflow side that
  holds the ambient pressure under a stream that keeps leaving.
  - Why a memory. With an exterior at rest the stream is pushed back
    (lot 1, limit a). A boundary state that depends on the interior state
    alone reflects every frequency the same way: it cannot both let the
    waves out and hold P under a stream. So the side keeps the normal
    velocity of its exterior medium, one value per base cell along the
    side, which follows the interior with the time constant T
    (`CaseDef::relaxOpenSides`, called by the runner after each base
    step; `charbc::outflow` takes it as the velocity of the exterior).
    Short waves see a fixed exterior and leave; the pressure next to the
    side relaxes to P at the rate 1/(2T). Fine patches read the memory of
    the base cell they sit in. It is the only state of a case outside the
    grids: saved at the end of the checkpoints of the four classes (older
    files, which end before it, still load).
  - Measured (`bc_open`, 200 cells). Gas set in motion at u = 0.3 from
    one end of a duct, at t = 20: pressure and velocity at 6e-6 of (1,
    0.3) with `relax 0.5` (8e-3 at t = 5); 0.19 and 0.15 off with
    `outflow` and with `transmissive`; `backpressure` 4e-7. Pulse
    crossing the side in 0.1, what comes back: 1.4% for T = 2, 5.3% for
    T = 0.5, 34% for T = 0.05 (6e-5 without relaxation): the price of
    holding the pressure.
  - `cases/open_jet.ini`, wall jet at Mach 0.5 leaving through the right
    side, means over t = 20..30: with `relax 1` the pressure next to the
    side is 0.993 and the jet leaves at 0.54; with `outflow 1` 1.087 and
    0.22 (the jet is blocked); with `transmissive` 1.001 and 0.52. No
    reference in a larger domain was run for this case.
  - GPU and restart: `AmrGpuML` against `AmrML` with four relaxed sides,
    5.1e-6 (gate 1e-4). Restart identical byte for byte on the four
    classes (1500 + 1500 steps, so that the memory is not zero; it fails
    if the memory is not restored).
  - What it does NOT do: help the lift-off. Against `rocket_twogas.ini`
    in a domain 3 times as wide and twice as high (half resolution, t =
    3), mean |p - p_ref| over the domain: `transmissive` 0.038, `outflow`
    0.056, `relax 1` 0.083, `relax 0.3` 0.110 (next to the rocket: 0.012,
    0.019, 0.053, 0.076). During the blast the gas piles up outside the
    domain: the pressure at the place of the side is 1.34 in the wide
    domain at t = 2, and a side that pulls it to the ambient one is
    wrong. The trajectory is the same to 6 digits in the five runs. The
    rocket cases keep their transmissive sides.
  - Limits: `relax` on `outflow` only (not `farfield`); one T per side
    segment, given by hand; the memory lives at the base resolution.
- **Boundary conditions: subsonic inlets** ✅ (`feature/bc-inlets`; test 7
  of `bc_open`, CI CPU; test 4 of `bc_open_gpu`, CI GPU; case
  `cases/inlet_duct.ini`). `inlet NAME` imposes the velocity and the
  temperature of a named state, `massflow NAME` its mass flux and its
  temperature; the pressure comes from the interior along the outgoing
  acoustic relation (`charbc::velocityInlet`, `massFlowInlet`), so the
  density of what enters follows it. Two gases: what enters is the gas of
  NAME. A state that does not enter through its side is refused at
  parsing.
  - Measured (`bc_open`, duct of 200 cells, state (1, 0.3, 1)). Exit
    holding p = 1.2: `inlet` settles at (1.2, 0.3, 1.2) to 1.1e-4,
    `massflow` at (1.2, 0.25, 1.2) to 1.5e-6; `inflow` at u = 0.144, rho u
    = 0.164 (it pins a pressure of 1 in its ghosts). Inlet started at once
    in gas at rest, against the exact piston solution with a hotter gas
    let in: L1 error on the density 3.0e-3, pressure behind the shock
    1.41303 for 1.41305. Closed duct, pressure rising to 1.70: mass let
    in by `massflow` over rho u t, +3.5e-4 (`inlet` +66%, `inflow` -53%);
    with gas 2 (gamma 1.25) let in a gas of gamma 1.6, +1.1e-4 for the
    mass and for the mass of gas 2. Uniform flow equal to the state:
    1e-8.
  - GPU: `AmrGpuML` against `AmrML`, two gases, a side half `massflow`
    half `inlet`, 3 subcycled levels: 3.1e-6 / 3.4e-5 (gate 1e-4). These
    ghosts are filled on the CPU like the other wave-based sides.
  - `cases/inlet_duct.ini`: settles at (1.2, 0.25, 1.2) to 3e-5 at t =
    120.
  - Limits: an inlet holds a velocity or a flux, so it reflects the
    acoustic waves (92% of a pulse for `inlet`, 73% for `massflow`;
    `farfield` 7e-5): a duct between an inlet and a held pressure rings
    unless the exit absorbs (`outflow ... relax`). Subsonic only. The
    state is constant in time (no ramp, no profile). Acoustic relation on
    the interior gamma when the gas let in is another one.
- **Boundary conditions: moving, isothermal and heat-flux walls** ✅
  (`feature/bc-walls`; gate `bc_wall`, CI CPU; `bc_wall_gpu`, CI GPU; case
  `cases/cavity.ini`). `noslip [speed U] [T TW | flux Q]`: the viscous
  wall of a side of the domain can move in its own plane, be held at a
  temperature, or let a heat flux in. Plain `noslip` is unchanged (at
  rest, adiabatic, same ghost cells). Done in the ghost cells
  (`CaseDef::side_`): same pressure as the mirror cell, tangential
  velocity and temperature reflected about the wall value, or temperature
  shifted by Q d / k; `CaseDef` now reads `mu`.
  - Measured against exact solutions between two plates (`bc_wall`, mu =
    0.05, 32 cells across). Couette flow at U = 1.5 between walls at T = 1
    (viscous heating 0.23): 2.5e-5 on u, 8.2e-5 on T, order of T 1.92 (8
    -> 32 cells); with adiabatic walls instead the gas heats without limit
    (1.9 off at t = 40). Adiabatic moving wall: 5.6e-5 on u, 3.5e-4 on T,
    recovery temperature 1.23173 for 1.23143. Flux 0.05 let in a gas at
    rest: 2.6e-4 on T, heat leaving through the other wall equal to Q to
    1.4e-3 (0.20 off with an adiabatic wall). Two subcycled levels with
    fine patches against the walls: 1.3e-4 on T for 3.0e-4 on one level.
  - `cases/cavity.ini` (Re = 100, lid at Mach 0.25, 64 x 64): smallest u
    on the vertical centre line -0.2094 U (Ghia: -0.2109), v on the
    horizontal one +0.1758 / -0.2476 U (+0.1753 / -0.2453).
  - GPU: `AmrGpuML` against `AmrML`, square with the four kinds of wall,
    2 subcycled levels, 1672 steps: 4.0e-6 (gate 1e-4). Ghosts filled on
    the CPU (they are built from the state).
  - Limits. (a) [lifted by the next entry] An isothermal wall under shear
    is not tight: mass enters
    at a constant rate (Couette, 16 cells: +3.2e-3 at t = 5, +7.9e-3 at
    t = 40, +1.3e-2 at t = 80; 32 cells: +1.3e-3 at t = 40; 64: +3.9e-4;
    cavity +2.2e-3 over t = 100). Cause: the ghost cells are not the
    mirror of the interior, the half-step predictor heats them and the
    wall face sees a pressure jump. Adiabatic walls and a gas at rest
    stay at 1e-5. (b) On 64 cells the fp32 steady state of the Couette
    flow stalls at 3e-4 on u (updates under the rounding of the
    momentum). (c) Constant mu, Pr, wall velocity and temperature; walls
    of the domain only (not the immersed or cut-cell bodies).
- **Boundary conditions: tight walls** ✅ (`feature/bc-wall-tight`; gates
  `bc_wall`, CI CPU, and `bc_wall_gpu`, CI GPU). The walls with options
  (`noslip speed / T / flux`) let no mass through any more. It lifts
  limit (a) above.
  - Cause of the leak, measured before the fix. The ghost cells of such a
    wall are not the mirror of the interior, so the Riemann flux of the
    wall face is not that of a wall: an isothermal wall under shear let
    mass in at a constant rate (Couette, 16 cells: +7.9e-3 at t = 40,
    +1.3e-2 at t = 80), and a moving ADIABATIC lid leaked too in a cavity
    (-2.6e-4 over t = 1, through the corners; not seen on the Couette
    flow, which is why the previous lot called it tight).
  - Fix. The ghost cells of these walls carry the value 2 in the solid
    mask (`CaseDef::wallAt` -> `wallAt` hook of `Amr2`, `AmrML`, `AmrGpu`,
    `AmrGpuML`). The step treats them as a body for the convective flux
    (wall flux of the interior state, no mass, no energy) and the viscous
    flux reads their values as those of fluid cells (`addViscousFluxes`,
    `viscFluxX/Y` of `euler2d.metal`: mask == 1 for a body). The
    geometric queries of the classes (restriction, reflux, tagging) do
    not see them. No new kernel, no layout change.
  - Measured. Couette, 16 cells: mass drift +2.1e-6 at t = 40 and at
    t = 80 (3700 times less, and it no longer grows); 8 to 64 cells:
    2e-7 to 2e-5. Errors unchanged or better (32 cells: 8.5e-5 on u,
    6.6e-5 on T, order 1.88). Square with the four kinds of wall: -5.9e-8
    for -2.5e-4. `cases/cavity.ini`: 1.6e-5 over 61000 steps for 2.2e-3;
    centre-line minimum -0.2117 U (Ghia -0.2109; -0.2094 before), v
    +0.1774 / -0.2497 U (+0.1753 / -0.2453).
  - GPU: `AmrGpuML` against `AmrML` 4.4e-6, and now `AmrGpu` against
    `Amr2` 4.3e-6 (the classes the runner picks for a 2-level case).
  - Limits: not done for WENO nor for cut cells (lifted since, see
    below). Plain `noslip` and
    `reflective` are unchanged (exact mirrors, tight by symmetry).
- **A blast that is still leaving: refinement box and buffer** ✅
  (`feature/bc-open-blast`; gates `refine_box`, CI CPU, `refine_box_gpu`,
  CI GPU; case `cases/rocket_far.ini`). Answer to the negative result of
  the relaxed outflow on the rocket: not a new side, more domain.
  - Tried first and NOT kept: an outflow whose exterior follows the
    interior in velocity AND in pressure (time constant T), its pressure
    going back to the ambient one (T2). On `rocket_twogas.ini` at half
    resolution, t = 3, mean |p - p_ref| against a domain 3 times as wide:
    `transmissive` 0.038, `outflow` 0.056, the new side 0.064 (T 0.2, T2
    2), 0.069 (T 0.05), 0.069 (T 1, T2 5), 0.089 (T 0.2, T2 5), 0.111 (T
    0.2). Worse in every setting; the code was removed.
  - Why no side can do it. The error of `transmissive` sits along the
    sides (0.060 there, 0.017 in the middle half) and grows from the time
    the front reaches them: what is missing is what comes back from
    outside behind the front. A side only knows the interior.
  - What was built: `[amr] refine_box = x0 x1 y0 y1`. Outside the box the
    gradient criteria tag nothing (the bodies are still followed), in the
    six AMR classes. The domain is enlarged and the added part stays at
    the base resolution.
  - Measured on the rocket (same metric): buffer of 1 on each side, base
    twice as coarse and one more level: 0.0087 in 63 s; buffer of 2:
    0.0042 in 66 s; buffer of 4: 0.0026 in 73 s; buffer of 4 with the
    base of the case: 0.0013 in 97 s. The case alone: 0.038 in 46 s; the
    reference: 103 s. A base 4 times as coarse with 4 levels gains
    nothing (72 s, 430 patches).
  - Gate `refine_box` (blast in the unit square, reference 3 times as
    wide, AmrML and Amr2): unit square alone 1.9e-2; buffer of 0.5
    refined in the box 1.5e-4 for 1.34 times the patch-steps; the same
    buffer refined everywhere 3.4e-6 for 3.2 times; base twice as coarse
    on 3 levels 3.3e-4; no patch away from the box. `refine_box_gpu`:
    `AmrGpuML` / `AmrML` 2.6e-6, `AmrGpu` / `Amr2` 2.7e-6, same
    hierarchy at every step.
  - Seen on the way: the jet under the rocket is sensitive. Two domains
    of different sizes with the same cells (8 x 8 and 12 x 10) are 0.002
    apart next to the rocket at t = 2, before anything can come back from
    their sides, and 0.016 at t = 3 (0.008 over the domain). Probable
    cause, not checked: the rounding of the cell size (8/320 for 12/480).
    Any comparison of such fields has this floor; the trajectory does not
    (same to 6 digits).
  - Limits: a box only (one rectangle); the buffer costs what its base
    cells cost (the levels are not subcycled in the rocket cases); its
    width is chosen by hand.
- **Tight walls with WENO and cut cells; WENO mass drift** ✅
  (`feature/bc-wall-tight-weno`; gates `bc_wall` test 5, CI CPU, and
  `bc_wall_gpu`, CI GPU, three more pairs of classes and the moving body).
  Lifts the limit left by the tight walls.
  - Measured first, on `cases/cavity.ini` (t = 20, 2 levels): mass drift
    4.1e-4 with WENO and 2.3e-5 with cut cells (a square body in the
    middle), both growing with time, for 1.5e-7 with MUSCL.
  - Found on the way: under WENO the walls were NOT the main cause. The
    SSP-RK3 stages were coded a u0 + b adv; in fp32 the weights 1/3 and 2/3
    sum to 1 + 3e-8, so the mass grew by 3e-8 per step whatever the
    boundaries (Couette flow, 16 cells: +1.5e-4 over 5000 steps, tight or
    not). Now adv + a (u0 - adv), in `Weno2D.hpp`, `AmrML` and the Metal
    kernels (`rkUpdateBody`, `rkUpdateYBody`): every WENO case changes at
    rounding level.
  - What the walls did leak. WENO and cut cells have no half-step
    predictor: left as ghost-cell walls they leak only while the flow
    settles, not at a constant rate as MUSCL did. Couette flow, t = 40:
    -1.2e-5 (WENO), -1.3e-5 (cut cells). The earlier text of
    `docs/CASE_FORMAT.md` gave them the MUSCL figures (+7.9e-3): wrong,
    corrected.
  - Fix. WENO5: the faces of mask value 2 get the wall flux of the
    reconstructed interior state (`wenoFluxes`, `wenoFluxBody`; same
    `wallAt` hook as MUSCL). Cut cells: the side mask their fluxes already
    receive carries, 4 bits higher, the sides that are tight walls
    (`CaseDef::tightSides` -> `AmrConfig::tightSides`; `cutCellDcO2`,
    `moving::rate`, `ccFlux*o2Body`, and `MV_WALLX/Y` flags for the moving
    kernels), on `Amr2`, `AmrML`, `AmrGpuCut`, `AmrGpuMLCut`.
  - Measured after. Couette flow: +3.8e-7 (WENO), +4.9e-7 (cut cells),
    errors unchanged (2.1e-5 on u, 2.3e-4 on T). Cavity, t = 20, 2 levels:
    WENO 1.3e-6 on CPU and on GPU (4.1e-4 before); cut cells 1.7e-6 on
    CPU, 2.9e-6 on GPU (2.3e-5 before), and no longer growing.
  - GPU lock-step, start from rest in a square with the four kinds of
    wall: WENO 1.3e-6; cut cells with a body at rest 1.8e-5 (`AmrGpuMLCut`
    / `AmrML` and `AmrGpuCut` / `Amr2`); moving body 1.1e-6.
  - Also fixed: `AmrGpuCut` never told its patches which of their edges
    are physical sides (constant reconstruction there, as `Amr2` does);
    it does now.
  - Limits. Not with two gases (the runner prints a note; MUSCL done
    since, cf. "Tight walls with two gases"). With cut cells
    a side with two conditions of which only one is such a wall stays a
    ghost-cell wall (note printed). Not the walls: with cut cells on 3
    levels the same cavity drifts by 7e-5 on CPU (5e-5 without the tight
    walls) and 1.5e-4 on GPU; explained in the next entry.
- **Mass drift on 3 levels: fp32 rounding, not a defect** (investigation,
  `fix/cutcell-mass-3levels`; no code change).
  - Question: the cavity of the previous entry drifts by 2e-6 on 2 levels
    and 7e-5 on 3 with cut cells. A flux that does not balance?
  - No. The same run with `Real = double` (CPU classes, scratch build)
    drifts by 2.7e-15: the 3-level cut-cell path (fluxes, reflux,
    restriction, regridding) is exactly conservative.
  - Ruled out on the way: regridding (mass jump summed over 2300 regrids:
    2e-11); the body (same drift with no body at all); the tight walls
    (same without).
  - Where it comes from: one patch of level 1 and one of level 2 in the
    corner where the lid leaves the wall are enough (+1.8e-6 at t = 2 for
    1e-7 without them; patches forced anywhere else: 1e-7 or less). The
    density falls to 0.6 there and the time step is the viscous one.
  - It is not a rate. With the time step it changes sign and size: cfl
    0.4, 0.2, 0.1 and 0.4 without subcycling give +1.8e-6, +2.2e-7,
    -2.2e-6, -2.0e-6. MUSCL in the same corner gives the same spread
    (-3.2e-7, -5.5e-7, -1.7e-6, -1.1e-6): nothing is specific to cut
    cells. The 7e-5 at t = 20 is 2e-9 per step, under the floor of 1e-8
    per step and per active patch the conservation gates are set on.
  - Reading (consistent with the above, not proved cell by cell): each
    fp32 update rounds to the nearest representable density; in a slowly
    changing flow with small steps the same cells round the same way step
    after step, so what a face takes from one cell is not exactly what the
    next one receives.
  - Not done: a compensated update would remove it at the price of one
    more buffer per grid on CPU and GPU (backlog). A gate that builds a
    CPU class in double precision and asks for 1e-12 would catch a real
    flux imbalance hidden under this floor; it needs a switch on `Real`
    in `core/Types.hpp`, not added without a decision.

- **Heated bodies, lot 1: cut cells at rest on the CPU** ✅
  (`feature/body-walls`; gate `body_wall`, CI CPU; case
  `cases/hot_disk.ini`). `[solid] wall.N = T TW | flux Q`: the wall of a
  body, adiabatic until now, can be held at a temperature or let a heat
  flux in, body by body.
  - Scope decided with the user: temperature and flux (no tangential
    speed), on cut cells AND on the staircase, body by body. In lots:
    1. cut cells at rest, CPU (this one); 2. staircase bodies, CPU then
    GPU; 3. cut cells on the GPU; 4. moving bodies.
  - How. The embedded wall of a cut cell already probes the velocity a
    distance d_n from the wall for its shear; the same probe gives the
    temperature, and the wall takes k (T_probe - TW) / d_n from the gas, or
    gives Q (`cutCellDcO2`, hook `bodyWallAt` of `Amr2` and `AmrML`). The
    option of a cut cell is that of the region holding a point just
    behind its wall (`CaseDef::bodyWallAt`): no per-cell storage.
  - Measured (`body_wall`). Conduction between a body at T = 1.5 and a
    body at T = 1 whose walls fall inside the cells: error on T 4.5e-4,
    1.3e-4, 3.7e-5 with 16, 32, 64 cells (order 1.81); adiabatic bodies:
    0.48. Flux on one body, temperature on the other: 7.8e-5. Two levels:
    1.2e-4 with 16 cells (AmrML and Amr2) for 4.5e-4 on one. A disk at T =
    1.5 in a square with sides at T = 1: heat taken by the sides 0.7669 for
    0.7688 by the shape-factor formula 2 pi / ln(1.08 w / D) (-0.2 %, a
    formula good to a few percent), steady to 8.6e-8 at t = 8.
  - Limits: the runner refuses `wall.N` without cut cells, on `backend =
    hybrid`, with moving bodies or two gases (lots 2 to 4). The wall
    temperature and flux are constants.
- **Heated bodies, lot 2: staircase bodies, CPU and GPU** ✅
  (`feature/body-walls-staircase`; gates `body_wall` tests 5 and 6, CI CPU,
  and `body_wall_gpu`, CI GPU; case `cases/hot_bodies.ini`).
  - How. A staircase wall sits on cell faces: the viscous flux mirrors the
    fluid cell into a ghost, until now with its own temperature
    (adiabatic). The ghost now takes 2 TW - T (the mean is TW) or
    T + Q h / k (the difference carries Q), as on the sides of the domain
    (`addViscousFluxes`; `bodyGhost` in `shaders/euler2d.metal`).
  - Option per body without a new buffer: the solid mask carries it. Mask
    values: 1 body with an adiabatic wall, 2 ghost of a tight wall of the
    domain, 3 + k body with the option k of a table of 8
    (`AmrConfig::bodyWalls`, `wkind` / `wval` at the end of the kernel
    `Params`). `CaseDef::solidAt` returns the value; the four AMR classes
    carry the mask as before. The tests `== 1` on the mask became
    `maskBody` / `isBody`.
  - Measured, CPU (`body_wall`). Flat walls on cell faces, 16 cells: T / T
    3.7e-7 (the linear field is exact for the scheme; adiabatic: 0.47),
    flux / T 1.9e-5. Two levels: 2.4e-4 with 16 cells and 6.2e-5 with 32
    (order 1.95): the error left is that of the interpolation between
    levels, not of the wall; Amr2, flux / T: 8.2e-5. Staircase disk at T =
    1.5 in a square at T = 1, 64 cells: heat rate 0.7805, +1.8 % of the cut
    cells (0.7669) and +1.5 % of the shape-factor formula.
  - Measured, GPU (`body_wall_gpu`). A disk at T = 1.5, a rectangle with a
    flux and an adiabatic one in a square at T = 1, 2 subcycled levels,
    1091 steps: AmrGpuML against AmrML 1.9e-6, AmrGpu against Amr2 2.2e-6,
    same hierarchy (16 fine patches). Witness: the same GPU run with the
    table emptied keeps T = 1 to 1.2e-7, for 0.46 with the options.
    `cases/hot_bodies.ini` through the runner: 9.7 s hybrid, 26.6 s cpu,
    same density range.
  - Limits: `scheme = muscl` and a single gas (the WENO and two-gas steps
    do not read the body mask in their viscous flux); 8 distinct options
    per case; a staircase wall is where the faces are, so an oblique or
    curved wall keeps the error of the staircase (1.8 % on the disk).
    Left: cut cells on the GPU (lot 3), moving bodies (lot 4).
- **Heated bodies, lot 3: cut cells at rest on the GPU** ✅
  (`feature/body-walls-cutcell-gpu`; gate `body_wall_gpu`, cut-cell pairs).
  - How. The option of a wall now rides the moments of its cut cell
    (`EBFace::wall`), filled by `CaseDef::cutCellMoments` from the region
    that cuts the cell: the CPU scheme and the upload of the GPU geometry
    read the same field. The hook `bodyWallAt` of lot 1 (a point probed
    behind the wall) is gone. On the GPU the per-cell geometry record
    `CCMom` grows from 8 to 10 floats (`wkind`, `wval`) and `ccDcO2Body`
    adds the heat term, as `cutCellDcO2`.
  - A trap found on the way: the gradient kernels read the fluid fraction
    through a float view of the geometry buffer with a hard-coded stride
    of 8 (`ccGradBody(q, geo, 8, 0, ...)`). With 10 floats per cell every
    cut-cell GPU run went wrong, without any option (`bc_wall_gpu`: 1.2e-1
    for 1.7e-5). Stride fixed, and a `static_assert` on `sizeof(CCMom)`
    now points at it.
  - Measured (`body_wall_gpu`). The disk at T = 1.5, the rectangle with a
    flux and the adiabatic one as cut cells, 2 subcycled levels, 1152
    steps: AmrGpuMLCut against AmrML 9.9e-6, AmrGpuCut against Amr2 1.0e-5,
    same hierarchy; T next to the disk 1.429 (staircase: 1.425).
    `bc_wall_gpu` back to 1.7e-5. `body_wall` (CPU) unchanged after the
    move of the option to the moments. `cases/hot_disk.ini` through the
    runner to t = 8: 35.8 s cpu, 54.7 s hybrid (64 x 64 on one level: too
    small for the GPU to pay), same density range.
  - Limits: bodies at rest (lot 4: moving bodies); should two bodies with
    different options cut the same cell, the last one gives its option.
- **Heated bodies, lot 4: moving cut-cell bodies, CPU and GPU** ✅
  (`feature/body-walls-moving`; gates `body_wall` test 7 and
  `body_wall_gpu`, moving pairs; case `cases/hot_moving_body.ini`).
  - How. `moving::rate` and the kernel `mvRateBody` add the heat term to
    the traction of the moving wall, with the same probe. The option per
    cell comes from the body that cuts it at the start, the middle or the
    end of the step (`cutcell::wallsOfCells`, `MovingGeometry::wall`); the
    AMR classes get the option of each body in the order of `bodiesAt`
    (`bodyWalls`). On the GPU it rides the per-step record `MVMom` without
    growing it: two flag bits and the free float `pad1`. The grids that a
    moving case sends through the scheme at rest read it in their moments
    (`buildPolygons` with the options).
  - Measured, CPU (`body_wall` test 7). The lower body slides at U = 0.8
    under a body at rest (Couette flow with viscous heating, exact): T 1.5
    / T 1, error on T 7.5e-4 and 2.0e-4 with 16 and 32 cells (order 1.90),
    on u 6.8e-6; flux on the sliding body / T 1: 8.0e-5; 2 subcycled
    levels, 16 cells: 1.3e-4; adiabatic bodies: 0.44.
  - Measured, GPU (`body_wall_gpu`), in the driven square of `bc_wall_gpu`.
    A translating rectangle with a flux and a rectangle at rest at T = 1.5,
    2 levels, 1573 steps: AmrGpuMLCut against AmrML 1.9e-5. The translating
    rectangle held at T = 1.5: 3.6e-7 over the first 14 steps (T next to it
    already 1.375).
  - **Finding: a moving isothermal wall on two levels amplifies rounding.**
    Over a long time the last pair drifts apart: 3.3e-3 at t = 1. It is not
    the GPU: AmrML run twice with initial pressures 2.4e-7 apart ends up to
    1.6e-3 apart as well (5e-7 with an adiabatic wall), from the 18th step
    on, and the two come back together afterwards (1.7e-5 at step 300).
    Needs the motion AND two levels: 1.2e-5 on one level, 1.9e-6 with the
    body 100 times slower; a flux on the moving body: 4e-6. The exact
    Couette test passes on two levels, where the wall slides without
    changing the cut cells. Likely the wall term k (T - TW) / d_n in the
    small cells the motion creates on the fine level (stiff: about
    0.7 / kappa per fine step); cause not pinned down. Hence the short
    horizon of the isothermal moving pair of the gate.
  - Also found: on `main`, a body moving in a gas at rest between sides all
    at T = 1 (no option anywhere) already gives 7e-4 between AmrGpuMLCut
    and AmrML at t = 1, for 1.1e-6 in the driven square of `bc_wall_gpu`.
    Not looked into.
  - `cases/hot_moving_body.ini` through the runner: 42.9 s hybrid, 113.5 s
    cpu, same density range (0.6686 to 1.1950).
  - Limits: single gas; rotating and free bodies take the same path but
    only translation is gated; on an injecting cell the heat goes through
    the whole wall of the cell, injecting piece included; an aligned moving
    wall (lying on cell faces) is not seen as cut by its cell and stays
    adiabatic there.

- **Tight walls with two gases** ✅ (`feature/tight-walls-two-gas`; gates
  `bc_wall` test 6 and `bc_wall_gpu`, two-gas pair; case
  `cases/cavity_two_gas.ini`).
  - How. The two-gas MUSCL step (`step2DY`, kernels `flux_x_y` /
    `flux_y_y` and their pool versions) reads the mask of the class: on
    the faces of a ghost cell of value 2 the flux is the wall pressure of
    the interior face state with its own gamma (`wallPressureG`, moved to
    `physics/TwoGas.hpp`), so no mass, no gas 2, no energy, and a contact
    at rest for Gamma; the viscous flux still reads the ghost. `AmrML` and
    `AmrGpuML`; the runner wires `wallAt` with `[species]` under MUSCL.
  - Measured. Couette flow, 16 cells, t = 40 (CPU): mass +2.0e-6 for
    +8.4e-3 as ghost-cell walls, errors unchanged (2.2e-5 on u, 2.3e-4 on
    T); on 2 levels +4.6e-6. Cavity with two gases, t = 20, 2 levels: 1.6e-7
    on CPU, 7.9e-7 on GPU (2.2e-4 before). GPU lock-step in the square
    with the four kinds of wall: 7.2e-6, gas 2 and Gamma compared too.
  - Bug found on the way: the two-gas `init` of `AmrGpuML` never built the
    mask of the base level (nothing read it with two gases). The lock-step
    gate missed the effect when fine patches covered every wall; it now
    also gates the mass drift of the GPU class (1e-6).
  - Mass of gas 2: −1.4e-4 at t = 40 in the Couette flow (1.4e-8 per
    step, 3.0e-8 on 2 levels), +1.1e-2 as ghost-cell walls. It is the fp32
    rounding of the smeared interface, not the walls: the same run built
    once in double precision gives 3e-15 (and 7e-16 on the mass).
  - Limits. MUSCL only: with two gases WENO and cut cells keep ghost-cell
    walls (note printed; done in the next entry). With `mu > 0` both gases need the same gamma =
    1.4 (the viscous flux and the wall ghosts use the single-gas law);
    older than this lot and not checked by the runner.

- **Tight walls with two gases, WENO5 and cut cells** ✅
  (`feature/tight-walls-two-gas-weno-cut`; gates `bc_wall` test 6 and
  `bc_wall_gpu`, two-gas WENO5 pair and Euler cut-cell pairs).
  - Found first: the two-gas WENO5 scheme had **no viscous flux** (`mu`
    silently ignored: a lid-driven cavity stayed at rest). `wenoFluxesY`
    and the kernels `weno_flux_x_y` / `weno_flux_y_y` now add the viscous
    flux of the one-gas scheme, then take the mask of the tight walls
    (wall pressure with the gamma of the interior face state). No case of
    `cases/` used WENO5 with two gases and `mu > 0`.
  - Cut cells with two gases are Euler only (the runner refuses `mu > 0`),
    where a `noslip` wall with options acts as a plain wall: `moving::rateG`
    and the kernel `mvFaceG` take the tight sides (`MV_WALLX/Y` flags) like
    the one-gas balance. The runner no longer prints a note for two gases.
  - Measured. Couette flow with two gases under WENO5, 16 cells, t = 40:
    2e-5 on u, 2.3e-4 on T, mass +1.1e-6 (−1.2e-5 as ghost-cell walls), gas
    2 at the rounding of the interface (9e-9 per step). Cavity with two
    gases under WENO5, t = 20: 1.3e-6 on CPU and on GPU. GPU lock-step:
    WENO5 6.4e-6; cut cells, pressure jump around a body at rest: 2.5e-5,
    fluid mass −2.4e-8 on CPU and GPU (+3.1e-4 as ghost-cell walls).
  - Not these walls: with the body moving the same Euler pair differs by
    1.1e-3 between CPU and GPU in 144 steps (masses tight: −1.1e-8 and
    −2.3e-8). The gap is there without the tight sides (1.9e-3) and with
    one gas (7.6e-4 tight, 1.4e-3 not): the backlog item on a body moving
    in a gas at rest. Printed by the gate, not gated.
  - Limit. `mu > 0` with two gases still needs gamma1 = gamma2 = 1.4 (lifted
    in the next entry).

- **Viscous flux with two gases of different gamma** ✅
  (`feature/viscous-two-gas`; gates `bc_wall` test 7 and `bc_wall_gpu`,
  two-gas pairs now at gamma 1.4 and 5/3; case `cases/cavity_two_gas.ini`).
  - Before: with `mu > 0` the two-gas schemes took the temperature and the
    conductivity from the one-gas law (gamma = 1.4), whatever the gases;
    the ghosts of the `noslip` walls too.
  - How. `addViscousFluxes` takes the Gamma field: pressure of each cell
    from its own Gamma, conductivity of a face mu (1 + Gamma) / Pr at the
    mean Gamma of its two cells (`heatConductivityG`; same mu, Pr and gas
    constant for both gases). Kernels `viscFluxXG` / `viscFluxYG` in the
    two-gas predictor, flux and WENO5 kernels. Viscous time-step limit
    with the larger gamma. Ghosts of the `noslip` walls built in the gas
    of their mirror cell (`CaseDef::wallSide_`, through
    `fillSpeciesPhysical`, which the runner now wires for them too).
  - Measured, gamma 1.4 under 5/3, MUSCL and WENO5 alike. Couette flow: T
    to 1.4e-3, 3.6e-4, 8.9e-5 at 8, 16, 32 cells (order 2.0; 1.2e-2
    against the one-gas solution). Heat flux through both layers: 1.0e-3
    at 32 cells (3.8e-2 against the one-gas solution); the heated layer
    expands and the interface settles at y = 0.527, inside a cell: order
    1 at most there. GPU lock-step: 1.1e-5 (MUSCL), 5.8e-6 (WENO5).
    Cavity with the two gases, t = 20: mass 2.7e-7 on CPU, 1.4e-6 on GPU.
  - Also: the two-gas `init` of `AmrGpuML` now fills the ghosts of the
    scalars as `AmrML` does. The two-gas pairs of `bc_wall_gpu` tag at
    0.005: at 0.01 a patch came back one regrid apart on the two classes
    near t = 0.84 (a tag at the threshold, decided by the rounding; states
    8e-5 apart for a while, 3.7e-6 before).
  - Limits. One mu, one Pr and one gas constant for both gases; no
    diffusion of one gas into the other; not with bodies (two gases with
    cut cells stay Euler only; lifted by the next entry).

- **Viscous cut cells with two gases** ✅
  (`feature/viscous-cutcell-two-gas`; gates `body_wall` test 8 and
  `body_wall_gpu`; case `cases/hot_moving_body_two_gas.ini`).
  - Before: the runner refused `mu > 0` and `wall.N` with two gases and
    cut-cell bodies.
  - How. `moving::rateG` takes `mu` and gets the viscous terms of
    `moving::rate`: Stokes + Fourier on the faces with the pressure of
    each cell from its own Gamma and the conductivity at the mean Gamma
    of the two cells, no-slip traction of the wall and its work, thermal
    option of the wall with the conductivity of the gas of the cell.
    Nothing for phi and Gamma. Kernels `mvFaceG` and `mvDuGBody` mirror
    it. Viscous time-step limit of `AmrGpuMLCut` with the larger gamma.
  - Measured, a wall sliding at 0.8 and held at T = 1.5 under a wall at
    T = 1. Gas 2 alone (gamma 5/3): T to 8.8e-4 and 2.3e-4 at 16 and 32
    cells (order 1.9), u to 1e-5. Gamma 1.4 under 5/3: 5.4e-3 and 2.5e-3
    (4.1e-2 against the one-gas solution); with a heat flux on the
    sliding wall 1.3e-3; on two levels 3.6e-3 at 16 cells. The interface
    settles inside a cell (y = 0.589): order 1 at most there. GPU
    lock-step, a moving body with a flux and a body at T = 1.5 in the two
    gases, 1862 steps: 1.6e-5, same hierarchy (1.9e-5 with one gas).
    `hot_moving_body_two_gas.ini`, 11569 steps: mass drift 2.9e-5 on CPU
    and GPU, same density range.
  - Limits. Those of the entry above (one mu, one Pr, one gas constant,
    no diffusion between the gases); no `[reaction]` with two-gas cut
    cells; body walls without a tangential speed of their own.

- **CPU/GPU gap of a moving body: the slope limiter of the cut cells** ✅
  (`fix/moving-body-cpu-gpu-gap`; gates `bc_wall_gpu`, moving body with
  two gases now gated at 1e-4, and `body_wall_gpu`, moving isothermal wall
  now to t = 1).
  - Symptom: a body moving in Euler on two levels, CPU and GPU 1.9e-3
    apart after 144 steps (1e-6 on one level, or at order 1).
  - Cause: not the GPU port. The CPU class run twice, the initial state
    one ulp apart, drifts as much (6.2e-4); without the limiter, 1e-6. The
    Barth-Jespersen limiter of `lsqGradients` gave ONE factor to the whole
    gradient, tested on the 8 neighbours: a lateral slope just beyond the
    tolerance scaled the wall-normal slope by tol/|d|, so one ulp on d
    became up to 50 ulp on the face state, step after step, worst in the
    small cells a body is about to cover.
  - Fix: the limiter acts direction by direction (x slope against the
    neighbours along x, y slope against those along y), then one factor
    for the diagonal neighbours on the slopes already limited (without
    it, a negative density at the corner of a jet: mass off by 6e-3 in
    `body_rotation`). CPU `lsqGradients`, kernels `ccGradBody` and
    `mvGradGBody` (`bjLim`).
  - Measured, 144 steps: CPU against GPU 1.3e-6 on two levels (1.9e-3);
    CPU against itself one ulp apart 1.6e-6 (6.2e-4). `bc_wall_gpu`,
    moving body with two gases: 1.1e-6 (1.9e-3). `body_wall_gpu`, moving
    isothermal wall to t = 1, 1548 steps: 4.9e-7 (it was limited to the
    first 0.015). The 36 cut-cell gates pass with their thresholds
    unchanged; disk at T = 1.5 in a square: heat within 0.01 % of the
    shape factor formula (0.2 %).
  - Not rerun: the gates without cut cells (the change is in the
    cut-cell gradients only), `cutcell_viscous`.

- **Gases with their own viscosity, Prandtl number and gas constant** ✅
  (`feature/gas-properties`; gates `gas_props` and `gas_props_gpu`; case
  `cases/cavity_two_fluids.ini`).
  - Before: one mu, Pr = 0.72 and T = p / rho for both gases.
  - Grammar: `[species] mu1, mu2, pr1, pr2, r1, r2` (defaults: the
    top-level mu, 0.72, 1). Without any of these keys the CPU classes
    are unchanged bit for bit; the Metal kernels keep the same formulas
    but compile with one more branch, which moves the GPU rounding (the
    two-gas pairs of `bc_wall_gpu` now tag at 0.002: at 0.005 a tag at
    the threshold put a patch one regrid apart on the two classes).
  - How. `GasTransport` (`physics/TwoGas.hpp`): T = p / (rho R(Y)), R
    mass-weighted (exact); mu and mu / Pr mass-weighted in a cell (a
    mixing rule); k = R (1 + Gamma) mu / Pr; a face takes the mean of its
    two cells. `addViscousFluxes` takes it with phi; the ghosts of the
    `noslip` walls hold the temperature with the R of their gas and take
    its conductivity for a flux; the viscous time-step limit takes the
    diffusivity of each cell (CPU and GPU classes alike: with one bound
    for the grid, the GPU class made 2.4 times more steps in the cavity).
    Kernels: `viscFluxXG` / `viscFluxYG` read the properties from the
    parameters (`trOn`), so the MUSCL predictor, the fluxes and the WENO5
    kernels follow.
  - Measured, gas 2 with half the viscosity, Pr = 1, R = 2, 32 cells
    between two walls. Gas 2 alone, Couette: T 7.0e-5 (order 1.7), u
    8e-5. Gas 1 under gas 2, Couette: u 1.0e-2, T 4.0e-4 (2.4e-1 and
    1.2e-2 with the properties of gas 1 for both). Heat flux through both
    layers: T 3.2e-3 (5.5e-2). MUSCL and WENO5 alike. Drift of the mass
    3.3e-4 and of gas 2 8e-4 over 43000 steps: 8e-9 and 2e-8 per step,
    the fp32 rounding of the smeared interface (gated per step). GPU
    lock-step on two levels: 1.7e-5 (MUSCL), 6.2e-6 (WENO5). Cavity with
    the two fluids, t = 20: 11069 steps and the same density range on CPU
    and GPU, mass 3e-7 and 1e-7.
  - Limits. The interface lies inside a cell where the properties jump:
    order 1 at most (u to 1e-2 for a shear velocity of 1.5). With too
    small a viscosity the steady state stalls on the fp32 rounding (u
    2e-4 with mu = 0.02 at 32 cells). Not with bodies (staircase or cut
    cells) nor `[reaction]`: refused by the runner. No diffusion of one
    gas into the other, no dependence of mu on the temperature. Open
    sides and inlets are untouched: they are written on rho and p.

- **Gases with their own properties around cut-cell bodies** ✅
  (`feature/gas-properties-cutcell`; gates `gas_props` test 4 and
  `gas_props_gpu`; case `cases/hot_moving_body_two_fluids.ini`).
  - Before: the runner refused `[species] mu1, ...` with `[solid]`.
  - How. `moving::rateG` takes the `GasTransport`: on the faces T = p /
    (rho R(Y)) and the means of the viscosities and conductivities of the
    two cells; at the wall the viscosity of the gas of the cell for the
    no-slip traction, its conductivity and its R for `wall.N = T TW`.
    Kernels `mvFaceG` and `mvDuGBody` mirror it (`trOn` in the
    parameters). Viscous time-step limit of `AmrGpuMLCut` from the
    diffusivity of each cell, as `AmrML`.
  - Measured, the two layers of `gas_props` between two bodies whose
    walls fall inside the cells (y = 0.27 and 0.81), 32 cells. Couette,
    the upper body sliding: u 1.3e-2, T 8.4e-4 (2.4e-1 and 1.0e-2 with
    the properties of gas 1 for both). Heat flux through the lower body:
    T 2.0e-3 (2.7e-2). Drift of the mass -2e-5, of gas 2 +7e-5 over 42000
    steps. GPU lock-step on two levels, a moving body with a heat flux and
    a body at T = 1.5 across the two gases, 2007 steps: 7.6e-7, same
    hierarchy, same time step. `hot_moving_body_two_fluids.ini`: 9680
    steps on CPU and GPU, same density range, mass 1.5e-5.
  - Limits. Those of the entry above (order 1 at the interface, mixing
    rule, no `[reaction]`). Injection through a body is untouched: the
    injected state gives rho and p.

## Backlog (pulled into a milestone when it serves, never in the abstract)

Steady-state mode (local time stepping — would give the log residuals their
full meaning **and unblock the internal nozzle regimes**; cf. nozzle lesson);
a compensated update (the bits
lost by each fp32 update carried to the next step) if the rounding drift of
the mass ever matters, cf. the entry on 3 levels below; walls of bodies
with a tangential speed (rotating cylinder); open sides: try `outflow P relax T` on the nozzle jet and `farfield` on
the free stream of Blasius (both exist, neither tried there); Richardson tagging;
perf (GPU pipelining, GPU ghost fill, multi-level
syncs); GPU kernel for the sides built from the waves and the walls with
options (planned as the last lot of the boundary-condition work, NOT
done: the GPU fills physical ghosts only between the two stages of the
moving cut-cell path, so it would speed up only a case with moving bodies
AND such a side, about 10 % measured on `rocket_twogas` with `outflow`
sides; no case does that, the rocket cases keep `transmissive`); point probes; ellipse/polygon regions; 4-quadrant 2D Riemann;
refinement ratio 4; additional sources (Coriolis, heating); Metal System Trace
(requires full Xcode).

## Non-goals (to stay focused)

- No MPI / multi-machine — one Mac is the project's scope.
- No turbulence models (RANS/LES) and no implicit solver.
- Not a production code at *scale* (unstructured meshes, all-round generality)
  — but an **industrial-grade UX** *is* an explicit goal (facet 4): ease of use
  over generality, code readability over extreme optimization.

## Lessons learned (design notes)

- **Physical BCs of edge patches: always at the fine level**
  (`fillPatchPhysical`). Prolongating the coarse ghosts at the domain edges
  breaks consistency as soon as a wave touches the boundary — a bug found in
  phase 7, two orders of magnitude on conservation.
- Float32 conservation gates are calibrated on the **measured rounding floor**
  (~1e-8/step per active patch), not on an ideal value; the discriminating
  test is the contrast with/without refluxing on a frozen mesh crossed by the
  waves.
- Apple Silicon benchmarks: ±30% variance on small cases (GPU frequency
  governor) — always best-of-N, and large cases are more reliable.
- Convergence order is measured **in a smooth regime AND on the right grid
  regime**: TVD limiters cap at 4/3 at smooth extrema (sine), the O(A²)
  nonlinear steepening caps the return-to-IC tests at large N, and the fp32
  floor caps everything below ~1e-6 — each gate must know which of the three
  it is measuring.
- Reflecting walls under gravity: extrapolate the pressure hydrostatically
  into the ghosts (the mirror reverses the gradient and pumps energy up to
  blow-up).
- Tagging: stencils must read the ghosts (never clamp at patch seams); the
  periodic wrap applies to ALL levels including the parent coordinates of the
  prolongation; the regrid cadence must be per-level (scale-invariant buffer).
- **The rendering shader reads the same memory as the solver**: the NG 2→3
  transition (v1.3) was verified bit-identical on the DATA path (headless
  output), but the live fragment shader hardcoded the ghost offset (`+2`, width
  `nx0+4`) → all displayed cases garbled (whatever the scheme) while the gates
  passed. The ghost offset is now passed as a uniform (`ng`). Lesson: a
  "bit-identical" check must cover ALL consumers of the memory, not just the
  solver — the zero-copy rendering is one.
- **C-D nozzle: regimes & steady convergence** (declarative `backpressure` BC
  added: staircase schedule `t0 p0 t1 p1 …`). The backpressure sweep and the
  per-regime cases revealed two STRUCTURAL limits (not bugs), each pointing to
  a backlog item: (a) convergence to a subsonic STEADY state is very slow in
  explicit (the throat M creeps up over tens of time units, and the true first
  critical — choking — is lower than the 1D prediction because of boundary-
  layer / immersed-boundary blockage) → **steady-state mode (local time
  stepping / pseudo-time)**; (b) in an open domain, the jet exhausting into a
  quiescent ambient creates a mixing layer + outflow reflections
  (`backpressure` transmissive in supersonic) that prevent a clean steady state
  and stiffen the time step → **characteristic non-reflecting outflow**. As a
  bonus: the transonic normal shock is intrinsically unsteady (λ shock train +
  separation), and the over/under-expanded regimes have a turbulent jet (KH)
  that never freezes — the useful "established" state there is the near-exit
  SHOCK structure, not a frozen field. Key diagnostic: plot the **Mach field +
  M=1 sonic line**, not the schlieren (which over-reacts to AMR noise and exit
  mixing — it made me wrongly conclude there was a shock).
- **Stiff inviscid KH = ill-posed** (σ ∝ k, no cutoff): the fine roll-up
  structure is amplified truncation noise, hence SCHEME-DEPENDENT. MUSCL and
  WENO5-HLLC diverge completely in the small billows (different patterns, not
  just +14-19% enstrophy on the primary roll), and refining gives MORE
  roll-ups, never convergence. To compare two schemes you need a physical
  cutoff — `mu > 0` or a resolved-thickness tanh shear layer (cf. Lecoanet
  2016) — then both converge to the same field, WENO5 at lower resolution. The
  flux splitting (LLF) makes it worse: it dissipates ∝ |u|+c on ALL waves, so
  it smooths contacts and shear that HLLC keeps sharp.
