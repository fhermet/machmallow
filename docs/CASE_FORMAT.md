# `.ini` case-file reference

Exhaustive reference for the case file (`CaseDef` + `AmrConfig`). For a
step-by-step tutorial see [`docs/GUIDE.md`](GUIDE.md); for a quick cheat
sheet: `./build/run --list`.

File conventions: INI format; `#` **and** `;` start a comment; **one key per
line**. Unknown keys are flagged by `./build/run --check`.

---

## Top-level keys (no section)

| Key | Default | Meaning |
|---|---|---|
| `t_end` | 0.2 | final physical time |
| `cfl` | 0.4 | CFL number |
| `mu` | 0 | dynamic viscosity; `> 0` → Navier–Stokes (incompatible with two-gas) |
| `backend` | `hybrid` | `cpu` (reference) \| `hybrid` (Metal GPU) |
| `scheme` | `muscl` | `muscl` (MUSCL-Hancock) \| `weno5` (WENO5 + RK3; with cut-cell bodies, moving or not: WENO5 away from them, see `[solid]`) |
| `restart` | — | path to a checkpoint to resume from (cf. `[output]`) |

---

## `[domain]` — physical domain

| Key | Meaning |
|---|---|
| `x0, x1, y0, y1` | rectangle bounds |

## `[grid]` — base resolution

| Key | Meaning |
|---|---|
| `nx, ny` | base cells (**multiples of `amr.block`**) |

> Keep **square cells**: `nx/ny = (x1-x0)/(y1-y0)`, otherwise anisotropic
> accuracy (`--check` suggests the value).

## `[physics]` — sources

| Key | Meaning |
|---|---|
| `gravity = gx gy` | gravity (half-dt in the Hancock predictor + split source: a fluid at rest stays balanced); `reflective` walls become hydrostatic |

---

## `[species]` — two-gas (optional)

Enables the two-gas model (mass-fraction `Y` transport via `phi = rho·Y`,
quasi-conservative `Gamma` closure).

With `mu > 0` (MUSCL, WENO5 and cut-cell bodies; CPU and GPU) the two gases share
μ and Pr = 0.72 and the temperature is T = p/ρ (same gas constant), unless
they are given their own (`mu1`, `pr1`, `r1`, ...: see below). The
viscous flux takes the pressure of each cell from its own Γ = 1/(γ − 1)
and the conductivity of a face is κ = μ (1 + Γ)/Pr = μ γ/((γ − 1) Pr) at
the mean Γ of its two cells, so γ1 ≠ γ2 is fine. The ghosts of the `noslip`
walls are built in the gas of their mirror cell. Gate `bc_wall` test 7
(γ = 1.4 under γ = 5/3, 32 cells across): Couette flow, 9e-5 on T (order
2.0; 1.2e-2 with the one-gas formulas); a heat flux through both layers,
1e-3 (order 1 at most: the interface lies inside a cell). No diffusion of
one gas into the other. See `cases/cavity_two_gas.ini`.

With bodies: `solid_method = cutcell` (not the staircase mask), `rect`,
`triangle` and `polygon` regions, fixed or moving (`velocity.N`, `spin.N`,
`mass.N`), `backend = cpu` or `hybrid`, no `[reaction]`. A body blows the
gas of its injected state (`inject.N`): give that state `gas = 2` and the
exhaust is gas 2. See `cases/rocket_twogas.ini`. With `mu > 0` the walls of
the bodies are no-slip and take the thermal options `wall.N`: the viscous
flux, the wall shear and the heat of the wall use the pressure and the
conductivity of the gas of each cell, as above. Gate `body_wall` test 8
(a sliding heated wall, 32 cells): gas 2 alone, 2.3e-4 on T (order 1.9);
γ = 1.4 under γ = 5/3, 2.5e-3 (4e-2 with the one-gas formulas; order 1 at
most, the interface lies inside a cell). See
`cases/hot_moving_body_two_gas.ini`.

| Key | Default | Meaning |
|---|---|---|
| `gamma1` | 1.4 | γ of gas 1 (default for states) |
| `gamma2` | 1.4 | γ of gas 2 (states with `gas = 2`) |
| `mu1`, `mu2` | top-level `mu` | dynamic viscosity of each gas |
| `pr1`, `pr2` | 0.72 | Prandtl number of each gas |
| `r1`, `r2` | 1 | gas constant of each gas: T = p/(ρ R) |

### Gases with their own properties: `mu1`, `mu2`, `pr1`, `pr2`, `r1`, `r2`

Giving one of these keys lets each gas have its own viscosity, Prandtl
number and gas constant (the others keep their defaults). The temperature
becomes T = p/(ρ R) with the gas constant of the mixture, mass-weighted:
R(Y) = (1 − Y) r1 + Y r2. A state still gives `rho` and `p`: two gases at
the same pressure and temperature have densities in the ratio r2/r1 (a gas
twice lighter: `r2 = 2`, `rho` halved). The walls `noslip T TW` hold that
temperature, and `noslip flux Q` uses the conductivity of the gas next to
the wall.

In a cell the viscosity and μ/Pr are mass-weighted between the two gases (a
simple mixing rule: exact in each gas, a model in the cells where they mix)
and the conductivity is κ = cp μ/Pr with cp = R (1 + Γ): κ = μ R γ/((γ − 1)
Pr) in each gas. A face takes the mean of its two cells. `mu1` and `mu2`
are both zero (Euler) or both positive.

MUSCL and WENO5, `backend = cpu` or `hybrid`, any number of levels, and
cut-cell bodies (`[solid]` with `solid_method = cutcell`, fixed or moving):
the faces, the no-slip traction of the bodies and their thermal option
`wall.N` take the properties of the gas of each cell, and `wall.N = T TW`
holds T = p/(ρ R). Not with `[reaction]`: refused. No diffusion of one gas
into the other; viscosities do not depend on the temperature.

Gate `gas_props` (32 cells between two walls, gas 2 with half the
viscosity, Pr = 1 and R = 2): gas 2 alone in a Couette flow, T to 7e-5
(order 1.7) and u to 8e-5; gas 1 under gas 2, u to 1e-2 and T to 4e-4
(0.24 and 1.2e-2 with the properties of gas 1 for both); a heat flux
through both layers, T to 3e-3 (5.5e-2). The interface lies inside a cell
and the properties jump there: order 1 at most on u and T. Gate
`gas_props_gpu`: GPU against CPU on two levels, 1.7e-5 (MUSCL), 6e-6
(WENO5). Between two cut-cell bodies whose walls fall inside the cells:
u to 1.3e-2 and T to 8e-4 (0.24 and 1.0e-2), heat flux through a body 2e-3
(2.7e-2); GPU against CPU with a moving heated body, 8e-7. See
`cases/cavity_two_fluids.ini` and `cases/hot_moving_body_two_fluids.ini`.

## `[reaction]` — combustion (optional)

Single-step Arrhenius source on the progress variable λ (implies `species`,
with `gamma1 = gamma2 = gamma`). Strang-split around the hydrodynamics.

| Key | Meaning |
|---|---|
| `A` | pre-exponential factor |
| `Ea` | activation energy |
| `q` | heat release |
| `Tign` | ignition temperature (cutoff) |
| `gamma` | shared γ (default 1.4) |

---

## `[state.NAME]` — named primitive states

One state per `[state.<name>]` section. Referenced by IC regions, `inflow`
BCs, and `ic.default`.

| Key | Default | Meaning |
|---|---|---|
| `rho` | 1 | density |
| `u, v` | 0 | velocity |
| `p` | 1 | pressure |
| `gas` | 1 | 1 or 2 (two-gas case; `gas = 2` requires `[species]`) |
| `shock` | — | **derived state** Rankine–Hugoniot (see below) |

**Derived post-shock state**: `shock = <upstream> mach <Ms> [+x|-x|+y|-y]`
computes the post-shock R-H state for a shock of Mach `Ms` (> 1) propagating
into the (non-derived) state `<upstream>`, default direction `+x`. The solver
records the lab-frame front speed (used by `speed auto`).

---

## `[ic]` — initial condition

```ini
default = NAME           # state everywhere, before the regions
region.N = <shape> : NAME # stacked regions (N=1..99, the LAST one wins)
perturb.N = <perturbation>
```

### Region shapes

| Shape | Semantics |
|---|---|
| `halfplane a b c [speed s]` | half-plane `a·x + b·y < c`; `speed s` advances the front at normal speed `s`; `speed auto` = R-H speed of the state (a `shock=` state) |
| `band x lo hi` / `band y lo hi` | band `lo < x < hi` (or in y) |
| `rect x0 x1 y0 y1` | rectangle |
| `circle cx cy r` | disk centered at (cx,cy), radius r |
| `sinex x0 amp lambda` | cosine interface: `x < x0 + amp·cos(2π y/lambda)` |

### Perturbations (applied after the regions)

| Shape | Effect on variable `var ∈ {u,v,rho,p}` |
|---|---|
| `var sin periods amp` | `+ amp·sin(2π·periods·(x-x0)/lx)` |
| `var erf x0 width amp` | `+ amp·erf((x-x0)/width)` |
| `var sing periods amp yc sigma` | sine in x × Gaussian envelope in y (center yc, σ) |
| `p hydro yref` | hydrostatic pressure: `p += rho·gy·(y-yref)` |

---

## `[solid]` — immersed bodies (optional)

```ini
region.N = <shape>       # solid block (N=1..99; same grammar as [ic],
                         # WITHOUT a state or motion)
```

Cells whose center falls inside a `[solid]` region are removed from the flow;
fluid↔solid faces become **reflective slip walls** (mirrored normal
velocity), or **no-slip (adherent)** walls as soon as `mu > 0` (the viscous
fluxes impose zero wall velocity — validated on Blasius, gate
`immersed_noslip`). The shapes are the IC region shapes — `rect`, `circle`,
`halfplane`, `band`, `sinex` — plus **`triangle x1 y1 x2 y2 x3 y3`** (three
vertices, any order) and **`polygon x1 y1 x2 y2 ... xn yn`** (the outline of
a body: at least 3 vertices, in order around it, either way, not closed),
without the `: NAME` (a solid has no state) or `speed` (static).

A polygon may be **concave**, but its edges must not cross or touch each
other (rejected at parse time, like a repeated vertex or a zero area). Curved
shapes are given as polylines. Keep the whole region on one line (`#` and `;`
start a comment).

```ini
[solid]
region.1 = rect 0.7 1.01 -0.01 0.03   # block / aligned wall
region.2 = circle 0.5 0.5 0.1         # cylinder (staircased)
```

The **AMR automatically refines the body boundary** (fluid cells touching a
solid are tagged) in addition to shocks — useful to smooth the staircase;
standard `[amr]` rules (`levels`, `tag_threshold`, `subcycle`…). See
`cases/cylinder_bowshock.ini` and `cases/wc_step.ini`.

> **Current limits** (v1.6): `backend = cpu` **or `hybrid`** (GPU, verified
> CPU/GPU lock-step — arbitrary AMR depth and viscous no-slip on both),
> `scheme = muscl` single-gas. See the [roadmap](../ROADMAP.md). Reference
> case: `cases/shock_wall.ini` (gates `immersed_case`, `immersed_amr`,
> `immersed_gpu`).

### Exact boundary: `solid_method = cutcell`

```ini
solid_method = cutcell   # top level; default: staircase
```

The body is no longer a staircase of removed cells but an **exact embedded
boundary**: each cell knows its fluid volume fraction, its face apertures and
its wall segment (2nd order, viscous-capable, AMR at any depth on `cpu` and
`hybrid`; the boundary band is refined automatically).

The `[solid]` regions must be `circle`, `halfplane`, `rect`, `triangle` or
`polygon` (not `band` / `sinex`). Several regions are combined into **one** geometry:
they may **touch** (a ramp against a box makes a trapezoid) but must **not
overlap**, and two distinct bodies should stay at least one cell apart. A body
standing on a domain wall should continue beyond it, so the ghost cells under
it are solid too:

```ini
[solid]
region.1 = triangle 12 0 13 0 13 0.2   # nose ramp
region.2 = rect 13 20 -1 0.2           # body, continued below the floor y = 0
region.3 = rect 12 13 -1 0             # block under the ramp
```

Prefer **one `polygon`** to an assembly of touching pieces whenever a body
has a single outline:

```ini
[solid]
# the same body as above, by its outline
region.1 = polygon 12 0 13 0.2 20 0.2 20 -1 12 -1
```

Besides being simpler to write, it is more accurate: where two pieces end on
the same cell face (here the ramp and the box at x = 13, y = 0.2), the
assembly counts the solid part of that face twice and closes it too much (in
the cell holding the corner, 0.6 instead of 0.8 in the gate `casedef_test`);
the polygon has the exact aperture.

Edges lying on cell faces (a box aligned with the grid) are exact walls. See
`cases/cylinder_cutcell.ini`, `cases/train_tunnel_cutcell.ini` and
`cases/ogive_cutcell.ini` (gates `cutcell_poly`, `casedef_test`).

### Injection through a body face: `inject.N`

With `solid_method = cutcell`, edges of a `rect`, `triangle` or `polygon`
region can blow a named state instead of being a wall — a nozzle outlet, a
blowing slot, a control jet:

```ini
[state.jet]
rho = 0.5
u = 0
v = -5.0
p = 1.0

[solid]
region.1 = polygon 1.1 0.6 1.3 0.6 1.3 1.2 1.2 1.45 1.1 1.2
inject.1 = 1 jet         # edge 1 of region 1 blows the state `jet`
```

- `inject.N = EDGE [EDGE ...] STATE`. Edge `k` (from 1) joins vertex `k` to
  vertex `k+1` of the region, the last one closing the outline. For a `rect`:
  1 bottom, 2 right, 3 top, 4 left.
- The flux through the edge is the Riemann (HLLC) flux between the gas
  outside and `STATE`, as on a domain `inflow` side: with a **supersonic**
  outlet the mass, momentum and energy rates are exactly those of `STATE`
  (`rho un L` per unit depth); with a subsonic one the outside pressure
  feeds back, as it should. Give the velocity of `STATE` pointing out of the
  body.
- The rest of the body stays a wall, including the part of a cut cell an
  injecting edge shares with a wall edge at a corner.

- `inject_ramp.N = T [FROM]` — ignition ramp: the injected state goes
  smoothly (C2 quintic, as the start of a moving body) from the state `FROM`
  to `STATE` over `[0, T]`, in primitive variables. `FROM` defaults to the
  `[ic] default` state: from the ambient gas at rest, the edge starts as a
  wall and opens progressively. Without it the start is impulsive: a strong
  jet opens a starting shock at once (and may touch the pressure floor on the
  very first steps).

- With `velocity.N` (moving body) the injecting edges follow the body, and
  `STATE` is given **in the frame of the body**: its velocity is the exhaust
  velocity relative to the nozzle. The flux is computed in that frame and
  brought back to the grid frame, so a supersonic outlet blows `rho un L`
  whatever the motion.

Limits: one injected state (and one ramp) per case (`scheme = weno5` as for
the moving bodies, see below); with
two gases (`[species]`) the gas blown is the `gas` of `STATE`; the viscous wall traction is kept on the injecting edge when `mu > 0`;
the motion is prescribed (the thrust does not drive the body).
See `cases/jet_cutcell.ini`, `cases/rocket_ignition.ini` (a rocket on its
pad, with a flame deflector) and `cases/rocket_liftoff.ini` (the same rocket
rising); gates `cutcell_inject`, `cutcell_inject_gpu`,
`cutcell_inject_moving`, `cutcell_inject_moving_gpu`.
With cut cells the `mass` / energy columns of the diagnostics log are fluid
integrals (weighted by the fluid volume of the cut cells), so `mass` grows at
exactly `rho un L` while nothing leaves the domain.

### Heated bodies: `wall.N`

In a viscous case (`mu > 0`) the wall of a body is adherent and, by default,
adiabatic. A region can take a thermal option, body by body:

```ini
[solid]
region.1 = circle 0.5 0.5 0.2
wall.1 = T 1.5        # held at the temperature 1.5 (T = p/rho)
region.2 = rect 2 3 0 0.1
wall.2 = flux 0.05    # lets the heat flux 0.05 into the gas
```

- `wall.N = T TW`: the wall is held at the temperature TW;
- `wall.N = flux Q`: the wall gives the gas the heat flux Q (Q < 0 cools).

With cut cells (`solid_method = cutcell`) the wall takes from the gas the
heat k (T − TW) / d, T being the temperature at the point where the scheme
already probes the velocity for the wall shear, a distance d from the wall.
With staircase bodies (the default method) the wall sits on the cell faces:
the fluid cell across a wall face is mirrored into a ghost whose temperature
gives the wall its value (2 TW − T, or T + Q h / k), as on the sides of the
domain. The option of each body rides the solid mask, so the CPU and GPU
classes read it alike; a case takes at most 8 distinct options. With two
gases (`[species]`, cut cells only) k is that of the gas of the cell.

Measured (gate `body_wall`): conduction between two bodies whose walls fall
inside the cells, error on the temperature 1.3e-4 with 32 cells, order 1.8;
imposed flux, 8e-5; a disk at T = 1.5 in a square with sides at T = 1 gives
the heat rate of the shape-factor formula to 0.2 %. Case
`cases/hot_disk.ini`. Staircase bodies with walls on cell faces: 4e-7 on one
level (the linear field is exact for the scheme), 2.4e-4 with 16 cells on
two levels, where the error left is that of the interpolation between
levels (order 1.9); the staircase disk gives the heat rate of the cut cells
to 1.8 %. On the GPU (gate `body_wall_gpu`) the state follows the CPU
classes to 2e-6 with staircase bodies and to 1e-5 with cut cells. Case
`cases/hot_bodies.ini`.

With cut cells the key also applies to moving bodies (`velocity.N`, `spin.N`,
`mass.N`): the heat term joins the traction of the moving wall. Measured: a
body sliding at U = 0.8 along a body at rest (Couette flow with viscous
heating, exact), error on the temperature 2.0e-4 with 32 cells (order 1.9),
8e-5 with a flux on the sliding body. Case `cases/hot_moving_body.ini`.

**Limits**: a single gas; staircase bodies need `scheme = muscl`. The runner
refuses the other cases with this key rather than running them adiabatic.
With a moving wall held at a temperature on two levels or more, the scheme
amplifies rounding differences (two CPU runs whose initial pressures differ
by 2.4e-7 end up to 1.6e-3 apart, then come back together): the result is
right to that level, but the GPU and CPU runs no longer follow each other
step by step. A wall with a flux, or at rest, does not show it.

### Moving bodies: `velocity.N`

With `solid_method = cutcell`, a region becomes a **body in prescribed
translation** as soon as it has a velocity:

```ini
[solid]
region.1 = rect 2 2.5 -1 2
velocity.1 = 0.25 0      # (u, v) of region 1, constant
ramp.1 = 8               # optional: smooth start from rest over [0, 8]
region.2 = rect 18 60 1 9   # no velocity: static (a tunnel, a wall)
```

- `velocity.N = u v` moves region N at that velocity; without `ramp.N` the
  start is impulsive (a piston).
- `ramp.N = T` brings the body from rest to (u, v) over `[0, T]` with a smooth
  (C²) law; it then covers `T/2` less than at constant speed.
- A body made of several touching regions (ramp + box) needs the same
  `velocity` / `ramp` on each of them.

The wall does work on the gas (moving-wall flux), cells are covered and
uncovered conservatively, and the refined band follows the body. Limits of the
moving path: `rect`, `triangle` and `polygon` regions only (every region of
the case, moving or not). `scheme = weno5` is WENO5 **away from the bodies**
there (and with two gases around bodies at rest, which take the same path):
a face whose six cells along its normal are whole fluid cells, at the
beginning and at the end of the step, takes its two states (and Y, Γ with
two gases) from the WENO5 reconstruction; the other faces keep the
2nd-order scheme, and the time integration stays the two-stage one of the
moving path. On a vortex carried past a body the error is 14 times lower
than with `muscl` at 64 and 128 cells (gate `weno_bodies`); reference case
`cases/rocket_twogas_weno5.ini`. Bodies at rest in one gas take the same
path with `scheme = weno5` (13 to 16 times lower on a vortex at rest next
to a body at rest; `cases/ogive_cutcell_weno5.ini`), provided every region
is a `rect`, a `triangle` or a `polygon`. Staircase bodies, and cut-cell
`circle` / `halfplane` regions, keep `scheme = muscl`. With `mu > 0` the moving wall is
no-slip (the gas sticks to it and receives the work of the wall shear),
second-order like the static cut cells. It runs on the
multi-level classes (`cpu` and `hybrid`), and the time step is also limited so
that a wall crosses at most half a cell per step. Cells inside a body are
written with the ambient state at rest (first domain corner). Cases:
`cases/piston_moving.ini`, `cases/train_tunnel_entry.ini` (gate
`cutcell_moving_case`).

### Rotating bodies: `spin.N`

A moving region can also **turn** about its centre:

```ini
[solid]
region.1 = rect 0.35 0.65 0.45 0.55   # a bar
spin.1 = 4                  # rad per unit time, counter-clockwise
center.1 = 0.53 0.48        # optional: centre of the rotation
ramp.1 = 0.05               # optional: smooth start, as for velocity.N
```

- `spin.N = omega` — angular velocity of region N. It combines with
  `velocity.N` (the centre translates) and shares `ramp.N`.
- `center.N = cx cy` — centre of the rotation; default: the centroid of the
  outline.
- An injecting edge (`inject.N`) turns with the body: its normal, and the
  velocity of the injected state, which is given for the outline of the case
  file.

Same limits as the translation (`rect`, `triangle`, `polygon` regions,
multi-level classes). The time step also keeps the
fastest corner from crossing more than half a cell per step.

### Free bodies: `mass.N`

A moving region becomes a **free body** as soon as it has a mass: its
trajectory is no longer prescribed, the force of the fluid drives it.

```ini
[solid]
region.1 = polygon ...      # the rocket
inject.1 = 1 exhaust        # it blows through its edge 1
mass.1 = 6 y                # free body of mass 6, free along y only
hold.1 = 1                  # on its pad until the thrust beats the weight
body_gravity = 0 -0.2       # gravity on the free bodies
```

- `mass.N = M [x|y]` — mass of region N (per unit depth, in the units of the
  case: `rho L²`). The optional axis restricts the motion to x or y.
  `velocity.N` is then the initial velocity; `ramp.N` is rejected.
- `body_gravity = gx gy` — acceleration applied to every free body. It does
  not act on the gas (that is `[source] gravity`).
- `hold.N = 1` — the body stays at rest until the fluid force gives it an
  acceleration against `body_gravity` (a rocket during its ignition ramp).
- `inertia.N = I` — the body is also free to **turn**: the torque of the
  fluid about `center.N` (its centre of mass; default: the centroid of the
  outline) drives its rotation. `spin.N` is then the initial angular
  velocity. Without `mass.N` the body only turns, about a centre that stays
  where `velocity.N` puts it (a vane, a rotor).
- `backend = cpu` or `hybrid` multi-level classes. A checkpoint holds the
  position, velocity, angle, spin and mass of the free bodies: `restart`
  takes the run up where it stopped (cf. `[output]`).

The force is the pressure of the gas on the walls of the body plus the
momentum flux through its injecting edges (`inject.N`): the thrust. The body
loses the mass it blows, so fluid and body together keep the total momentum
and the total mass. The coupling is explicit, once per base step: the body
moves at constant velocity over the step, then the force of the new state
updates its velocity (first order in time: the momentum budget closes to
0.4 % in the gate, and the gap halves with the time step).

The rotation goes the same way on the angular momentum `I omega`, with the
torque of the same fluxes. A body that loses mass keeps its radius of
gyration (`I` follows the mass), and the mass it blows leaves with the
velocity of the nozzle, rotation included. The centre of mass is fixed in the
body, whatever it blows and where.

The runner writes `<prefix>_body.csv`, one line per step and free body:
`t, body, x, y, vx, vy, mass, fx, fy, mdot, theta, omega, torque` (`x, y`:
displacement of the centre from the case file; `theta`: angle the body has
turned by). `tools/schlieren_video.py --solid-case` reads it to place and
turn the body in each frame.

Leave a body that is exactly symmetric and lying on grid lines free along its
axis only (`mass.N = M y`): free sideways too, nothing but rounding decides
which way it leaves. The lateral force the cells at the lips of its outlet
then give it is small (a first-order error: 0.2 % of the thrust with 8 cells
across the outlet, 0.05 % with 32) but not reproducible from one machine or
backend to the other (cf. ROADMAP). Cases: `cases/rocket_free.ini`, `cases/rocket_tilt.ini` (the
same rocket with its centre of mass off the axis of the thrust: it tilts and
veers); gates `body_dynamics`, `body_dynamics_gpu`, `body_rotation`,
`body_rotation_gpu`, `casedef_test`.

---

## `[bc]` — boundary conditions

```ini
x = periodic            # or y = periodic (otherwise, per side)
left|right|bottom|top = <spec>
```

| Type | Effect |
|---|---|
| `transmissive` | zero gradient (outflow) |
| `reflective` | slip wall (mirrored normal component; hydrostatic under gravity) |
| `noslip` | adherent viscous wall (both components mirrored; `mu > 0`), at rest and adiabatic |
| `noslip speed U` | the wall **moves** in its own plane at `U` (along +x for `bottom` / `top`, +y for `left` / `right`): lid-driven cavity, Couette flow |
| `noslip T TW` | **isothermal** wall, held at the temperature `TW` (T = p/ρ) |
| `noslip flux Q` | wall with an **imposed heat flux** `Q` let into the gas (negative: taken out); the conductivity is μγ / ((γ−1) Pr), Pr = 0.72 |
| `analytic` | re-evaluates the region stack at time `t` in the ghosts → **exact moving-shock BC** (top of the DMR) |
| `inflow NAME` | imposes the primitive state `NAME` |
| `inlet NAME` | **subsonic inlet, velocity imposed**: the velocity and the temperature p/ρ of `NAME` are imposed, the pressure comes from the interior (so the density of what enters follows it). `NAME` must enter through the side. With two gases what enters is the `gas` of `NAME` |
| `massflow NAME` | **subsonic inlet, mass flow imposed**: the same with the mass flux ρu of `NAME` instead of its velocity |
| `outflow P` | **non-reflecting side on an ambient medium at rest**, known by its pressure `P`: the waves leave, and the side brings the gas back to `P` afterwards (a `transmissive` side keeps the pressure where the waves left it). Supersonic outflow → transmissive. The gas that flows back in is the interior one |
| `outflow P relax T` | the same, for a **stream that keeps leaving** (jet, duct exit): the exterior follows the stream with the time constant `T`, so the pressure next to the side settles at `P` (in about 2 `T`) instead of rising to push the stream out. Waves shorter than `T` still leave; slower ones are reflected as by an imposed pressure. Take `T` a few times the duration of the waves that must leave |
| `farfield NAME` | **open side on a medium in the state `NAME`** (it may move): the boundary is the interface of a Riemann problem with that medium, so the flow enters or leaves cell by cell, a wave coming from outside enters as it should, and a uniform flow equal to `NAME` goes through unchanged. Supersonic inflow → `NAME`; supersonic outflow → transmissive. With two gases what enters is the `gas` of `NAME` |
| `reservoir NAME` | **stagnation-condition inlet**: `NAME` gives stagnation (ρ0, p0); static pressure comes from the interior, the state is isentropic and the normal velocity adjusts (M deduced from p0/p) → non-reflecting, stable feed (nozzle chamber) |
| `backpressure t0 p0 t1 p1 ...` | **scheduled outlet pressure**: subsonic outflow → imposes a static pressure following a **piecewise-linear schedule** (time-pressure pairs, ≥2, increasing in `t`; constant before `t0` and after the last node); supersonic outflow → transmissive. ρ,u,v extrapolated. **Plateaus** (`… t1 p t2 p …`) PAUSE the flow on each regime; drives a regime sweep (nozzle, `cases/nozzle.ini`) |

**Segmented side**: `<specA> if x < val else <specB>` (or `if y < val`) —
e.g. the bottom of the DMR: `analytic if x < 0.1667 else reflective`.

**Viscous walls.** The options of `noslip` combine (`noslip speed 0.3 T 1`;
`T` and `flux` exclude each other) and can differ on the two parts of a
split side. Measured against exact solutions between two plates (gate
`bc_wall`, 32 cells across): Couette flow with viscous heating between
isothermal walls, 9e-5 on the velocity and 7e-5 on the temperature (order
1.9); adiabatic moving wall, recovery temperature to 3e-4; imposed flux,
3e-4 on the temperature and heat balance to 1.3e-3. `cases/cavity.ini`
(lid-driven cavity, Re = 100, Mach 0.25): smallest u on the centre line
−0.212 U for −0.211 in the incompressible reference. These walls are
**tight**: no mass crosses them (the wall face carries the pressure of the
interior state only; the ghost cells serve the viscous flux). Mass drift
of the Couette flow: 2e-6 at t = 40 and at t = 80; of the cavity: 2e-5
over 61000 steps (rounding). Limits:
- they are tight with **WENO and cut cells** too (`scheme = weno5`,
  `solid_method = cutcell`, bodies at rest or moving; Couette flow, 16
  cells: 4e-7 and 5e-7 for −1.3e-5 as ghost-cell walls), and with **two
  gases** (`[species]`, CPU and GPU: no mass and no gas 2 through them).
  MUSCL, Couette flow, 16 cells: 2e-6 for 8e-3 as ghost-cell walls;
  `cases/cavity_two_gas.ini`: 8e-7 over 12200 steps for 2e-4. WENO5: 1e-6
  for −1.2e-5 (the two-gas WENO5 scheme has the viscous flux since then;
  before, `mu` was ignored there without a word). Cut cells with two
  gases: tight too (3e-8 for 3e-4 on a pressure jump around a body, in
  Euler). With cut cells not on a
  side that has two conditions of which only one is such a wall: there
  they stay ghost-cell walls and a little mass crosses them. The runner
  says so;
- with two gases the mass of gas 2 keeps the **fp32 rounding** of a smeared
  interface, about 1e-8 per step (Couette flow above: −1.4e-4 at t = 40,
  1e-15 in double precision), walls or not;
- what is left is the **fp32 rounding** of the updates, which grows with
  the number of fine steps: lid-driven cavity with a square body and cut
  cells, t = 20: 2e-6 on 2 levels, 7e-5 on 3 (about 2e-9 per step). The
  scheme itself is conservative: the same case in double precision drifts
  by 3e-15;
- constant μ and Pr; the wall velocity and temperature are constants (no
  law in time, no profile); with two gases μ and Pr are those of both, the
  temperature is p/ρ (same gas constant) and the conductivity that of the
  gas next to the wall, cf. `[species]`;
- on `backend = hybrid` these ghosts are filled on the CPU.

**A blast that is still leaving: put the sides far away.** Once the front
of a blast is out of the domain, the waves that follow it come back in
from outside. A condition on a side cannot know them, whatever it is: on
`rocket_twogas.ini` (half resolution, t = 3, against a domain 3 times as
wide) `transmissive` is 0.038 off on the pressure, `outflow` 0.056, and an
exterior that follows the interior in velocity and in pressure (tried, not
kept) 0.064 to 0.110. Only more domain knows them, and it is affordable if
it stays coarse: enlarge `[domain]` and give `[amr] refine_box` the region
of interest. Measured on the same case:

| domain | error on p | run time |
|---|---|---|
| the case alone, `transmissive` | 0.038 | 46 s |
| buffer of 1 on each side, base twice as coarse, one more level | 0.0087 | 63 s |
| buffer of 2 (`cases/rocket_far.ini`) | 0.0042 | 66 s |
| buffer of 4 | 0.0026 | 73 s |
| buffer of 4 at the resolution of the base of the case | 0.0013 | 97 s |

Take the buffer wide enough for a wave to cross it twice during what is
left of the run after the front has reached the side. To keep the buffer
cheap, make the base grid coarser and add a level: inside the box the
finest resolutions are the same. The jet under such a rocket is sensitive
(two domains of different sizes with the same cells are 0.016 apart next
to it at t = 3, before their sides can matter): these numbers are means
over the domain, dominated by the sides. Gate `refine_box`: on a blast in a square, a buffer of half the
square cuts the error by 120 for 1.3 times the patches.

**Which inlet?** `inflow` pins the whole state in the ghosts: right for a
supersonic inlet, and for a subsonic one only if the pressure downstream
happens to be that of the state. `inlet` and `massflow` let the pressure
free (`cases/inlet_duct.ini`). Measured (gate `bc_open`, test 7), duct
whose exit holds p = 1.2, state (ρ, u, p) = (1, 0.3, 1): `inlet` settles at
u = 0.3 and `massflow` at ρu = 0.3, to 1e-4; `inflow` at u = 0.14, ρu =
0.16. In a closed duct the mass let in by `massflow` is ρu × time to 3e-4
while the pressure rises by 70%. `reservoir` imposes stagnation conditions
instead. Limits: an inlet holds a velocity or a mass flux, so it
**reflects** the acoustic waves (92% and 73% of a pulse, as a piston
would): give the waves another way out (`outflow ... relax`), or the duct
rings. Subsonic only, and no law in time yet (the state is constant).

**Which open side?** `outflow` and `farfield` are built from the waves that
cross the boundary (`numerics/CharBC.hpp`, [numerics](NUMERICS.md)); see
`cases/open_blast.ini`. Measured (gate `bc_open`):

- an acoustic pulse leaving at normal incidence comes back at 6e-5 of its
  amplitude (`transmissive`: 3e-4; `backpressure`, which holds the pressure:
  0.8);
- a shock entering from outside is computed as if the exterior were inside
  the domain (`inflow`, which pins the ghosts to the state, is 8 times
  further);
- after a blast has left a square, the pressure is back to the ambient one
  to 1e-3; with `transmissive` sides it stays 1% under it.

Limits, to know before choosing:

- these sides know the ambient state and nothing else. In two dimensions
  the tail of a wave that has left (the pressure stays under the ambient
  one for a while in the unbounded problem) is not reproduced: while it
  lasts the field is off by its size (1% of the ambient pressure in the
  blast above), whatever the type;
- `outflow` takes the exterior at rest: a **stream that keeps leaving**
  through it (a jet, a wall jet) is pushed back, and the pressure rises
  next to the side until it drives the stream out (about ρ c u / 2). That
  is what `outflow P relax T` is for (`cases/open_jet.ini`): in a duct a
  stream at u = 0.3 settles at the ambient pressure to 6e-6 (0.19 off
  without), and a wall jet at Mach 0.5 leaves at 0.54 instead of 0.22. The
  price is a partial reflection of the waves that are not short against
  `T`: a pulse crossing the side in 0.1 comes back at 1.4% for `T` = 2, 5%
  for `T` = 0.5, 34% for `T` = 0.05;
- `relax` supposes that the exterior IS at the pressure `P`. While a blast
  is still piling gas up outside the domain it is not: on the lift-off of
  `rocket_twogas.ini` (to t = 3, against a domain 3 times as wide) the
  pressure field is 0.038 off with `transmissive` sides, 0.056 with
  `outflow`, 0.083 with `outflow 1 relax 1`. For such a transient use a
  buffer (below);
- a vortex or an interface crossing the side sends back a small pressure
  wave (the side reads its velocity as a wave);
- on `backend = hybrid` the ghosts of these sides are filled on the CPU
  (as those of `reservoir` and `backpressure`): about 10% slower on a
  moving-body case than with sides the GPU fills itself (52 s for 46 s on
  `rocket_twogas.ini` at half resolution); the other cases are not
  concerned (their physical ghosts are always filled on the CPU).

---

## `[amr]` — adaptive mesh refinement

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | if `false`, base grid only |
| `block` | 8 | block size (coarse cells) |
| `levels` | 2 | total number of levels (base + refinements) |
| `tag_threshold` | 0.08 | refinement threshold on relative `|grad rho|` |
| `tag_velocity` | 0 | threshold on velocity jump / sound speed (0 = off) |
| `refine_box` | none | `x0 x1 y0 y1`: outside this box the two gradient criteria tag nothing (bodies are still followed). The rest of the domain stays at the base resolution: a cheap **buffer** between the region of interest and the sides (see "Which open side?") |
| `regrid_every` | 4 | re-tag every K base steps |
| `subcycle` | false | true = Berger–Colella subcycling (fine at dt/2) |
| `max_patches` | 0 | GPU slot-pool cap (0 = auto ~1/8 of the working set). With `solid_method = cutcell` the pools grow with the patches and 0 means no cap: a value stops the run with a message before it leaves the memory of the machine |

## `[output]` — VTK / checkpoint output

| Key | Default | Meaning |
|---|---|---|
| `frames` | 4 | number of VTK images spaced in time |
| `every` | 0 | one image every K steps (takes precedence over `frames` if > 0) |
| `prefix` | — | file prefix (`<prefix>_0001.vthb`…) |
| `checkpoint` | — | checkpoint file, written at the end of the run |
| `checkpoint_every` | 0 | also write it every K base steps (the same file, replaced; 0 = off) |
| `max_steps` | 0 | stop after N steps (0 = unlimited) |

**Restart.** `restart = <file>` (top level) takes a run up from a checkpoint
of the same case — same grid, `amr.block`, `amr.levels`, same bodies — and
gives the run made in one go, bit for bit (a larger `t_end` simply goes
further). The file holds the state of every level, the patches, the regrid
counters, the geometry of the moving bodies, the state of the free bodies
and the number of steps and frames done: the frames go on from their last
number, and `<prefix>_body.csv` and the diagnostics log go on without the
lines of a previous run past the checkpoint (`step` and `wall_s` go on too;
the log keeps the line written when the first run stopped). With `checkpoint_every`, a long run that is stopped
loses at most K steps; the file is replaced only once the new one is whole.
Every class restarts, two gases and reaction included.
`tools/restart_check.sh <case.ini> <N>` checks a case: N + N steps with a
restart against 2 N in one go, final checkpoints compared byte for byte,
and the end of the body and diagnostics logs.

## `[render]` — real-time view (backend `hybrid`)

| Key | Default | Meaning |
|---|---|---|
| `live` | false | open the Metal window |
| `scale` | 4 | pixels per base cell |
| `every` | 2 | refresh every K base steps |
| `grid` | true | draw the AMR patch outlines |
| `rho_min, rho_max` | 0, 0 | color range (0/0 = auto-scale) |

Window controls: **space** = pause, **q** / close = quit.

## `[diagnostics]` — CSV log

| Key | Default | Meaning |
|---|---|---|
| `every` | 0 | one line every K base steps (0 = off) |
| `file` | `<prefix>_log.csv` | CSV path |

Columns: `step, t, dt, res_{mass,momx,momy,energy}, cells, patches,
rho_min/max, p_min/max, mass, kinetic_energy, total_energy, enstrophy,
species_mass, wall_s, mcells_per_s` (details in [`GUIDE.md`](GUIDE.md#4-reading-the-log)).

---

## Minimal example (Sod)

```ini
backend = cpu
t_end = 0.2
[domain]
x0 = 0
x1 = 1
y0 = 0
y1 = 0.25
[grid]
nx = 128          # multiples of amr.block (8)
ny = 32
[state.left]
rho = 1
p = 1
[state.right]
rho = 0.125
p = 0.1
[ic]
default = right
region.1 = halfplane 1 0 0.5 : left
[bc]
left = transmissive
right = transmissive
y = periodic
[output]
frames = 1
prefix = out/sod
```

See `cases/` for complete examples (DMR, bubble, RM, detonation,
deflagration, Blasius…) and `cases/TEMPLATE.ini` (commented template).
