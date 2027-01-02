cmake_minimum_required(VERSION 3.24)
project(machmallow LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

# Metal backend: device/queue wrapper + metal-cpp implementation TU.
# Shaders are compiled at runtime (no Xcode required).
add_library(mm_metal STATIC
  src/backend/metal/MetalContext.cpp
  src/backend/metal/metal_impl.cpp
)
target_include_directories(mm_metal PUBLIC src third_party/metal-cpp)
target_link_libraries(mm_metal PUBLIC
  "-framework Metal"
  "-framework Foundation"
  "-framework QuartzCore"
)
target_compile_definitions(mm_metal PUBLIC
  MACHMALLOW_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
)

# Phase 0: Metal toolchain validation benchmark.
add_executable(machmallow src/main.cpp)
target_link_libraries(machmallow PRIVATE mm_metal)

# Phase 1: 1D Sod shock tube validation (CPU only).
add_executable(sod1d src/drivers/sod1d.cpp)
target_include_directories(sod1d PRIVATE src)

# Phase 2: 2D uniform-grid drivers (CPU only).
add_executable(sod2d src/drivers/sod2d.cpp)
target_include_directories(sod2d PRIVATE src)

add_executable(dmr src/drivers/dmr.cpp)
target_include_directories(dmr PRIVATE src)

# Phase 4: 2-level AMR validation on the Sod tube (CPU only).
add_executable(sod_amr src/drivers/sod_amr.cpp)
target_include_directories(sod_amr PRIVATE src)

# Phase 3: GPU step, validated against the CPU path.
add_executable(dmr_gpu src/drivers/dmr_gpu.cpp)
target_link_libraries(dmr_gpu PRIVATE mm_metal)

# Phase 5: hybrid CPU/GPU AMR on the double Mach reflection.
add_executable(dmr_amr src/drivers/dmr_amr.cpp)
target_link_libraries(dmr_amr PRIVATE mm_metal)

# Phase 7: viscous (Navier-Stokes) validation, CPU + GPU parity.
add_executable(shear src/drivers/shear.cpp)
target_link_libraries(shear PRIVATE mm_metal)

# Analytic validation suite (Toro battery, acoustic order, isentropic
# vortex, Sedov exponent).
add_executable(analytic_suite src/drivers/analytic_suite.cpp)
target_include_directories(analytic_suite PRIVATE src)

# v1.5 reacting flow: laminar deflagration (viscous reacting path).
add_executable(deflagration src/drivers/deflagration.cpp)
target_link_libraries(deflagration PRIVATE mm_metal)

# v1.5 reacting flow: 1D Chapman-Jouguet detonation (Strang coupling).
add_executable(detonation src/drivers/detonation.cpp)
target_link_libraries(detonation PRIVATE mm_metal)

# v1.5 reacting flow: 0D constant-volume reactor (reaction integrator).
add_executable(reactor src/drivers/reactor.cpp)
target_include_directories(reactor PRIVATE src)

# No-slip wall validation: Blasius flat-plate boundary layer (GPU).
add_executable(blasius src/drivers/blasius.cpp)
target_link_libraries(blasius PRIVATE mm_metal)

# GPU/hybrid vs pure-CPU throughput benchmark (study, run manually).
add_executable(benchmark src/drivers/benchmark.cpp)
target_link_libraries(benchmark PRIVATE mm_metal)

# Convergence study: observed L1 order of both schemes (smooth + Sod).
add_executable(convergence src/drivers/convergence.cpp)
add_executable(mms src/drivers/mms.cpp)
target_include_directories(mms PRIVATE src)

add_executable(cutcell_geom src/drivers/cutcell_geom.cpp)
target_include_directories(cutcell_geom PRIVATE src)
add_executable(weno_bodies src/drivers/weno_bodies.cpp)
target_include_directories(weno_bodies PRIVATE src)

add_executable(cutcell_poly src/drivers/cutcell_poly.cpp)
target_include_directories(cutcell_poly PRIVATE src)

add_executable(cutcell_piston src/drivers/cutcell_piston.cpp)
target_include_directories(cutcell_piston PRIVATE src)

add_executable(cutcell_moving_o2 src/drivers/cutcell_moving_o2.cpp)
target_include_directories(cutcell_moving_o2 PRIVATE src)
add_executable(cutcell_moving_amr src/drivers/cutcell_moving_amr.cpp)
target_include_directories(cutcell_moving_amr PRIVATE src)
add_executable(cutcell_moving_viscous src/drivers/cutcell_moving_viscous.cpp)
target_include_directories(cutcell_moving_viscous PRIVATE src)
add_executable(cutcell_moving_gpu src/drivers/cutcell_moving_gpu.cpp)
target_link_libraries(cutcell_moving_gpu PRIVATE mm_metal)
add_executable(cutcell_moving_case src/drivers/cutcell_moving_case.cpp)
target_link_libraries(cutcell_moving_case PRIVATE mm_metal)

add_executable(cutcell_o2 src/drivers/cutcell_o2.cpp)
target_include_directories(cutcell_o2 PRIVATE src)

add_executable(cutcell_amr src/drivers/cutcell_amr.cpp)
target_include_directories(cutcell_amr PRIVATE src)

add_executable(cutcell_amr_prod src/drivers/cutcell_amr_prod.cpp)
target_include_directories(cutcell_amr_prod PRIVATE src)

add_executable(cutcell_inject src/drivers/cutcell_inject.cpp)
target_include_directories(cutcell_inject PRIVATE src)

add_executable(cutcell_inject_moving src/drivers/cutcell_inject_moving.cpp)
target_include_directories(cutcell_inject_moving PRIVATE src)
add_executable(body_dynamics src/drivers/body_dynamics.cpp)
target_include_directories(body_dynamics PRIVATE src)
add_executable(body_species src/drivers/body_species.cpp)
target_include_directories(body_species PRIVATE src)

add_executable(bc_open src/drivers/bc_open.cpp)
target_include_directories(bc_open PRIVATE src)
# Viscous walls with options (moving, isothermal, heat flux): exact Couette
# and conduction solutions.
add_executable(bc_wall src/drivers/bc_wall.cpp)
target_include_directories(bc_wall PRIVATE src)
add_executable(gas_props src/drivers/gas_props.cpp)
target_include_directories(gas_props PRIVATE src)
# Thermal options of the walls of the bodies ([solid] wall.N), cut cells
add_executable(body_wall src/drivers/body_wall.cpp)
target_include_directories(body_wall PRIVATE src)
# Refinement box ([amr] refine_box): coarse buffer around the region of
# interest, for a blast that is still leaving.
add_executable(refine_box src/drivers/refine_box.cpp)
target_include_directories(refine_box PRIVATE src)
add_executable(body_rotation src/drivers/body_rotation.cpp)
target_include_directories(body_rotation PRIVATE src)

add_executable(cutcell_amr_ml src/drivers/cutcell_amr_ml.cpp)
target_include_directories(cutcell_amr_ml PRIVATE src)

add_executable(cutcell_amr_o2 src/drivers/cutcell_amr_o2.cpp)
target_include_directories(cutcell_amr_o2 PRIVATE src)

# V&V: cylinder surface Cp (cut cells vs staircase vs Rayleigh pitot).
add_executable(cutcell_cp src/drivers/cutcell_cp.cpp)
target_include_directories(cutcell_cp PRIVATE src)

# V&V: subsonic viscous cylinder Re=40 (recirculation bubble Lw/D, Cd), GPU.
add_executable(cutcell_cylinder src/drivers/cutcell_cylinder.cpp)
target_link_libraries(cutcell_cylinder PRIVATE mm_metal)
target_include_directories(cutcell_cylinder PRIVATE src)

add_executable(cutcell_viscous src/drivers/cutcell_viscous.cpp)
target_include_directories(cutcell_viscous PRIVATE src)

add_executable(cutcell_euler src/drivers/cutcell_euler.cpp)
target_include_directories(cutcell_euler PRIVATE src)

add_executable(immersed src/drivers/immersed.cpp)
target_include_directories(immersed PRIVATE src)

add_executable(immersed_case src/drivers/immersed_case.cpp)
target_include_directories(immersed_case PRIVATE src)

add_executable(immersed_amr src/drivers/immersed_amr.cpp)
target_include_directories(immersed_amr PRIVATE src)

add_executable(immersed_wedge src/drivers/immersed_wedge.cpp)
target_include_directories(immersed_wedge PRIVATE src)

add_executable(immersed_noslip src/drivers/immersed_noslip.cpp)
target_include_directories(immersed_noslip PRIVATE src)

add_executable(immersed_gpu src/drivers/immersed_gpu.cpp)
target_link_libraries(immersed_gpu PRIVATE mm_metal)
target_include_directories(convergence PRIVATE src)

add_executable(cutcell_gpu src/drivers/cutcell_gpu.cpp)
target_link_libraries(cutcell_gpu PRIVATE mm_metal)
target_include_directories(cutcell_gpu PRIVATE src)

# Hybrid CPU/GPU two-level cut-cell AMR, lock-step vs the Amr2 cut oracle.
add_executable(cutcell_gpu_amr src/drivers/cutcell_gpu_amr.cpp)
target_link_libraries(cutcell_gpu_amr PRIVATE mm_metal)
target_include_directories(cutcell_gpu_amr PRIVATE src)

# Hybrid CPU/GPU multi-level cut-cell AMR, lock-step vs the AmrML cut oracle.
add_executable(cutcell_inject_gpu src/drivers/cutcell_inject_gpu.cpp)
target_link_libraries(cutcell_inject_gpu PRIVATE mm_metal)
target_include_directories(cutcell_inject_gpu PRIVATE src)

add_executable(cutcell_inject_moving_gpu src/drivers/cutcell_inject_moving_gpu.cpp)
target_link_libraries(cutcell_inject_moving_gpu PRIVATE mm_metal)
add_executable(body_dynamics_gpu src/drivers/body_dynamics_gpu.cpp)
target_link_libraries(body_dynamics_gpu PRIVATE mm_metal)
# Two gases with cut-cell bodies on the GPU (AmrGpuMLCut against AmrML).
add_executable(bc_open_gpu src/drivers/bc_open_gpu.cpp)
target_link_libraries(bc_open_gpu PRIVATE mm_metal)
add_executable(bc_wall_gpu src/drivers/bc_wall_gpu.cpp)
target_link_libraries(bc_wall_gpu PRIVATE mm_metal)
add_executable(gas_props_gpu src/drivers/gas_props_gpu.cpp)
target_link_libraries(gas_props_gpu PRIVATE mm_metal)
# Thermal options of the walls of the staircase bodies on the GPU
add_executable(body_wall_gpu src/drivers/body_wall_gpu.cpp)
target_link_libraries(body_wall_gpu PRIVATE mm_metal)
add_executable(refine_box_gpu src/drivers/refine_box_gpu.cpp)
target_link_libraries(refine_box_gpu PRIVATE mm_metal)
add_executable(body_species_gpu src/drivers/body_species_gpu.cpp)
target_link_libraries(body_species_gpu PRIVATE mm_metal)
add_executable(body_rotation_gpu src/drivers/body_rotation_gpu.cpp)
target_link_libraries(body_rotation_gpu PRIVATE mm_metal)
# Multi-level checkpoint: restart against the run in one go, bit for bit.
add_executable(checkpoint_tree src/drivers/checkpoint_tree.cpp)
target_include_directories(checkpoint_tree PRIVATE src)
add_executable(checkpoint_tree_gpu src/drivers/checkpoint_tree.cpp)
target_compile_definitions(checkpoint_tree_gpu PRIVATE MM_CHECKPOINT_GPU)
target_link_libraries(checkpoint_tree_gpu PRIVATE mm_metal)
target_include_directories(cutcell_inject_moving_gpu PRIVATE src)

add_executable(cutcell_gpu_ml src/drivers/cutcell_gpu_ml.cpp)
target_link_libraries(cutcell_gpu_ml PRIVATE mm_metal)
target_include_directories(cutcell_gpu_ml PRIVATE src)

# GPU viscous cut-cell (Couette), lock-step vs CPU + exact profile.
add_executable(cutcell_gpu_viscous src/drivers/cutcell_gpu_viscous.cpp)
target_link_libraries(cutcell_gpu_viscous PRIVATE mm_metal)
target_include_directories(cutcell_gpu_viscous PRIVATE src)

# Viscous cut cells in the AMR (GPU), lock-step vs Amr2/AmrML O2 viscous.
add_executable(cutcell_amr_viscous src/drivers/cutcell_amr_viscous.cpp)
target_link_libraries(cutcell_amr_viscous PRIVATE mm_metal)
target_include_directories(cutcell_amr_viscous PRIVATE src)

# WENO5 + SSP-RK3 scheme validation (uniform grid, CPU).
add_executable(weno_suite src/drivers/weno_suite.cpp)
target_include_directories(weno_suite PRIVATE src)

# Two-gas (mass fraction + mixture gamma) scheme validation.
add_executable(species_suite src/drivers/species_suite.cpp)
target_include_directories(species_suite PRIVATE src)

# Multi-level AMR validation (CPU reference).
add_executable(ml_amr src/drivers/ml_amr.cpp)
target_include_directories(ml_amr PRIVATE src)

# Hybrid multi-level AMR validation + 3-level DMR showcase.
add_executable(mlgpu_amr src/drivers/mlgpu_amr.cpp)
target_link_libraries(mlgpu_amr PRIVATE mm_metal)
# by hand: asks the GPU for more memory than the machine has
add_executable(gpu_oom src/drivers/gpu_oom.cpp)
target_link_libraries(gpu_oom PRIVATE mm_metal)
target_include_directories(gpu_oom PRIVATE src)
add_executable(amr_uniform src/drivers/amr_uniform.cpp)
target_include_directories(amr_uniform PRIVATE src)
add_executable(amr_uniform_gpu src/drivers/amr_uniform.cpp)
target_compile_definitions(amr_uniform_gpu PRIVATE MM_UNIFORM_GPU)
target_link_libraries(amr_uniform_gpu PRIVATE mm_metal)

# Quantitative Haas & Sturtevant gate (two-gas helium bubble, GPU).
add_executable(hs_suite src/drivers/hs_suite.cpp)
target_link_libraries(hs_suite PRIVATE mm_metal)

# Velocity tagging + periodic AMR validation (Kelvin-Helmholtz).
add_executable(kh_amr src/drivers/kh_amr.cpp)
target_link_libraries(kh_amr PRIVATE mm_metal)

# Live view: programmatic Cocoa window + Metal render pass.
add_library(mm_render STATIC src/render/CocoaShim.mm)
target_include_directories(mm_render PUBLIC src)
set_source_files_properties(src/render/CocoaShim.mm PROPERTIES
  COMPILE_OPTIONS "-fobjc-arc")
target_link_libraries(mm_render PUBLIC "-framework Cocoa")

# Generic case runner driven by cases/*.ini files.
add_executable(run src/drivers/run.cpp)
target_link_libraries(run PRIVATE mm_metal mm_render)

# Declarative case system vs presets/exact solutions (+ gravity gates).
add_executable(casedef_test src/drivers/casedef_test.cpp)
target_link_libraries(casedef_test PRIVATE mm_metal)
