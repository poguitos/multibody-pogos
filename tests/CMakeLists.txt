# CMakeLists.txt in tests/
#
# Tests are grouped into one executable per domain, mirroring the
# include/mbd/ folder structure. ctest discovers all Catch2 cases.

include(Catch)

# Settings common to every test executable.
add_library(mbd_test_config INTERFACE)
target_link_libraries(mbd_test_config
    INTERFACE
        multibody_core
        Catch2::Catch2WithMain
        mbd_warnings
)
target_include_directories(mbd_test_config
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# Without a precompiled header every test file parses Catch2, Eigen and the
# engine's headers again. The header is compiled once here and reused by
# every test executable. Each test file still includes what it uses, so the
# tests also build with -DMBD_PCH=OFF (the Linux CI job does that to keep the
# includes honest).
if (MBD_PCH)
    add_library(mbd_test_pch OBJECT support/pch.cpp)
    target_link_libraries(mbd_test_pch PRIVATE mbd_test_config)
    target_precompile_headers(mbd_test_pch PRIVATE support/pch.hpp)
endif()

function(mbd_add_test_exe name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE mbd_test_config)
    if (MBD_PCH)
        target_precompile_headers(${name} REUSE_FROM mbd_test_pch)
    endif()
    catch_discover_tests(${name})
endfunction()

mbd_add_test_exe(test_core
    test_core_types.cpp
    core/test_math.cpp
    core/test_transform3.cpp
    core/test_message_catalogue.cpp
)

mbd_add_test_exe(test_model
    model/test_rigid_body.cpp
)

# The multibody kernel (plan Phase 2): spatial algebra, joint models, recursive
# algorithms, constraints, the constrained solve and the simulator. Every joint
# and constraint type is checked against finite differences, conservation laws
# and closed-form solutions; new joints, constraints and forces must pass these
# before anything is built on them (see documentation/Master_plan.md, working
# rule 2).
mbd_add_test_exe(test_kernel
    kernel/test_spatial.cpp
    kernel/test_kernel_analytic.cpp
    kernel/test_kernel_invariants.cpp
    kernel/test_kernel_threads.cpp
    kernel/test_kernel_constraints.cpp
    kernel/test_kernel_constrained.cpp
    kernel/test_kernel_simulator.cpp
    kernel/test_kernel_joints_physics.cpp
    kernel/test_kernel_validate.cpp
    kernel/test_kernel_outputs.cpp
    kernel/test_kernel_assembly.cpp
    kernel/test_kernel_statics.cpp
    kernel/test_kernel_linearization.cpp
    kernel/test_kernel_events.cpp
    kernel/test_kernel_debugging.cpp
    kernel/test_kernel_states.cpp
    kernel/test_kernel_integrators.cpp
    kernel/test_kernel_drift.cpp
    kernel/test_kernel_sparse.cpp
    kernel/test_kernel_manufactured.cpp
    kernel/test_kernel_iftomm.cpp
    kernel/test_kernel_hmmwv.cpp
    io/test_model_files.cpp
)
find_package(Threads REQUIRED)
target_link_libraries(test_kernel PRIVATE Threads::Threads)

# Allocation counts (plan task 2.10). Its own executable, because it replaces
# the global operator new to count what stepping a simulation allocates.
mbd_add_test_exe(test_alloc
    alloc/alloc_counter.cpp
    alloc/test_step_allocations.cpp
)

mbd_add_test_exe(test_forces
    forces/test_aerodynamics.cpp
    forces/test_anti_roll_bar.cpp
    forces/test_full_tire.cpp
    forces/test_pacejka.cpp
    forces/test_force_library.cpp
    forces/test_force_connectors.cpp
    forces/test_contact.cpp
    forces/test_road.cpp
    forces/test_magic_formula.cpp
    forces/test_magic_formula_mfeval.cpp
    forces/test_simple_tyres.cpp
    forces/test_hysteresis.cpp
    test_force_elements.cpp
)

mbd_add_test_exe(test_vehicle
    vehicle/test_dwb_dynamic.cpp
    vehicle/test_dwb_steering.cpp
    vehicle/test_mcpherson.cpp
    vehicle/test_vehicle_template_dynamic.cpp
    vehicle/test_vehicle_assembly.cpp
    vehicle/test_vehicle_statics.cpp
    vehicle/test_vehicle_road.cpp
    vehicle/test_wheel.cpp
    vehicle/test_suspensions.cpp
    vehicle/test_steering_system.cpp
    vehicle/test_powertrain.cpp
    vehicle/test_brakes.cpp
    vehicle/test_mass_properties.cpp
    vehicle/test_subsystems.cpp
    vehicle/test_parameters.cpp
    vehicle/test_vehicle_files.cpp
    vehicle/test_vehicle_handle.cpp
    vehicle/test_simplified.cpp
    vehicle/test_setup.cpp
    vehicle/test_diagnostics.cpp
    vehicle/test_reference_cars.cpp
    vehicle/test_parameter_reach.cpp
    test_vehicle.cpp
    test_vehicle_template.cpp
    test_steering.cpp
    test_drivetrain.cpp
    test_suspension_kinematics.cpp
    test_mcpherson_dynamic.cpp
    test_multilink.cpp
    test_quarter_car.cpp
)

# The vehicle files' tests change files' JSON (task 8.2).
target_link_libraries(test_vehicle PRIVATE nlohmann_json::nlohmann_json)

mbd_add_test_exe(test_analysis
    analysis/test_track.cpp
    analysis/test_track_surface.cpp
    analysis/test_lap_vehicle.cpp
    analysis/test_lap_speed_profile.cpp
    analysis/test_lap_simulation.cpp
    analysis/test_lap_validation.cpp
    test_bicycle_model.cpp
    test_optimization.cpp
)

# The how-to guides' examples (task H.6): each example of docs/help/howto/
# runs here, and a test checks that the guides quote them exactly.
mbd_add_test_exe(test_howto
    howto/test_howto_time_integration.cpp
    howto/test_howto_forces.cpp
    howto/test_howto_analyses.cpp
    howto/test_howto_outputs.cpp
    howto/test_howto_checking.cpp
    howto/test_howto_vehicles.cpp
    howto/test_howto_cars.cpp
    howto/test_howto_pages.cpp
)

# The regression harness (plan task 5.5, D49): deterministic scenarios against
# their stored references (regression/data/), on every commit; the long ones
# ([long]) nightly.
mbd_add_test_exe(test_regression
    regression/regression.cpp
    regression/scenarios.cpp
    regression/test_regression.cpp
)
