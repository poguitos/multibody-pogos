# The engine, as one compiled library. Headers under include/mbd/ hold
# declarations, small inline functions and templates; everything else is
# compiled here once (plan task 2.8).

add_library(multibody_core
    kernel/joint_models.cpp
    kernel/model.cpp
    kernel/algorithms.cpp
    kernel/constraints.cpp
    kernel/constrained_dynamics.cpp
    kernel/forces.cpp
    kernel/simulator.cpp
    kernel/simulator_implicit.cpp
    kernel/simulator_linear.cpp
    kernel/simulator_multirate.cpp
    kernel/tree_cholesky.cpp
    kernel/checks.cpp
    kernel/validate.cpp
    kernel/joint_forces.cpp
    kernel/outputs.cpp
    kernel/least_change.cpp
    kernel/conflicts.cpp
    kernel/assembly.cpp
    kernel/statics.cpp
    kernel/linearization.cpp
    kernel/describe.cpp
    forces/force_element.cpp
    forces/curve.cpp
    forces/spring_damper.cpp
    forces/rotational_spring_damper.cpp
    forces/bushing.cpp
    forces/user_force.cpp
    forces/pacejka.cpp
    forces/tire.cpp
    forces/aerodynamics.cpp
    forces/anti_roll_bar.cpp
    forces/contact.cpp
    forces/road.cpp
    forces/magic_formula.cpp
    forces/simple_tyres.cpp
    forces/tyre_model.cpp
    forces/hysteresis.cpp
    vehicle/suspension/double_wishbone.cpp
    vehicle/suspension/mcpherson.cpp
    vehicle/suspension/multilink.cpp
    vehicle/suspension/mass.cpp
    vehicle/suspension/trailing_arm.cpp
    vehicle/suspension/solid_axle.cpp
    vehicle/vehicle.cpp
    vehicle/vehicle_template.cpp
    vehicle/corners.cpp
    vehicle/drivetrain.cpp
    vehicle/powertrain.cpp
    vehicle/brakes.cpp
    vehicle/mass_properties.cpp
    vehicle/parameters.cpp
    vehicle/vehicle_fields.cpp
    vehicle/simplified.cpp
    vehicle/setup.cpp
    vehicle/diagnostics.cpp
    vehicle/wheel.cpp
    analysis/position_kinematics.cpp
    analysis/bicycle_model.cpp
    analysis/track.cpp
    analysis/track_surface.cpp
    analysis/lap_vehicle.cpp
    analysis/lap_speed_profile.cpp
    analysis/optimization.cpp
    analysis/recorder.cpp
    analysis/damper_dyno.cpp
    io/model_file.cpp
    io/table_file.cpp
    io/vehicle_file.cpp
    io/tir_file.cpp
)

# Public headers live in the top-level include directory
target_include_directories(multibody_core
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

# Link to Eigen and spdlog (header-only is enough for spdlog)
target_link_libraries(multibody_core
    PUBLIC
        Eigen3::Eigen
        spdlog::spdlog_header_only
    PRIVATE
        mbd_warnings
        nlohmann_json::nlohmann_json   # model and vehicle files, src/io only
)

# Each source file would otherwise parse Eigen and the kernel headers again,
# about ten seconds per file with MSVC.
if (MBD_PCH)
    target_precompile_headers(multibody_core PRIVATE pch.hpp)
endif()
