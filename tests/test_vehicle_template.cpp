#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <Eigen/Geometry>
#include <cmath>

#include "mbd/vehicle/vehicle.hpp"
#include "mbd/vehicle/drivetrain.hpp"

// The template-built vehicle on the kernel (plan task 2.7).

using Catch::Matchers::WithinAbs;

namespace
{
    /// Forward speed of the chassis in the world.
    mbd::Real forward_speed(const mbd::kernel::Simulator& sim, const mbd::Vehicle& vh)
    {
        const auto& s = sim.states()[static_cast<std::size_t>(vh.chassis_body)];
        return s.v_WB.dot(s.q_WB * mbd::Vec3::UnitX());
    }
}

// ============================================================================
// Topology tests
// ============================================================================

TEST_CASE("Template: DefaultSedan has correct topology", "[template][topology]")
{
    using namespace mbd;

    kernel::System sys;
    auto vh = build_vehicle(sys, VehicleTemplate::DefaultSedan(), ModelOptions::rolling_chassis());

    // ground + chassis + 4 sliders + 4 wheels = 10 bodies
    REQUIRE(sys.model.nbodies() == 10);

    // 6 (chassis) + 4 (prismatic) + 4 (spin) = 14 DOF
    REQUIRE(sys.model.nv == 14);

    // 9 joints (1 free + 4 prismatic + 4 revolute): one per body but ground
    REQUIRE(sys.model.nbodies() - 1 == 9);

    // 8 force elements (4 springs + 4 tires), no constraints
    REQUIRE(sys.force_elements.size() == 8);
    REQUIRE(sys.constraints.empty());

    // Chassis body is 1
    REQUIRE(vh.chassis_body == 1);
}

TEST_CASE("Template: SportsCar preset builds successfully", "[template][topology]")
{
    using namespace mbd;

    kernel::System sys;
    auto vh = build_vehicle(sys, VehicleTemplate::SportsCar(), ModelOptions::rolling_chassis());

    // DWB front + DWB rear: ground + chassis + front steering rack + 4*4
    // (LCA, upright, UCA, wheel) = 19 bodies
    REQUIRE(sys.model.nbodies() == 19);
    REQUIRE(vh.rack_body[0] > 0);
    REQUIRE(vh.rack_body[1] == 0);
    // Velocities: 6 (chassis) + 1 (rack) + 4*(1+3+1+1) = 31. The rack's driver
    // takes its freedom away again.
    REQUIRE(sys.model.nv == 31);
}

TEST_CASE("Template: FWDHatchback preset builds successfully", "[template][topology]")
{
    using namespace mbd;

    kernel::System sys;
    auto vh = build_vehicle(sys, VehicleTemplate::FWDHatchback(), ModelOptions::rolling_chassis());

    // McPherson front (3 bodies each with the wheel, steered: plus a rack) +
    // Simple rear (slider and wheel)
    // Bodies: 1 (ground) + 1 (chassis) + 1 (rack) + 2*3 (MC front) + 2*2 (simple rear) = 13
    REQUIRE(sys.model.nbodies() == 13);
    // Velocities: 6 (chassis) + 1 (rack) + 2*(1+3+1) (MC front) + 2*(1+1) (simple rear) = 21
    REQUIRE(sys.model.nv == 21);
    REQUIRE(vh.rack_body[0] > 0);
}

// ============================================================================
// Equilibrium tests
// ============================================================================

TEST_CASE("Template: DefaultSedan reaches static equilibrium", "[template][equilibrium]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    kernel::Simulator sim(sys);
    sim.method = kernel::Integrator::RK4;
    vh.place(sim);
    sim.q(2) += 0.02; // Small perturbation of the chassis height (ISO Z)
    sim.initialize();

    // RK4 at 0.5 ms: at rest each wheel's spin, on its joint since task 7.3,
    // is held by its tyre's slip below V_low, a motion that decays at about
    // 3000 per second, which RK4 follows below 0.9 ms (2.785 / h) and not at
    // 1 ms, where the spins chatter by a few hundredths of a rad/s.
    sim.run(5.0, 0.0005);

    // Velocities should be near zero
    for (int i = 0; i < sys.model.nv; ++i) {
        REQUIRE_THAT(sim.v(i), WithinAbs(0.0, 0.02));
    }
}

TEST_CASE("Template: equilibrium tire loads are correct", "[template][equilibrium]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    kernel::Simulator sim(sys);
    vh.place(sim);

    // One evaluation applies every force element at this state.
    sim.acceleration(sim.q, sim.v, sim.time);

    // Front/rear loads depend on the CG's position between the axles
    const Real L = tmpl.wheelbase();
    const Real a = tmpl.front_axle.wheel_centre.x() - tmpl.chassis.com.x();   // the CG to the front axle
    const Real W_total = tmpl.total_mass() * g_accel;
    const Real W_front_per = W_total * (L - a) / L * 0.5;
    const Real W_rear_per  = W_total * a / L * 0.5;

    // The car stands unpitched (equal loads on equal tyres, its wheel centres
    // at one height) with every tyre at its load: the loads to rounding,
    // 1e-16 of the radius, 0.3 m, times 2.1e5 N/m, 6e-12 N of 3826 N, a few
    // such; allow 1e-12 of them. (Until task 8.3 the placement was
    // approximate, and the loads were allowed 5 %.)
    REQUIRE_THAT(vh.tire(0)->get_vertical_force(), WithinAbs(W_front_per, W_front_per * 1e-12));
    REQUIRE_THAT(vh.tire(1)->get_vertical_force(), WithinAbs(W_front_per, W_front_per * 1e-12));
    REQUIRE_THAT(vh.tire(2)->get_vertical_force(), WithinAbs(W_rear_per,  W_rear_per * 1e-12));
    REQUIRE_THAT(vh.tire(3)->get_vertical_force(), WithinAbs(W_rear_per,  W_rear_per * 1e-12));
}

TEST_CASE("Template: a car of simple corners is placed as every other, its wheel centres at its axles' points",
          "[template][equilibrium]")
{
    using namespace mbd;

    // Task 8.3: one placement for every car. The sedan stands unpitched, so
    // gravity is along its own axes and it is in equilibrium to rounding:
    // forces of 3826 N balanced to 6e-12 N (above) on parts of 40 kg at the
    // least, and the car's tyres' spring forces on the wheels: allow 1e-10
    // m/s^2 (rad/s^2). With its centre of mass 0.3 m further forward it
    // stands pitched, and still every wheel centre is at its axle's point in
    // the vehicle frame and at its tyre's loaded radius above the road. The
    // loads are the lever rule's, by hand: the chassis's 1400 kg at 1.05 m
    // behind the front axle puts 1400 x 1.65 / 2.7 = 855.556 kg on the front
    // axle, its wheels 80 kg: 467.778 kg a wheel; the rear 312.222 kg.
    for (const bool forward : {false, true}) {
        VehicleTemplate t = VehicleTemplate::DefaultSedan();
        if (forward) t.chassis.com.x() += 0.3;
        kernel::System sys;
        const Vehicle vh = build_vehicle(sys, t, ModelOptions::rolling_chassis());
        kernel::Simulator sim(sys);
        vh.place(sim);
        const Transform3 to_chassis = sim.states()[static_cast<std::size_t>(vh.chassis_body)].pose_WB().inverse();
        for (int c = 0; c < 4; ++c) {
            const AxleConfig& ax = c < 2 ? t.front_axle : t.rear_axle;
            const Vec3 p = sim.states()[static_cast<std::size_t>(vh.wheel(c))].p_WB;
            INFO("corner " << c << (forward ? ", centre of mass forward" : ""));
            CHECK((to_chassis.apply(p) - ax.centre(c % 2 == 1)).norm() < 1e-14);
            const Real mass = !forward ? 1560.0 / 4.0 : c < 2 ? 0.5 * (1400.0 * 1.65 / 2.7 + 80.0)
                                                              : 0.5 * (1400.0 * 1.05 / 2.7 + 80.0);
            CHECK_THAT(vh.design_tyre_load[static_cast<std::size_t>(c / 2)], WithinAbs(mass * g_accel, 1e-9));
            const TyreBody tyre = ax.tyre_body();
            CHECK_THAT(p.z(), WithinAbs(tyre.free_radius - mass * g_accel / tyre.vertical_stiffness, 1e-14));
        }
        if (!forward) {
            const VecX a = sim.acceleration(sim.q, sim.v, sim.time);
            INFO("largest acceleration " << a.cwiseAbs().maxCoeff());
            CHECK(a.cwiseAbs().maxCoeff() < 1e-10);
        }
    }
}

// ============================================================================
// All four tires have correct accessors
// ============================================================================

TEST_CASE("Template: tire accessors work for all corners", "[template][tires]")
{
    using namespace mbd;

    kernel::System sys;
    auto vh = build_vehicle(sys, VehicleTemplate::DefaultSedan(), ModelOptions::rolling_chassis());

    for (int c = 0; c < 4; ++c) {
        REQUIRE(vh.tire(c) != nullptr);
        REQUIRE(vh.wheel(c) >= 2); // After chassis
    }

    // All wheel body indices should be distinct
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            REQUIRE(vh.wheel(i) != vh.wheel(j));
        }
    }
}

// ============================================================================
// Steering via vehicle handle
// ============================================================================

TEST_CASE("Template: steering applies to front axle only (sedan)", "[template][steering]")
{
    using namespace mbd;

    kernel::System sys;
    auto vh = build_vehicle(sys, VehicleTemplate::DefaultSedan(), ModelOptions::rolling_chassis());

    vh.set_steering(0.1);

    // Front tires should have nonzero steer angles
    REQUIRE(vh.tire(0)->steer_angle > 0.0);
    REQUIRE(vh.tire(1)->steer_angle > 0.0);
    REQUIRE(vh.tire(0)->steer_angle > vh.tire(1)->steer_angle); // Inner > outer

    // Rear tires should have zero steer
    REQUIRE_THAT(vh.tire(2)->steer_angle, WithinAbs(0.0, 1e-12));
    REQUIRE_THAT(vh.tire(3)->steer_angle, WithinAbs(0.0, 1e-12));

    vh.clear_steering();
    for (int c = 0; c < 4; ++c) {
        REQUIRE_THAT(vh.tire(c)->steer_angle, WithinAbs(0.0, 1e-12));
    }
}

// ============================================================================
// Parameter changes affect behavior
// ============================================================================

TEST_CASE("Template: heavier car has lower tire load frequency", "[template][params]")
{
    using namespace mbd;

    // Light car
    auto tmpl_light = VehicleTemplate::DefaultSedan();
    tmpl_light.chassis.mass = 1000.0;

    // Heavy car (same springs)
    auto tmpl_heavy = VehicleTemplate::DefaultSedan();
    tmpl_heavy.chassis.mass = 2000.0;

    // Both build.
    kernel::System sys_light, sys_heavy;
    build_vehicle(sys_light, tmpl_light, ModelOptions::rolling_chassis());
    build_vehicle(sys_heavy, tmpl_heavy, ModelOptions::rolling_chassis());

    // Natural frequency: omega = sqrt(k/m)
    // Heavier car should have lower frequency
    const Real f_light = std::sqrt(tmpl_light.front_axle.k_spring /
                                   tmpl_light.total_mass());
    const Real f_heavy = std::sqrt(tmpl_heavy.front_axle.k_spring /
                                   tmpl_heavy.total_mass());

    REQUIRE(f_heavy < f_light);
}

TEST_CASE("Template: stiffer springs give higher frequency", "[template][params]")
{
    using namespace mbd;

    auto tmpl_soft = VehicleTemplate::DefaultSedan();
    tmpl_soft.front_axle.k_spring = 20000.0;
    tmpl_soft.rear_axle.k_spring  = 20000.0;

    auto tmpl_stiff = VehicleTemplate::DefaultSedan();
    tmpl_stiff.front_axle.k_spring = 40000.0;
    tmpl_stiff.rear_axle.k_spring  = 40000.0;

    const Real f_soft  = std::sqrt(tmpl_soft.front_axle.k_spring /
                                   tmpl_soft.total_mass());
    const Real f_stiff = std::sqrt(tmpl_stiff.front_axle.k_spring /
                                   tmpl_stiff.total_mass());

    REQUIRE(f_stiff > f_soft);
}

// ============================================================================
// Driving with drivetrain integration
// ============================================================================

TEST_CASE("Template: vehicle with drivetrain accelerates",
          "[template][drivetrain]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    kernel::Simulator sim(sys);
    sim.method = kernel::Integrator::RK4;
    vh.place(sim);
    sim.initialize();

    Drivetrain dt(tmpl.drivetrain);
    dt.initialize(sim, vh);
    dt.connect(sim, vh);

    // Settle
    dt.throttle = 0.0;
    sim.run(0.3, 0.001);

    // Accelerate
    dt.throttle = 0.5;
    sim.run(3.0, 0.001);

    REQUIRE(forward_speed(sim, vh) > 3.0);
}

// ============================================================================
// Cornering with template-built vehicle
// ============================================================================

TEST_CASE("Template: vehicle corners with steering", "[template][cornering]")
{
    using namespace mbd;

    // Use uniform spring rates to avoid pitch-induced load imbalance
    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.rear_axle.k_spring = tmpl.front_axle.k_spring;
    tmpl.rear_axle.c_damper = tmpl.front_axle.c_damper;

    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    kernel::Simulator sim(sys);
    sim.method = kernel::Integrator::RK4;
    vh.place(sim);
    // 10 m/s forward: the chassis velocity is in its own axes (at rest
    // orientation, the world's).
    const int v_forward = sys.model.idx_v[vh.chassis_body] + 3;
    sim.v(v_forward) = 10.0;
    sim.initialize();

    // Gentle speed controller: a push along the chassis's forward axis.
    sim.force_callback = [&](kernel::Simulator& s, Real, VecX& tau) {
        tau(v_forward) += 500.0 * (10.0 - forward_speed(s, vh));
    };

    // Settle
    sim.run(0.5, 0.001);

    // Steer left and drive
    vh.set_steering(0.03);
    const Real y_before = sim.states()[static_cast<std::size_t>(vh.chassis_body)].p_WB.y();
    sim.run(3.0, 0.001);
    const Real y_after = sim.states()[static_cast<std::size_t>(vh.chassis_body)].p_WB.y();

    // Should turn left (positive Y)
    REQUIRE(y_after - y_before > 0.05);
}

// ============================================================================
// Kinematic analysis from template
// ============================================================================

TEST_CASE("Template: DWB kinematic analysis from template",
          "[template][kinematics]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::SportsCar();

    kernel::System sys;
    auto [dwb, bump_idx] = build_dwb_for_analysis(sys, tmpl, 0); // FL corner
    (void)bump_idx;
    Kinematics k(sys);

    auto result = sweep_bump_travel(k, dwb.upright_body, -0.03, 0.03, 11);

    for (const auto& pt : result.points) {
        REQUIRE(pt.converged);
    }

    // Should produce measurable camber change
    const Real camber_range = std::abs(result.points.back().camber -
                                       result.points.front().camber);
    REQUIRE(camber_range > 0.001);
}

// ============================================================================
// Template presets produce different vehicles
// ============================================================================

TEST_CASE("Template: different presets have different masses",
          "[template][presets]")
{
    using namespace mbd;

    auto sedan = VehicleTemplate::DefaultSedan();
    auto sports = VehicleTemplate::SportsCar();
    auto hatch = VehicleTemplate::FWDHatchback();

    REQUIRE(sedan.total_mass() != sports.total_mass());
    REQUIRE(sports.total_mass() != hatch.total_mass());
}

TEST_CASE("Template: different presets have different drivetrains",
          "[template][presets]")
{
    using namespace mbd;

    auto sedan = VehicleTemplate::DefaultSedan();
    auto hatch = VehicleTemplate::FWDHatchback();

    REQUIRE(sedan.drivetrain.layout == DriveLayout::RWD);
    REQUIRE(hatch.drivetrain.layout == DriveLayout::FWD);
}

// ============================================================================
// Symmetry
// ============================================================================

TEST_CASE("Template: symmetric bounce keeps corners equal",
          "[template][symmetry]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    kernel::Simulator sim(sys);
    sim.method = kernel::Integrator::RK4;
    vh.place(sim);
    sim.q(2) += 0.015; // Pure heave (the chassis height, ISO Z)
    sim.initialize();

    sim.run(0.5, 0.001);

    // Left/right symmetry: FL=FR and RL=RR (suspension travel of each corner)
    // Front/rear may differ due to different spring rates
    auto travel = [&](int c) { return sim.q(sys.model.idx_q[vh.upright(c)]); };
    REQUIRE_THAT(travel(1), WithinAbs(travel(0), 1e-5)); // FR == FL
    REQUIRE_THAT(travel(3), WithinAbs(travel(2), 1e-5)); // RR == RL
}
