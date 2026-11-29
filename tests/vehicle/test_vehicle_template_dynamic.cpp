#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include "mbd/vehicle/vehicle.hpp"
#include "mbd/vehicle/drivetrain.hpp"
#include "mbd/kernel/validate.hpp"

// Template-built vehicles with linkage suspensions, on the kernel (plan task
// 2.7). A steered axle with linkage suspension carries a steering rack: one
// more body and velocity, held by one more constraint equation (its driver).

using Catch::Matchers::WithinAbs;

namespace
{
    int equation_count(const mbd::kernel::System& sys)
    {
        int n = 0;
        for (const auto& c : sys.constraints) n += c->size();
        return n;
    }

    mbd::Real forward_speed(const mbd::kernel::Simulator& sim, const mbd::Vehicle& vh)
    {
        const auto& s = sim.states()[static_cast<std::size_t>(vh.chassis_body)];
        return s.v_WB.dot(s.q_WB * mbd::Vec3::UnitX());
    }

    /// The height of the chassis's centre of mass (ISO Z): since task 8.1 the
    /// chassis frame's origin is at the front axle on the ground.
    mbd::Real chassis_height(const mbd::kernel::Simulator& sim, const mbd::Vehicle& vh)
    {
        const auto& s = sim.states()[static_cast<std::size_t>(vh.chassis_body)];
        return (s.p_WB + s.q_WB * vh.spec.chassis.com).z();
    }

    mbd::Real total_tire_load(mbd::kernel::Simulator& sim, const mbd::Vehicle& vh)
    {
        sim.acceleration(sim.q, sim.v, sim.time);   // applies the force elements
        mbd::Real total = 0.0;
        for (int c = 0; c < 4; ++c) total += vh.tire(c)->get_vertical_force();
        return total;
    }
}

// ============================================================================
// Topology: DWB front / Simple rear (like SportsCar preset with DWB)
// ============================================================================

TEST_CASE("Dynamic template: all-DWB vehicle has correct topology",
          "[tmpl_dyn][topology]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.front_axle.suspension_type = SuspensionType::DoubleWishbone;
    tmpl.rear_axle.suspension_type  = SuspensionType::DoubleWishbone;

    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    // Bodies: 1 (ground) + 1 (chassis) + 1 (front rack) + 4*4 (LCA, upright,
    // UCA, wheel) = 19
    REQUIRE(sys.model.nbodies() == 19);

    // Velocities: 6 (chassis) + 1 (rack) + 4 * (1+3+1+1) = 31
    REQUIRE(sys.model.nv == 31);

    // Constraints: 4 corners * 2 (upper ball joint + tie rod) + the rack driver = 9
    REQUIRE(sys.constraints.size() == 9);

    // Equations: 4 * (3 + 1) + 1 = 17, leaving 31 - 17 = 14 freedoms
    REQUIRE(equation_count(sys) == 17);

    // Force elements: 4 springs + 4 tires = 8
    REQUIRE(sys.force_elements.size() == 8);
    REQUIRE(vh.rack_body[0] > 0);
}

TEST_CASE("Dynamic template: all-McPherson vehicle has correct topology",
          "[tmpl_dyn][topology]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.front_axle.suspension_type = SuspensionType::McPherson;
    tmpl.rear_axle.suspension_type  = SuspensionType::McPherson;

    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    // Bodies: 1 (ground) + 1 (chassis) + 1 (rack) + 4*3 (LCA, upright, wheel) = 15
    REQUIRE(sys.model.nbodies() == 15);

    // Velocities: 6 + 1 + 4 * (1+3+1) = 27
    REQUIRE(sys.model.nv == 27);

    // Constraints: 4 * 2 + 1 = 9; equations 4 * (2 strut line + 1 tie rod) + 1 = 13
    REQUIRE(sys.constraints.size() == 9);
    REQUIRE(equation_count(sys) == 13);
}

TEST_CASE("Dynamic template: mixed suspension (DWB front, simple rear)",
          "[tmpl_dyn][topology]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.front_axle.suspension_type = SuspensionType::DoubleWishbone;
    tmpl.rear_axle.suspension_type  = SuspensionType::Simple;

    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    // Bodies: 1 + 1 + 1 (rack) + 2*4 (DWB) + 2*2 (simple) = 15
    REQUIRE(sys.model.nbodies() == 15);

    // Velocities: 6 + 1 + 2*6 (DWB) + 2*2 (simple) = 23
    REQUIRE(sys.model.nv == 23);

    // Constraints: 2 corners * 2 (only front DWB) + the rack driver = 5
    REQUIRE(sys.constraints.size() == 5);
}

// ============================================================================
// Reference configuration satisfies constraints
// ============================================================================

TEST_CASE("Dynamic template: all-DWB reference config satisfies constraints",
          "[tmpl_dyn][reference]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.front_axle.suspension_type = SuspensionType::DoubleWishbone;
    tmpl.rear_axle.suspension_type  = SuspensionType::DoubleWishbone;

    kernel::System sys;
    build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    Kinematics k(sys);   // the neutral configuration
    REQUIRE_THAT(k.phi().norm(), WithinAbs(0.0, 1e-9));
}

TEST_CASE("Dynamic template: all-McPherson reference config satisfies constraints",
          "[tmpl_dyn][reference]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.front_axle.suspension_type = SuspensionType::McPherson;
    tmpl.rear_axle.suspension_type  = SuspensionType::McPherson;

    kernel::System sys;
    build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    Kinematics k(sys);
    REQUIRE_THAT(k.phi().norm(), WithinAbs(0.0, 1e-9));
}

// ============================================================================
// Tire attachment: tire forces act on the wheel, which turns on the upright
// ============================================================================

TEST_CASE("Dynamic template: DWB tire attaches to the wheel on the upright",
          "[tmpl_dyn][tires]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.front_axle.suspension_type = SuspensionType::DoubleWishbone;
    tmpl.rear_axle.suspension_type  = SuspensionType::DoubleWishbone;

    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    for (int c = 0; c < 4; ++c) {
        REQUIRE(vh.tire(c) != nullptr);
        REQUIRE(vh.tire(c)->wheel_body_idx == vh.wheel(c));
        REQUIRE(sys.model.parent[vh.wheel(c)] == vh.upright(c));
        REQUIRE(sys.model.name[vh.upright(c)] == "dyn_upright");
        REQUIRE(sys.model.joint[vh.wheel(c)]->name() == std::string("revolute"));
    }
}

// ============================================================================
// Static equilibrium under gravity
// ============================================================================

TEST_CASE("Dynamic template: all-DWB vehicle settles under gravity",
          "[tmpl_dyn][equilibrium]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.front_axle.suspension_type = SuspensionType::DoubleWishbone;
    tmpl.rear_axle.suspension_type  = SuspensionType::DoubleWishbone;

    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    kernel::Simulator sim(sys);
    sim.method = kernel::Integrator::RK4;
    vh.place(sim);   // rough initial condition
    sim.initialize();

    // Let it settle for 3 seconds. Since task 7.4 the tyres hold a side
    // force at rest: settling moves the double wishbones' contacts across, and
    // the treads' lateral deflections keep about 300 N on each tyre, left and
    // right opposed. With the wheels' toe-out at this height (0.8 and 0.95
    // degrees) those forces push the free car backwards by a few newtons
    // (17 N measured at 1 s), against the rolling resistance, which acts in
    // full from 0.01 m/s of rolling: it creeps at under 2 mm/s (measured),
    // its wheels rolling with it at under 0.01 rad/s.
    sim.run(3.0, 0.001);

    // Chassis should be at roughly the expected height
    // The exact height depends on the DWB geometry, but should be around 0.25-0.30 m
    REQUIRE(chassis_height(sim, vh) > 0.20);
    REQUIRE(chassis_height(sim, vh) < 0.60);

    // Velocities should be small (settled)
    for (int i = 0; i < sys.model.nv; ++i) {
        INFO("velocity coordinate " << i << ": " << sim.v(i));
        REQUIRE(std::abs(sim.v(i)) < 0.1);
    }

    // Total tire load should approximately equal vehicle weight: the model's
    // (with the arms and uprights, which the template's total_mass() leaves
    // out, F9)
    Real mass = 0.0;
    for (int b = 1; b < sys.model.nbodies(); ++b) mass += sys.model.inertia[static_cast<std::size_t>(b)].mass;
    const Real W_total = mass * g_accel;
    REQUIRE_THAT(total_tire_load(sim, vh), WithinAbs(W_total, W_total * 0.05));
}

// ============================================================================
// Simple suspension still works
// ============================================================================

TEST_CASE("Dynamic template: simple suspension still works (regression)",
          "[tmpl_dyn][regression]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    // Default is all simple

    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    // Topology: 10 bodies, 14 DOF (each corner a slider and a wheel, task 7.3)
    REQUIRE(sys.model.nbodies() == 10);
    REQUIRE(sys.model.nv == 14);
    REQUIRE(sys.constraints.empty());

    kernel::Simulator sim(sys);
    sim.method = kernel::Integrator::RK4;
    vh.place(sim);
    sim.initialize();
    sim.run(2.0, 0.001);

    // Should settle
    for (int i = 0; i < sys.model.nv; ++i) {
        REQUIRE(std::abs(sim.v(i)) < 0.05);
    }
}

// ============================================================================
// Driving with DWB suspension
// ============================================================================

TEST_CASE("Dynamic template: all-DWB vehicle drives forward",
          "[tmpl_dyn][driving]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.front_axle.suspension_type = SuspensionType::DoubleWishbone;
    tmpl.rear_axle.suspension_type  = SuspensionType::DoubleWishbone;

    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    kernel::Simulator sim(sys);
    sim.method = kernel::Integrator::RK4;
    vh.place(sim);
    sim.initialize();

    Drivetrain dt(tmpl.drivetrain);
    dt.initialize(sim, vh);
    dt.connect(sim, vh);

    // Settle at idle
    dt.throttle = 0.0;
    sim.run(0.5, 0.001);

    // Apply moderate throttle
    dt.throttle = 0.5;
    sim.run(3.0, 0.001);

    // Vehicle should be moving forward
    REQUIRE(forward_speed(sim, vh) > 1.0);

    // Chassis should still be near ground
    REQUIRE(chassis_height(sim, vh) > 0.15);
    REQUIRE(chassis_height(sim, vh) < 0.60);
}

// ============================================================================
// Steering with DWB
// ============================================================================

TEST_CASE("Dynamic template: DWB vehicle corners with steering",
          "[tmpl_dyn][cornering]")
{
    using namespace mbd;

    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.front_axle.suspension_type = SuspensionType::DoubleWishbone;
    tmpl.rear_axle.suspension_type  = SuspensionType::DoubleWishbone;
    tmpl.rear_axle.k_spring = tmpl.front_axle.k_spring;

    kernel::System sys;
    auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());

    // Verify calibration produced a nonzero ratio for steered corners
    REQUIRE(std::abs(vh.corners[0].rack_per_rad) > 1e-6);
    REQUIRE(std::abs(vh.corners[1].rack_per_rad) > 1e-6);

    kernel::Simulator sim(sys);
    sim.method = kernel::Integrator::RK4;
    vh.place(sim);
    const int v_forward = sys.model.idx_v[vh.chassis_body] + 3;
    sim.v(v_forward) = 10.0;
    sim.initialize();

    sim.force_callback = [&](kernel::Simulator& s, Real, VecX& tau) {
        tau(v_forward) += 500.0 * (10.0 - forward_speed(s, vh));
    };

    // Settle at speed without steering
    sim.run(0.5, 0.001);

    // Apply left steering through the rack and the tie rods
    vh.set_steering(0.03);
    const Real y_before = sim.states()[static_cast<std::size_t>(vh.chassis_body)].p_WB.y();
    sim.run(3.0, 0.001);
    const Real y_after = sim.states()[static_cast<std::size_t>(vh.chassis_body)].p_WB.y();

    // Should turn LEFT (positive Y)
    REQUIRE(y_after - y_before > 0.05);
}

TEST_CASE("Template vehicles pass validate() with fourteen degrees of freedom", "[vehicle][validate]")
{
    using namespace mbd;

    // Whatever the suspension, the chassis keeps its six freedoms and each
    // corner one bump travel and its wheel's spin (task 7.3): the linkage
    // joints' extra freedoms are removed by independent constraint
    // equations, and a steered linkage axle's rack by its driver. Double
    // wishbone: 31 velocities, 17 equations; McPherson: 27 and 13; simple: 14
    // and none.
    for (const SuspensionType type : {SuspensionType::Simple, SuspensionType::DoubleWishbone,
                                      SuspensionType::McPherson}) {
        auto tmpl = VehicleTemplate::DefaultSedan();
        tmpl.front_axle.suspension_type = type;
        tmpl.rear_axle.suspension_type = type;
        kernel::System sys;
        build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());
        const kernel::ValidationReport r = kernel::validate(sys);
        INFO(r.summary());
        CHECK(r.ok());
        CHECK(r.warnings.empty());
        CHECK(r.redundant_equations == 0);
        CHECK(r.degrees_of_freedom == 14);
    }
}

TEST_CASE("Dynamic template: the sedan drives the same with the mass matrix factorized along its tree",
          "[tmpl_dyn][sparse]")
{
    // Task 4.8 (D39): the double-wishbone sedan, a chassis on a free joint
    // with four corners and a steering rack hung from it, half a second of
    // throttle and steering with RK4 at 1 ms, once with the dense Cholesky of
    // the mass matrix and once with the tree's factorization. Every step's
    // solves differ by rounding only, so the states agree to rounding grown
    // over 500 steps.
    using namespace mbd;
    auto run = [](kernel::ConstraintSolver::MassFactorization how, bool& tree_used) {
        auto tmpl = VehicleTemplate::DefaultSedan();
        tmpl.front_axle.suspension_type = SuspensionType::DoubleWishbone;
        tmpl.rear_axle.suspension_type = SuspensionType::DoubleWishbone;
        kernel::System sys;
        auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());
        kernel::Simulator sim(sys);
        sim.solver().mass_factorization = how;
        vh.place(sim);
        sim.initialize();
        Drivetrain dt(tmpl.drivetrain);
        dt.initialize(sim, vh);
        dt.connect(sim, vh);
        dt.throttle = 0.4;
        for (int k = 0; k < 500; ++k) {
            vh.set_steering(0.01 * std::min(1.0, k / 200.0));
            sim.step(0.001);
        }
        tree_used = sim.solver().tree_factorization();
        return std::make_pair(VecX(sim.q), VecX(sim.v));
    };
    bool dense_tree = true, tree_tree = false;
    const auto [q_dense, v_dense] = run(kernel::ConstraintSolver::MassFactorization::Dense, dense_tree);
    const auto [q_tree, v_tree] = run(kernel::ConstraintSolver::MassFactorization::Tree, tree_tree);
    INFO("|q| " << q_dense.norm() << ", difference " << (q_tree - q_dense).norm() << "; |v| " << v_dense.norm()
                << ", difference " << (v_tree - v_dense).norm());
    CHECK(!dense_tree);
    CHECK(tree_tree);
    CHECK((q_tree - q_dense).norm() < 1e-9 * q_dense.norm());
    CHECK((v_tree - v_dense).norm() < 1e-8 * (1.0 + v_dense.norm()));
}
