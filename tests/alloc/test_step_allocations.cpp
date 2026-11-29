// No allocation per step (plan task 2.10): once a simulation is set up and has
// taken its first steps, stepping it allocates no memory. Every allocation
// through operator new is counted (alloc_counter.cpp); in a build with
// EIGEN_RUNTIME_NO_MALLOC, Eigen's own allocations, which use malloc, fail an
// assertion as well (the CI job kernel-no-malloc).

#include <catch2/catch_test_macros.hpp>

#include <initializer_list>
#include <memory>

#include <Eigen/Core>

#include "alloc/alloc_counter.hpp"
#include "mbd/forces/force_element.hpp"
#include "mbd/kernel/constraints.hpp"
#include "mbd/kernel/simulator.hpp"
#include "mbd/vehicle/drivetrain.hpp"
#include "mbd/vehicle/vehicle.hpp"

using namespace mbd;

namespace {

/// Allocations made during `steps` steps of 1 ms.
long allocations_in_steps(kernel::Simulator& sim, int steps)
{
#if defined(EIGEN_RUNTIME_NO_MALLOC)
    Eigen::internal::set_is_malloc_allowed(false);
#endif
    mbd_test::start_counting_allocations();
    for (int k = 0; k < steps; ++k) sim.step(1e-3);
    const long n = mbd_test::stop_counting_allocations();
#if defined(EIGEN_RUNTIME_NO_MALLOC)
    Eigen::internal::set_is_malloc_allowed(true);
#endif
    return n;
}

} // namespace

TEST_CASE("Stepping the double-wishbone sedan allocates no memory", "[alloc][vehicle]")
{
    // Chassis, steering rack, four corners closed by constraints, springs,
    // dampers, tyres and the drivetrain: everything a step does, with RK4,
    // with Dormand-Prince's error control, and with the Newton iterations of
    // generalised-alpha, SDIRK4 and Radau IIA, with the linearly implicit
    // step's derivatives, with multirate RK4's fast steps (their work is
    // sized in the first step), and with generalised-alpha solved on the
    // constraints (task 4.7).
    struct Run {
        kernel::Integrator method;
        int multirate;
        bool stabilized{false};
    };
    for (const Run run : {Run{kernel::Integrator::RK4, 1}, Run{kernel::Integrator::DormandPrince, 1},
                          Run{kernel::Integrator::GeneralizedAlpha, 1}, Run{kernel::Integrator::SDIRK4, 1},
                          Run{kernel::Integrator::RadauIIA, 1}, Run{kernel::Integrator::LinearlyImplicitEuler, 1},
                          Run{kernel::Integrator::RK4, 6}, Run{kernel::Integrator::GeneralizedAlpha, 1, true}}) {
        auto tmpl = VehicleTemplate::DefaultSedan();
        tmpl.front_axle.suspension_type = SuspensionType::DoubleWishbone;
        tmpl.rear_axle.suspension_type = SuspensionType::DoubleWishbone;
        kernel::System sys;
        auto vh = build_vehicle(sys, tmpl, ModelOptions::rolling_chassis());
        kernel::Simulator sim(sys);
        sim.method = run.method;
        sim.multirate = run.multirate;
        sim.implicit_control.stabilized_index2 = run.stabilized;
        vh.place(sim);
        sim.initialize();
        Drivetrain dt(tmpl.drivetrain);
        dt.initialize(sim, vh);
        dt.connect(sim, vh);
        dt.throttle = 0.3;
        vh.set_steering(0.02);
        sim.run(0.05, 1e-3);   // past the first steps, which may report warnings

        const kernel::IntegratorStats before = sim.integrator_stats();
        CHECK(allocations_in_steps(sim, 100) == 0);
        const kernel::IntegratorStats& after = sim.integrator_stats();
        INFO("in 100 steps: " << after.steps - before.steps << " integrator steps, "
             << after.rejected - before.rejected << " rejected, " << after.evaluations - before.evaluations
             << " evaluations");
        CHECK(after.steps - before.steps >= 100);
    }
}

TEST_CASE("Stepping a constrained mechanism allocates no memory", "[alloc][kernel]")
{
    // A planar four-bar closed in 3D (redundant equations) on a spring, with
    // each integrator.
    kernel::System sys;
    const auto revolute = std::make_shared<kernel::RevoluteJointModel>();
    auto link = [](Real mass, const Vec3& com) {
        RigidBodyInertia I = RigidBodyInertia::from_solid_box(mass, Vec3(0.05, 0.05, 0.05));
        I.com_B = com;
        return I;
    };
    const int crank = sys.model.add_body(0, revolute, Transform3(), Transform3(),
                                         link(1.0, Vec3(0.0, 0.5, 0.0)));
    const int coupler = sys.model.add_body(crank, revolute,
                                           Transform3::FromTranslation(Vec3(0.0, 1.0, 0.0)),
                                           Transform3(), link(2.0, Vec3(1.0, 0.0, 0.0)));
    const int rocker = sys.model.add_body(coupler, revolute,
                                          Transform3::FromTranslation(Vec3(2.0, 0.0, 0.0)),
                                          Transform3(), link(1.0, Vec3(0.0, -0.5, 0.0)));
    sys.constraints.push_back(kernel::revolute_closure(
        kernel::Marker{rocker, Transform3::FromTranslation(Vec3(0.0, -1.0, 0.0))},
        kernel::Marker{0, Transform3::FromTranslation(Vec3(2.0, 0.0, 0.0))}));
    sys.force_elements.push_back(std::make_shared<LinearSpringDamper>(
        0, coupler, Vec3(1.0, 2.0, 0.0), Vec3(1.0, 0.0, 0.0), 50.0, 2.0, 0.5));

    // The last run: generalised-alpha solved on the constraints, whose
    // redundant equations are dummies in its Newton matrix.
    struct Run {
        kernel::Integrator method;
        bool stabilized;
    };
    for (const Run run : {Run{kernel::Integrator::RK4, false}, Run{kernel::Integrator::SemiImplicitEuler, false},
                          Run{kernel::Integrator::DormandPrince, false}, Run{kernel::Integrator::GeneralizedAlpha, false},
                          Run{kernel::Integrator::SDIRK4, false}, Run{kernel::Integrator::RadauIIA, false},
                          Run{kernel::Integrator::LinearlyImplicitEuler, false},
                          Run{kernel::Integrator::GeneralizedAlpha, true}}) {
        kernel::Simulator sim(sys);
        sim.method = run.method;
        sim.implicit_control.stabilized_index2 = run.stabilized;
        sim.v(0) = 1.0;
        sim.initialize();
        sim.run(0.01, 1e-3);   // the redundancy is reported in the first step

        CHECK(allocations_in_steps(sim, 100) == 0);
    }
}
