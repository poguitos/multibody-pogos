// Static equilibrium of a full vehicle (plan task 3.5): the double-wishbone
// sedan settles in under 20 Newton iterations to accelerations below 1e-6.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <string>

#include "mbd/kernel/algorithms.hpp"
#include "mbd/kernel/linearization.hpp"
#include "mbd/kernel/simulator.hpp"
#include "mbd/kernel/statics.hpp"
#include "mbd/vehicle/vehicle.hpp"

using namespace mbd;

namespace {

VehicleTemplate sedan()
{
    auto tmpl = VehicleTemplate::DefaultSedan();
    tmpl.front_axle.suspension_type = SuspensionType::DoubleWishbone;
    tmpl.rear_axle.suspension_type = SuspensionType::DoubleWishbone;
    return tmpl;
}

/// How far the chassis origin moves in `duration` of simulation from the
/// simulator's state. RK4 at 0.5 ms: at rest the wheels' spins (on their
/// joints since task 7.3) are held by the tyres' slip below V_low, a motion
/// that decays at about 3000 per second, which RK4 follows below 0.9 ms and
/// not at 1 ms, where they chatter and the car creeps.
Real chassis_drift(kernel::Simulator& sim, const Vehicle& vh, Real duration)
{
    const int cq = sim.system.model.idx_q[static_cast<std::size_t>(vh.chassis_body)];
    const Vec3 start = sim.q.segment<3>(cq);
    sim.run(duration, 5e-4);
    return (sim.q.segment<3>(cq) - start).norm();
}

} // namespace

TEST_CASE("Statics: the double-wishbone sedan settles in under 20 iterations", "[vehicle][statics]")
{
    kernel::System sys;
    auto vh = build_vehicle(sys, sedan(), ModelOptions::rolling_chassis());
    const kernel::Model& model = sys.model;
    kernel::Simulator sim(sys);
    vh.place(sim);
    sim.initialize();
    const VecX q_start = sim.q;

    const kernel::StaticReport r = kernel::static_equilibrium(sim);
    INFO(r.summary(model));
    CHECK(r.converged);
    CHECK(r.iterations < 20);
    CHECK(r.residual < 1e-6);
    CHECK(r.relaxation_steps == 0);
    CHECK(r.warnings.empty());

    // Fourteen degrees of freedom, as validate() counts: seven without
    // stiffness at rest, the chassis's position on the ground and its
    // heading (the tyres give no horizontal force without slip) and the four
    // wheels' spin angles (task 7.3: a tyre's force depends on its wheel's
    // spin rate, not on the angle it has turned through). Statics does not
    // move along them but for second-order effects: in the free joint's own
    // coordinates (its rigid motion is an exponential), a rise dz with a
    // pitch or roll dth moves the others by about dth dz / 2.
    CHECK(r.degrees_of_freedom == 14);
    CHECK(r.supported == 7);
    CHECK(r.neutral == 7);
    const int cv = model.idx_v[static_cast<std::size_t>(vh.chassis_body)];
    // Free joint, ISO 8855 chassis axes: rotation (roll X, pitch Y, yaw Z),
    // then translation (forward X, lateral Y, up Z).
    const VecX& d = r.position_change;
    const Real second_order = 0.5 * (std::abs(d(cv)) + std::abs(d(cv + 1))) * std::abs(d(cv + 5));
    INFO("chassis changes: yaw " << d(cv + 2) << ", forward " << d(cv + 3) << ", lateral " << d(cv + 4)
         << "; second-order bound " << second_order);
    CHECK(std::abs(d(cv + 2)) <= second_order + 1e-9);
    CHECK(std::abs(d(cv + 3)) <= second_order + 1e-9);
    CHECK(std::abs(d(cv + 4)) <= second_order + 1e-9);

    // The tyres carry the weight. The vertical forces on the whole vehicle,
    // the tyres' and gravity's, sum to the mass times the vertical
    // accelerations, each below 1e-6 in its own coordinate; 1e-5 of the
    // weight allows for the lever arms that turn rotations into heights.
    Real mass = 0.0;
    for (int i = 1; i < model.nbodies(); ++i) mass += model.inertia[static_cast<std::size_t>(i)].mass;
    Real Fz = 0.0;
    for (int c = 0; c < 4; ++c) Fz += vh.tire(c)->get_vertical_force();
    INFO("tyre loads " << Fz << " N, weight " << mass * g_accel << " N");
    CHECK(std::abs(Fz - mass * g_accel) < 1e-5 * mass * g_accel);

    // At rest there, it stays there: a second of simulation moves the chassis
    // by less than a micrometre. With accelerations below 1e-6, a mode of
    // frequency w moves by at most 2e-6 / w^2, and the slowest supported
    // mode, the body's heave at about 1 Hz, gives 5e-8 m; along the neutral
    // directions there is no force. The same second from the builder's
    // starting state is printed for comparison.
    kernel::Simulator from_start(sys);
    from_start.q = q_start;
    from_start.initialize();
    const Real drift_start = chassis_drift(from_start, vh, 1.0);
    const Real drift = chassis_drift(sim, vh, 1.0);
    INFO("chassis drift over 1 s: from the start " << drift_start << " m, from equilibrium " << drift << " m");
    CHECK(drift < 1e-6);
}

TEST_CASE("Statics: the sedan started 1 cm too high settles to the same equilibrium", "[vehicle][statics]")
{
    // 1 cm keeps every tyre loaded (their static deflection is about 1.9 cm).
    // From higher, with the wheels in the air, this template has no rebound
    // stops and (when this was written, before task 7.3) its tyre's contact
    // point was fixed on the upright, so the hanging rear suspension could
    // fold over and the "contact point" leave the ground: an equilibrium of
    // the model, not of a car (journal: static equilibrium; the builders'
    // task 7.x).
    kernel::System sys;
    auto vh = build_vehicle(sys, sedan(), ModelOptions::rolling_chassis());
    const kernel::Model& model = sys.model;
    const int cq = model.idx_q[static_cast<std::size_t>(vh.chassis_body)];

    kernel::Simulator reference(sys);
    vh.place(reference);
    reference.initialize();
    REQUIRE(kernel::static_equilibrium(reference).converged);

    kernel::Simulator sim(sys);
    vh.place(sim);
    sim.q(cq + 2) += 0.01;   // Z, up
    sim.initialize();
    const kernel::StaticReport r = kernel::static_equilibrium(sim);
    INFO(r.summary(model));
    CHECK(r.converged);
    CHECK(r.residual < 1e-6);
    CHECK(std::abs(sim.q(cq + 2) - reference.q(cq + 2)) < 1e-6);
}

TEST_CASE("Linearisation: the sedan at rest has seven neutral positions and no unstable mode",
          "[vehicle][linearization]")
{
    // About its static equilibrium: fourteen degrees of freedom; the
    // position on the ground, the heading and the four wheels' spin angles
    // (task 7.3) have no stiffness, so seven eigenvalues are zero. Their
    // rates are not free: below V_low a tyre's slip force opposes any
    // velocity of its contact, and any spin of its wheel, so they decay
    // (real, negative eigenvalues). Springs, dampers and gravity about a
    // stable equilibrium are passive: no eigenvalue may have a positive real
    // part beyond the differences' error (relative 1e-6 of the largest).
    kernel::System sys;
    auto vh = build_vehicle(sys, sedan(), ModelOptions::rolling_chassis());
    kernel::Simulator sim(sys);
    vh.place(sim);
    sim.initialize();
    REQUIRE(kernel::static_equilibrium(sim).converged);

    const kernel::LinearModel lm = kernel::linearize(sim);
    INFO(lm.summary(sys.model));
    CHECK(lm.degrees_of_freedom == 14);
    CHECK(lm.warnings.empty());
    int zeros = 0;
    Real largest = 0.0, most_positive = -1e300;
    for (const kernel::Mode& mode : lm.modes) {
        const int count = mode.oscillatory() ? 2 : 1;
        if (mode.natural_frequency < 1e-3) zeros += count;
        largest = std::max(largest, mode.natural_frequency);
        most_positive = std::max(most_positive, mode.eigenvalue.real());
    }
    CHECK(zeros == 7);
    CHECK(most_positive < 1e-6 * largest);
}
