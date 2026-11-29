// Task 8.6 (D82): the reference cars, cars/. Each is what its file says it is:
// its masses and loads by hand, standing as it is drawn (and the formula car as
// it is set up), without a warning of the diagnostics; turning at walking pace
// as its geometry says; and the HMMWV the benchmark's (tests/kernel/hmmwv.hpp,
// made from the kernel's parts), in its linkages' motion, its masses, its loads
// and its springs.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "../kernel/hmmwv.hpp"
#include "mbd/analysis/position_kinematics.hpp"
#include "mbd/io/vehicle_file.hpp"
#include "mbd/kernel/simulator.hpp"
#include "mbd/vehicle/diagnostics.hpp"
#include "mbd/vehicle/setup.hpp"
#include "mbd/vehicle/vehicle.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace mbd;
namespace fs = std::filesystem;

namespace {

VehicleTemplate reference_car(const std::string& name)
{
    const fs::path cars = fs::path(__FILE__).parent_path().parent_path().parent_path() / "cars";
    return io::load_vehicle((cars / name / (name + ".json")).string());
}

/// A mass and where it is along the car.
using Masses = std::vector<std::pair<Real, Real>>;

struct Car {
    std::string name;
    Masses masses;          ///< By hand, from the file: the axles' parts at their wheel centres
    Real half_wheelbase;    ///< [m]
    std::array<Real, 2> ride;    ///< The frequencies expected of such a car, from and to [Hz]
};

} // namespace

TEST_CASE("Reference cars: each stands as it is drawn, with the loads of its masses, and nothing to warn of",
          "[vehicle][cars]")
{
    const std::vector<Car> cars{
        // A sedan: 1.1 to 1.5 Hz.
        {"sedan",
         {{1240.0, -1.10}, {75.0, -1.40}, {40.0, -2.35},          // the chassis, the driver, the fuel
          {2.0 * (17.0 + 4.5 + 16.0), 0.0}, {2.5, -0.135},        // front wheels, arms, uprights; the rack
          {2.0 * 1.5, -0.12},                                     // the front bar's halves, at their middles
          {2.0 * (17.0 + 20.0), -2.70}, {2.0 * 1.0, -2.555}},     // rear wheels, uprights; its bar's halves
         1.35, {{1.1, 1.5}}},
        // A sports car: 1.3 to 1.8 Hz.
        {"sports_car",
         {{1180.0, -1.30}, {80.0, -1.55}, {50.0, -2.15}, {2.0 * (21.0 + 4.0 + 2.5 + 13.0), 0.0}, {2.0, 0.13},
          {2.0 * (22.0 + 4.5 + 2.5 + 14.0), -2.55}},
         1.275, {{1.3, 1.8}}},
        // A formula car without its downforce: 2.5 to 4 Hz.
        {"formula",
         {{600.0, -1.75}, {75.0, -1.55}, {2.0 * (14.0 + 2.0 + 1.5 + 8.0 + 0.5), 0.0}, {1.5, 0.12}, {2.0 * 0.4, -0.08},
          {2.0 * (16.0 + 2.2 + 1.6 + 9.0 + 0.6), -3.0}, {2.0 * 0.4, -2.91}},
         1.5, {{2.5, 4.0}}},
        // The HMMWV: 1.5 to 2.2 Hz.
        {"hmmwv",
         {{2086.52, -1.592965}, {9.072, -0.21}, {2.0 * (71.105 + 23.965 + 5.813 + 19.45), 0.0},
          {2.0 * (71.105 + 23.965 + 5.813 + 19.45), -3.30193}},
         1.650965, {{1.5, 2.2}}},
    };
    for (const Car& c : cars) {
        const VehicleTemplate t = reference_car(c.name);
        INFO(c.name);
        Real mass = 0.0, moment = 0.0;
        for (const auto& m : c.masses) {
            mass += m.first;
            moment += m.first * m.second;
        }
        CHECK_THAT(t.total_mass(), WithinRel(mass, 1e-12));
        CHECK_THAT(t.wheelbase(), WithinRel(2.0 * c.half_wheelbase, 1e-12));

        const VehicleDiagnostics d = diagnose(t);
        for (const std::string& w : d.warnings) UNSCOPED_INFO(w);
        CHECK(d.warnings.empty());
        CHECK_THAT(d.mass.total_mass, WithinRel(mass, 1e-12));
        CHECK(d.model.redundant_equations == 0);

        // The axles' loads by the lever rule. The parts of a corner lie within
        // a few centimetres of its wheel centre: 0.04 m of its 40 to 120 kg on
        // a wheelbase of 2.6 to 3.3 m is at most 0.2 % of the axle's load.
        const Real rear = -moment / (2.0 * c.half_wheelbase), front = mass - rear;
        const Real front_is = d.mass.sprung[0] + d.mass.sprung[1] + d.mass.unsprung[0] + d.mass.unsprung[1];
        const Real rear_is = d.mass.sprung[2] + d.mass.sprung[3] + d.mass.unsprung[2] + d.mass.unsprung[3];
        INFO("front axle " << front_is << " kg, by hand " << front << "; rear " << rear_is << ", " << rear);
        CHECK_THAT(front_is, WithinRel(front, 2e-3));
        CHECK_THAT(rear_is, WithinRel(rear, 2e-3));

        for (const CornerDiagnostics& k : d.corners) {
            INFO(k.name << ": ride " << k.ride_frequency << " Hz, damping " << k.ride_damping << ", hop " << k.hop_frequency);
            CHECK(k.ride_frequency > c.ride[0]);
            CHECK(k.ride_frequency < c.ride[1]);
            CHECK(k.ride_damping > 0.2);
            CHECK(k.ride_damping < 0.75);
            CHECK(k.hop_frequency > 9.0);
            CHECK(k.hop_frequency < 20.0);
        }

        // At rest: the wheel centres were given at their tyres' loaded radii
        // (the sedan's, the sports car's and the formula car's rounded to 0.1
        // mm; the HMMWV's one height for both axles, 0.7 mm from either's), so
        // that the vehicle frame's origin is on the ground. The formula car
        // is set up: below.
        kernel::System sys;
        const Vehicle car = build_vehicle(sys, t, ModelOptions::rolling_chassis());
        kernel::Simulator sim(sys);
        car.place(sim);
        const RigidBodyState& s = sim.states()[static_cast<std::size_t>(car.chassis_body)];
        const Real pitch = std::asin(-(s.q_WB * Vec3::UnitX()).z());
        INFO("the frame's origin " << 1e3 * s.p_WB.z() << " mm above the ground, pitch " << pitch << " rad");
        if (c.name != "formula") {
            CHECK(std::abs(s.p_WB.z()) < (c.name == "hmmwv" ? 1e-3 : 1e-4));
            CHECK(std::abs(pitch) < (c.name == "hmmwv" ? 6e-4 : 1e-4));
        }
    }
}

// Its file holds the adjustments that solve_setup found for its targets,
// rounded to 1 um: a ride height moves by about 0.6 of a pushrod's length (its
// motion ratio), a camber by 1/0.23 rad per metre at the upper ball joint, a
// toe by 1/0.12. So 0.5 um each are below 1e-6 m and 5e-6 rad; allowed twice.
TEST_CASE("Reference cars: the formula car is set up to its targets", "[vehicle][cars]")
{
    const VehicleTemplate t = reference_car("formula");
    kernel::System sys;
    const Vehicle car = build_vehicle(sys, t, ModelOptions::rolling_chassis());
    kernel::Simulator sim(sys);
    car.place(sim);
    const SetupState s = measure_setup(sim, car);
    INFO("ride heights " << s.ride_height_front << ", " << s.ride_height_rear << "; camber " << s.camber[0] << ", "
                         << s.camber[2] << "; toe " << s.toe[0] << ", " << s.toe[2] << "; cross weight " << s.cross_weight);
    CHECK_THAT(s.ride_height_front, WithinAbs(0.028, 2e-6));
    CHECK_THAT(s.ride_height_rear, WithinAbs(0.052, 2e-6));
    CHECK_THAT(s.cross_weight, WithinAbs(0.5, 1e-9));
    CHECK_THAT(s.roll, WithinAbs(0.0, 1e-9));
    for (std::size_t side = 0; side < 2; ++side) {
        CHECK_THAT(s.camber[side], WithinAbs(-0.0524, 1e-5));
        CHECK_THAT(s.camber[2 + side], WithinAbs(-0.0262, 1e-5));
        CHECK_THAT(s.toe[side], WithinAbs(-0.002, 1e-5));
        CHECK_THAT(s.toe[2 + side], WithinAbs(0.002, 1e-5));
    }
}

// At walking pace a car turns about the point where its wheels' axles meet: its
// yaw rate is V tan(delta) / L, delta the angle of the one front wheel of the
// bicycle model, to which set_steering's is calibrated at the centre. Off it
// by: the calibration's curvature (the steering's ratio over 0.04 rad), the
// slip angles' difference between the axles, V^2 delta / (L g) times the
// understeer gradient of a few degrees per g, 1e-4 of delta, and for the toed
// formula car nothing on average. Allowed 2 %.
TEST_CASE("Reference cars: at walking pace each turns as its geometry says", "[vehicle][cars]")
{
    for (const std::string& name : {"sedan", "sports_car", "formula", "hmmwv"}) {
        VehicleTemplate t = reference_car(name);
        if (t.steering.input == SteeringInput::WheelTorque) t.steering.input = SteeringInput::WheelAngle;
        kernel::System sys;
        Vehicle car = build_vehicle(sys, t, ModelOptions::rolling_chassis());
        kernel::Simulator sim(sys);
        car.place(sim);
        const Real V = 2.0, delta = 0.04;
        car.set_speed(sim, V);
        car.set_steering(delta);
        sim.run(3.0, 1e-3);
        const RigidBodyState& s = sim.states()[static_cast<std::size_t>(car.chassis_body)];
        // The velocity of the rear axle's middle along the car: the bicycle's.
        const Vec3 rear = s.q_WB * Vec3(t.rear_axle.wheel_centre.x(), 0.0, 0.0);
        const Real along = (s.v_WB + s.w_WB.cross(rear)).dot(s.q_WB * Vec3::UnitX());
        const Real predicted = along * std::tan(delta) / t.wheelbase();
        INFO(name << ": " << along << " m/s, yaw rate " << s.w_WB.z() << " rad/s, predicted " << predicted << " ("
                  << 100.0 * (s.w_WB.z() / predicted - 1.0) << " %)");
        CHECK(along > 1.5);
        CHECK_THAT(s.w_WB.z(), WithinRel(predicted, 0.02));
    }
}

// ============================================================================
// The HMMWV and the benchmark
// ============================================================================

// A wishbone with its two chassis points keeps its ball joint at two
// distances. The benchmark's points, in its file's own frame, are five such
// distances and they hold an upright at each height: the template's upright,
// with its arms on axes, must keep them over the travel. Its points are given
// in metres to 1e-6 (they are sums of the benchmark's, exact in it) and its
// mechanism is solved to 1e-12: allowed 1e-10 m.
TEST_CASE("Reference cars: the HMMWV's linkages move as the benchmark's", "[vehicle][cars]")
{
    using mbd_test::Hmmwv;
    const VehicleTemplate t = reference_car("hmmwv");
    Real worst = 0.0;
    for (const int axle : {0, 1}) {
        const Hmmwv::Axle a = axle == 0 ? Hmmwv::front_axle() : Hmmwv::rear_axle();
        const Vec3 wheel = (axle == 0 ? t.front_axle : t.rear_axle).wheel_centre;
        // A point of the benchmark's in the vehicle frame: relative to its wheel centre.
        const auto point = [&](const Vec3& p) { return Vec3(wheel + p - a.spindle); };
        kernel::System sys;
        const CornerRig rig = build_corner_rig(sys, t, 2 * axle);
        Kinematics k(sys);
        for (const Real travel : {-0.08, -0.04, 0.0, 0.04, 0.08}) {
            k.t = travel;
            REQUIRE(k.solve(50, 1e-13));
            const RigidBodyState u = k.state(rig.corners[0].upright_body);
            CHECK_THAT(u.p_WB.z(), WithinAbs(wheel.z() + travel, 1e-11));
            const auto kept = [&](const Vec3& on_upright, const Vec3& on_chassis) {
                const Vec3 now = u.p_WB + u.q_WB * Vec3(on_upright - a.spindle);
                const Real e = (now - point(on_chassis)).norm() - (on_upright - on_chassis).norm();
                worst = std::max(worst, std::abs(e));
            };
            kept(a.lca_upright, a.lca_front);
            kept(a.lca_upright, a.lca_back);
            kept(a.uca_upright, a.uca_front);
            kept(a.uca_upright, a.uca_back);
            kept(a.tierod_upright, a.tierod_chassis);
        }
    }
    INFO("largest change of a distance " << worst << " m");
    CHECK(worst < 1e-10);
}

// The two have the same masses, where Chrono has them but for the arms' and
// the uprights' (here rods and lumped points). Their centres of mass differ by
// at most 0.05 m of the 49 kg of a corner's arms and upright: 2 * 2.5 kg m on a
// wheelbase of 3.3 m, 1.5 kg of an axle's 1250 to 1330: 0.12 %, allowed 0.15 %.
// The benchmark's springs were given free lengths that rest it at its design
// position, found by its own statics (tests/kernel/hmmwv.hpp, kFreeLength); the
// template's builder finds its own by virtual work. The springs' rates there
// are about 4e5 N/m and their forces 12 kN: those 0.12 %, and the arms' and the
// upright's weight (480 N a corner) carried up to 0.05 / 0.48 otherwise, 50 N
// more at the spring by its ratio of 0.45, are 65 N: 0.16 mm, allowed 0.2 mm.
TEST_CASE("Reference cars: the HMMWV has the benchmark's masses, loads and springs", "[vehicle][cars]")
{
    mbd_test::Hmmwv h;
    Real mass = 0.0;
    for (const RigidBodyInertia& I : h.sys.model.inertia) mass += I.mass;
    kernel::Simulator benchmark(h.sys);
    h.design(benchmark);
    kernel::StaticOptions options;
    options.tolerance = 1e-8;
    REQUIRE(kernel::static_equilibrium(benchmark, options).converged);

    const VehicleTemplate t = reference_car("hmmwv");
    CHECK_THAT(t.total_mass(), WithinRel(mass, 1e-12));
    kernel::System sys;
    const Vehicle car = build_vehicle(sys, t, ModelOptions::rolling_chassis());
    kernel::Simulator sim(sys);
    car.place(sim);
    (void)sim.acceleration(sim.q, sim.v, sim.time);
    for (std::size_t c = 0; c < 4; ++c) {
        const Real load = car.corners[c].tire->get_vertical_force(), theirs = h.tyre(benchmark, c).force;
        const Real free = car.corners[c].spring->params().free_length, theirs_free = mbd_test::Hmmwv::kFreeLength[c / 2];
        INFO("corner " << c << ": load " << load << " N, the benchmark's " << theirs << " ("
                       << 100.0 * (load / theirs - 1.0) << " %); spring's free length " << 1e3 * free << " mm, "
                       << 1e3 * theirs_free);
        CHECK_THAT(load, WithinRel(theirs, 1.5e-3));
        CHECK_THAT(free, WithinAbs(theirs_free, 2e-4));
    }
}
