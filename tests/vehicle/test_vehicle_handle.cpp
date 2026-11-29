// Task 8.3 (D77, D78): the Vehicle that build_vehicle gives. Its parts are
// those the specification and the options call for, wired as they were by
// hand before; it keeps them alive; and it can be placed again, every state
// of every part as at the first time.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "mbd/forces/road.hpp"
#include "mbd/forces/simple_tyres.hpp"
#include "mbd/vehicle/vehicle.hpp"

using Catch::Matchers::StartsWith;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace mbd;

namespace {

std::string error_of(const std::function<void()>& f)
{
    try {
        f();
    } catch (const MbdError& e) {
        return e.what();
    }
    return "no error";
}

/// The sports car with every system: a powertrain, a brake system, bars,
/// downforce, a damper on a top mount in front.
VehicleTemplate full_car()
{
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.front_axle.k_arb = 20000.0;
    t.front_axle.top_mount_stiffness = 2e6;
    t.chassis.ClA = 1.0;
    t.powertrain = PowertrainParams{};
    t.powertrain->engine = EngineMap::from(t.drivetrain.engine);
    t.powertrain->coupling = Coupling::Clutch;
    t.brake_system = BrakeSystemParams{};
    return t;
}

/// A drive of 0.5 s: throttle, then brake and steering; the state at its end.
struct End {
    VecX q, v, x;
    bool operator==(const End& o) const { return q == o.q && v == o.v && x == o.x; }
};
End drive(kernel::Simulator& sim, const std::function<void(Real)>& throttle, const std::function<void(Real)>& brake,
          const std::function<void(Real)>& steer)
{
    throttle(0.6);
    sim.run(0.2, 5e-4);
    throttle(0.0);
    brake(0.4);
    steer(0.03);
    sim.run(0.3, 5e-4);
    throttle(0.0);
    brake(0.0);
    steer(0.0);
    return {sim.q, sim.v, sim.x};
}
End drive(kernel::Simulator& sim, Vehicle& car)
{
    return drive(sim, [&](Real u) { car.set_throttle(u); }, [&](Real u) { car.set_brake(u); },
                 [&](Real u) { car.set_steering(u); });
}

} // namespace

TEST_CASE("Vehicle: its parts are those the specification and the options call for", "[vehicle][handle]")
{
    // Every drive with every brake, on a car that has all the data and on one
    // that has the simple drivetrain's only. The table is the meaning of
    // DriveModel and BrakeModel.
    for (const bool all : {false, true}) {
        VehicleTemplate t = full_car();
        if (!all) {
            t.powertrain.reset();
            t.brake_system.reset();
        }
        for (const DriveModel d : {DriveModel::AsGiven, DriveModel::None, DriveModel::Simple, DriveModel::Powertrain}) {
            for (const BrakeModel b : {BrakeModel::AsGiven, BrakeModel::None, BrakeModel::Simple, BrakeModel::System}) {
                INFO("all " << all << ", drive " << static_cast<int>(d) << ", brakes " << static_cast<int>(b));
                ModelOptions o;
                o.drive = d;
                o.brakes = b;
                kernel::System sys;
                if (!all && (d == DriveModel::Powertrain || b == BrakeModel::System)) {
                    CHECK_THAT(error_of([&] { (void)build_vehicle(sys, t, o); }), StartsWith("MBD-V012"));
                    continue;
                }
                const bool powertrain = d == DriveModel::Powertrain || (d == DriveModel::AsGiven && all);
                const bool system = b == BrakeModel::System || (b == BrakeModel::AsGiven && all);
                const bool simple_drive = d == DriveModel::Simple || (d == DriveModel::AsGiven && !all);
                const bool simple_brakes = b == BrakeModel::Simple || (b == BrakeModel::AsGiven && !all);
                Vehicle car = build_vehicle(sys, t, o);
                CHECK((car.powertrain != nullptr) == powertrain);
                CHECK((car.brakes != nullptr) == system);
                REQUIRE((car.drivetrain != nullptr) == (simple_drive || simple_brakes));
                if (car.drivetrain) {
                    CHECK((car.drivetrain->params.engine.max_torque > 0.0) == simple_drive);
                    CHECK((car.drivetrain->params.brakes.max_torque > 0.0) == simple_brakes);
                }
                CHECK((error_of([&] { car.set_throttle(0.1); }) == "no error") == (d != DriveModel::None));
                CHECK((error_of([&] { car.set_brake(0.1); }) == "no error") == (b != BrakeModel::None));
                if (powertrain) CHECK(car.powertrain->throttle == 0.1);
                if (simple_drive) CHECK(car.drivetrain->throttle == 0.1);
                if (system) CHECK(car.brakes->pedal == 0.1);
                if (simple_brakes) CHECK(car.drivetrain->brake == 0.1);
            }
        }
    }
    // The rest: on, and off. The front bar is a force element, and the rear
    // axle has none.
    const VehicleTemplate t = full_car();
    kernel::System with, without;
    const Vehicle on = build_vehicle(with, t);
    CHECK(on.aerodynamics != nullptr);
    CHECK(on.anti_roll_bar[0] != nullptr);
    CHECK(on.anti_roll_bar[1] == nullptr);
    ModelOptions o;
    o.aerodynamics = false;
    o.anti_roll_bars = false;
    const Vehicle off = build_vehicle(without, t, o);
    CHECK(off.aerodynamics == nullptr);
    CHECK(off.anti_roll_bar[0] == nullptr);
    CHECK(with.force_elements.size() == without.force_elements.size() + 2);
    // A bar on drop links is left out too, with its halves (two bodies).
    VehicleTemplate links = t;
    links.front_axle.arb_links.enabled = true;
    kernel::System with_links, without_links;
    CHECK(build_vehicle(with_links, links).arb_torsion[0] != nullptr);
    CHECK(build_vehicle(without_links, links, o).arb_torsion[0] == nullptr);
    CHECK(with_links.model.nbodies() == without_links.model.nbodies() + 2);

    // The corners by name.
    CHECK(&on.corner(Corner::RL) == &on.corners[2]);
    CHECK(on.corner(Corner::FR).wheel_body == on.wheel(1));
}

TEST_CASE("Vehicle: one call connects what was connected by hand", "[vehicle][handle]")
{
    // The same car and the same drive, its parts made and wired by hand as
    // before task 8.3 and by the Vehicle: the states at the end are equal bit
    // for bit. With the simple drivetrain, and with the powertrain and the
    // brake system (wired to each other).
    for (const bool all : {false, true}) {
        INFO((all ? "powertrain and brake system" : "simple drivetrain"));
        VehicleTemplate t = full_car();
        if (!all) {
            t.powertrain.reset();
            t.brake_system.reset();
        }
        std::array<End, 2> end;
        for (std::size_t k = 0; k < 2; ++k) {
            kernel::System sys;
            ModelOptions o;
            if (k == 0) {
                o.drive = DriveModel::None;
                o.brakes = BrakeModel::None;
            }
            Vehicle car = build_vehicle(sys, t, o);
            kernel::Simulator sim(sys);
            if (k == 1) {
                car.connect(sim);
                car.place(sim);
                sim.initialize();
                end[k] = drive(sim, car);
                continue;
            }
            car.place(sim);
            const auto steer = [&](Real u) { car.set_steering(u); };
            if (all) {
                Powertrain p(*t.powertrain);
                BrakeSystem b(*t.brake_system);
                p.connect(sim, car);
                b.connect(sim, car);
                b.drive_torque = [&](int c) { return p.shaft_torque[static_cast<std::size_t>(c)]; };
                sim.initialize();
                end[k] = drive(sim, [&](Real u) { p.throttle = u; }, [&](Real u) { b.pedal = u; }, steer);
            } else {
                Drivetrain d(t.drivetrain);
                d.initialize(sim, car);
                d.connect(sim, car);
                sim.initialize();
                end[k] = drive(sim, [&](Real u) { d.throttle = u; }, [&](Real u) { d.brake = u; }, steer);
            }
        }
        REQUIRE(end[0].x.size() == end[1].x.size());
        // It drove, and not only stood: 0.6 of the engine for 0.2 s.
        INFO("travelled " << end[0].q(0) << " m");
        CHECK(end[0].q(0) > 0.01);
        CHECK((end[0].q - end[1].q).cwiseAbs().maxCoeff() == 0.0);
        CHECK((end[0].v - end[1].v).cwiseAbs().maxCoeff() == 0.0);
        CHECK((end[0].x - end[1].x).cwiseAbs().maxCoeff() == 0.0);
    }
}

TEST_CASE("Vehicle: placed again, it starts again exactly", "[vehicle][handle]")
{
    // After a drive, place() and set_speed() put every state back: the tyres'
    // deflections, the top mounts', the driveline's, the line pressures, the
    // gear, the locked wheels. The second drive from the same start ends
    // where the first did, bit for bit. The time is put back too, for the
    // gearbox's shifts compare times.
    for (const bool all : {false, true}) {
        for (const bool rolling : {false, true}) {
            INFO((all ? "powertrain and brake system" : "simple drivetrain") << (rolling ? ", at 25 m/s" : ", from rest"));
            VehicleTemplate t = full_car();
            if (!all) {
                t.powertrain.reset();
                t.brake_system.reset();
            }
            kernel::System sys;
            Vehicle car = build_vehicle(sys, t);
            kernel::Simulator sim(sys);
            car.connect(sim);
            std::array<End, 2> start, end;
            for (std::size_t k = 0; k < 2; ++k) {
                sim.time = 0.0;
                car.place(sim);
                if (rolling) car.set_speed(sim, 25.0);
                sim.initialize();
                start[k] = {sim.q, sim.v, sim.x};
                end[k] = drive(sim, car);
            }
            CHECK(start[0] == start[1]);
            CHECK((end[0].q - end[1].q).cwiseAbs().maxCoeff() == 0.0);
            CHECK((end[0].v - end[1].v).cwiseAbs().maxCoeff() == 0.0);
            CHECK((end[0].x - end[1].x).cwiseAbs().maxCoeff() == 0.0);
            CHECK_FALSE(start[0].v == end[0].v);
        }
    }
}

TEST_CASE("Vehicle: its System keeps its parts alive", "[vehicle][handle]")
{
    // The Vehicle goes out of scope; the simulation goes on, as it does with
    // the Vehicle there (the address sanitizer's job would see a part freed).
    std::array<End, 2> end;
    for (std::size_t k = 0; k < 2; ++k) {
        kernel::System sys;
        auto car = std::make_optional(build_vehicle(sys, full_car()));
        kernel::Simulator sim(sys);
        car->connect(sim);
        car->place(sim);
        sim.initialize();
        car->set_throttle(0.5);
        const std::weak_ptr<Powertrain> powertrain = car->powertrain;
        const std::weak_ptr<BrakeSystem> brakes = car->brakes;
        if (k == 1) {
            car.reset();
            CHECK_FALSE(powertrain.expired());
            CHECK_FALSE(brakes.expired());
        }
        sim.run(0.2, 5e-4);
        end[k] = {sim.q, sim.v, sim.x};
    }
    CHECK(end[0] == end[1]);
    // And they go with the last of the two.
    std::weak_ptr<Powertrain> powertrain;
    {
        kernel::System sys;
        Vehicle car = build_vehicle(sys, full_car());
        kernel::Simulator sim(sys);
        car.connect(sim);
        powertrain = car.powertrain;
    }
    CHECK(powertrain.expired());
}

TEST_CASE("Vehicle: connected once, to one simulator", "[vehicle][handle]")
{
    kernel::System sys;
    Vehicle car = build_vehicle(sys, full_car());
    kernel::Simulator sim(sys);
    car.connect(sim);
    const std::size_t elements = sys.force_elements.size();
    CHECK_THAT(error_of([&] { car.connect(sim); }), StartsWith("MBD-V012: Vehicle::connect: the vehicle is connected to this"));
    kernel::Simulator other(sys);
    CHECK_THAT(error_of([&] { car.connect(other); }), StartsWith("MBD-V012: Vehicle::connect: the vehicle is connected to another"));
    CHECK(sys.force_elements.size() == elements);   // nothing added twice
}

TEST_CASE("Vehicle: given a speed, it rolls level at it, its wheels without slip", "[vehicle][handle]")
{
    // A car whose weight is far from the middle stands pitched; the speed is
    // along its heading in the horizontal plane, not along its own X axis. A
    // wheel that rolls freely has no longitudinal slip speed (allowed 1e-11
    // m/s, as roll_wheels' own test).
    VehicleTemplate t = VehicleTemplate::DefaultSedan();
    t.chassis.com.x() += 0.4;
    kernel::System sys;
    const Vehicle car = build_vehicle(sys, t, ModelOptions::rolling_chassis());
    kernel::Simulator sim(sys);
    car.place(sim);
    car.set_speed(sim, 30.0);
    const RigidBodyState& s = sim.states()[static_cast<std::size_t>(car.chassis_body)];
    const Real pitch = std::asin(-(s.q_WB * Vec3::UnitX()).z());
    INFO("pitch " << pitch << " rad");
    CHECK(std::abs(pitch) > 1e-3);
    CHECK((s.v_WB - Vec3(30.0, 0.0, 0.0)).norm() < 1e-13);
    CHECK(s.w_WB.norm() == 0.0);
    CHECK_THAT(car.speed(sim), WithinRel(30.0 * std::cos(pitch), 1e-14));
    sim.acceleration(sim.q, sim.v, sim.time);
    for (int c = 0; c < 4; ++c) CHECK_THAT(car.tire(c)->last_Vsx, WithinAbs(0.0, 1e-11));
}

TEST_CASE("Vehicle: the simple brakes hold against the powertrain, and give way above their torque", "[vehicle][handle]")
{
    // The sedan on stiff linear tyres, a motor of 100 N m through a ratio of 8
    // at 0.92: 736 N m to the rear axle, 368 N m a wheel (the half-shafts'
    // ringing goes to twice that, 736, while the motor's torque comes on at
    // once; the brakes are let on fully first and then eased). All the braking
    // is at the rear, 3000 N m a wheel at full pedal. Eased to 420 N m a wheel
    // once the ringing has died (exp(-4.4 t), task 7.12: 2.5 s, 1.7e-5), the
    // brakes hold the wheels locked; eased to 300, the drive overcomes them
    // and the wheels turn. A brake that did not know of the powertrain's
    // torque would hold them for ever.
    VehicleTemplate t = VehicleTemplate::DefaultSedan();
    LinearTyreParams lt;
    lt.rolling_resistance = 0.0;
    lt.vertical_stiffness = 2e7;
    t.front_axle.tyre_model = t.rear_axle.tyre_model = std::make_shared<LinearTyre>(lt);
    t.drivetrain.brakes.front_bias = 0.0;
    t.drivetrain.brakes.max_torque = 6000.0;
    PowertrainParams p;
    p.coupling = Coupling::Direct;
    p.engine = EngineMap::motor(100.0, 1e6, 1e6, 0.02);
    p.gear_ratios = {1.0};
    p.final_drive = 8.0;
    p.automatic = false;
    t.powertrain = p;
    ModelOptions o = ModelOptions::rolling_chassis();
    o.drive = DriveModel::Powertrain;
    o.brakes = BrakeModel::Simple;
    kernel::System sys;
    Vehicle car = build_vehicle(sys, t, o);
    kernel::Simulator sim(sys);
    car.connect(sim);
    car.place(sim);
    sim.initialize();
    car.set_brake(1.0);
    car.set_throttle(1.0);
    sim.run(2.5, 5e-4);
    car.set_brake(0.14);
    sim.run(0.5, 5e-4);
    INFO("shaft torque " << car.powertrain->shaft_torque[2] << " N m");
    CHECK_THAT(car.powertrain->shaft_torque[2], WithinRel(368.0, 1e-3));
    CHECK(car.drivetrain->wheel_locked[2]);
    CHECK(car.drivetrain->wheel_locked[3]);
    CHECK(std::abs(car.speed(sim)) < 1e-3);
    car.set_brake(0.10);
    sim.run(1.0, 5e-4);
    CHECK_FALSE(car.drivetrain->wheel_locked[2]);
    // What is left over accelerates the car: 2 (368 - 300) / R on the car and
    // its wheels, over 1 s; only its sign and size are checked here, within a
    // tenth: 2 x 68 / 0.3135 / (1560 + 4 x 0.5 x 40 + the driveline's 0.07 x
    // 64 / 0.3135^2 = 45.6 + 0.6) = 0.2574 m/s^2.
    INFO("speed " << car.speed(sim));
    CHECK_THAT(car.speed(sim), WithinRel(0.2574, 0.1));
}

TEST_CASE("Vehicle: the road, and what is refused", "[vehicle][handle]")
{
    kernel::System sys;
    Vehicle car = build_vehicle(sys, full_car());
    const auto road = std::make_shared<FlatRoad>(0.1, 0.8);
    car.set_road(road);
    for (int c = 0; c < 4; ++c) CHECK(car.tire(c)->road == road);
    CHECK(car.aerodynamics->params.road == road);
    CHECK_THAT(error_of([&] { car.set_road(nullptr); }), StartsWith("MBD-F051"));

    // A bar between a solid axle and itself would do nothing.
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.rear_axle.suspension_type = SuspensionType::SolidAxle;
    t.rear_axle.k_arb = 10000.0;
    kernel::System other;
    CHECK_THAT(error_of([&] { (void)build_vehicle(other, t); }), StartsWith("MBD-V012: build_vehicle: the rear axle's anti-roll bar"));
    t.rear_axle.arb_links.enabled = true;
    kernel::System linked;
    CHECK(error_of([&] { (void)build_vehicle(linked, t); }) == "no error");
}
