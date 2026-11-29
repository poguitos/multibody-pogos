// The examples of the how-to guide docs/help/howto/cars.md (task H.6, Phase
// 8's tasks 8.1 to 8.6), each run and checked against a value derived by hand.
// The guide quotes the code between the example markers exactly
// (test_howto_pages.cpp).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

#include "mbd/io/vehicle_file.hpp"
#include "mbd/vehicle/diagnostics.hpp"
#include "mbd/vehicle/parameters.hpp"
#include "mbd/vehicle/setup.hpp"
#include "mbd/vehicle/vehicle.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace mbd;
using namespace mbd::kernel;

namespace {

/// The repository's cars/.
const std::string cars =
    (std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "cars").string();

} // namespace

TEST_CASE("How-to cars: a car from its file, looked over and driven", "[howto]")
{
    // The sedan of cars/README.md: 1511.5 kg, the sum of its file's masses. On
    // a straight, level road with neither throttle nor brake its speed falls by
    // the drag, rho V^2 CdA / 2 = 0.5 * 1.225 * 20^2 * 0.65 = 159 N, the rolling
    // resistance, about 0.8 % of the weight (the tyre's QSY1 = 0.00702 and
    // the two terms of the speed, QSY3 and QSY4), 1.04 to 1.25 times 104 N, and
    // its engine's and converter's drag. The first two alone slow it by (159 + 104) /
    // 1511.5 = 0.17 m/s^2; four times that is more than the engine adds in
    // a gear as low as first, whose braking the idling engine's drag bounds.
    // [example: cars-load]
    VehicleTemplate spec = io::load_vehicle(cars + "/sedan/sedan.json");   // cars: the repository's folder of cars
    const VehicleDiagnostics report = diagnose(spec);   // what the specification makes, before it is run
    std::cout << report;                                // its warnings come first
    System sys;
    Vehicle car = build_vehicle(sys, spec);             // everything the file has: powertrain, brakes, bars, drag
    Simulator sim(sys);
    car.connect(sim);
    car.place(sim);
    car.set_speed(sim, 20.0);
    sim.run(2.0, 5e-4);
    // [end example]
    CHECK(report.warnings.empty());
    CHECK_THAT(report.mass.total_mass, WithinRel(1511.5, 1e-12));
    CHECK(car.powertrain != nullptr);
    CHECK(car.brakes != nullptr);
    const Real slowed = (20.0 - car.speed(sim)) / 2.0;
    INFO("slowed by " << slowed << " m/s^2");
    CHECK(slowed > 0.0);
    CHECK(slowed < 4.0 * 0.17);
}

TEST_CASE("How-to cars: parameters by path, and sets of them", "[howto]")
{
    // [example: cars-parameters]
    VehicleTemplate base = io::load_vehicle(cars + "/formula/formula.json");
    set_parameter(base, "front_axle.k_spring", 210e3);                  // [N/m], as ParameterInfo says
    set_parameter(base, "front_axle.dwb.tierod_inner.z", 0.247);        // a point's component [m]
    const Real mass = std::get<Real>(get_parameter(base, "chassis.mass"));

    const ParameterSet wet{"wet", {{"front_axle.k_spring", 170e3}, {"rear_axle.k_spring", 160e3}}};
    const ParameterSet driver{"a heavier driver", {{"chassis.lumped_masses[0].mass", 82.0}}};
    const VehicleTemplate tonight = with_parameter_sets(base, {wet, driver});   // in order; base unchanged

    for (const ParameterInfo& p : parameters(base)) {
        if (p.path.find("shims") != std::string::npos) std::cout << p.path << " [" << p.unit << "]\n";
    }
    // [end example]
    CHECK(mass == 600.0);
    CHECK(tonight.front_axle.k_spring == 170e3);
    CHECK(base.front_axle.k_spring == 210e3);
    CHECK(tonight.front_axle.dwb.tierod_inner.z() == 0.247);
    // 788.9 kg (cars/README.md's formula car) and a driver 7 kg heavier.
    CHECK_THAT(tonight.total_mass(), WithinRel(788.9 + 7.0, 1e-12));
    std::string message;
    try {
        set_parameter(base, "front_axle.k_sprin", 1.0);
    } catch (const MbdError& e) {
        message = e.what();
    }
    CHECK(message == "MBD-V009: 'front_axle.k_sprin' is not a parameter of the vehicle; the nearest is "
                     "'front_axle.k_spring'");
}

TEST_CASE("How-to cars: a setup solved and measured", "[howto]")
{
    // The sports car's targets, met as task 8.4 says: 0.1 mm, 1 N and 1e-5
    // rad. Its loads by hand: 1479 kg with its driver and its fuel, half of it
    // on the front left and the rear right wheel; the front axle's share by the
    // lever rule, with the corners' parts at their wheel centres, is 700.7 kg
    // (test_reference_cars.cpp).
    // [example: cars-setup]
    VehicleTemplate spec = io::load_vehicle(cars + "/sports_car/sports_car.json");
    spec.setup.camber_front = -0.035;      // [rad], the top towards the car; its file has the other targets
    SetupReport report;
    const VehicleTemplate ready = solve_setup(spec, &report);   // the same car, its shims and seats found
    std::cout << report;

    System sys;
    const Vehicle car = build_vehicle(sys, ready, ModelOptions::rolling_chassis());
    Simulator sim(sys);
    car.place(sim);                        // assembled with its lengths and settled: at its targets
    const SetupState state = measure_setup(sim, car);
    // [end example]
    CHECK_THAT(state.camber[0], WithinAbs(-0.035, 1e-5));
    CHECK_THAT(state.camber[1], WithinAbs(-0.035, 1e-5));
    CHECK_THAT(state.camber[2], WithinAbs(-0.0262, 1e-5));
    CHECK_THAT(state.ride_height_front, WithinAbs(0.0, 1e-4));
    CHECK_THAT(state.cross_weight, WithinAbs(0.5, 1e-4));
    const Real total = 1479.0 * g_accel;
    CHECK_THAT(state.load[0] + state.load[3], WithinAbs(0.5 * total, 1.0));
    CHECK_THAT(state.load[0] + state.load[1], WithinRel(700.7 * g_accel, 2e-3));
}

TEST_CASE("How-to cars: the same car more simply modelled", "[howto]")
{
    // The simple corners' springs are the linkages' wheel rates, the car's
    // mass is kept.
    // [example: cars-fidelity]
    const VehicleTemplate spec = io::load_vehicle(cars + "/sports_car/sports_car.json");
    ModelOptions options;
    options.suspension = {SuspensionModel::Simple, SuspensionModel::Simple};   // derived from the linkages
    options.tyres = {TyreFidelity::Linear, TyreFidelity::Linear};              // derived from the Magic Formula
    options.drive = DriveModel::None;
    System sys;
    Vehicle car = build_vehicle(sys, spec, options);   // car.spec: what was built
    // [end example]
    const VehicleDiagnostics full = diagnose(spec);
    CHECK_THAT(car.spec.front_axle.k_spring, WithinRel(full.corners[0].wheel_rate[1], 1e-9));
    CHECK_THAT(car.spec.total_mass(), WithinRel(1479.0, 1e-12));
    CHECK(car.powertrain == nullptr);
    CHECK(car.brakes != nullptr);
}

TEST_CASE("How-to cars: a car saved", "[howto]")
{
    const std::filesystem::path folder = std::filesystem::temp_directory_path() / "mbd_howto_cars";
    std::filesystem::create_directories(folder);
    const std::string path = (folder / "my_car.json").string();
    // [example: cars-save]
    VehicleTemplate spec = VehicleTemplate::SportsCar();   // a preset, or a car built field by field
    spec.name = "my car";
    spec.front_axle.damper_curve = Curve::table({-1.0, 0.0, 1.0}, {-2000.0, 0.0, 3000.0});
    io::save_vehicle(spec, path);
    const VehicleTemplate again = io::load_vehicle(path);   // the same car, to the last digit
    // [end example]
    CHECK(io::vehicle_to_json(again) == io::vehicle_to_json(spec));
    CHECK(again.front_axle.damper_curve.value(0.4) == spec.front_axle.damper_curve.value(0.4));
    std::filesystem::remove_all(folder);
}
