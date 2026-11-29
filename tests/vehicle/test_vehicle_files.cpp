// Task 8.2 (D76): vehicle files. The task's "done when" is that an invalid
// file, or an unknown key, gives a message naming the field; so the checks of
// it are exhaustive rather than examples: every key of a file that has every
// key is misspelt in turn, removed in turn, and given a value of another kind
// and one outside its range in turn, and each time the message must name that
// place. The other property is that a car survives its file unchanged: every
// parameter, and what is computed from it, bit for bit.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#define JSON_USE_IMPLICIT_CONVERSIONS 0
#include <nlohmann/json.hpp>

#include "mbd/forces/simple_tyres.hpp"
#include "mbd/io/table_file.hpp"
#include "mbd/io/tir_file.hpp"
#include "mbd/io/vehicle_file.hpp"
#include "mbd/kernel/simulator.hpp"
#include "mbd/vehicle/drivetrain.hpp"
#include "mbd/vehicle/mass_properties.hpp"
#include "mbd/vehicle/parameters.hpp"
#include "mbd/vehicle/vehicle.hpp"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::StartsWith;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace mbd;
using Json = nlohmann::ordered_json;
namespace fs = std::filesystem;

namespace {

fs::path tests_dir() { return fs::path(__FILE__).parent_path().parent_path(); }
fs::path example_dir() { return tests_dir() / "vehicle" / "data" / "example_car"; }

std::string file_text(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

/// The text with \n line ends, whatever the checkout made of them.
std::string unix_lines(const std::string& s)
{
    std::string out;
    for (const char c : s) {
        if (c != '\r') out += c;
    }
    return out;
}

/// MBD_SCHEMA_UPDATE=1: write the stored files again (std::getenv, which
/// MSVC deprecates).
bool update_stored()
{
#ifdef _MSC_VER
    char* value = nullptr;
    std::size_t size = 0;
    if (_dupenv_s(&value, &size, "MBD_SCHEMA_UPDATE") != 0 || value == nullptr) return false;
    const std::string v(value);
    std::free(value);
    return v == "1";
#else
    const char* value = std::getenv("MBD_SCHEMA_UPDATE");
    return value != nullptr && std::string(value) == "1";
#endif
}

std::string error_of(const std::function<void()>& f)
{
    try {
        f();
    } catch (const MbdError& e) {
        return e.what();
    }
    return "no error";
}

std::string read_error(const std::string& text, const std::string& directory = "")
{
    return error_of([&] { (void)io::vehicle_from_json(text, directory); });
}

/// A car with every value a file can hold given: both optional systems, two
/// lumped masses, every optional point, every right table, the tensors. Its
/// springs and dampers are straight and it has no aerodynamic map, so that
/// no value is replaced by a curve or the map.
VehicleTemplate everything()
{
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.chassis.lumped_masses = {{"driver", 75.0, Vec3(-1.55, 0.37, 0.45), Mat3::Identity()},
                               {"fuel", 40.0, Vec3(-2.2, 0.0, 0.35), 0.5 * Mat3::Identity()}};
    t.chassis.aero_dClA_dh = 0.5;
    t.front_axle.spring_layout = SpringLayout::Pushrod;
    for (AxleConfig* ax : {&t.front_axle, &t.rear_axle}) {
        ax->bump_travel = 0.06;
        ax->bump_stop = Curve::table({0.0, 0.01, 0.02}, {0.0, 2000.0, 8000.0});
        ax->rebound_travel = 0.07;
        ax->rebound_stop = Curve::linear(2e5);
        ax->top_mount_stiffness = 1.5e6;
        ax->k_arb = 9000.0;
        ax->arb_links.enabled = true;
        // The table's example, moved a little, so that none is left out.
        for (Vec3* p : {&ax->mcpherson.lca_pivot, &ax->five_link.inner[2], &ax->trailing_arm.pivot,
                        &ax->solid_axle.lower_axle}) {
            *p += Vec3(0.001, 0.0, 0.0);
        }
    }
    t.steering.input = SteeringInput::WheelAngle;
    t.drivetrain.layout = DriveLayout::AWD;
    t.powertrain = PowertrainParams{};
    t.powertrain->engine = EngineMap::from(t.drivetrain.engine);
    t.powertrain->engine.max_power = 2.5e5;
    t.powertrain->layout = DriveLayout::AWD;
    t.powertrain->differential = Differential::LimitedSlip;
    t.powertrain->isolator = BoucWen{3000.0, 1.0, 20.0, 5.0, 1.5};
    t.brake_system = BrakeSystemParams{};
    t.brake_system->knee_pressure = 4e6;
    t.brake_system->abs = true;
    t.setup.ride_height_front = 0.01;
    t.setup.ride_height_rear = 0.02;
    t.setup.roll = 0.001;
    t.setup.cross_weight = 0.5;
    t.setup.camber_front = t.setup.camber_rear = -0.02;
    t.setup.toe_front = t.setup.toe_rear = 0.002;
    t.setup.adjuster_front = t.setup.adjuster_rear = RideHeightAdjuster::Pushrod;
    for (const auto& [path, value] : parameter_values(t)) set_parameter(t, path, value);
    return t;
}

bool same(const ParameterValue& a, const ParameterValue& b)
{
    if (a.index() != b.index()) return false;
    if (const Real* x = std::get_if<Real>(&a)) return *x == std::get<Real>(b);
    if (const Vec3* p = std::get_if<Vec3>(&a)) return *p == std::get<Vec3>(b);
    if (const bool* f = std::get_if<bool>(&a)) return *f == std::get<bool>(b);
    return std::get<std::string>(a) == std::get<std::string>(b);
}

/// A container or a value of a JSON text, as the messages name it.
struct Place {
    std::string path;     ///< "front_axle.dwb.lca_outer", "" for the whole
    Json::json_pointer at;
};

/// Every object of j (with its place), and every key of every object.
void collect(const Json& j, const Place& here, std::vector<Place>& objects, std::vector<std::pair<Place, std::string>>& keys)
{
    if (j.is_object()) {
        objects.push_back(here);
        for (auto it = j.begin(); it != j.end(); ++it) {
            keys.emplace_back(here, it.key());
            Place next{here.path.empty() ? it.key() : here.path + "." + it.key(), here.at / it.key()};
            collect(it.value(), next, objects, keys);
        }
    } else if (j.is_array()) {
        for (std::size_t k = 0; k < j.size(); ++k) {
            collect(j[k], {here.path + "[" + std::to_string(k) + "]", here.at / k}, objects, keys);
        }
    }
}

std::string place_of(const Place& where, const std::string& key)
{
    return where.path.empty() ? key : where.path + "." + key;
}

/// The same object without `key`, and with `with` in its place (same order).
Json renamed(const Json& object, const std::string& key, const std::string& with)
{
    Json out = Json::object();
    for (auto it = object.begin(); it != object.end(); ++it) out[it.key() == key ? with : it.key()] = it.value();
    return out;
}

} // namespace

// ============================================================================
// A car survives its file
// ============================================================================

TEST_CASE("Vehicle files: a car read back is the same car, and writes the same text", "[vehicle][files]")
{
    // The presets, the car with everything, each suspension with a right
    // table, curves in place of numbers, a map, and each kind of tyre: the
    // text read back writes itself again, and every parameter that the file
    // holds is the same number, bit for bit.
    std::vector<VehicleTemplate> cars{VehicleTemplate::DefaultSedan(), VehicleTemplate::SportsCar(),
                                      VehicleTemplate::FWDHatchback(), everything()};
    for (const SuspensionType s : {SuspensionType::McPherson, SuspensionType::FiveLink, SuspensionType::TrailingArm,
                                   SuspensionType::SolidAxle}) {
        VehicleTemplate t = VehicleTemplate::SportsCar();
        t.rear_axle.suspension_type = s;
        t.rear_axle.mcpherson_right = t.rear_axle.mcpherson.mirrored();
        t.rear_axle.mcpherson_right->strut_top.x() += 0.003;
        cars.push_back(t);
    }
    {
        VehicleTemplate t = VehicleTemplate::SportsCar();
        t.front_axle.spring_curve = Curve::table({0.0, 0.1, 0.3}, {0.0, 3000.0, 12000.0});
        t.front_axle.damper_curve = Curve::table({-1.0, 0.0, 1.0}, {-1500.0, 0.0, 2600.0});
        t.rear_axle.bump_travel = 0.03;
        t.rear_axle.bump_stop = Curve::bushing({1e4, 0.005, 0.02, 2e6});
        auto map = std::make_shared<AeroMap>();
        map->nodes[0] = {0.05, 0.1, 0.2};
        map->nodes[4] = {0.0, 0.1};
        for (int k = 0; k < 6; ++k) map->values.push_back(Vec6(Vec6::LinSpaced(0.1 * k, 1.0 / 3.0 + k)));
        t.chassis.aero_map = map;
        t.chassis.aero_front_point = Vec3(0.1, 0.0, 0.1);
        t.front_axle.tyre_model = std::make_shared<BrushTyre>(BrushTyreParams{});
        t.rear_axle.tyre_model = std::make_shared<FialaTyre>(FialaTyreParams{});
        cars.push_back(t);
        LinearTyreParams lt;
        lt.friction = 1.0 / 3.0;
        t.front_axle.tyre_model = std::make_shared<LinearTyre>(lt);
        t.rear_axle.tyre_model = nullptr;
        t.rear_axle.tyre = io::read_tir((tests_dir() / "forces" / "data" / "mf52_test_tyre.tir").string()).parameters;
        t.rear_axle.tyre.side = TyreSide::Right;
        cars.push_back(t);
    }
    for (const VehicleTemplate& t : cars) {
        INFO(t.name);
        const std::string text = io::vehicle_to_json(t);
        const VehicleTemplate read = io::vehicle_from_json(text);
        CHECK(io::vehicle_to_json(read) == text);
        const Json j = Json::parse(text);
        const auto values = parameter_values(t);
        const auto after = parameter_values(read);
        REQUIRE(after.size() == values.size());
        std::size_t held = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            INFO(values[i].first);
            REQUIRE(after[i].first == values[i].first);
            std::string pointer = "/";
            for (const char c : values[i].first) pointer += c == '.' || c == '[' ? '/' : c == ']' ? '\0' : c;
            std::erase(pointer, '\0');
            if (j.contains(Json::json_pointer(pointer))) {
                ++held;
                CHECK(same(after[i].second, values[i].second));
            } else if (const Vec3* p = std::get_if<Vec3>(&values[i].second)) {
                // Left out: a table the car does not use, the example's to
                // rounding, or a point that follows from others.
                CHECK((std::get<Vec3>(after[i].second) - *p).norm() <= 1e-12);
            } else if (const Real* x = std::get_if<Real>(&values[i].second)) {
                // Left out: the box's inertia, which follows; or a number a
                // curve or the map replaces.
                const bool replaced = values[i].first.find("k_spring") != std::string::npos
                                   || values[i].first.find("c_damper") != std::string::npos
                                   || (t.chassis.aero_map && values[i].first.rfind("chassis.", 0) == 0);
                if (!replaced) CHECK(std::get<Real>(after[i].second) == *x);
            }
        }
        INFO(held << " of " << values.size() << " parameters in the file");
        CHECK(held > 60);
        CHECK(after.size() == values.size());
        for (const bool rear : {false, true}) {
            const AxleConfig &a = rear ? t.rear_axle : t.front_axle, &b = rear ? read.rear_axle : read.front_axle;
            CHECK(a.dwb_right.has_value() == b.dwb_right.has_value());
            CHECK(a.mcpherson_right.has_value() == b.mcpherson_right.has_value());
            CHECK(a.wheel_centre_right.has_value() == b.wheel_centre_right.has_value());
            CHECK(std::string(a.make_tyre()->name()) == b.make_tyre()->name());
            TyreInput in;
            in.Fz = 3500.0;
            in.kappa = 0.03;
            in.alpha = -0.05;
            in.gamma = 0.02;
            const TyreOutput x = a.make_tyre()->evaluate(in), y = b.make_tyre()->evaluate(in);
            CHECK(x.Fx == y.Fx);
            CHECK(x.Fy == y.Fy);
            CHECK(x.Mz == y.Mz);
            CHECK(a.tyre_body().side == b.tyre_body().side);
        }
    }
}

TEST_CASE("Vehicle files: every parameter reaches the file and comes back", "[vehicle][files]")
{
    // The car with everything: each parameter in turn changed to a value the
    // format may hold, written, read: it reads back exactly. A path the
    // writer or the reader forgot would read back its old value.
    const VehicleTemplate base = everything();
    const auto infos = parameters(base);
    const auto values = parameter_values(base);
    int checked = 0;
    for (std::size_t i = 0; i < infos.size(); ++i) {
        const ParameterInfo& info = infos[i];
        INFO(info.path);
        ParameterValue v = values[i].second;
        if (Real* x = std::get_if<Real>(&v)) {
            *x += (1.0 + *x) / 64.0;   // a fraction below 0.98 stays one
            if (info.path == "powertrain.isolator.gamma") *x = 6.25;   // below beta
        } else if (Vec3* p = std::get_if<Vec3>(&v)) {
            *p += Vec3(0.015625, -0.0078125, 0.00390625);
        } else if (bool* f = std::get_if<bool>(&v)) {
            *f = !*f;
        } else if (info.kind == ParameterKind::Text) {
            v = std::get<std::string>(v) + " \"x\" \xC3\xA9";   // quotes and an accent
        } else {
            // A choice: each of its names. A simple corner has no stops and a
            // trailing arm and a solid axle no steering, which the reader
            // refuses on this car (checked below).
            for (const std::string& name : info.choices) {
                if (info.path == "front_axle.suspension_type" && (name == "Simple" || name == "TrailingArm" || name == "SolidAxle")) continue;
                if (info.path == "rear_axle.suspension_type" && name == "Simple") continue;
                INFO(name);
                VehicleTemplate t = base;
                set_parameter(t, info.path, name);
                CHECK(same(get_parameter(io::vehicle_from_json(io::vehicle_to_json(t)), info.path), name));
            }
            ++checked;
            continue;
        }
        VehicleTemplate t = base;
        set_parameter(t, info.path, v);
        const VehicleTemplate read = io::vehicle_from_json(io::vehicle_to_json(t));
        CHECK(same(get_parameter(read, info.path), v));
        ++checked;
    }
    INFO(checked << " parameters");
    CHECK(checked == static_cast<int>(infos.size()));
    CHECK(checked > 330);
}

TEST_CASE("Vehicle files: a car from its file drives exactly as the original", "[vehicle][files]")
{
    // The sports car with its front springs' curve, steered and braked, from
    // 20 m/s, 0.2 s in steps of 1 ms: every coordinate and speed of the car
    // read from the file is the original's, bit for bit. That it is a drive
    // and not a car standing still: unbraked it would travel 4 m; a fifth of
    // the brakes, 1200 N m at a radius of at least 0.29 m on at least 1300 kg,
    // slows it by at most 1200 / 0.29 / 1300 = 3.2 m/s^2, 0.064 m less; the
    // engine's drag, the rolling resistance and the turn take a little more.
    // Between 3.85 and 4 m.
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.front_axle.spring_curve = Curve::table({0.0, 0.1, 0.3}, {0.0, 3000.0, 12000.0});
    std::array<VecX, 2> q, v;
    Real travelled = 0.0;
    for (std::size_t k = 0; k < 2; ++k) {
        kernel::System sys;
        const VehicleTemplate car = k == 0 ? t : io::vehicle_from_json(io::vehicle_to_json(t));
        Vehicle vh = build_vehicle(sys, car, ModelOptions::rolling_chassis());
        kernel::Simulator sim(sys);
        vh.place(sim);
        sim.v(3) = 20.0;   // the free joint's linear velocity along X
        Drivetrain drivetrain(car.drivetrain);
        drivetrain.initialize(sim, vh);
        drivetrain.brake = 0.2;
        drivetrain.connect(sim, vh);
        vh.set_steering(0.02);
        sim.initialize();
        const auto chassis = static_cast<std::size_t>(vh.chassis_body);
        const Real x0 = sim.states()[chassis].p_WB.x();
        for (int i = 0; i < 200; ++i) sim.step(1e-3);
        travelled = sim.states()[chassis].p_WB.x() - x0;
        q[k] = sim.q;
        v[k] = sim.v;
    }
    REQUIRE(q[0].size() == q[1].size());
    INFO("travelled " << travelled << " m");
    CHECK(travelled > 3.85);
    CHECK(travelled < 4.0);
    CHECK(q[0] == q[1]);
    CHECK(v[0] == v[1]);
}

// ============================================================================
// Done when: an invalid file, or an unknown key, gives a message naming it
// ============================================================================

TEST_CASE("Vehicle files: every key misspelt is refused, naming its place and the nearest key", "[vehicle][files]")
{
    // Every key of a file that has every key, with an 'x' appended: never
    // ignored. Keys of the header are the format's own message (MBD-I003,
    // MBD-I005 or the unknown key); every other is MBD-I004 at its place. In
    // an object of parameters the message also names the key meant, which
    // is at distance 1.
    const Json j = Json::parse(io::vehicle_to_json(everything()));
    std::vector<Place> objects;
    std::vector<std::pair<Place, std::string>> keys;
    collect(j, Place(), objects, keys);
    int named = 0;
    for (const auto& [where, key] : keys) {
        if (where.path.empty() && (key == "format" || key == "version")) continue;
        INFO(place_of(where, key));
        Json changed = j;
        changed[where.at] = renamed(j.at(where.at), key, key + "x");
        const std::string message = read_error(changed.dump());
        CHECK_THAT(message, StartsWith("MBD-I004: " + (where.path.empty() ? "the file" : where.path)
                                       + ": unknown key '" + key + "x'"));
        if (message.find("the nearest here is '" + key + "'") != std::string::npos) ++named;
    }
    INFO(keys.size() << " keys, the one meant named for " << named);
    CHECK(keys.size() > 400);
    // All but the two of the header and the few of curves, whose messages
    // list their five keys instead.
    CHECK(named >= static_cast<int>(keys.size()) - 2 - 40);

    // A key added where there is none like it, in every object.
    for (const Place& where : objects) {
        INFO(where.path);
        Json changed = j;
        changed[where.at]["remarks"] = "x";
        CHECK_THAT(read_error(changed.dump()), StartsWith("MBD-I004: " + (where.path.empty() ? "the file" : where.path)
                                                          + ": unknown key 'remarks'"));
    }
    CHECK(objects.size() > 40);

    // A key given twice.
    std::string text = io::vehicle_to_json(everything());
    text.insert(text.find("\"wheel_mass\""), "\"wheel_mass\": 30, ");
    CHECK_THAT(read_error(text), StartsWith("MBD-I004: the key 'wheel_mass' is given twice"));
}

TEST_CASE("Vehicle files: every value of another kind, or outside its range, is refused by name", "[vehicle][files]")
{
    const VehicleTemplate base = everything();
    const Json j = Json::parse(io::vehicle_to_json(base));
    int kinds = 0, ranges = 0;
    for (const ParameterInfo& info : parameters(base)) {
        std::string pointer = "/";
        for (const char c : info.path) pointer += c == '.' || c == '[' ? '/' : c == ']' ? '\0' : c;
        std::erase(pointer, '\0');
        const Json::json_pointer at(pointer);
        REQUIRE(j.contains(at));
        const auto with = [&](const Json& value) {
            Json changed = j;
            changed[at] = value;
            return read_error(changed.dump());
        };
        INFO(info.path);
        // Another kind: null, an object, and a text (a number for a text).
        CHECK_THAT(with(nullptr), StartsWith("MBD-I006: " + info.path + ": expected"));
        CHECK_THAT(with(Json::object()), StartsWith("MBD-I006: " + info.path + ": expected"));
        const bool word = info.kind == ParameterKind::Text || info.kind == ParameterKind::Choice;
        CHECK_THAT(with(word ? Json(1.5) : Json("1.5")), StartsWith("MBD-I006: " + info.path));
        if (info.kind == ParameterKind::Point) {
            CHECK_THAT(with({1.0, 2.0}), StartsWith("MBD-I006: " + info.path + ": expected 3 numbers"));
            CHECK_THAT(with({1.0, 2.0, "3"}), StartsWith("MBD-I006: " + info.path + "[2]: expected a number"));
        }
        ++kinds;
        // Outside its range.
        const auto refused = [&](const Json& value) {
            CHECK_THAT(with(value), StartsWith("MBD-I009: " + info.path + ": "));
            ++ranges;
        };
        if (info.kind == ParameterKind::Choice) refused("Wankel");
        if (info.range == ParameterRange::Direction) refused({0.0, 0.0, 0.0});
        if (info.range == ParameterRange::Positive || info.range == ParameterRange::PositiveFraction) refused(0.0);
        if (info.kind == ParameterKind::Number && info.range != ParameterRange::Any) refused(-0.5);
        if (info.range == ParameterRange::Fraction || info.range == ParameterRange::PositiveFraction) refused(1.5);
        if (info.may_be_infinite) refused("-inf");
    }
    INFO(kinds << " parameters, " << ranges << " values outside a range");
    CHECK(kinds > 330);
    CHECK(ranges > 150);

    // Lists of another length; a number JSON has and a double has not.
    const auto with = [&](const char* pointer, const Json& value) {
        Json changed = j;
        changed[Json::json_pointer(pointer)] = value;
        return read_error(changed.dump());
    };
    CHECK_THAT(with("/front_axle/five_link/inner", Json::array({{0, 0, 0}})),
               StartsWith("MBD-I006: front_axle.five_link.inner: expected a list of 5, found one of 1"));
    CHECK_THAT(with("/front_axle/five_link/inner", 3.0),
               StartsWith("MBD-I006: front_axle.five_link.inner: expected a list, found the number 3"));
    CHECK_THAT(with("/drivetrain/gearbox/ratios", Json::array()),
               StartsWith("MBD-I009: drivetrain.gearbox.ratios: a gearbox needs at least one ratio"));
    CHECK_THAT(with("/powertrain/gear_ratios", Json::array()),
               StartsWith("MBD-I009: powertrain.gear_ratios: a gearbox needs at least one ratio"));
    CHECK_THAT(with("/chassis/lumped_masses/1/mass", "heavy"), StartsWith("MBD-I006: chassis.lumped_masses[1].mass"));
    CHECK_THAT(read_error(R"({"format": "multibody vehicle", "version": 1, "name": 1e999})"), StartsWith("MBD-I002"));
}

TEST_CASE("Vehicle files: what a car needs and its file does not give is refused, not taken from another car",
          "[vehicle][files]")
{
    // Each key of the file that has every key, removed in turn. Either the
    // reader names it as missing, or the key is one of those that a file may
    // leave out, listed here: a feature that is off without it, a value that
    // follows from others, a table or number the car does not use, or a
    // setting of the numerics. The list is the test: a key that stops being
    // needed, so that a default of some other car would be taken without a
    // word, is found because it is not on it.
    const std::set<std::string> may_be_left_out{
        // the header, and features that are off
        "units", "chassis.lumped_masses", "chassis.lumped_masses.inertia", "chassis.lumped_masses.inertia.xx",
        "chassis.lumped_masses.inertia.yy", "chassis.lumped_masses.inertia.zz", "chassis.lumped_masses.inertia.xy",
        "chassis.lumped_masses.inertia.xz", "chassis.lumped_masses.inertia.yz", "chassis.aero_dClA_dh", "axle.k_arb",
        "axle.c_arb", "axle.carrier_mass", "axle.arb_links", "axle.arb_links.enabled", "axle.top_mount_stiffness", "axle.shims",
        "axle.shims.camber", "axle.shims.toe", "axle.shims.pushrod", "axle.shims.spring_seat", "axle.shims.side",
        "axle.shims.side.design", "axle.shims.side.setup", "axle.shims.bar", "axle.shims.bar.design",
        "axle.shims.bar.setup", "powertrain", "brake_system", "powertrain.engine.max_power",
        "powertrain.centre_viscous", "powertrain.lsd_viscous", "powertrain.lsd_preload", "powertrain.lsd_ramp",
        "powertrain.isolator", "powertrain.isolator.stiffness", "brake_system.abs", "brake_system.knee_pressure",
        // follow from others
        "chassis.half_extents", "chassis.inertia", "chassis.inertia.xy", "chassis.inertia.xz", "chassis.inertia.yz",
        "chassis.aero_cop", "chassis.aero_reference_point", "chassis.aero_front_point", "chassis.aero_rear_point",
        "axle.wheel_centre_right", "axle.upper_arm_mass", "axle.dwb_right", "axle.mcpherson_right", "axle.five_link_right",
        "axle.trailing_arm_right", "steering.rack_centre",
        // not used by this car (double wishbones, a pushrod in front and a coil-over behind; powertrain and
        // brakes in place of the drivetrain; a converter, not a clutch)
        "axle.spring_rest_length", "axle.spring_layout", "axle.mcpherson", "axle.five_link", "axle.trailing_arm",
        "axle.solid_axle", "axle.axle_mass", "rear_axle.rocker_mass", "front_axle.dwb.spring_chassis",
        "front_axle.dwb.spring_arm", "rear_axle.dwb.pushrod_arm", "rear_axle.dwb.rocker_pivot",
        "rear_axle.dwb.rocker_axis", "rear_axle.dwb.rocker_pushrod", "rear_axle.dwb.rocker_spring",
        "rear_axle.dwb.pushrod_spring_chassis", "drivetrain", "powertrain.clutch_capacity",
        "powertrain.clutch_slip_speed",
        // the numerics
        "brake_system.lock_time"};
    const auto general = [](std::string path) {
        // Lists by their name, both axles as one, both sides of a shim as one.
        std::string out;
        bool in = false;
        for (const char c : path) {
            if (c == '[') in = true;
            if (!in) out += c;
            if (c == ']') in = false;
        }
        for (const char* side : {".left", ".right"}) {
            for (const char* stack : {".shims.camber", ".shims.toe", ".shims.pushrod", ".shims.spring_seat"}) {
                const std::size_t at = out.find(std::string(stack) + side);
                if (at != std::string::npos) out.replace(at, std::string(stack).size() + std::string(side).size(), ".shims.side");
            }
        }
        return out;
    };
    const auto allowed = [&](const std::string& path) {
        const std::string g = general(path);
        if (may_be_left_out.count(g) != 0) return true;
        std::string any = g;
        for (const char* axle : {"front_axle", "rear_axle"}) {
            if (any.rfind(axle, 0) == 0) any.replace(0, std::string(axle).size(), "axle");
        }
        // A point of a right table, or of a table this car does not use, and
        // whatever is in the drivetrain (not used by this car).
        for (const char* table : {"dwb_right.", "mcpherson_right.", "five_link_right.", "trailing_arm_right.",
                                  "mcpherson.", "five_link.", "trailing_arm.", "solid_axle."}) {
            if (any.rfind(std::string("axle.") + table, 0) == 0) return true;
        }
        if (any.rfind("drivetrain.", 0) == 0) return true;
        // Targets: each is sought only if given.
        if (any == "setup" || any.rfind("setup.", 0) == 0) return true;
        return may_be_left_out.count(any) != 0;
    };

    const Json j = Json::parse(io::vehicle_to_json(everything()));
    std::vector<Place> objects;
    std::vector<std::pair<Place, std::string>> keys;
    collect(j, Place(), objects, keys);
    int needed = 0, optional = 0;
    std::set<std::string> seen;
    for (const auto& [where, key] : keys) {
        const std::string path = place_of(where, key);
        // A tyre's coefficients have the .tir files' defaults, a curve's and a
        // shape's numbers their own; checked below.
        if (where.path.find("tyre") != std::string::npos || where.path.find("_stop") != std::string::npos
            || where.path.find("full_load") != std::string::npos || where.path.find("engine.drag") != std::string::npos) {
            continue;
        }
        INFO(path);
        Json changed = j;
        changed[where.at].erase(key);
        const std::string message = read_error(changed.dump());
        if (path == "format" || path == "version") {
            CHECK_THAT(message, StartsWith("MBD-I003"));
            continue;
        }
        if (message == "no error") {
            CHECK(allowed(path));
            ++optional;
            continue;
        }
        ++needed;
        const std::string place = where.path.empty() ? "the file" : where.path;
        if (path == "front_axle.bump_travel" || path == "front_axle.rebound_travel" || path == "rear_axle.bump_travel"
            || path == "rear_axle.rebound_travel") {
            // Its stop is left without an effect, which is what is said.
            CHECK_THAT(message, StartsWith("MBD-I010: " + where.path + ".") && ContainsSubstring("'" + key + "'"));
        } else {
            CHECK_THAT(message, StartsWith("MBD-I005: " + place + ": the key '" + key + "' is missing"));
        }
    }
    INFO(needed << " keys needed, " << optional << " that may be left out");
    CHECK(needed > 120);
    CHECK(optional > 200);

    // On a car that uses the parts that this one does not, they are needed.
    const auto without = [](VehicleTemplate t, const char* object, const char* key) {
        Json f = Json::parse(io::vehicle_to_json(t));
        f[Json::json_pointer(object)].erase(key);
        return read_error(f.dump());
    };
    VehicleTemplate t = VehicleTemplate::SportsCar();
    CHECK_THAT(without(t, "/front_axle/dwb", "spring_arm"),
               StartsWith("MBD-I005: front_axle.dwb: the key 'spring_arm' is missing"));
    CHECK_THAT(without(t, "/front_axle", "dwb"), StartsWith("MBD-I005: front_axle: the key 'dwb' is missing"));
    CHECK_THAT(without(t, "", "drivetrain"), StartsWith("MBD-I005: the file: the key 'drivetrain' is missing"));
    CHECK_THAT(without(t, "", "rear_axle"), StartsWith("MBD-I005: the file: the key 'rear_axle' is missing"));
    CHECK_THAT(without(t, "/front_axle", "k_spring"),
               StartsWith("MBD-I005: front_axle: the key 'k_spring' is missing (or 'spring_curve' in its place)"));
    CHECK_THAT(without(t, "/chassis", "CdA"),
               StartsWith("MBD-I005: chassis: the key 'CdA' is missing (or 'aero_map' in its place)"));
    t.rear_axle.suspension_type = SuspensionType::SolidAxle;
    CHECK_THAT(without(t, "/rear_axle", "axle_mass"), StartsWith("MBD-I005: rear_axle: the key 'axle_mass' is missing"));
    t.rear_axle.suspension_type = SuspensionType::McPherson;
    CHECK_THAT(without(t, "/rear_axle/mcpherson", "strut_top"), StartsWith("MBD-I005: rear_axle.mcpherson: the key 'strut_top'"));
    t = VehicleTemplate::DefaultSedan();
    CHECK_THAT(without(t, "/rear_axle", "spring_rest_length"), StartsWith("MBD-I005: rear_axle: the key 'spring_rest_length'"));
    t.powertrain = PowertrainParams{};
    t.powertrain->engine = EngineMap::from(t.drivetrain.engine);
    t.powertrain->coupling = Coupling::Clutch;
    CHECK_THAT(without(t, "/powertrain", "clutch_capacity"), StartsWith("MBD-I005: powertrain: the key 'clutch_capacity'"));
    CHECK_THAT(without(t, "/powertrain/engine", "drag"), StartsWith("MBD-I005: powertrain.engine: the key 'drag'"));
    CHECK_THAT(without(t, "/front_axle/tyre", "FNOMIN"), StartsWith("MBD-I005: front_axle.tyre: the key 'FNOMIN'"));
    CHECK_THAT(without(t, "/front_axle/tyre", "type"), StartsWith("MBD-I005: front_axle.tyre: the key 'type'"));
    t.front_axle.tyre_model = std::make_shared<BrushTyre>(BrushTyreParams{});
    for (const char* key : {"free_radius", "friction", "carcass_stiffness_y", "half_contact_length"}) {
        CHECK_THAT(without(t, "/front_axle/tyre", key),
                   StartsWith("MBD-I005: front_axle.tyre: the key '" + std::string(key) + "' is missing"));
    }
}

TEST_CASE("Vehicle files: values that do not fit together are refused by name", "[vehicle][files]")
{
    const Json all = Json::parse(io::vehicle_to_json(everything()));
    const Json car = Json::parse(io::vehicle_to_json(VehicleTemplate::SportsCar()));
    const Json sedan = Json::parse(io::vehicle_to_json(VehicleTemplate::DefaultSedan()));
    const auto with = [](const Json& base, const char* pointer, const Json& value) {
        Json changed = base;
        changed[Json::json_pointer(pointer)] = value;
        return read_error(changed.dump());
    };
    // Sides and ends of the car (Y left, X forward).
    CHECK_THAT(with(car, "/front_axle/wheel_centre", {0, -0.8, 0.3}), StartsWith("MBD-I009: front_axle.wheel_centre: the left"));
    CHECK_THAT(with(car, "/front_axle/wheel_centre_right", {0, 0.8, 0.3}),
               StartsWith("MBD-I009: front_axle.wheel_centre_right: the right"));
    CHECK_THAT(with(car, "/rear_axle/wheel_centre", {2.7, 0.8, 0.3}), StartsWith("MBD-I009: rear_axle.wheel_centre: the rear"));
    // Two values of which one would have no effect.
    const Json curve{{"x", {0.0, 0.1}}, {"y", {0.0, 4000.0}}};
    CHECK_THAT(with(car, "/front_axle/spring_curve", curve), StartsWith("MBD-I010: front_axle.k_spring: has no effect beside 'spring_curve'"));
    CHECK_THAT(with(car, "/front_axle/damper_curve", curve), StartsWith("MBD-I010: front_axle.c_damper: has no effect beside 'damper_curve'"));
    CHECK_THAT(with(car, "/chassis/aero_map", {{"coefficients", {{-0.7, 0, 0, 0, 0, 0}}}}),
               StartsWith("MBD-I010: chassis.CdA: has no effect beside 'aero_map'"));
    CHECK_THAT(with(car, "/front_axle/bump_stop", curve), StartsWith("MBD-I010: front_axle.bump_stop: has no effect without 'bump_travel'"));
    CHECK_THAT(with(sedan, "/rear_axle/top_mount_stiffness", 1e6), StartsWith("MBD-I010: rear_axle.top_mount_stiffness: has no effect on a simple corner"));
    {
        Json j = sedan;
        j["front_axle"].erase("c_damper");
        j["front_axle"]["damper_curve"] = curve;
        CHECK_THAT(read_error(j.dump()), StartsWith("MBD-I010: front_axle.damper_curve: has no effect on a simple corner"));
    }
    // A zero curve is none; a curve that must rise and does not.
    CHECK_THAT(with(car, "/front_axle/spring_curve", Json::object()), StartsWith("MBD-I009: front_axle.spring_curve: the curve is zero"));
    {
        Json j = car;
        j["front_axle"].erase("k_spring");
        j["front_axle"]["spring_curve"] = {{"x", {0.0, 0.1, 0.2}}, {"y", {0.0, 4000.0, 3000.0}}};
        CHECK_THAT(read_error(j.dump()), StartsWith("MBD-I009: front_axle.spring_curve: the force must rise"));
        j["front_axle"]["spring_curve"] = {{"x", {0.0, 0.1, 0.1}}, {"y", {0.0, 4000.0, 5000.0}}};
        CHECK_THAT(read_error(j.dump()), ContainsSubstring("(at front_axle.spring_curve in the file)"));
    }
    // Steering, an engine's and a gearbox's speeds, the brakes' slips.
    CHECK_THAT(with(all, "/front_axle/suspension_type", "TrailingArm"), StartsWith("MBD-I009: front_axle.is_steered"));
    CHECK_THAT(with(all, "/steering/column_axis", {0, 1, 0}), StartsWith("MBD-I009: steering.column_axis"));
    CHECK_THAT(with(car, "/drivetrain/engine/idle_rpm", 5000), StartsWith("MBD-I009: drivetrain.engine.peak_torque_rpm"));
    CHECK_THAT(with(car, "/drivetrain/engine/redline_rpm", 4000), StartsWith("MBD-I009: drivetrain.engine.redline_rpm"));
    CHECK_THAT(with(car, "/drivetrain/gearbox/shift_down_rpm", 6600), StartsWith("MBD-I009: drivetrain.gearbox.shift_down_rpm"));
    CHECK_THAT(with(all, "/powertrain/shift_down_speed", 700), StartsWith("MBD-I009: powertrain.shift_down_speed"));
    CHECK_THAT(with(all, "/powertrain/engine/idle_speed", 800), StartsWith("MBD-I009: powertrain.engine.redline_speed"));
    CHECK_THAT(with(all, "/powertrain/converter_stall_ratio", 0.9), StartsWith("MBD-I009: powertrain.converter_stall_ratio"));
    CHECK_THAT(with(all, "/powertrain/converter_coupling_point", 1.0), StartsWith("MBD-I009: powertrain.converter_coupling_point"));
    CHECK_THAT(with(all, "/powertrain/isolator/gamma", 30), StartsWith("MBD-I009: powertrain.isolator.beta"));
    CHECK_THAT(with(all, "/powertrain/isolator/n", 0.5), StartsWith("MBD-I009: powertrain.isolator.n"));
    CHECK_THAT(with(all, "/brake_system/abs_apply_slip", 0.2), StartsWith("MBD-I009: brake_system.abs_apply_slip"));
    // A tensor no body has: the model's own check, with the place.
    CHECK_THAT(with(all, "/chassis/inertia/xx", -5), StartsWith("MBD-V008") && ContainsSubstring("(at chassis in the file)"));
    // Tyres.
    CHECK_THAT(with(car, "/front_axle/tyre/type", "rubber"), StartsWith("MBD-I007: front_axle.tyre.type: unknown tyre type 'rubber'"));
    CHECK_THAT(with(car, "/front_axle/tyre/FITTYP", 60), StartsWith("MBD-I009: front_axle.tyre.FITTYP"));
    CHECK_THAT(with(car, "/front_axle/tyre/TYRESIDE", "Left"), StartsWith("MBD-I009: front_axle.tyre.TYRESIDE"));
    CHECK_THAT(with(car, "/front_axle/tyre/PKY1", "x"), StartsWith("MBD-I006: front_axle.tyre.PKY1: expected a number"));
    CHECK_THAT(with(car, "/front_axle/tyre/FNOMIN", -1), StartsWith("MBD-F053") && ContainsSubstring("(at front_axle.tyre in the file)"));
    CHECK_THAT(with(car, "/front_axle/tyre/VERTICAL_STIFFNESS", 0), StartsWith("MBD-I009: front_axle.tyre: "));
    CHECK_THAT(with(car, "/front_axle/tyre", 3), StartsWith("MBD-I006: front_axle.tyre: expected an object"));
    // The map.
    Json j = car;
    for (const char* key : {"CdA", "ClA", "aero_h_ref", "aero_dClA_dh"}) j["chassis"].erase(key);
    const Json row{-0.7, 0, -1, 0, 0, 0};
    CHECK(with(j, "/chassis/aero_map", {{"yaw", {0, 1}}, {"coefficients", Json::array({row, row})}}) == "no error");
    CHECK_THAT(with(j, "/chassis/aero_map", {{"yaw", {0, 1}}, {"coefficients", Json::array({row})}}),
               StartsWith("MBD-I009: chassis.aero_map.coefficients: expected 2 rows"));
    CHECK_THAT(with(j, "/chassis/aero_map", {{"yaw", {1, 0}}, {"coefficients", Json::array({row, row})}}),
               StartsWith("MBD-I009: chassis.aero_map.yaw"));
    CHECK_THAT(with(j, "/chassis/aero_map", {{"coefficients", Json::array({Json::array({1, 2})})}}),
               StartsWith("MBD-I006: chassis.aero_map.coefficients[0]: expected 6 numbers"));
    CHECK_THAT(with(j, "/chassis/aero_map", Json::object()), StartsWith("MBD-I005: chassis.aero_map: the key 'coefficients'"));
    // The header, and text that is not JSON.
    CHECK_THAT(with(car, "/format", "multibody model"), StartsWith("MBD-I003: the file: not a vehicle file"));
    CHECK_THAT(with(car, "/version", 2), StartsWith("MBD-I003: version: this program reads version 1; the file has the number 2"));
    CHECK_THAT(with(car, "/units", "mm"), StartsWith("MBD-I003: units"));
    CHECK_THAT(read_error("[]"), StartsWith("MBD-I003"));
    CHECK_THAT(read_error("{\"format\": "), StartsWith("MBD-I002"));
    CHECK_THAT(error_of([] { (void)io::load_vehicle("no_such_dir/car.json"); }), StartsWith("MBD-I001: cannot read the vehicle file"));
}

TEST_CASE("Vehicle files: what a file cannot hold is refused when writing", "[vehicle][files]")
{
    struct Slick final : TyreModel {
        const char* name() const override { return "slick"; }
        TyreOutput evaluate(const TyreInput&) const override { return {}; }
        TyreBody body() const override { return {0.3, 2e5, 50.0, 4000.0, 1.0, TyreSide::Left}; }
    };
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.rear_axle.tyre_model = std::make_shared<Slick>();
    CHECK_THAT(error_of([&] { (void)io::vehicle_to_json(t); }),
               StartsWith("MBD-I008: rear_axle.tyre: a tyre of the kind 'slick' cannot be written"));
    t = VehicleTemplate::SportsCar();
    t.front_axle.wheel_mass = std::numeric_limits<Real>::quiet_NaN();
    CHECK_THAT(error_of([&] { (void)io::vehicle_to_json(t); }), StartsWith("MBD-I008: front_axle.wheel_mass"));
    t.front_axle.wheel_mass = -3.0;
    CHECK_THAT(error_of([&] { (void)io::vehicle_to_json(t); }),
               StartsWith("MBD-I008: front_axle.wheel_mass: a value out of its range (must be positive; it is -3)"));
    t = VehicleTemplate::SportsCar();
    t.name = "\xFF";
    CHECK_THAT(error_of([&] { (void)io::vehicle_to_json(t); }), StartsWith("MBD-I008"));
    CHECK_THAT(error_of([&] { io::save_vehicle(VehicleTemplate::SportsCar(), "no_such_dir/car.json"); }),
               StartsWith("MBD-I001: cannot write the vehicle file"));
}

// ============================================================================
// Curve files, maps, tyres
// ============================================================================

TEST_CASE("Vehicle files: a car with its curves, map and tyres in files of their own", "[vehicle][files]")
{
    // tests/vehicle/data/example_car, written by hand. The values expected
    // are the files', converted by hand: 100 mm/s is 0.1 m/s, 3 kN 3000 N,
    // 4500 rpm 150 pi rad/s, 10 deg pi / 18 rad.
    const VehicleTemplate t = io::load_vehicle((example_dir() / "car.json").string());
    CHECK(t.name == "example car");
    CHECK(t.front_axle.damper_curve.table_x() == std::vector<Real>{-1.0, -0.3, -0.1, 0.0, 0.1, 0.3, 1.0});
    CHECK(t.front_axle.damper_curve.value(0.1) == 500.0);
    CHECK(t.front_axle.damper_curve.value(-0.3) == -800.0);
    CHECK(t.front_axle.spring_curve.table_x() == std::vector<Real>{0.0, 0.1, 0.2, 0.3});
    CHECK(t.front_axle.spring_curve.table_y() == std::vector<Real>{0.0, 3000.0, 7000.0, 13000.0});
    CHECK(t.front_axle.bump_stop.value(0.02) == 8000.0);
    REQUIRE(t.powertrain);
    CHECK_THAT(t.powertrain->engine.full_load.value(150.0 * pi), WithinRel(400.0, 1e-14));
    CHECK_THAT(t.powertrain->engine.drag.value(100.0 * pi), WithinRel(-30.0, 1e-14));
    CHECK(t.powertrain->gear_ratios.size() == 6);
    REQUIRE(t.brake_system);
    CHECK(t.brake_system->front_gain == 1.9e-4);
    CHECK(std::isinf(t.brake_system->knee_pressure));   // left out: no valve
    REQUIRE(t.chassis.aero_map);
    const AeroMap& m = *t.chassis.aero_map;
    CHECK(m.nodes[0] == std::vector<Real>{0.08, 0.12});
    REQUIRE(m.nodes[4].size() == 2);
    CHECK_THAT(m.nodes[4][1], WithinRel(pi / 18.0, 1e-15));
    CHECK(m.nodes[1] == std::vector<Real>{0.0});
    // Each corner of the grid is its row's, and the middle the four rows'
    // mean: A_x (-0.80 - 0.75 - 0.85 - 0.70) / 4 = -0.775, A_z (-1.10 - 1.60
    // - 1.40 - 1.20) / 4 = -1.325, B_z (0.15 + 0 + 0.18 + 0) / 4 = 0.0825.
    CHECK(m.at({0.08, 0.0, 0.0, 0.0, 0.0})(2) == -1.60);
    CHECK_THAT(m.at({0.12, 0.0, 0.0, 0.0, pi / 18.0})(1), WithinRel(-0.30, 1e-14));
    const Vec6 mid = m.at({0.10, 0.0, 0.0, 0.0, pi / 36.0});
    CHECK_THAT(mid(0), WithinRel(-0.775, 1e-13));
    CHECK_THAT(mid(2), WithinRel(-1.325, 1e-13));
    CHECK_THAT(mid(5), WithinRel(0.0825, 1e-13));
    // The tyre: the file's, every other coefficient at its default.
    CHECK(t.front_axle.tyre.UNLOADED_RADIUS == 0.32);
    CHECK(t.front_axle.tyre.PKY1 == -20.0);
    CHECK(t.front_axle.tyre.PEY1 == 0.0);
    CHECK(t.front_axle.tyre.version == MagicFormulaVersion::MF61);
    CHECK(t.front_axle.tyre_model == nullptr);

    // Saved, it is complete in itself: the same car without the files.
    const std::string text = io::vehicle_to_json(t);
    const VehicleTemplate alone = io::vehicle_from_json(text, "nowhere");
    CHECK(io::vehicle_to_json(alone) == text);
    CHECK(alone.front_axle.damper_curve.value(0.23) == t.front_axle.damper_curve.value(0.23));
    CHECK(alone.chassis.aero_map->at({0.09, 0.0, 0.0, 0.0, 0.1}) == m.at({0.09, 0.0, 0.0, 0.0, 0.1}));

    // It builds. Its mass, by hand: the chassis 1250 and the driver 75; the
    // front axle's 2 (34 + 2 * 4 + 12) = 108 and its rack 2.5; the rear's 2 (34
    // + 9 + 12) = 110: 1545.5 kg.
    kernel::System sys;
    const Vehicle vh = build_vehicle(sys, t, ModelOptions::rolling_chassis());
    kernel::Simulator sim(sys);
    vh.place(sim);
    sim.initialize();
    const MassReport r = mass_report(sim, vh);
    CHECK_THAT(r.total_mass, WithinRel(1545.5, 1e-12));
    CHECK_THAT(t.total_mass(), WithinRel(1545.5, 1e-12));
}

TEST_CASE("Vehicle files: a spring's curve carries the design force at the design length", "[vehicle][files]")
{
    // The builder's free length is the one at which the curve gives the
    // design force at the design length. Check it on a curve with a closed
    // form: the line f(x) = 35000 x as a table is the straight spring, so the
    // car is the one with k_spring = 35000, with the same free length; and a
    // stiffening table (slopes 30, 40, 60 kN/m) gives at the design length
    // the same force, at the compression where the table has it.
    VehicleTemplate t = VehicleTemplate::SportsCar();
    const auto front = [](const VehicleTemplate& car) {
        kernel::System sys;
        const Vehicle vh = build_vehicle(sys, car, ModelOptions::rolling_chassis());
        const VehicleCorner& c = vh.corners[0];
        return std::array<Real, 4>{c.design_spring_force, c.design_spring_length, c.spring->params().free_length,
                                   c.spring->law(c.design_spring_length, 0.0).force};
    };
    const std::array<Real, 4> line = front(t);
    t.front_axle.spring_curve = Curve::table({0.0, 0.2, 0.4}, {0.0, 7000.0, 14000.0});
    const std::array<Real, 4> table = front(t);
    CHECK(table[0] == line[0]);   // the design force is the car's weight's, not the spring's
    CHECK(table[1] == line[1]);
    CHECK_THAT(table[2], WithinRel(line[2], 1e-13));
    const Curve stiffening = Curve::table({0.0, 0.1, 0.2, 0.3}, {0.0, 3000.0, 7000.0, 13000.0});
    t.front_axle.spring_curve = stiffening;
    const std::array<Real, 4> curved = front(t);
    CHECK_THAT(curved[3], WithinRel(line[0], 1e-12));
    CHECK_THAT(stiffening.value(curved[2] - curved[1]), WithinRel(line[0], 1e-12));
    CHECK(std::abs(curved[2] - line[2]) > 1e-3);   // another free length

    // Refused where it cannot be: a curve that does not rise, and a simple
    // corner, which has no place for it.
    t.front_axle.spring_curve = Curve::table({0.0, 0.1, 0.2}, {0.0, 3000.0, 2000.0});
    CHECK_THAT(error_of([&] { (void)front(t); }), StartsWith("MBD-V004"));
    VehicleTemplate sedan = VehicleTemplate::DefaultSedan();
    sedan.rear_axle.damper_curve = Curve::linear(100.0);
    kernel::System sys;
    CHECK_THAT(error_of([&] { (void)build_vehicle(sys, sedan, ModelOptions::rolling_chassis()); }), StartsWith("MBD-V011"));
}

TEST_CASE("Vehicle files: an error in a file that the car names gives that file, the line, and the field",
          "[vehicle][files]")
{
    const std::string car = file_text(example_dir() / "car.json");
    const std::string directory = example_dir().string();
    REQUIRE(read_error(car, directory) == "no error");
    const auto with = [&](const std::string& from, const std::string& to) {
        std::string text = car;
        const std::size_t at = text.find(from);
        REQUIRE(at != std::string::npos);
        return read_error(text.replace(at, from.size(), to), directory);
    };
    CHECK_THAT(with("front_damper.csv", "no_such.csv"),
               StartsWith("MBD-I030: cannot read the file no_such.csv") && ContainsSubstring("(at front_axle.damper_curve.file in the file)"));
    // A file of another quantity: its columns are not the damper's.
    CHECK_THAT(with("front_damper.csv", "front_spring.csv"),
               StartsWith("MBD-I032: front_spring.csv, line 3: unknown column 'compression'; the columns here are "
                          "extension_rate [m/s], force [N]")
                   && ContainsSubstring("(at front_axle.damper_curve in the file)"));
    CHECK_THAT(with("\"aero_map\": {\"file\": \"aero.csv\"}", "\"aero_map\": {\"file\": \"engine.csv\"}"),
               StartsWith("MBD-I032: engine.csv, line 2") && ContainsSubstring("(at chassis.aero_map in the file)"));
    CHECK_THAT(with("{\"file\": \"tyre.tir\"}", "{\"file\": \"aero.csv\"}"),
               ContainsSubstring("aero.csv") && ContainsSubstring("(at front_axle.tyre in the file)"));
    CHECK_THAT(with("{\"file\": \"tyre.tir\"}", "{\"file\": \"tyre.tir\", \"LMUY\": 0.9}"),
               StartsWith("MBD-I004: front_axle.tyre: unknown key 'LMUY'"));
    CHECK_THAT(with("{\"file\": \"tyre.tir\"}", "{\"file\": 3}"), StartsWith("MBD-I006: front_axle.tyre.file"));
    CHECK_THAT(with("{\"file\": \"front_spring.csv\"}", "{\"file\": \"front_spring.csv\", \"slope\": 1}"),
               StartsWith("MBD-I004: front_axle.spring_curve: unknown key 'slope'"));
    // From a file, the message ends with the vehicle file's name.
    const fs::path bad = fs::temp_directory_path() / "mbd_test_bad_car.json";
    {
        std::ofstream out(bad, std::ios::binary);
        std::string text = car;
        out << text.replace(text.find("\"wheel_mass\""), 12, "\"wheel_mas\"");
    }
    CHECK_THAT(error_of([&] { (void)io::load_vehicle(bad.string()); }),
               StartsWith("MBD-I004: front_axle: unknown key 'wheel_mas'; the nearest here is 'wheel_mass'")
                   && ContainsSubstring("mbd_test_bad_car.json"));
    fs::remove(bad);
}

TEST_CASE("Vehicle files: a .tir file's key that no Magic Formula has is refused", "[vehicle][files]")
{
    // read_tir lists the keys it does not use (D63); a vehicle file refuses
    // one that no .tir file has, a misspelling whose coefficient would stay
    // at its default. The keys of MF-Swift, the fitted ranges and the header
    // are accepted.
    const fs::path dir = fs::temp_directory_path() / "mbd_test_tir";
    fs::create_directories(dir);
    const std::string tir = file_text(example_dir() / "tyre.tir");
    const std::string car = [] {
        Json j = Json::parse(io::vehicle_to_json(VehicleTemplate::SportsCar()));
        j["front_axle"]["tyre"] = {{"file", "t.tir"}};
        return j.dump();
    }();
    const auto with = [&](const std::string& from, const std::string& to) {
        std::string text = tir;
        const std::size_t at = text.find(from);
        REQUIRE(at != std::string::npos);
        std::ofstream(dir / "t.tir", std::ios::binary) << text.replace(at, from.size(), to);
        return read_error(car, dir.string());
    };
    CHECK(with("PKY1 ", "PKY1 ") == "no error");
    CHECK(with("[ALIGNING_COEFFICIENTS]", "[VERTICAL]\nBOTTOM_STIFF = 2e6\n[CONTACT_PATCH]\nQ_RA1 = 0.5\n"
                                          "[SLIP_ANGLE_RANGE]\nALPMAX = 1.5\n[TURNSLIP_COEFFICIENTS]\nPDXP1 = 0.4\n"
                                          "[ALIGNING_COEFFICIENTS]") == "no error");
    CHECK_THAT(with("PKY1 ", "PYK1 "),
               StartsWith("MBD-I011: t.tir: LATERAL_COEFFICIENTS.PYK1: not a key of a Magic Formula tyre; the nearest is '")
                   && ContainsSubstring("(at front_axle.tyre in the file)"));
    CHECK_THAT(with("LATERAL_STIFFNESS", "LATERAL_STIFNESS"), ContainsSubstring("the nearest is 'LATERAL_STIFFNESS'"));
    CHECK_THAT(with("PKY1                     = -20", "PKY1 = minus"), StartsWith("MBD-I024: t.tir, line"));
    fs::remove_all(dir);
}

TEST_CASE("Table files: units are converted, every fault names its line", "[vehicle][files]")
{
    const std::vector<io::TableColumn> columns{{"speed", "rad/s"}, {"torque", "N m"}, {"drag", "N m", false}};
    const std::string head = "# multibody table, version 1\n";
    // A semicolon or a tab separates where the headings have one; blank
    // lines, comments, Excel's mark and Windows' line ends are nothing.
    // 60 rpm is 2 pi rad/s.
    const io::Table t = io::parse_table("\xEF\xBB\xBF" + head + "\r\n# test bench 3\r\ntorque [kN m];speed [rpm]\r\n0.25; 60\r\n\r\n-1e-1;120\r\n",
                                        columns);
    REQUIRE(t.names == std::vector<std::string>{"torque", "speed"});
    CHECK(t["torque"] == std::vector<Real>{250.0, -100.0});
    CHECK_THAT(t["speed"][0], WithinRel(2.0 * pi, 1e-15));
    CHECK(t.lines == std::vector<int>{5, 7});
    CHECK_FALSE(t.has("drag"));
    CHECK(io::parse_table(head + "speed [rad/s]\ttorque [Nm]\n1\t2\n", columns)["torque"][0] == 2.0);
    // Decimal millimetres are the nearest double to the same number of
    // metres: 12.3 mm is 0.0123 m exactly as a program writes it.
    CHECK(io::parse_table(head + "x [mm]\n12.3\n", {{"x", "m"}})["x"][0] == 0.0123);
    CHECK(io::parse_table(head + "x [cm]\n250\n", {{"x", "m"}})["x"][0] == 2.5);

    const auto fault = [&](const std::string& text) {
        return error_of([&] { (void)io::parse_table(text, columns, "e.csv"); });
    };
    const std::string headings = "speed [rad/s], torque [N m]\n";
    CHECK_THAT(fault(headings + "1, 2\n"), StartsWith("MBD-I031: e.csv, line 1: not a table this program reads"));
    CHECK_THAT(fault("# multibody table, version 2\n" + headings), StartsWith("MBD-I031: e.csv, line 1"));
    CHECK_THAT(fault(""), StartsWith("MBD-I031: e.csv: the file is empty"));
    CHECK_THAT(fault(head), StartsWith("MBD-I032: e.csv: the line of column headings is missing"));
    CHECK_THAT(fault(head + "speed, torque\n"), StartsWith("MBD-I032: e.csv, line 2: the heading 'speed' must be"));
    CHECK_THAT(fault(head + "speed [rad/s], torqe [N m]\n"), StartsWith("MBD-I032: e.csv, line 2: unknown column 'torqe'"));
    CHECK_THAT(fault(head + "speed [rad/s], speed [rpm]\n"), StartsWith("MBD-I032: e.csv, line 2: the column 'speed' is given twice"));
    CHECK_THAT(fault(head + "speed [mph], torque [N m]\n"),
               StartsWith("MBD-I032: e.csv, line 2: the column 'speed' is in 'mph'; its units here are rad/s, rpm"));
    CHECK_THAT(fault(head + "speed [rpm]\n"), StartsWith("MBD-I032: e.csv, line 2: the column 'torque [N m]' is missing"));
    CHECK_THAT(fault(head + headings), StartsWith("MBD-I033: e.csv: the table has no rows"));
    CHECK_THAT(fault(head + headings + "1, 2\n3\n"), StartsWith("MBD-I033: e.csv, line 4: 1 values for 2 columns"));
    CHECK_THAT(fault(head + headings + "1, 2, 5\n"), ContainsSubstring("decimals are written with a point"));
    CHECK_THAT(fault(head + headings + "1, 2x\n"), StartsWith("MBD-I033: e.csv, line 3: torque: '2x' is not a number"));
    CHECK_THAT(fault(head + headings + "1,\n"), StartsWith("MBD-I033: e.csv, line 3: torque: '' is not a number"));
    CHECK_THAT(fault(head + headings + "1, inf\n"), StartsWith("MBD-I033: e.csv, line 3: torque: 'inf'"));
    CHECK_THAT(fault(head + "speed [rpm]; torque [N m]\n1; 2,5\n"), StartsWith("MBD-I033: e.csv, line 3: torque: '2,5'"));

    // A map whose rows are not a grid.
    const std::string h = head + "front_height [mm], yaw [deg], A_x [m^2], A_y [m^2], A_z [m^2], B_x [m^3], B_y [m^3], B_z [m^3]\n";
    const auto map_fault = [&](const std::string& rows) {
        return error_of([&] { (void)io::parse_aero_map(h + rows, "a.csv"); });
    };
    CHECK(map_fault("50, 0, -1, 0, 0, 0, 0, 0\n80, 0, -1, 0, 0, 0, 0, 0\n") == "no error");
    CHECK_THAT(map_fault("50, 0, -1, 0, 0, 0, 0, 0\n80, 0, -1, 0, 0, 0, 0, 0\n50, 0, -2, 0, 0, 0, 0, 0\n"),
               StartsWith("MBD-I034: a.csv, line 5: the point (front_height 0.05, yaw 0) is given before, on line 3"));
    CHECK_THAT(map_fault("50, 0, -1, 0, 0, 0, 0, 0\n80, 0, -1, 0, 0, 0, 0, 0\n50, 10, -2, 0, 0, 0, 0, 0\n"),
               StartsWith("MBD-I034: a.csv: the rows must give every combination of the variables' values (4 points); 1 "
                          "are missing, the first (front_height 0.08, yaw 0.1745"));
    CHECK_THAT(error_of([] { (void)io::read_aero_map("no_such.csv"); }), StartsWith("MBD-I030: cannot read the file no_such.csv"));
    CHECK_THAT(error_of([&] { (void)io::read_table("no_such.csv", columns); }), StartsWith("MBD-I030"));
}

// ============================================================================
// Parameter sets; the schema
// ============================================================================

TEST_CASE("Vehicle files: parameter sets as files", "[vehicle][files]")
{
    const ParameterSet wet{"wet", {{"front_axle.k_spring", 32000.0 / 3.0},
                                   {"front_axle.dwb.uca_outer", Vec3(0.0, 0.68, 0.41)},
                                   {"rear_axle.arb_links.enabled", true},
                                   {"drivetrain.layout", std::string("AWD")},
                                   {"front_axle.bump_travel", std::numeric_limits<Real>::infinity()},
                                   {"rear_axle.wheel_centre.x", -2.71}}};
    const std::string text = io::parameter_set_to_json(wet);
    const ParameterSet read = io::parameter_set_from_json(text);
    CHECK(read.name == "wet");
    REQUIRE(read.values.size() == wet.values.size());
    for (std::size_t i = 0; i < wet.values.size(); ++i) {
        CHECK(read.values[i].first == wet.values[i].first);
        CHECK(same(read.values[i].second, wet.values[i].second));
    }
    const VehicleTemplate t = with_parameter_sets(VehicleTemplate::SportsCar(), {read});
    CHECK(t.front_axle.k_spring == 32000.0 / 3.0);
    CHECK(t.drivetrain.layout == DriveLayout::AWD);
    const fs::path path = fs::temp_directory_path() / "mbd_test_wet.json";
    io::save_parameter_set(wet, path.string());
    CHECK(io::parameter_set_to_json(io::load_parameter_set(path.string())) == text);
    fs::remove(path);

    const auto fault = [](const std::string& s) { return error_of([&] { (void)io::parameter_set_from_json(s); }); };
    const std::string head = R"({"format": "multibody parameter set", "version": 1, )";
    CHECK_THAT(fault(R"({"format": "multibody vehicle", "version": 1})"), StartsWith("MBD-I003: the file: not a parameter set file"));
    CHECK_THAT(fault(head + R"("name": "a"})"), StartsWith("MBD-I005: the file: the key 'values'"));
    CHECK_THAT(fault(head + R"("name": "a", "values": {}, "nmae": 1})"), StartsWith("MBD-I004: the file: unknown key 'nmae'"));
    CHECK_THAT(fault(head + R"("name": "a", "values": {"chassis.mass": null}})"), StartsWith("MBD-I006: values.chassis.mass"));
    CHECK_THAT(fault(head + R"("name": "a", "values": {"chassis.com": [1, 2]}})"), StartsWith("MBD-I006: values.chassis.com: expected 3"));
    CHECK_THAT(fault(head + R"("name": "a", "values": []})"), StartsWith("MBD-I006: values: expected an object"));
    CHECK_THAT(error_of([] {
                   (void)io::parameter_set_to_json({"twice", {{"chassis.mass", 1.0}, {"chassis.mass", 2.0}}});
               }),
               StartsWith("MBD-I008: values: the path 'chassis.mass' given twice"));
    // A path that is not one is refused when the set is applied, by name; so
    // is a value outside its range.
    const ParameterSet bad = io::parameter_set_from_json(head + R"("name": "q", "values": {"chassis.mas": 1200}})");
    CHECK_THAT(error_of([&] { (void)with_parameter_sets(VehicleTemplate::SportsCar(), {bad}); }),
               StartsWith("MBD-V009: 'chassis.mas'") && ContainsSubstring("'q'"));
    CHECK_THAT(error_of([] {
                   (void)with_parameter_sets(VehicleTemplate::SportsCar(), {{"light", {{"chassis.mass", -1.0}}}});
               }),
               StartsWith("MBD-V009: chassis.mass: must be positive; it is -1") && ContainsSubstring("'light'"));
}

TEST_CASE("Vehicle files: the stored files are what the program writes, and read as they were", "[vehicle][files]")
{
    // tests/vehicle/data/written/: files written by version 1 of the format,
    // which every later program must read as the same car; the schema is
    // checked on them too (python/tests/test_vehicle_schema.py). Run with
    // MBD_SCHEMA_UPDATE=1 to write them again after a change to the
    // parameters.
    const fs::path dir = tests_dir() / "vehicle" / "data" / "written";
    const std::vector<std::pair<const char*, VehicleTemplate>> cars{{"sedan.json", VehicleTemplate::DefaultSedan()},
                                                                    {"sports_car.json", VehicleTemplate::SportsCar()},
                                                                    {"hatchback.json", VehicleTemplate::FWDHatchback()},
                                                                    {"everything.json", everything()}};
    for (const auto& [file, car] : cars) {
        INFO(file);
        const std::string text = io::vehicle_to_json(car);
        if (update_stored()) {
            fs::create_directories(dir);
            std::ofstream(dir / file, std::ios::binary) << text;
        }
        CHECK(unix_lines(file_text(dir / file)) == text);
        CHECK(io::vehicle_to_json(io::load_vehicle((dir / file).string())) == text);
    }
}

TEST_CASE("Vehicle files: the stored schema is the program's", "[vehicle][files]")
{
    // docs/schema/vehicle.schema.json is vehicle_schema()'s text; run this
    // case with MBD_SCHEMA_UPDATE=1 to write it again after a change to the
    // parameters. (python/tests/test_vehicle_schema.py checks with an
    // independent validator that it accepts the cars the reader accepts and
    // refuses what the reader refuses.)
    const fs::path path = tests_dir().parent_path() / "docs" / "schema" / "vehicle.schema.json";
    const std::string schema = io::vehicle_schema();
    if (update_stored()) {
        fs::create_directories(path.parent_path());
        std::ofstream(path, std::ios::binary) << schema;
    }
    CHECK(unix_lines(file_text(path)) == schema);
    const Json s = Json::parse(schema);
    // Every parameter of a car has its place in it, closed objects all the way.
    const VehicleTemplate t = everything();
    for (const ParameterInfo& info : parameters(t)) {
        INFO(info.path);
        const Json* at = &s;
        std::string name;
        const auto down = [&] {
            if (name.empty()) return;
            if (name.front() == '[') {
                REQUIRE(at->contains("items"));
                at = &at->at("items");
            } else {
                REQUIRE(at->contains("properties"));
                CHECK(at->at("additionalProperties") == false);
                REQUIRE(at->at("properties").contains(name));
                at = &at->at("properties").at(name);
            }
            name.clear();
        };
        for (const char c : info.path) {
            if (c == '.' || c == '[') down();
            if (c != '.') name += c;
        }
        down();
        CHECK((at->contains("type") || at->contains("enum") || at->contains("anyOf")));
    }
}
