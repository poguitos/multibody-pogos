// Task 8.1, part 2 (D75): a vehicle's parameters by path, parameter sets as
// named overlays, shims. The checks are of the addressing itself: what a
// path writes is what it reads, no two paths hold one value, overlays apply
// in order, and every refusal names what it refuses.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "mbd/vehicle/parameters.hpp"
#include "mbd/vehicle/vehicle.hpp"

using Catch::Matchers::ContainsSubstring;
using namespace mbd;

namespace {

/// A car with something at every kind of path: a lumped mass, gear ratios,
/// setup targets (a target not given reads as infinity, which written leaves
/// it out; a right wheel's then reads as the left's).
VehicleTemplate example_car()
{
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.chassis.lumped_masses = {{"driver", 75.0, Vec3(-1.55, 0.37, 0.45), Mat3::Zero()}};
    SetupTargets& s = t.setup;
    s.ride_height_front = s.ride_height_rear = 0.06;
    s.roll = 0.0;
    s.cross_weight = 0.5;
    for (std::optional<Real>* x : {&s.camber_front, &s.camber_front_right, &s.camber_rear, &s.camber_rear_right,
                                   &s.toe_front, &s.toe_front_right, &s.toe_rear, &s.toe_rear_right}) {
        *x = 0.01;
    }
    return t;
}

/// Give every value that may be left out (optional points, right tables,
/// the chassis's tensor), as it reads: the same car, nothing left to a
/// fallback.
VehicleTemplate given_everywhere(VehicleTemplate t)
{
    for (const auto& [path, value] : parameter_values(t)) set_parameter(t, path, value);
    return t;
}

/// A value changed: a number by 1/64 (and a 64th of itself, so that zero
/// moves too and 0.92 stays a fraction), a point by (0.125, -0.0625, 0.03125), a flag flipped, a
/// choice to its next name, a text extended. Each a different value of the
/// same kind, exactly representable.
ParameterValue changed(const ParameterInfo& info, const ParameterValue& v)
{
    switch (info.kind) {
        case ParameterKind::Number: {
            const Real x = std::get<Real>(v);
            return std::isfinite(x) ? Real(x + 0.015625 + x / 64.0) : Real(0.5);
        }
        case ParameterKind::Point: return Vec3(std::get<Vec3>(v) + Vec3(0.125, -0.0625, 0.03125));
        case ParameterKind::Flag: return !std::get<bool>(v);
        case ParameterKind::Choice: {
            const std::string& s = std::get<std::string>(v);
            const auto it = std::find(info.choices.begin(), info.choices.end(), s);
            const std::size_t next = (static_cast<std::size_t>(it - info.choices.begin()) + 1) % info.choices.size();
            return info.choices[next];
        }
        case ParameterKind::Text: return std::get<std::string>(v) + "_x";
    }
    return v;
}

bool same(const ParameterValue& a, const ParameterValue& b)
{
    if (a.index() != b.index()) return false;
    if (const Real* x = std::get_if<Real>(&a)) return *x == std::get<Real>(b);   // infinities compare equal too
    if (const Vec3* p = std::get_if<Vec3>(&a)) return *p == std::get<Vec3>(b);
    if (const bool* f = std::get_if<bool>(&a)) return *f == std::get<bool>(b);
    return std::get<std::string>(a) == std::get<std::string>(b);
}

} // namespace

TEST_CASE("Parameters: each path reads what it writes, and holds a value of its own", "[vehicle][parameters]")
{
    // On a car with every optional value given (so that no value reads
    // through another's fallback), for every path: writing a changed value
    // reads back exactly, and leaves every other path's value as it was. So
    // the paths address distinct fields, and none is a stale copy.
    const VehicleTemplate base = given_everywhere(example_car());
    const auto values = parameter_values(base);
    const auto infos = parameters(base);
    REQUIRE(values.size() == infos.size());

    std::set<std::string> unique;
    for (const auto& info : infos) unique.insert(info.path);
    CHECK(unique.size() == infos.size());   // no path twice

    int checked = 0;
    for (std::size_t i = 0; i < infos.size(); ++i) {
        VehicleTemplate t = base;
        const ParameterValue v = changed(infos[i], values[i].second);
        set_parameter(t, infos[i].path, v);
        const auto after = parameter_values(t);
        REQUIRE(after.size() == values.size());
        for (std::size_t j = 0; j < after.size(); ++j) {
            INFO("wrote " << infos[i].path << ", read " << after[j].first);
            CHECK(same(after[j].second, j == i ? v : values[j].second));
        }
        ++checked;
    }
    INFO(checked << " paths");
    CHECK(checked > 250);
}

TEST_CASE("Parameters: a value left out reads as the one used, and writing it gives it", "[vehicle][parameters]")
{
    VehicleTemplate t = example_car();
    // The aerodynamic points and the rack's centre: the chassis's centre of
    // mass; the right wheel centre and the right table: the left's mirror.
    CHECK(std::get<Vec3>(get_parameter(t, "chassis.aero_cop")) == t.chassis.com);
    CHECK(std::get<Vec3>(get_parameter(t, "steering.rack_centre")) == t.chassis.com);
    CHECK(std::get<Vec3>(get_parameter(t, "front_axle.wheel_centre_right")) == mirrored(t.front_axle.wheel_centre));
    CHECK(std::get<Vec3>(get_parameter(t, "front_axle.dwb_right.uca_outer")) == mirrored(t.front_axle.dwb.uca_outer));
    // Writing one point of the right table gives the table: the mirror image
    // but for that point, and the builder's right corner uses it.
    const Vec3 moved = mirrored(t.front_axle.dwb.uca_outer) + Vec3(0.0, 0.0, 0.01);
    set_parameter(t, "front_axle.dwb_right.uca_outer", moved);
    REQUIRE(t.front_axle.dwb_right.has_value());
    CHECK(t.front_axle.dwb_right->uca_outer == moved);
    CHECK(t.front_axle.dwb_right->lca_outer == mirrored(t.front_axle.dwb.lca_outer));
    CHECK(detail::make_dwb_params_for_corner(t.front_axle, true).uca_outer == moved);
    CHECK(detail::make_dwb_params_for_corner(t.front_axle, false).uca_outer == t.front_axle.dwb.uca_outer);
    // A point's component; the chassis's tensor entries, symmetric.
    set_parameter(t, "chassis.com.z", 0.42);
    CHECK(t.chassis.com.z() == 0.42);
    CHECK(std::get<Real>(get_parameter(t, "front_axle.wheel_centre.y")) == t.front_axle.wheel_centre.y());
    set_parameter(t, "chassis.inertia.xz", -40.0);
    REQUIRE(t.chassis.inertia.has_value());
    CHECK((*t.chassis.inertia)(0, 2) == -40.0);
    CHECK((*t.chassis.inertia)(2, 0) == -40.0);
    // A target: the right wheel's is the left's until given; infinity is none.
    VehicleTemplate u = VehicleTemplate::SportsCar();
    CHECK(std::isinf(std::get<Real>(get_parameter(u, "setup.camber_front"))));
    set_parameter(u, "setup.camber_front", -0.04);
    CHECK(std::get<Real>(get_parameter(u, "setup.camber_front_right")) == -0.04);
    set_parameter(u, "setup.camber_front_right", -0.03);
    CHECK(u.setup.camber_front == -0.04);
    CHECK(u.setup.camber_front_right == -0.03);
    set_parameter(u, "setup.camber_front_right", std::numeric_limits<Real>::infinity());
    CHECK_FALSE(u.setup.camber_front_right.has_value());
    // A choice by its name.
    set_parameter(t, "rear_axle.suspension_type", std::string("TrailingArm"));
    CHECK(t.rear_axle.suspension_type == SuspensionType::TrailingArm);
}

TEST_CASE("Parameters: sets apply in order, a later value replacing an earlier one", "[vehicle][parameters]")
{
    const VehicleTemplate base = VehicleTemplate::SportsCar();
    const ParameterSet circuit{"circuit", {{"front_axle.k_spring", 40000.0}, {"chassis.mass", 1250.0}}};
    const ParameterSet wet{"wet", {{"front_axle.k_spring", 32000.0}, {"front_axle.c_damper", 2200.0}}};
    const VehicleTemplate t = with_parameter_sets(base, {circuit, wet});
    CHECK(t.front_axle.k_spring == 32000.0);
    CHECK(t.chassis.mass == 1250.0);
    CHECK(t.front_axle.c_damper == 2200.0);
    CHECK(t.rear_axle.k_spring == base.rear_axle.k_spring);
    // The other order: the circuit's spring wins.
    CHECK(with_parameter_sets(base, {wet, circuit}).front_axle.k_spring == 40000.0);
    // The built car carries the set: its chassis body's mass.
    kernel::System sys;
    const Vehicle vh = build_vehicle(sys, t, ModelOptions::rolling_chassis());
    CHECK(sys.model.inertia[static_cast<std::size_t>(vh.chassis_body)].mass == 1250.0);
}

TEST_CASE("Parameters: refusals name the path, the set, the kind or the choices", "[vehicle][parameters]")
{
    VehicleTemplate t = VehicleTemplate::SportsCar();
    CHECK_THROWS_WITH(set_parameter(t, "front_axle.k_sprng", 1.0),
                      ContainsSubstring("MBD-V009") && ContainsSubstring("front_axle.k_sprng")
                          && ContainsSubstring("nearest is 'front_axle.k_spring'"));
    CHECK_THROWS_WITH(get_parameter(t, "rear_axle.dwb.uca_outer.w"), ContainsSubstring("MBD-V009"));
    CHECK_THROWS_WITH(set_parameter(t, "chassis.mass", Vec3(1.0, 2.0, 3.0)),
                      ContainsSubstring("MBD-V009") && ContainsSubstring("must be a number"));
    CHECK_THROWS_WITH(set_parameter(t, "front_axle.suspension_type", std::string("Pushrod")),
                      ContainsSubstring("MBD-V009") && ContainsSubstring("DoubleWishbone"));
    const ParameterSet bad{"qualifying", {{"chassis.mas", 1200.0}}};
    CHECK_THROWS_WITH(with_parameter_sets(t, {bad}),
                      ContainsSubstring("MBD-V009") && ContainsSubstring("qualifying"));
}

TEST_CASE("Parameters: shims are given as the hardware sets them", "[vehicle][parameters]")
{
    // Design and setup thicknesses are parameters of their own; their
    // difference is the change. Equal thicknesses build the car as it was,
    // whatever they are. (What a change does: task 8.4, test_setup.cpp.)
    VehicleTemplate t = VehicleTemplate::SportsCar();
    set_parameter(t, "front_axle.shims.camber.left.design", 0.004);
    set_parameter(t, "front_axle.shims.camber.left.setup", 0.004);
    set_parameter(t, "rear_axle.shims.spring_seat.right.design", 0.010);
    set_parameter(t, "rear_axle.shims.spring_seat.right.setup", 0.010);
    CHECK(t.front_axle.shims.camber[0].change() == 0.0);
    CHECK_FALSE(t.front_axle.shims.changed());
    kernel::System plain, stacked;
    const Vehicle a = build_vehicle(plain, VehicleTemplate::SportsCar());
    const Vehicle b = build_vehicle(stacked, t);
    CHECK(a.corners[3].spring->params().free_length == b.corners[3].spring->params().free_length);
    set_parameter(t, "front_axle.shims.toe.right.setup", 0.001);
    CHECK(t.front_axle.shims.toe[1].change() == 0.001);
    CHECK(t.front_axle.shims.changed());
    CHECK_FALSE(t.front_axle.shims.at_design().changed());
    CHECK(t.front_axle.shims.at_design().camber[0].setup == 0.004);
}
