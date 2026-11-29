#pragma once

// A vehicle's parameters by path (plan task 8.1, part 2, decision D75).
//
// Every parameter of a VehicleTemplate has a path, the names of the members
// that lead to it joined by dots: "chassis.mass", "front_axle.k_spring",
// "front_axle.dwb.uca_outer", "drivetrain.gearbox.ratios[2]". A point's
// components are numbers of their own: "front_axle.wheel_centre.x". Paths
// serve parameter sets (named overlays, applied in order), the file format
// of task 8.2, the parameter-reach test of task 8.6 and the optimisers of
// task 8.7.
//
// A value not given (an optional point, a right table, the chassis's tensor)
// reads as the value the car uses: the chassis's centre of mass for an
// aerodynamic point, the left table's mirror image for a right one, the
// box's inertia. Writing it gives it, starting from that value, so that a
// right table written at one point keeps the mirror image at the others.
//
// The curves (spring, damper, stops, engine) have paths too, with functions of
// their own (task 8.7). Not by path: the tyre's parameters and the aerodynamic
// map. Vehicle files hold them (mbd/io/vehicle_file.hpp).

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "mbd/vehicle/vehicle_template.hpp"

namespace mbd {

/// A parameter's value: a number, a point, a flag, or a word (a choice's
/// name, the car's name).
using ParameterValue = std::variant<Real, Vec3, bool, std::string>;

enum class ParameterKind { Number, Point, Flag, Choice, Text };

/// What a number, or a point, may be (task 8.2): any finite value, or
/// above zero, not below it, from 0 to 1, above 0 and at most 1; a direction is
/// a point that must not be zero.
enum class ParameterRange { Any, Positive, NotNegative, Fraction, PositiveFraction, Direction };

/// What a path holds.
struct ParameterInfo {
    std::string path;
    ParameterKind kind{ParameterKind::Number};
    std::string unit;                    ///< SI, as "m", "N/m", "kg m^2", "1" for a pure number; empty for a word
    std::vector<std::string> choices;    ///< A choice's names
    ParameterRange range{ParameterRange::Any};
    bool may_be_infinite{false};         ///< Positive infinity means "none" here (a stop, a knee)
};

/// Every parameter of `t`, in a fixed order (points as points, not their
/// components; the lumped masses, gear ratios, powertrain and brake system
/// that `t` has).
std::vector<ParameterInfo> parameters(const VehicleTemplate& t);

/// Every parameter's path and value, in the order of parameters().
std::vector<std::pair<std::string, ParameterValue>> parameter_values(const VehicleTemplate& t);

/// The value at `path`. Throws MBD-V009 for a path that is not one.
ParameterValue get_parameter(const VehicleTemplate& t, const std::string& path);

/// Set the value at `path`. Throws MBD-V009 for a path that is not one, a
/// value of another kind or outside its range, or a choice that is not one of
/// its names.
void set_parameter(VehicleTemplate& t, const std::string& path, const ParameterValue& value);

/// Set several values, in order, as set_parameter would each: the list of
/// parameters is made once (task 8.7, for an optimiser's many trials). What
/// is refused leaves the values before it set.
void set_parameters(VehicleTemplate& t, const std::vector<std::pair<std::string, ParameterValue>>& values);

/// The paths of the curves of `t` (task 8.7): each axle's spring_curve,
/// damper_curve, bump_stop and rebound_stop, and a powertrain's
/// engine.full_load and engine.drag.
std::vector<std::string> curve_paths(const VehicleTemplate& t);

/// The curve at `path`, and setting it. Throws MBD-V009 for a path that is not
/// one, naming the nearest.
Curve get_curve(const VehicleTemplate& t, const std::string& path);
void set_curve(VehicleTemplate& t, const std::string& path, const Curve& curve);

/// A named list of values by path: a setup (a circuit's springs, a wet
/// race's), a variant, an optimiser's trial.
struct ParameterSet {
    std::string name;
    std::vector<std::pair<std::string, ParameterValue>> values;
};

/// `base` with the sets applied in order: a later value at a path replaces
/// an earlier one. Throws MBD-V009, naming the set, for a value that
/// set_parameter refuses.
VehicleTemplate with_parameter_sets(VehicleTemplate base, const std::vector<ParameterSet>& sets);

} // namespace mbd
