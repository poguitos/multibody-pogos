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
// Not by path: the tyre's parameters, curves (spring, damper, stops, engine),
// the aerodynamic map. Vehicle files hold them (mbd/io/vehicle_file.hpp).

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
