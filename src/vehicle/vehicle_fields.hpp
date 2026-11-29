#pragma once

// The one list of a VehicleTemplate's fields (plan tasks 8.1 and 8.2,
// decisions D75 and D76): what each is called, its kind, unit, range, and
// when a car needs it. Internal to the library: parameters by path
// (parameters.cpp), and vehicle files, their reader, their writer and their
// schema (src/io/vehicle_file.cpp), all go through it, so that a key of a
// file is a parameter's path and a field is named, measured and bounded in
// one place. A field added to the template is added in fields_of()
// (vehicle_fields.cpp).

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "mbd/vehicle/parameters.hpp"
#include "mbd/vehicle/vehicle_template.hpp"

namespace mbd::detail {

/// A field of a template: what it is, and how to read and write it.
struct VehicleField {
    ParameterInfo info;
    std::function<ParameterValue()> get;
    std::function<void(const ParameterValue&)> set;

    /// For a value that may be left out: whether it is given (null: always).
    std::function<bool()> given;
    /// Whether the car, as it is, cannot do without a value of its own here
    /// (null: it can; the value left out is a feature that is off, a part
    /// the car does not have, or a value that follows from others).
    std::function<bool()> needed;
    bool always_needed{false};   ///< needed whatever the rest of the car is (the schema's "required")
    /// The key beside this one that may be given in its place ("": none), and
    /// whether this car gives it, so that this value has no effect.
    std::string alternative;
    std::function<bool()> replaced;
    /// A hardpoint table's path, and whether the car uses that table: an
    /// unused one that is still the example's is left out of a file.
    std::string table;
    std::function<bool()> table_used;
};

/// What a file holds at a path besides single values.
struct VehiclePart {
    enum class Kind { Curve, Tyre, AeroMap };
    std::string path;
    Kind kind{Kind::Curve};
    std::string description;

    Curve* curve{nullptr};                             // Kind::Curve
    /// A curve file's columns: the variable's and the value's, and their units.
    std::string x_column, x_unit, y_column, y_unit;
    std::vector<std::string> other_columns;            // columns the file may have for other curves
    AxleConfig* axle{nullptr};                         // Kind::Tyre
    std::shared_ptr<const AeroMap>* map{nullptr};      // Kind::AeroMap

    std::function<bool()> needed;
    bool always_needed{false};
    bool not_zero{false};   ///< A zero curve here would be the same as none, and is refused in a file
};

/// The fields of one template, each bound to it: the template must outlive
/// the list and keep its lists' lengths.
struct VehicleFields {
    std::vector<VehicleField> list;
    std::vector<VehiclePart> parts;
    std::vector<std::string> lists;   ///< The paths of the lists whose length is the car's
};

VehicleFields fields_of(VehicleTemplate& t);

/// The name nearest to `name` among `names` (edit distance); "" if none.
std::string nearest_name(const std::string& name, const std::vector<std::string>& names);

/// What is wrong with a value for this parameter, "" if nothing: another
/// kind, not finite, outside its range, not one of its names.
std::string parameter_fault(const ParameterInfo& info, const ParameterValue& value);

} // namespace mbd::detail
