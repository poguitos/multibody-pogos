#pragma once

// Vehicle files (plan task 8.2, decision D76): a VehicleTemplate as JSON,
// and back. The format, version 1, is described in docs/vehicle-files.md,
// and by a JSON schema, docs/schema/vehicle.schema.json.
//
//   - A file's keys are the parameters' paths (mbd/vehicle/parameters.hpp):
//     "front_axle.dwb.lca_outer" is the member "lca_outer" of the member
//     "dwb" of "front_axle".
//   - Every key is checked: an unknown one is an error that names the place,
//     the key and the nearest key there (MBD-I004), never ignored. Every
//     value's kind, range and unit is the parameter's, and an error names its
//     path.
//   - What a car uses must be in its file (MBD-I005): a wheel's mass, every
//     hardpoint of its suspension. Nothing of the car is taken from the
//     template's defaults, which are some other car's. What may be left out
//     is a feature that is off, a part the car does not have, or a value that
//     follows from others (a right table: the left's mirror image).
//   - Curves, the aerodynamic map and the tyres are in the file, or in files
//     of their own that it names, {"file": "damper.csv"}, from the vehicle
//     file's folder: tables (mbd/io/table_file.hpp) and .tir files.
//   - Every number is written so that it reads back as the same double.

#include <string>

#include "mbd/vehicle/parameters.hpp"
#include "mbd/vehicle/vehicle_template.hpp"

namespace mbd::io {

/// The car as JSON text (format "multibody vehicle", version 1), complete in
/// itself: curves, map and tyres written out. MBD-I008 for what a file cannot
/// hold (a tyre model written in C++, a value that is not a number). A
/// hardpoint table the car does not use is left out where it is still the
/// example's.
[[nodiscard]] std::string vehicle_to_json(const VehicleTemplate& vehicle);

/// The car written in `text`; the files it names are looked for in
/// `directory`.
[[nodiscard]] VehicleTemplate vehicle_from_json(const std::string& text, const std::string& directory = "");

/// vehicle_to_json() written to the file at `path` (MBD-I001 if it cannot be).
void save_vehicle(const VehicleTemplate& vehicle, const std::string& path);

/// vehicle_from_json() of the file at `path` (MBD-I001 if it cannot be read),
/// the files it names looked for beside it.
[[nodiscard]] VehicleTemplate load_vehicle(const std::string& path);

/// The format's JSON schema (draft 2020-12), from the same list of
/// parameters the reader uses: every key, kind, unit and range, for an
/// editor's help and checks while typing. What a car needs because of its
/// other values (the hardpoints of its suspension) only the reader checks.
[[nodiscard]] std::string vehicle_schema();

/// A parameter set (D75) as JSON text (format "multibody parameter set",
/// version 1): its name, and its values by path.
[[nodiscard]] std::string parameter_set_to_json(const ParameterSet& set);
[[nodiscard]] ParameterSet parameter_set_from_json(const std::string& text);
void save_parameter_set(const ParameterSet& set, const std::string& path);
[[nodiscard]] ParameterSet load_parameter_set(const std::string& path);

} // namespace mbd::io
