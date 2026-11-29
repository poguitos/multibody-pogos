// The vehicle layer (plan task 8.7, D83): a car's specification with its
// parameters by path, its files, the built car and what a driver does to it,
// its setup, its diagnostics and its masses, and a corner alone.

#include <filesystem>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <pybind11/stl/filesystem.h>

#include "bindings.hpp"
#include "mbd/io/vehicle_file.hpp"
#include "mbd/kernel/simulator.hpp"
#include "mbd/vehicle/diagnostics.hpp"
#include "mbd/vehicle/mass_properties.hpp"
#include "mbd/vehicle/parameters.hpp"
#include "mbd/vehicle/setup.hpp"
#include "mbd/vehicle/vehicle.hpp"

namespace mbd::python {
namespace {

/// A parameter's value for Python: a number, a flag and a text as they are, a
/// point as a read-only array (it is a copy: writing an element of it would
/// change nothing, and says so).
py::object to_python(const ParameterValue& value)
{
    if (const Vec3* p = std::get_if<Vec3>(&value)) {
        py::object a = py::cast(*p);
        a.attr("setflags")(py::arg("write") = false);
        return a;
    }
    if (const Real* x = std::get_if<Real>(&value)) return py::float_(*x);
    if (const bool* b = std::get_if<bool>(&value)) return py::bool_(*b);
    return py::str(std::get<std::string>(value));
}

/// And back: MBD-V009 for what is none of the four.
ParameterValue from_python(const std::string& path, const py::handle& value)
{
    if (py::isinstance<py::bool_>(value) || py::isinstance(value, py::module_::import("numpy").attr("bool_"))) {
        return value.cast<bool>();
    }
    if (py::isinstance<py::str>(value)) return value.cast<std::string>();
    if (!value.is_none()) {
        // A sequence before a number: an array of one would pass for one.
        if (PySequence_Check(value.ptr()) != 0) {
            py::detail::make_caster<Vec3> point;
            if (point.load(value, true)) return py::detail::cast_op<Vec3>(point);
        } else {
            py::detail::make_caster<Real> number;
            if (number.load(value, true)) return py::detail::cast_op<Real>(number);
        }
    }
    MBD_THROW_IF(true, "MBD-V009: " + path + ": the value must be a number, a point (three numbers), true or false, or "
                                             "a text; it is " + py::repr(value).cast<std::string>());
    return Real(0.0);
}

std::vector<std::pair<std::string, ParameterValue>> values_of(const py::dict& values)
{
    std::vector<std::pair<std::string, ParameterValue>> out;
    for (const auto& [key, value] : values) {
        const std::string path = key.cast<std::string>();
        out.emplace_back(path, from_python(path, value));
    }
    return out;
}

py::dict dict_of(const std::vector<std::pair<std::string, ParameterValue>>& values)
{
    py::dict out;
    for (const auto& [path, value] : values) out[py::str(path)] = to_python(value);
    return out;
}

template <class T>
std::string text_of(const T& report)
{
    std::ostringstream s;
    s << report;
    return s.str();
}

/// The simulator must be of the System the car was built in: its elements are
/// there (MBD-P018). C++ code has the System at hand; Python code keeps it out
/// of sight.
const Vehicle& in(const Vehicle& car, const kernel::Simulator& sim)
{
    bool here = false;
    for (const auto& f : sim.system.force_elements) here = here || f.get() == car.corners[0].tire;
    MBD_THROW_IF(!here, "MBD-P018: the simulator is of another system than the one the vehicle was built in");
    return car;
}

Corner corner_named(const std::string& name)
{
    static const std::array<std::string, 4> names{{"FL", "FR", "RL", "RR"}};
    for (std::size_t i = 0; i < 4; ++i) {
        if (names[i] == name) return static_cast<Corner>(i);
    }
    MBD_THROW_IF(true, "MBD-P018: '" + name + "' is not a corner: FL, FR, RL or RR");
    return Corner::FL;
}

void bind_specification(py::module_& m)
{
    using namespace pybind11::literals;

    py::native_enum<ParameterKind>(m, "ParameterKind", "enum.Enum", "What a parameter's value is.")
        .value("Number", ParameterKind::Number)
        .value("Point", ParameterKind::Point)
        .value("Flag", ParameterKind::Flag)
        .value("Choice", ParameterKind::Choice)
        .value("Text", ParameterKind::Text)
        .finalize();
    py::native_enum<ParameterRange>(m, "ParameterRange", "enum.Enum", "What a number may be, or a point.")
        .value("Any", ParameterRange::Any)
        .value("Positive", ParameterRange::Positive)
        .value("NotNegative", ParameterRange::NotNegative)
        .value("Fraction", ParameterRange::Fraction)
        .value("PositiveFraction", ParameterRange::PositiveFraction)
        .value("Direction", ParameterRange::Direction)
        .finalize();
    py::class_<ParameterInfo>(m, "ParameterInfo", "What a path of a car holds.")
        .def_readonly("path", &ParameterInfo::path)
        .def_readonly("kind", &ParameterInfo::kind)
        .def_readonly("unit", &ParameterInfo::unit, "SI; '1' for a pure number, empty for a word.")
        .def_readonly("choices", &ParameterInfo::choices, "A choice's names.")
        .def_readonly("range", &ParameterInfo::range)
        .def_readonly("may_be_infinite", &ParameterInfo::may_be_infinite, "Infinity means 'none' here.");

    py::class_<ParameterSet>(m, "ParameterSet", "A named list of values by path, applied over a car.")
        .def(py::init([](const std::string& name, const py::dict& values) {
                 return ParameterSet{name, values_of(values)};
             }),
             "name"_a = "", "values"_a = py::dict(), "From a dict of paths and values, in its order.")
        .def_readwrite("name", &ParameterSet::name)
        .def_property(
            "values", [](const ParameterSet& s) { return dict_of(s.values); },
            [](ParameterSet& s, const py::dict& values) { s.values = values_of(values); },
            "A dict of paths and values (a copy: assign a whole one to change it).");

    py::class_<VehicleTemplate>(m, "VehicleTemplate",
                                "A car's specification: its parameters by path, car['front_axle.k_spring'] "
                                "(docs/vehicle-data.md).")
        .def(py::init<>(), "The template's example values.")
        .def_static("DefaultSedan", &VehicleTemplate::DefaultSedan, "A preset: simple corners.")
        .def_static("SportsCar", &VehicleTemplate::SportsCar, "A preset: double wishbones.")
        .def_static("FWDHatchback", &VehicleTemplate::FWDHatchback, "A preset: McPherson struts in front.")
        .def(
            "__getitem__",
            [](const VehicleTemplate& t, const std::string& path) { return to_python(get_parameter(t, path)); }, "path"_a,
            "The value at a path: a float, a read-only array of three for a point, a bool or a str.")
        .def(
            "__setitem__",
            [](VehicleTemplate& t, const std::string& path, const py::object& value) {
                set_parameter(t, path, from_python(path, value));
            },
            "path"_a, "value"_a, "Set the value at a path (MBD-V009 for no such path, another kind, or outside its range).")
        .def(
            "__contains__",
            [](const VehicleTemplate& t, const std::string& path) {
                for (const ParameterInfo& p : parameters(t)) {
                    if (p.path == path) return true;
                    if (p.kind == ParameterKind::Point && path.size() == p.path.size() + 2
                        && path.compare(0, p.path.size(), p.path) == 0
                        && (path.substr(p.path.size()) == ".x" || path.substr(p.path.size()) == ".y"
                            || path.substr(p.path.size()) == ".z")) {
                        return true;
                    }
                }
                return false;
            },
            "path"_a, "True for a parameter's path, or a point's component.")
        .def("__len__", [](const VehicleTemplate& t) { return parameters(t).size(); }, "The number of parameters.")
        .def(
            "__iter__",
            [](const VehicleTemplate& t) {
                py::list paths;
                for (const ParameterInfo& p : parameters(t)) paths.append(py::str(p.path));
                return py::iter(paths);
            },
            "Over the paths, in a fixed order.")
        .def(
            "keys",
            [](const VehicleTemplate& t) {
                std::vector<std::string> paths;
                for (const ParameterInfo& p : parameters(t)) paths.push_back(p.path);
                return paths;
            },
            "The paths, in a fixed order.")
        .def("items", [](const VehicleTemplate& t) { return dict_of(parameter_values(t)).attr("items")(); },
             "Every path with its value.")
        .def("parameters", [](const VehicleTemplate& t) { return parameters(t); },
             "What each path holds: its kind, unit, range and choices (ParameterInfo).")
        .def(
            "update", [](VehicleTemplate& t, const py::dict& values) { set_parameters(t, values_of(values)); }, "values"_a,
            "Set several values, in order, from a dict of paths and values; what is refused leaves those before it set.")
        .def(
            "with_values",
            [](VehicleTemplate t, const py::dict& values) {
                set_parameters(t, values_of(values));
                return t;
            },
            "values"_a, "A copy of the car with these values (a dict of paths and values).")
        .def("curves", [](const VehicleTemplate& t) { return curve_paths(t); },
             "The paths of its curves: springs, dampers, stops, and its engine's.")
        .def("curve", [](const VehicleTemplate& t, const std::string& path) { return get_curve(t, path); }, "path"_a,
             "The curve at a path (a copy; MBD-V009 for no such curve).")
        .def("set_curve", [](VehicleTemplate& t, const std::string& path, const Curve& c) { set_curve(t, path, c); },
             "path"_a, "curve"_a, "Set the curve at a path.")
        .def_readwrite("name", &VehicleTemplate::name)
        .def("wheelbase", &VehicleTemplate::wheelbase, "[m]")
        .def("total_mass", &VehicleTemplate::total_mass, "The mass of every body the builder makes [kg].")
        .def(
            "translate", [](VehicleTemplate& t, const Vec3& d) { t.translate(d); }, "d"_a,
            "Move every point of the car by d [m] (a table measured from another origin).")
        .def("copy", [](const VehicleTemplate& t) { return t; }, "A copy: nothing shared that one of them could change.")
        .def("__copy__", [](const VehicleTemplate& t) { return t; })
        .def("__deepcopy__", [](const VehicleTemplate& t, const py::dict&) { return t; }, "memo"_a)
        // As its file's text: for an optimiser's worker processes.
        .def(py::pickle([](const VehicleTemplate& t) { return py::make_tuple(io::vehicle_to_json(t)); },
                        [](const py::tuple& state) { return io::vehicle_from_json(state[0].cast<std::string>()); }));

    m.def(
        "with_parameter_sets",
        [](const VehicleTemplate& base, const std::vector<ParameterSet>& sets) { return with_parameter_sets(base, sets); },
        "base"_a, "sets"_a, "The car with the sets applied in order, a later value at a path replacing an earlier one.");

    m.def("vehicle_to_json", &io::vehicle_to_json, "car"_a,
          "The car as JSON text (docs/vehicle-files.md), its curves and tyres in it: every number reads back as the "
          "same double.");
    m.def(
        "vehicle_from_json",
        [](const std::string& text, const std::filesystem::path& directory) {
            return io::vehicle_from_json(text, directory.string());
        },
        "text"_a, "directory"_a = std::filesystem::path(),
        "The car written in `text`; the files it names are looked for in `directory`. What is wrong with it is an "
        "error naming the field (MBD-I002 to I011, I030 to I034).");
    m.def(
        "save_vehicle",
        [](const VehicleTemplate& car, const std::filesystem::path& path) { io::save_vehicle(car, path.string()); },
        "car"_a, "path"_a, "vehicle_to_json() written to the file at `path` (a str or a pathlib.Path).");
    m.def(
        "load_vehicle", [](const std::filesystem::path& path) { return io::load_vehicle(path.string()); }, "path"_a,
        "The car in the vehicle file at `path` (a str or a pathlib.Path), as those in cars/; see vehicle_from_json().");
    m.def("vehicle_schema", &io::vehicle_schema, "The vehicle files' JSON schema, as text.");
    m.def(
        "save_parameter_set",
        [](const ParameterSet& set, const std::filesystem::path& path) { io::save_parameter_set(set, path.string()); },
        "set"_a, "path"_a, "The set written to the file at `path`.");
    m.def(
        "load_parameter_set", [](const std::filesystem::path& path) { return io::load_parameter_set(path.string()); },
        "path"_a, "The set in the file at `path`.");
}

void bind_parts(py::module_& m)
{
    using namespace pybind11::literals;

    py::class_<TyreOutput>(m, "TyreOutput", "A tyre's forces and moments (ISO axes), and the quantities behind them.")
        .def_readonly("Fx", &TyreOutput::Fx)
        .def_readonly("Fy", &TyreOutput::Fy)
        .def_readonly("Fz", &TyreOutput::Fz)
        .def_readonly("Mx", &TyreOutput::Mx)
        .def_readonly("My", &TyreOutput::My)
        .def_readonly("Mz", &TyreOutput::Mz)
        .def_readonly("Kxk", &TyreOutput::Kxk, "Longitudinal slip stiffness [N].")
        .def_readonly("Kya", &TyreOutput::Kya, "Cornering stiffness [N/rad].")
        .def_readonly("mux", &TyreOutput::mux)
        .def_readonly("muy", &TyreOutput::muy)
        .def_readonly("trail", &TyreOutput::trail, "Pneumatic trail [m].");

    py::classh<FullTireForce, ForceElement>(m, "FullTireForce", "A wheel's tyre; its values are those of the last evaluation.")
        .def("get_vertical_force", &FullTireForce::get_vertical_force, "Its load [N].")
        .def_readonly("last_output", &FullTireForce::last_output)
        .def_readonly("last_kappa", &FullTireForce::last_kappa, "The longitudinal slip.")
        .def_readonly("last_alpha", &FullTireForce::last_alpha, "The slip angle [rad], positive to the left.")
        .def_readonly("last_gamma", &FullTireForce::last_gamma, "The inclination [rad].")
        .def_readonly("last_deflection", &FullTireForce::last_deflection, "[m]")
        .def_property_readonly("last_contact_pos_W", [](const FullTireForce& t) -> Vec3 { return t.last_contact_pos_W; })
        .def_readonly("last_Vx", &FullTireForce::last_Vx, "The contact's speed along the heading [m/s].")
        .def_readonly("last_Vsx", &FullTireForce::last_Vsx, "Longitudinal slip speed [m/s].")
        .def_readonly("last_Vsy", &FullTireForce::last_Vsy, "Lateral slip speed [m/s].")
        .def_readonly("last_spin", &FullTireForce::last_spin, "The wheel's spin about its axis [rad/s].")
        .def_readonly("R_free", &FullTireForce::R_free, "The free radius [m].");

    py::native_enum<SuspensionType>(m, "SuspensionType", "enum.Enum", "The suspensions (docs/suspensions.md).")
        .value("Simple", SuspensionType::Simple)
        .value("DoubleWishbone", SuspensionType::DoubleWishbone)
        .value("McPherson", SuspensionType::McPherson)
        .value("FiveLink", SuspensionType::FiveLink)
        .value("TrailingArm", SuspensionType::TrailingArm)
        .value("SolidAxle", SuspensionType::SolidAxle)
        .finalize();

    py::class_<VehicleCorner>(m, "VehicleCorner", "A corner of a built car: its bodies, its tyre, its spring.")
        .def_readonly("type", &VehicleCorner::type)
        .def_readonly("upright_body", &VehicleCorner::upright_body, "The body that carries the wheel.")
        .def_readonly("wheel_body", &VehicleCorner::wheel_body, "The wheel, on its spin joint.")
        .def_readonly("lca_body", &VehicleCorner::lca_body, "The lower arm (0: none).")
        .def_readonly("uca_body", &VehicleCorner::uca_body, "The upper arm (0: none).")
        .def_readonly("rocker_body", &VehicleCorner::rocker_body, "A pushrod's rocker (0: none).")
        .def_property_readonly(
            "tire", [](const VehicleCorner& c) { return c.tire; }, py::return_value_policy::reference_internal,
            "Its tyre (None for a corner of a rig).")
        .def_readonly("on_rack", &VehicleCorner::on_rack, "Steered by a rack.")
        .def_readonly("rack_per_rad", &VehicleCorner::rack_per_rad, "The rack's travel per radian of toe [m/rad].")
        .def_readonly("design_spring_force", &VehicleCorner::design_spring_force, "[N]")
        .def_readonly("design_spring_length", &VehicleCorner::design_spring_length, "[m]")
        .def_readonly("unsprung_mass", &VehicleCorner::unsprung_mass, "[kg]");

    py::class_<Drivetrain, std::shared_ptr<Drivetrain>>(m, "Drivetrain", "The drive and the brakes without states.")
        .def_readwrite("throttle", &Drivetrain::throttle)
        .def_readwrite("brake", &Drivetrain::brake)
        .def_readwrite("current_gear", &Drivetrain::current_gear, "From 1.")
        .def_readonly("engine_rpm", &Drivetrain::engine_rpm)
        .def_readonly("drive_torque", &Drivetrain::drive_torque, "On each wheel (FL, FR, RL, RR) [N m].")
        .def_readonly("brake_torque_applied", &Drivetrain::brake_torque_applied, "On each wheel [N m].")
        .def_readonly("wheel_locked", &Drivetrain::wheel_locked);
    py::class_<Powertrain, std::shared_ptr<Powertrain>>(m, "Powertrain", "The powertrain with states (docs/powertrain.md).")
        .def_readwrite("throttle", &Powertrain::throttle)
        .def_readwrite("clutch", &Powertrain::clutch, "Its engagement, 0 to 1.")
        .def_readwrite("gear", &Powertrain::gear, "From 1; the gearbox's when it is automatic.")
        .def("total_ratio", &Powertrain::total_ratio, "The engine's speed over the carriers'.")
        .def("shifting", &Powertrain::shifting, "True during a shift.")
        .def(
            "engine_speed",
            [](const Powertrain& p, const kernel::Simulator& sim) {
                for (std::size_t i = 0; i < sim.state_elements().size(); ++i) {
                    if (sim.state_elements()[i] != &p) continue;
                    if (p.engine_index() >= 0) return sim.x(sim.state_offset(i) + p.engine_index());
                    // Coupled directly: the carriers' speed, through the ratio.
                    const int a = p.carrier_index(0), b = p.carrier_index(1);
                    const Real share = a >= 0 && b >= 0 ? p.params.front_share : (a >= 0 ? 1.0 : 0.0);
                    const Real front = a >= 0 ? sim.x(sim.state_offset(i) + a) : 0.0;
                    const Real rear = b >= 0 ? sim.x(sim.state_offset(i) + b) : 0.0;
                    return p.total_ratio() * (share * front + (1.0 - share) * rear);
                }
                MBD_THROW_IF(true, "MBD-P018: the powertrain is not connected to this simulator (Vehicle.connect)");
                return Real(0.0);
            },
            "sim"_a, "The engine's speed in the simulator's state [rad/s].")
        .def_readonly("engine_torque", &Powertrain::engine_torque, "At the last evaluation [N m].")
        .def_readonly("gearbox_torque", &Powertrain::gearbox_torque, "At the gearbox's output [N m].")
        .def_readonly("shaft_torque", &Powertrain::shaft_torque, "On each wheel (FL, FR, RL, RR) [N m].");
    py::class_<BrakeSystem, std::shared_ptr<BrakeSystem>>(m, "BrakeSystem", "The brakes with line pressures (docs/brakes.md).")
        .def_readwrite("pedal", &BrakeSystem::pedal, "0 to 1.")
        .def_readonly("locked", &BrakeSystem::locked)
        .def_readonly("releasing", &BrakeSystem::releasing, "The anti-lock controller's state.")
        .def_readonly("torque_applied", &BrakeSystem::torque_applied, "On each wheel [N m].");
}

void bind_built_car(py::module_& m)
{
    using namespace pybind11::literals;
    using kernel::Simulator;
    using kernel::System;

    py::native_enum<SuspensionModel>(m, "SuspensionModel", "enum.Enum", "An axle's suspension, as given or simplified.")
        .value("AsGiven", SuspensionModel::AsGiven)
        .value("Simple", SuspensionModel::Simple)
        .finalize();
    py::native_enum<TyreFidelity>(m, "TyreFidelity", "enum.Enum", "An axle's tyres, as given or linear.")
        .value("AsGiven", TyreFidelity::AsGiven)
        .value("Linear", TyreFidelity::Linear)
        .finalize();
    py::native_enum<DriveModel>(m, "DriveModel", "enum.Enum", "The drive: as the specification has it, or less.")
        .value("AsGiven", DriveModel::AsGiven)
        .value("None_", DriveModel::None)
        .value("Simple", DriveModel::Simple)
        .value("Powertrain", DriveModel::Powertrain)
        .finalize();
    py::native_enum<BrakeModel>(m, "BrakeModel", "enum.Enum", "The brakes: as the specification has them, or less.")
        .value("AsGiven", BrakeModel::AsGiven)
        .value("None_", BrakeModel::None)
        .value("Simple", BrakeModel::Simple)
        .value("System", BrakeModel::System)
        .finalize();
    py::class_<ModelOptions>(m, "ModelOptions", "How finely a car is modelled, beside its specification.")
        .def(py::init<>())
        .def_readwrite("suspension", &ModelOptions::suspension, "Front and rear (SuspensionModel).")
        .def_readwrite("tyres", &ModelOptions::tyres, "Front and rear (TyreFidelity).")
        .def_readwrite("drive", &ModelOptions::drive)
        .def_readwrite("brakes", &ModelOptions::brakes)
        .def_readwrite("aerodynamics", &ModelOptions::aerodynamics)
        .def_readwrite("anti_roll_bars", &ModelOptions::anti_roll_bars)
        .def_static("rolling_chassis", &ModelOptions::rolling_chassis, "Without drive, brakes and aerodynamics.");

    py::class_<Vehicle>(m, "Vehicle", "A car built in a System: its parts by name, and what a driver does to it.")
        .def_property_readonly("spec", [](const Vehicle& v) { return v.spec; }, "What it was built from (a copy).")
        .def_property_readonly("options", [](const Vehicle& v) { return v.options; }, "How it was modelled (a copy).")
        .def_readonly("chassis_body", &Vehicle::chassis_body)
        .def_property_readonly(
            "corners",
            [](py::object self) {
                Vehicle& v = self.cast<Vehicle&>();
                py::tuple out(4);
                for (std::size_t i = 0; i < 4; ++i) {
                    out[i] = py::cast(&v.corners[i], py::return_value_policy::reference_internal, self);
                }
                return out;
            },
            "The four corners: front left, front right, rear left, rear right.")
        .def(
            "corner", [](Vehicle& v, const std::string& name) -> VehicleCorner& { return v.corner(corner_named(name)); },
            py::return_value_policy::reference_internal, "name"_a, "A corner by its name: FL, FR, RL or RR.")
        .def_readonly("rack_body", &Vehicle::rack_body, "The steering racks, front and rear (0: none).")
        .def_property_readonly("steering_wheel_body", [](const Vehicle& v) { return v.column.wheel_body; }, "0: none.")
        .def_readonly("design_tyre_load", &Vehicle::design_tyre_load, "Each axle's, per wheel, at rest [N].")
        .def_property_readonly("drivetrain", [](const Vehicle& v) { return v.drivetrain; }, "None unless it has one.")
        .def_property_readonly("powertrain", [](const Vehicle& v) { return v.powertrain; }, "None unless it has one.")
        .def_property_readonly("brakes", [](const Vehicle& v) { return v.brakes; }, "None unless it has them.")
        .def(
            "connect", [](Vehicle& v, Simulator& sim) { (void)in(v, sim); v.connect(sim); }, "sim"_a,
            "Attach the car's drive and brakes to a simulator of its system (once).")
        .def("place", [](const Vehicle& v, Simulator& sim) { in(v, sim).place(sim); }, "sim"_a,
             "Place the car at rest at its static equilibrium.")
        .def("put_at_design", [](const Vehicle& v, Simulator& sim) { in(v, sim).put_at_design(sim); }, "sim"_a,
             "Put the car at its design position.")
        .def("assemble", [](const Vehicle& v, Simulator& sim) { return in(v, sim).assemble(sim); }, "sim"_a,
             "Close the linkages with the setup's lengths, the spring units held, before any force acts.")
        .def("settle", [](const Vehicle& v, Simulator& sim) { return in(v, sim).settle(sim); }, "sim"_a,
             "Settle the car by statics from where it is.")
        .def("set_speed", [](const Vehicle& v, Simulator& sim, Real V) { in(v, sim).set_speed(sim, V); }, "sim"_a, "V"_a,
             "Give the car, where it stands, a speed along its heading [m/s], its wheels rolling freely.")
        .def("speed", [](const Vehicle& v, const Simulator& sim) { return in(v, sim).speed(sim); }, "sim"_a,
             "The chassis's velocity along its own X axis [m/s].")
        .def("roll_wheels", [](const Vehicle& v, Simulator& sim) { in(v, sim).roll_wheels(sim); }, "sim"_a,
             "Set every wheel spinning at its free-rolling rate.")
        .def("reset_states", [](const Vehicle& v, Simulator& sim) { in(v, sim).reset_states(sim); }, "sim"_a,
             "The states of the tyres and the top mounts as a simulator starts them.")
        .def("start", [](const Vehicle& v, Simulator& sim) { in(v, sim).start(sim); }, "sim"_a,
             "Start the drive and the brakes from the simulator's present state.")
        .def("set_throttle", &Vehicle::set_throttle, "throttle"_a, "0 to 1.")
        .def("set_brake", &Vehicle::set_brake, "pedal"_a, "0 to 1.")
        .def("set_steering", &Vehicle::set_steering, "delta"_a,
             "Steer by the angle of a single front wheel at the axle's centre [rad], positive to the left.")
        .def("steer", &Vehicle::steer, "f"_a,
             "Steer by a function of time (TimeFunction): the rack's travel [m], the steering wheel's angle [rad] or "
             "the torque on it [N m], as the car's steering.input says.")
        .def("set_steering_torque", &Vehicle::set_steering_torque, "torque"_a, "Hold a torque on the steering wheel [N m].")
        .def("clear_steering", &Vehicle::clear_steering, "Straight ahead.");

    m.def(
        "build_vehicle",
        [](System& sys, const VehicleTemplate& car, const ModelOptions& options) { return build_vehicle(sys, car, options); },
        "system"_a, "car"_a, "options"_a = ModelOptions(), py::keep_alive<0, 1>(),
        "Build the car in the system, as finely as the options say; before a simulator is made from it.");
    m.def("simplified", &simplified, "car"_a, "options"_a,
          "The car with what the options ask to simplify replaced by parameters derived from the full model's.");

    py::class_<CornerRig>(m, "CornerRig", "A corner alone, on a fixed chassis, its wheel's height driven.")
        .def_readonly("chassis_body", &CornerRig::chassis_body)
        .def_property_readonly(
            "corners",
            [](py::object self) {
                CornerRig& r = self.cast<CornerRig&>();
                py::list out;
                for (VehicleCorner& c : r.corners) {
                    out.append(py::cast(&c, py::return_value_policy::reference_internal, self));
                }
                return py::tuple(out);
            },
            "One, or a solid axle's two.");
    m.def("build_corner_rig", &build_corner_rig, "system"_a, "car"_a, "corner"_a,
          "One corner (0 to 3: FL, FR, RL, RR) on a fixed chassis, its wheel centre's height driven to its design "
          "value plus a Kinematics's t.");
    m.def("extract_toe", &extract_toe, "state"_a, "An upright's toe from its body state [rad], as positive to the left.");
    m.def("extract_camber", &extract_camber, "state"_a, "An upright's camber from its body state [rad].");
}

void bind_reports(py::module_& m)
{
    using namespace pybind11::literals;
    using kernel::Simulator;

    py::class_<MassReport>(m, "MassReport", "A car's masses and where they lie (docs/mass-properties.md).")
        .def_readonly("name", &MassReport::name)
        .def_readonly("total_mass", &MassReport::total_mass, "[kg]")
        .def_property_readonly("centre_of_mass", [](const MassReport& r) -> Vec3 { return r.centre_of_mass; },
                               "In the chassis frame [m].")
        .def_readonly("cg_height", &MassReport::cg_height, "Above the road [m].")
        .def_property_readonly("inertia", [](const MassReport& r) -> Mat3 { return r.inertia; },
                               "About the centre of mass, in the chassis's axes [kg m^2].")
        .def_readonly("unsprung", &MassReport::unsprung, "Each corner's unsprung mass [kg].")
        .def_readonly("sprung", &MassReport::sprung, "Each corner's sprung mass [kg].")
        .def_readonly("sprung_mass", &MassReport::sprung_mass, "[kg]")
        .def("corner_mass", &MassReport::corner_mass, "corner"_a, "What a corner's tyre carries, over g [kg].")
        .def("__str__", &text_of<MassReport>);
    m.def(
        "mass_report",
        [](const Simulator& sim, const Vehicle& car) { return mass_report(sim, in(car, sim)); }, "sim"_a, "car"_a,
        "The masses of the built car in the simulator's present state.");

    py::class_<LinkDiagnostics>(m, "LinkDiagnostics", "A link of a corner: its length by the hardpoints and as set up [m].")
        .def_readonly("name", &LinkDiagnostics::name)
        .def_readonly("length", &LinkDiagnostics::length)
        .def_readonly("setup", &LinkDiagnostics::setup);
    py::class_<CornerDiagnostics>(m, "CornerDiagnostics", "One corner of a car's diagnostics.")
        .def_readonly("name", &CornerDiagnostics::name)
        .def_readonly("links", &CornerDiagnostics::links)
        .def_readonly("angles", &CornerDiagnostics::angles, "Between the parts that turn each other [rad].")
        .def_readonly("motion_ratio", &CornerDiagnostics::motion_ratio)
        .def_readonly("wheel_rate", &CornerDiagnostics::wheel_rate, "At wheel travels of -20, 0 and +20 mm [N/m].")
        .def_readonly("sprung_mass", &CornerDiagnostics::sprung_mass, "[kg]")
        .def_readonly("unsprung_mass", &CornerDiagnostics::unsprung_mass, "[kg]")
        .def_readonly("ride_frequency", &CornerDiagnostics::ride_frequency, "[Hz]")
        .def_readonly("hop_frequency", &CornerDiagnostics::hop_frequency, "[Hz]")
        .def_readonly("ride_damping", &CornerDiagnostics::ride_damping, "Of critical.")
        .def_readonly("largest_turn", &CornerDiagnostics::largest_turn, "[rad/m]");
    py::class_<VehicleDiagnostics>(m, "VehicleDiagnostics", "What a specification makes (docs/vehicle-data.md).")
        .def_readonly("name", &VehicleDiagnostics::name)
        .def_readonly("model", &VehicleDiagnostics::model)
        .def_readonly("expected_freedoms", &VehicleDiagnostics::expected_freedoms)
        .def_readonly("mass", &VehicleDiagnostics::mass)
        .def_readonly("corners", &VehicleDiagnostics::corners, "FL, FR, RL, RR.")
        .def_readonly("asymmetry", &VehicleDiagnostics::asymmetry, "What differs between the sides, and by how much.")
        .def_readonly("warnings", &VehicleDiagnostics::warnings, "Each with its code.")
        .def("__str__", &text_of<VehicleDiagnostics>);
    m.def("diagnose", &diagnose, "car"_a, "The diagnostics of a car; print() gives them as a table.");

    py::class_<SetupState>(m, "SetupState", "A car as it stands, measured.")
        .def_readonly("ride_height_front", &SetupState::ride_height_front, "[m]")
        .def_readonly("ride_height_rear", &SetupState::ride_height_rear, "[m]")
        .def_readonly("roll", &SetupState::roll, "[rad], positive left side up.")
        .def_readonly("pitch", &SetupState::pitch, "[rad], positive nose down.")
        .def_readonly("load", &SetupState::load, "Each tyre's [N].")
        .def_readonly("cross_weight", &SetupState::cross_weight)
        .def_readonly("toe", &SetupState::toe, "[rad], positive towards the car's centre line.")
        .def_readonly("camber", &SetupState::camber, "[rad], positive when the top leans away from it.")
        .def_readonly("spring_length", &SetupState::spring_length, "[m]")
        .def_readonly("spring_force", &SetupState::spring_force, "[N]");
    py::class_<SetupResult>(m, "SetupResult", "One target of a setup and how it was met.")
        .def_readonly("name", &SetupResult::name)
        .def_readonly("unit", &SetupResult::unit)
        .def_readonly("target", &SetupResult::target)
        .def_readonly("value", &SetupResult::value);
    py::class_<SetupReport>(m, "SetupReport", "What solve_setup did (docs/setup.md).")
        .def_readonly("before", &SetupReport::before)
        .def_readonly("after", &SetupReport::after)
        .def_readonly("targets", &SetupReport::targets)
        .def_readonly("adjustments", &SetupReport::adjustments, "Each adjustment's path and its change from the design [m].")
        .def_readonly("iterations", &SetupReport::iterations)
        .def_readonly("settled", &SetupReport::settled, "How many times the car was settled.")
        .def("__str__", &text_of<SetupReport>);
    m.def(
        "measure_setup", [](Simulator& sim, const Vehicle& car) { return measure_setup(sim, in(car, sim)); }, "sim"_a,
        "car"_a, "The car in the simulator's present state: ride heights, loads, toe, camber.");
    m.def(
        "solve_setup",
        [](const VehicleTemplate& car) {
            SetupReport report;
            VehicleTemplate set = solve_setup(car, &report);
            return py::make_tuple(std::move(set), std::move(report));
        },
        "car"_a, "The car with its adjustments found so that it meets its targets (setup.*), and a report: (car, report).");
}

} // namespace

void bind_vehicle(py::module_& m)
{
    bind_specification(m);
    bind_parts(m);
    bind_built_car(m);
    bind_reports(m);
}

} // namespace mbd::python
