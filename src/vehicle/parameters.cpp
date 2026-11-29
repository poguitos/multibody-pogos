// A vehicle's parameters by path (plan task 8.1, part 2, decision D75), over
// the one list of a template's fields (vehicle_fields.hpp).

#include "mbd/vehicle/parameters.hpp"

#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "vehicle_fields.hpp"

namespace mbd {

namespace {

/// The field at `path`, or a point's component (".x", ".y", ".z"): its
/// index and the component (-1 for the whole value). Throws MBD-V009 naming
/// the nearest path when there is none.
std::pair<std::size_t, int> find(const detail::VehicleFields& f, const std::string& path)
{
    for (std::size_t i = 0; i < f.list.size(); ++i) {
        if (f.list[i].info.path == path) return {i, -1};
    }
    const std::size_t dot = path.rfind('.');
    if (dot != std::string::npos) {
        const std::string head = path.substr(0, dot), tail = path.substr(dot + 1);
        const int component = tail == "x" ? 0 : tail == "y" ? 1 : tail == "z" ? 2 : -1;
        if (component >= 0) {
            for (std::size_t i = 0; i < f.list.size(); ++i) {
                if (f.list[i].info.path == head && f.list[i].info.kind == ParameterKind::Point) return {i, component};
            }
        }
    }
    std::vector<std::string> names;
    for (const detail::VehicleField& field : f.list) names.push_back(field.info.path);
    MBD_THROW_IF(true, "MBD-V009: '" + path + "' is not a parameter of the vehicle; the nearest is '"
                           + detail::nearest_name(path, names) + "'");
    return {0, -1};
}

} // namespace

std::vector<ParameterInfo> parameters(const VehicleTemplate& t)
{
    VehicleTemplate copy = t;
    std::vector<ParameterInfo> out;
    for (const detail::VehicleField& field : detail::fields_of(copy).list) out.push_back(field.info);
    return out;
}

std::vector<std::pair<std::string, ParameterValue>> parameter_values(const VehicleTemplate& t)
{
    VehicleTemplate copy = t;
    std::vector<std::pair<std::string, ParameterValue>> out;
    for (const detail::VehicleField& field : detail::fields_of(copy).list) out.emplace_back(field.info.path, field.get());
    return out;
}

ParameterValue get_parameter(const VehicleTemplate& t, const std::string& path)
{
    VehicleTemplate copy = t;
    const detail::VehicleFields f = detail::fields_of(copy);
    const auto [i, component] = find(f, path);
    const ParameterValue v = f.list[i].get();
    if (component < 0) return v;
    return std::get<Vec3>(v)(component);
}

namespace {

void set_in(const detail::VehicleFields& f, const std::string& path, const ParameterValue& value)
{
    const auto [i, component] = find(f, path);
    if (component < 0) {
        f.list[i].set(value);
        return;
    }
    Vec3 p = std::get<Vec3>(f.list[i].get());
    const Real* x = std::get_if<Real>(&value);
    MBD_THROW_IF(x == nullptr, "MBD-V009: " + path + ": the value must be a number");
    p(component) = *x;
    f.list[i].set(p);
}

/// The curve at `path` among the template's parts.
Curve& curve_at(const detail::VehicleFields& f, const std::string& path)
{
    std::vector<std::string> names;
    for (const detail::VehiclePart& p : f.parts) {
        if (p.kind != detail::VehiclePart::Kind::Curve) continue;
        if (p.path == path) return *p.curve;
        names.push_back(p.path);
    }
    MBD_THROW_IF(true, "MBD-V009: '" + path + "' is not a curve of the vehicle; the nearest is '"
                           + detail::nearest_name(path, names) + "'");
    return *f.parts.front().curve;
}

} // namespace

void set_parameter(VehicleTemplate& t, const std::string& path, const ParameterValue& value)
{
    set_in(detail::fields_of(t), path, value);
}

void set_parameters(VehicleTemplate& t, const std::vector<std::pair<std::string, ParameterValue>>& values)
{
    const detail::VehicleFields f = detail::fields_of(t);
    for (const auto& [path, value] : values) set_in(f, path, value);
}

std::vector<std::string> curve_paths(const VehicleTemplate& t)
{
    VehicleTemplate copy = t;
    std::vector<std::string> out;
    for (const detail::VehiclePart& p : detail::fields_of(copy).parts) {
        if (p.kind == detail::VehiclePart::Kind::Curve) out.push_back(p.path);
    }
    return out;
}

Curve get_curve(const VehicleTemplate& t, const std::string& path)
{
    VehicleTemplate copy = t;
    return curve_at(detail::fields_of(copy), path);
}

void set_curve(VehicleTemplate& t, const std::string& path, const Curve& curve)
{
    curve_at(detail::fields_of(t), path) = curve;
}

VehicleTemplate with_parameter_sets(VehicleTemplate base, const std::vector<ParameterSet>& sets)
{
    const detail::VehicleFields f = detail::fields_of(base);
    for (const ParameterSet& set : sets) {
        for (const auto& [path, value] : set.values) {
            try {
                set_in(f, path, value);
            } catch (const std::exception& e) {
                MBD_THROW_IF(true, std::string(e.what()) + " (in the parameter set '" + set.name + "')");
            }
        }
    }
    return base;
}

} // namespace mbd
