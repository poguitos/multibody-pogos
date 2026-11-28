// A vehicle's parameters by path (plan task 8.1, part 2, decision D75): the
// one list of a VehicleTemplate's fields, their names and units.

#include "mbd/vehicle/parameters.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace mbd {

namespace {

/// A field of a template: what it is, and how to read and write it.
struct Field {
    ParameterInfo info;
    std::function<ParameterValue()> get;
    std::function<void(const ParameterValue&)> set;
};

template <class T>
struct Member {
    const char* name;
    const char* unit;                 ///< "m" for a point, "1" for a direction
    std::function<Vec3&(T&)> at;
};

std::vector<Member<DwbHardpoints>> dwb_members()
{
    using H = DwbHardpoints;
    return {{"lca_pivot", "m", [](H& h) -> Vec3& { return h.lca_pivot; }},
            {"lca_outer", "m", [](H& h) -> Vec3& { return h.lca_outer; }},
            {"uca_pivot", "m", [](H& h) -> Vec3& { return h.uca_pivot; }},
            {"uca_outer", "m", [](H& h) -> Vec3& { return h.uca_outer; }},
            {"tierod_inner", "m", [](H& h) -> Vec3& { return h.tierod_inner; }},
            {"tierod_outer", "m", [](H& h) -> Vec3& { return h.tierod_outer; }},
            {"arm_axis", "1", [](H& h) -> Vec3& { return h.arm_axis; }},
            {"spring_chassis", "m", [](H& h) -> Vec3& { return h.spring_chassis; }},
            {"spring_arm", "m", [](H& h) -> Vec3& { return h.spring_arm; }},
            {"pushrod_arm", "m", [](H& h) -> Vec3& { return h.pushrod_arm; }},
            {"rocker_pivot", "m", [](H& h) -> Vec3& { return h.rocker_pivot; }},
            {"rocker_axis", "1", [](H& h) -> Vec3& { return h.rocker_axis; }},
            {"rocker_pushrod", "m", [](H& h) -> Vec3& { return h.rocker_pushrod; }},
            {"rocker_spring", "m", [](H& h) -> Vec3& { return h.rocker_spring; }},
            {"pushrod_spring_chassis", "m", [](H& h) -> Vec3& { return h.pushrod_spring_chassis; }}};
}

std::vector<Member<McPhersonHardpoints>> mcpherson_members()
{
    using H = McPhersonHardpoints;
    return {{"lca_pivot", "m", [](H& h) -> Vec3& { return h.lca_pivot; }},
            {"lca_outer", "m", [](H& h) -> Vec3& { return h.lca_outer; }},
            {"strut_top", "m", [](H& h) -> Vec3& { return h.strut_top; }},
            {"strut_lower", "m", [](H& h) -> Vec3& { return h.strut_lower; }},
            {"tierod_inner", "m", [](H& h) -> Vec3& { return h.tierod_inner; }},
            {"tierod_outer", "m", [](H& h) -> Vec3& { return h.tierod_outer; }},
            {"arm_axis", "1", [](H& h) -> Vec3& { return h.arm_axis; }}};
}

std::vector<Member<FiveLinkHardpoints>> five_link_members()
{
    using H = FiveLinkHardpoints;
    static const char* const inner[5] = {"inner[0]", "inner[1]", "inner[2]", "inner[3]", "inner[4]"};
    static const char* const outer[5] = {"outer[0]", "outer[1]", "outer[2]", "outer[3]", "outer[4]"};
    std::vector<Member<H>> m;
    for (std::size_t i = 0; i < 5; ++i) m.push_back({inner[i], "m", [i](H& h) -> Vec3& { return h.inner[i]; }});
    for (std::size_t i = 0; i < 5; ++i) m.push_back({outer[i], "m", [i](H& h) -> Vec3& { return h.outer[i]; }});
    m.push_back({"spring_chassis", "m", [](H& h) -> Vec3& { return h.spring_chassis; }});
    m.push_back({"spring_upright", "m", [](H& h) -> Vec3& { return h.spring_upright; }});
    return m;
}

std::vector<Member<TrailingArmHardpoints>> trailing_arm_members()
{
    using H = TrailingArmHardpoints;
    return {{"pivot", "m", [](H& h) -> Vec3& { return h.pivot; }},
            {"axis", "1", [](H& h) -> Vec3& { return h.axis; }},
            {"spring_chassis", "m", [](H& h) -> Vec3& { return h.spring_chassis; }},
            {"spring_arm", "m", [](H& h) -> Vec3& { return h.spring_arm; }}};
}

std::vector<Member<SolidAxleHardpoints>> solid_axle_members()
{
    using H = SolidAxleHardpoints;
    return {{"lower_chassis", "m", [](H& h) -> Vec3& { return h.lower_chassis; }},
            {"lower_axle", "m", [](H& h) -> Vec3& { return h.lower_axle; }},
            {"upper_chassis", "m", [](H& h) -> Vec3& { return h.upper_chassis; }},
            {"upper_axle", "m", [](H& h) -> Vec3& { return h.upper_axle; }},
            {"panhard_chassis", "m", [](H& h) -> Vec3& { return h.panhard_chassis; }},
            {"panhard_axle", "m", [](H& h) -> Vec3& { return h.panhard_axle; }},
            {"spring_chassis", "m", [](H& h) -> Vec3& { return h.spring_chassis; }},
            {"spring_axle", "m", [](H& h) -> Vec3& { return h.spring_axle; }}};
}

std::string kind_name(ParameterKind k)
{
    switch (k) {
        case ParameterKind::Number: return "a number";
        case ParameterKind::Point: return "a point (three numbers)";
        case ParameterKind::Flag: return "true or false";
        case ParameterKind::Choice: return "one of its names";
        case ParameterKind::Text: return "a text";
    }
    return "?";
}

/// The fields of one template, each bound to it.
class Fields {
public:
    std::vector<Field> list;

    void number(const std::string& path, Real& r, const char* unit)
    {
        list.push_back({{path, ParameterKind::Number, unit, {}}, [&r] { return ParameterValue(r); },
                        [&r, path](const ParameterValue& v) { r = as<Real>(path, v, ParameterKind::Number); }});
    }
    void point(const std::string& path, Vec3& p, const char* unit = "m")
    {
        list.push_back({{path, ParameterKind::Point, unit, {}}, [&p] { return ParameterValue(p); },
                        [&p, path](const ParameterValue& v) { p = as<Vec3>(path, v, ParameterKind::Point); }});
    }
    void flag(const std::string& path, bool& b)
    {
        list.push_back({{path, ParameterKind::Flag, "", {}}, [&b] { return ParameterValue(b); },
                        [&b, path](const ParameterValue& v) { b = as<bool>(path, v, ParameterKind::Flag); }});
    }
    void text(const std::string& path, std::string& s)
    {
        list.push_back({{path, ParameterKind::Text, "", {}}, [&s] { return ParameterValue(s); },
                        [&s, path](const ParameterValue& v) { s = as<std::string>(path, v, ParameterKind::Text); }});
    }
    template <class E>
    void choice(const std::string& path, E& e, const std::vector<std::string>& names)
    {
        list.push_back({{path, ParameterKind::Choice, "", names},
                        [&e, names] { return ParameterValue(names[static_cast<std::size_t>(e)]); },
                        [&e, names, path](const ParameterValue& v) {
                            const std::string s = as<std::string>(path, v, ParameterKind::Choice);
                            const auto it = std::find(names.begin(), names.end(), s);
                            if (it == names.end()) {
                                std::string all;
                                for (const std::string& n : names) all += (all.empty() ? "" : ", ") + n;
                                MBD_THROW_IF(true, "MBD-V009: " + path + ": '" + s + "' is not one of " + all);
                            }
                            e = static_cast<E>(it - names.begin());
                        }});
    }
    /// A point that may be left out: it reads as `fallback()` then.
    void optional_point(const std::string& path, std::optional<Vec3>& p, std::function<Vec3()> fallback)
    {
        list.push_back({{path, ParameterKind::Point, "m", {}},
                        [&p, fallback] { return ParameterValue(p ? *p : fallback()); },
                        [&p, path](const ParameterValue& v) { p = as<Vec3>(path, v, ParameterKind::Point); }});
    }
    /// A table's points.
    template <class T>
    void table(const std::string& prefix, T& h, const std::vector<Member<T>>& members)
    {
        for (const Member<T>& m : members) point(prefix + "." + m.name, m.at(h), m.unit);
    }
    /// A right table that may be left out: each point reads as the left
    /// table's mirror image's then; writing one gives the right table, the
    /// mirror image first.
    template <class T>
    void right_table(const std::string& prefix, std::optional<T>& right, T& left, const std::vector<Member<T>>& members)
    {
        for (const Member<T>& m : members) {
            const std::string path = prefix + "." + m.name;
            const auto at = m.at;
            list.push_back({{path, ParameterKind::Point, m.unit, {}},
                            [&right, &left, at] {
                                T h = right ? *right : left.mirrored();
                                return ParameterValue(at(h));
                            },
                            [&right, &left, at, path](const ParameterValue& v) {
                                if (!right) right = left.mirrored();
                                at(*right) = as<Vec3>(path, v, ParameterKind::Point);
                            }});
        }
    }
    /// A symmetric tensor as its six entries, that may be left out: it reads
    /// as `fallback()` then.
    void optional_tensor(const std::string& prefix, std::optional<Mat3>& J, std::function<Mat3()> fallback)
    {
        static const std::array<std::pair<const char*, std::pair<int, int>>, 6> entries{
            {{"xx", {0, 0}}, {"yy", {1, 1}}, {"zz", {2, 2}}, {"xy", {0, 1}}, {"xz", {0, 2}}, {"yz", {1, 2}}}};
        for (const auto& e : entries) {
            const int i = e.second.first, j = e.second.second;
            const std::string path = prefix + "." + e.first;
            list.push_back({{path, ParameterKind::Number, "kg m^2", {}},
                            [&J, fallback, i, j] { return ParameterValue((J ? *J : fallback())(i, j)); },
                            [&J, fallback, i, j, path](const ParameterValue& v) {
                                if (!J) J = fallback();
                                (*J)(i, j) = (*J)(j, i) = as<Real>(path, v, ParameterKind::Number);
                            }});
        }
    }
    void tensor(const std::string& prefix, Mat3& J)
    {
        static const std::array<std::pair<const char*, std::pair<int, int>>, 6> entries{
            {{"xx", {0, 0}}, {"yy", {1, 1}}, {"zz", {2, 2}}, {"xy", {0, 1}}, {"xz", {0, 2}}, {"yz", {1, 2}}}};
        for (const auto& e : entries) {
            const int i = e.second.first, j = e.second.second;
            const std::string path = prefix + "." + e.first;
            list.push_back({{path, ParameterKind::Number, "kg m^2", {}}, [&J, i, j] { return ParameterValue(J(i, j)); },
                            [&J, i, j, path](const ParameterValue& v) {
                                J(i, j) = J(j, i) = as<Real>(path, v, ParameterKind::Number);
                            }});
        }
    }

    template <class V>
    static V as(const std::string& path, const ParameterValue& v, ParameterKind kind)
    {
        const V* x = std::get_if<V>(&v);
        MBD_THROW_IF(x == nullptr, "MBD-V009: " + path + ": the value must be " + kind_name(kind));
        return *x;
    }
};

const std::vector<std::string> suspension_names{"Simple", "DoubleWishbone", "McPherson", "FiveLink", "TrailingArm",
                                                "SolidAxle"};
const std::vector<std::string> layout_names{"CoilOver", "Pushrod"};
const std::vector<std::string> input_names{"RackTravel", "WheelAngle", "WheelTorque"};
const std::vector<std::string> drive_names{"RWD", "FWD", "AWD"};

void add_axle(Fields& f, const std::string& a, AxleConfig& ax)
{
    f.choice(a + ".suspension_type", ax.suspension_type, suspension_names);
    f.flag(a + ".is_steered", ax.is_steered);
    f.point(a + ".wheel_centre", ax.wheel_centre);
    f.optional_point(a + ".wheel_centre_right", ax.wheel_centre_right,
                     [&ax] { return mirrored(ax.wheel_centre); });
    f.number(a + ".k_spring", ax.k_spring, "N/m");
    f.number(a + ".c_damper", ax.c_damper, "N s/m");
    f.number(a + ".spring_rest_length", ax.spring_rest_length, "m");
    f.choice(a + ".spring_layout", ax.spring_layout, layout_names);
    f.number(a + ".bump_travel", ax.bump_travel, "m");
    f.number(a + ".rebound_travel", ax.rebound_travel, "m");
    f.number(a + ".top_mount_stiffness", ax.top_mount_stiffness, "N/m");
    f.number(a + ".k_arb", ax.k_arb, "N/m");
    f.number(a + ".c_arb", ax.c_arb, "N s/m");
    f.flag(a + ".arb_links.enabled", ax.arb_links.enabled);
    f.point(a + ".arb_links.bearing", ax.arb_links.bearing);
    f.point(a + ".arb_links.arm_end", ax.arb_links.arm_end);
    f.point(a + ".arb_links.link_lower", ax.arb_links.link_lower);
    f.number(a + ".arb_links.arm_mass", ax.arb_links.arm_mass, "kg");
    f.number(a + ".wheel_mass", ax.wheel_mass, "kg");
    f.table(a + ".dwb", ax.dwb, dwb_members());
    f.right_table(a + ".dwb_right", ax.dwb_right, ax.dwb, dwb_members());
    f.table(a + ".mcpherson", ax.mcpherson, mcpherson_members());
    f.right_table(a + ".mcpherson_right", ax.mcpherson_right, ax.mcpherson, mcpherson_members());
    f.table(a + ".five_link", ax.five_link, five_link_members());
    f.right_table(a + ".five_link_right", ax.five_link_right, ax.five_link, five_link_members());
    f.table(a + ".trailing_arm", ax.trailing_arm, trailing_arm_members());
    f.right_table(a + ".trailing_arm_right", ax.trailing_arm_right, ax.trailing_arm, trailing_arm_members());
    f.table(a + ".solid_axle", ax.solid_axle, solid_axle_members());
    f.number(a + ".arm_mass", ax.arm_mass, "kg");
    f.number(a + ".upright_mass", ax.upright_mass, "kg");
    f.number(a + ".axle_mass", ax.axle_mass, "kg");
    f.number(a + ".rocker_mass", ax.rocker_mass, "kg");
    const std::array<std::pair<const char*, std::array<ShimStack, 2>*>, 3> stacks{
        {{"camber", &ax.shims.camber}, {"toe", &ax.shims.toe}, {"pushrod", &ax.shims.pushrod}}};
    for (const auto& s : stacks) {
        for (std::size_t side = 0; side < 2; ++side) {
            const std::string p = a + ".shims." + s.first + (side == 0 ? ".left" : ".right");
            f.number(p + ".design", (*s.second)[side].design, "m");
            f.number(p + ".setup", (*s.second)[side].setup, "m");
        }
    }
}

Fields fields_of(VehicleTemplate& t)
{
    Fields f;
    f.text("name", t.name);

    ChassisConfig& c = t.chassis;
    f.number("chassis.mass", c.mass, "kg");
    f.point("chassis.half_extents", c.half_extents);
    f.point("chassis.com", c.com);
    f.optional_tensor("chassis.inertia", c.inertia,
                      [&c] { return RigidBodyInertia::from_solid_box(c.mass, c.half_extents).I_com_B; });
    for (std::size_t i = 0; i < c.lumped_masses.size(); ++i) {
        LumpedMass& l = c.lumped_masses[i];
        const std::string p = "chassis.lumped_masses[" + std::to_string(i) + "]";
        f.text(p + ".name", l.name);
        f.number(p + ".mass", l.mass, "kg");
        f.point(p + ".position", l.position);
        f.tensor(p + ".inertia", l.inertia);
    }
    const auto com = [&c] { return c.com; };
    f.number("chassis.CdA", c.CdA, "m^2");
    f.number("chassis.ClA", c.ClA, "m^2");
    f.optional_point("chassis.aero_cop", c.aero_cop, com);
    f.number("chassis.aero_h_ref", c.aero_h_ref, "m");
    f.number("chassis.aero_dClA_dh", c.aero_dClA_dh, "m");
    f.optional_point("chassis.aero_reference_point", c.aero_reference_point, com);
    f.optional_point("chassis.aero_front_point", c.aero_front_point, com);
    f.optional_point("chassis.aero_rear_point", c.aero_rear_point, com);

    add_axle(f, "front_axle", t.front_axle);
    add_axle(f, "rear_axle", t.rear_axle);

    SteeringConfig& s = t.steering;
    f.number("steering.max_steer_angle", s.max_steer_angle, "rad");
    f.number("steering.steering_ratio", s.steering_ratio, "1");
    f.choice("steering.input", s.input, input_names);
    f.number("steering.column_stiffness", s.column_stiffness, "N m/rad");
    f.number("steering.column_damping", s.column_damping, "N m s/rad");
    f.number("steering.wheel_inertia", s.wheel_inertia, "kg m^2");
    f.number("steering.pinion_inertia", s.pinion_inertia, "kg m^2");
    f.point("steering.column_axis", s.column_axis, "1");
    f.number("steering.stop_stiffness", s.stop_stiffness, "N/m");
    f.optional_point("steering.rack_centre", s.rack_centre, com);

    DrivetrainParams& d = t.drivetrain;
    f.number("drivetrain.engine.max_torque", d.engine.max_torque, "N m");
    f.number("drivetrain.engine.idle_rpm", d.engine.idle_rpm, "rpm");
    f.number("drivetrain.engine.peak_torque_rpm", d.engine.peak_torque_rpm, "rpm");
    f.number("drivetrain.engine.redline_rpm", d.engine.redline_rpm, "rpm");
    f.number("drivetrain.engine.idle_torque_fraction", d.engine.idle_torque_fraction, "1");
    f.number("drivetrain.engine.redline_torque_fraction", d.engine.redline_torque_fraction, "1");
    f.number("drivetrain.engine.inertia", d.engine.inertia, "kg m^2");
    for (std::size_t i = 0; i < d.gearbox.ratios.size(); ++i) {
        f.number("drivetrain.gearbox.ratios[" + std::to_string(i) + "]", d.gearbox.ratios[i], "1");
    }
    f.number("drivetrain.gearbox.final_drive", d.gearbox.final_drive, "1");
    f.number("drivetrain.gearbox.efficiency", d.gearbox.efficiency, "1");
    f.number("drivetrain.gearbox.shift_up_rpm", d.gearbox.shift_up_rpm, "rpm");
    f.number("drivetrain.gearbox.shift_down_rpm", d.gearbox.shift_down_rpm, "rpm");
    f.number("drivetrain.brakes.max_torque", d.brakes.max_torque, "N m");
    f.number("drivetrain.brakes.front_bias", d.brakes.front_bias, "1");
    f.choice("drivetrain.layout", d.layout, drive_names);
    f.number("drivetrain.front_torque_split", d.front_torque_split, "1");
    return f;
}

/// The edit distance between two paths (to name the nearest when a path is
/// not one).
std::size_t distance(const std::string& a, const std::string& b)
{
    std::vector<std::size_t> row(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j) row[j] = j;
    for (std::size_t i = 1; i <= a.size(); ++i) {
        std::size_t diagonal = row[0];
        row[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j) {
            const std::size_t up = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diagonal + (a[i - 1] == b[j - 1] ? 0 : 1)});
            diagonal = up;
        }
    }
    return row[b.size()];
}

/// The field at `path`, or a point's component (".x", ".y", ".z"): its
/// index and the component (-1 for the whole value). Throws MBD-V009 naming
/// the nearest path when there is none.
std::pair<std::size_t, int> find(const Fields& f, const std::string& path)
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
    std::string nearest;
    std::size_t best = std::string::npos;
    for (const Field& field : f.list) {
        const std::size_t d = distance(path, field.info.path);
        if (d < best) {
            best = d;
            nearest = field.info.path;
        }
    }
    MBD_THROW_IF(true, "MBD-V009: '" + path + "' is not a parameter of the vehicle; the nearest is '" + nearest + "'");
    return {0, -1};
}

} // namespace

std::vector<ParameterInfo> parameters(const VehicleTemplate& t)
{
    VehicleTemplate copy = t;
    std::vector<ParameterInfo> out;
    for (const Field& field : fields_of(copy).list) out.push_back(field.info);
    return out;
}

std::vector<std::pair<std::string, ParameterValue>> parameter_values(const VehicleTemplate& t)
{
    VehicleTemplate copy = t;
    std::vector<std::pair<std::string, ParameterValue>> out;
    for (const Field& field : fields_of(copy).list) out.emplace_back(field.info.path, field.get());
    return out;
}

ParameterValue get_parameter(const VehicleTemplate& t, const std::string& path)
{
    VehicleTemplate copy = t;
    const Fields f = fields_of(copy);
    const auto [i, component] = find(f, path);
    const ParameterValue v = f.list[i].get();
    if (component < 0) return v;
    return std::get<Vec3>(v)(component);
}

void set_parameter(VehicleTemplate& t, const std::string& path, const ParameterValue& value)
{
    const Fields f = fields_of(t);
    const auto [i, component] = find(f, path);
    if (component < 0) {
        f.list[i].set(value);
        return;
    }
    Vec3 p = std::get<Vec3>(f.list[i].get());
    p(component) = Fields::as<Real>(path, value, ParameterKind::Number);
    f.list[i].set(p);
}

VehicleTemplate with_parameter_sets(VehicleTemplate base, const std::vector<ParameterSet>& sets)
{
    for (const ParameterSet& set : sets) {
        for (const auto& [path, value] : set.values) {
            try {
                set_parameter(base, path, value);
            } catch (const std::exception& e) {
                MBD_THROW_IF(true, std::string(e.what()) + " (in the parameter set '" + set.name + "')");
            }
        }
    }
    return base;
}

} // namespace mbd
