// The one list of a VehicleTemplate's fields (vehicle_fields.hpp; plan tasks
// 8.1 and 8.2, decisions D75 and D76).

#include "vehicle_fields.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace mbd {

namespace {

using detail::VehicleField;
using detail::VehicleFields;
using detail::VehiclePart;

template <class T>
struct Member {
    const char* name;
    const char* unit;                 ///< "m" for a point, "1" for a direction
    std::function<Vec3&(T&)> at;
    int layout{0};                    ///< Used with any spring layout (0), a coil-over (1) or a pushrod (2)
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
            {"lca_axis", "1", [](H& h) -> Vec3& { return h.lca_axis; }},
            {"uca_axis", "1", [](H& h) -> Vec3& { return h.uca_axis; }},
            {"spring_chassis", "m", [](H& h) -> Vec3& { return h.spring_chassis; }, 1},
            {"spring_arm", "m", [](H& h) -> Vec3& { return h.spring_arm; }, 1},
            {"pushrod_arm", "m", [](H& h) -> Vec3& { return h.pushrod_arm; }, 2},
            {"rocker_pivot", "m", [](H& h) -> Vec3& { return h.rocker_pivot; }, 2},
            {"rocker_axis", "1", [](H& h) -> Vec3& { return h.rocker_axis; }, 2},
            {"rocker_pushrod", "m", [](H& h) -> Vec3& { return h.rocker_pushrod; }, 2},
            {"rocker_spring", "m", [](H& h) -> Vec3& { return h.rocker_spring; }, 2},
            {"pushrod_spring_chassis", "m", [](H& h) -> Vec3& { return h.pushrod_spring_chassis; }, 2}};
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

bool kind_fits(ParameterKind kind, const ParameterValue& v)
{
    switch (kind) {
        case ParameterKind::Number: return std::holds_alternative<Real>(v);
        case ParameterKind::Point: return std::holds_alternative<Vec3>(v);
        case ParameterKind::Flag: return std::holds_alternative<bool>(v);
        case ParameterKind::Choice:
        case ParameterKind::Text: return std::holds_alternative<std::string>(v);
    }
    return false;
}

std::string shown(Real x)
{
    std::ostringstream s;
    s.precision(12);
    s << x;
    return s.str();
}

using Predicate = std::function<bool()>;
using Range = ParameterRange;

/// Makes the list. Each of its functions adds a field and returns it, for
/// what is particular to it: needed, replaced.
class Lister {
public:
    VehicleFields out;

    VehicleField& add(ParameterInfo info, std::function<ParameterValue()> get,
                      std::function<void(const ParameterValue&)> write)
    {
        VehicleField f;
        f.info = info;
        f.get = std::move(get);
        f.set = [info, write = std::move(write)](const ParameterValue& v) {
            const std::string fault = detail::parameter_fault(info, v);
            MBD_THROW_IF(!fault.empty(), "MBD-V009: " + info.path + ": " + fault);
            write(v);
        };
        out.list.push_back(std::move(f));
        return out.list.back();
    }
    VehicleField& number(const std::string& path, Real& r, const char* unit, Range range = Range::Any)
    {
        return add({path, ParameterKind::Number, unit, {}, range, false}, [&r] { return ParameterValue(r); },
                   [&r](const ParameterValue& v) { r = std::get<Real>(v); });
    }
    /// A number that may be infinite (no stop, no knee).
    VehicleField& limit(const std::string& path, Real& r, const char* unit)
    {
        return add({path, ParameterKind::Number, unit, {}, Range::NotNegative, true},
                   [&r] { return ParameterValue(r); }, [&r](const ParameterValue& v) { r = std::get<Real>(v); });
    }
    static Range point_range(const char* unit) { return std::string(unit) == "1" ? Range::Direction : Range::Any; }
    VehicleField& point(const std::string& path, Vec3& p, const char* unit = "m")
    {
        return add({path, ParameterKind::Point, unit, {}, point_range(unit), false}, [&p] { return ParameterValue(p); },
                   [&p](const ParameterValue& v) { p = std::get<Vec3>(v); });
    }
    VehicleField& flag(const std::string& path, bool& b)
    {
        return add({path, ParameterKind::Flag, "", {}, Range::Any, false}, [&b] { return ParameterValue(b); },
                   [&b](const ParameterValue& v) { b = std::get<bool>(v); });
    }
    VehicleField& text(const std::string& path, std::string& s)
    {
        return add({path, ParameterKind::Text, "", {}, Range::Any, false}, [&s] { return ParameterValue(s); },
                   [&s](const ParameterValue& v) { s = std::get<std::string>(v); });
    }
    template <class E>
    VehicleField& choice(const std::string& path, E& e, const std::vector<std::string>& names)
    {
        return add({path, ParameterKind::Choice, "", names, Range::Any, false},
                   [&e, names] { return ParameterValue(names[static_cast<std::size_t>(e)]); },
                   [&e, names](const ParameterValue& v) {
                       const auto it = std::find(names.begin(), names.end(), std::get<std::string>(v));
                       e = static_cast<E>(it - names.begin());
                   });
    }
    /// A point that may be left out: it reads as `fallback()` then.
    VehicleField& optional_point(const std::string& path, std::optional<Vec3>& p, std::function<Vec3()> fallback)
    {
        VehicleField& f = add({path, ParameterKind::Point, "m", {}, Range::Any, false},
                              [&p, fallback] { return ParameterValue(p ? *p : fallback()); },
                              [&p](const ParameterValue& v) { p = std::get<Vec3>(v); });
        f.given = [&p] { return p.has_value(); };
        return f;
    }
    /// A number that may be left out: it reads as `fallback()` then.
    VehicleField& optional_value(const std::string& path, std::optional<Real>& r, const char* unit, Range range,
                                 std::function<Real()> fallback)
    {
        VehicleField& f = add({path, ParameterKind::Number, unit, {}, range, false},
                              [&r, fallback] { return ParameterValue(r ? *r : fallback()); },
                              [&r](const ParameterValue& v) { r = std::get<Real>(v); });
        f.given = [&r] { return r.has_value(); };
        return f;
    }
    /// A number that may be left out: it reads as `fallback()` then, infinity
    /// for none; writing infinity leaves it out.
    VehicleField& optional_number(const std::string& path, std::optional<Real>& r, const char* unit, Range range,
                                  std::function<Real()> fallback)
    {
        VehicleField& f = add({path, ParameterKind::Number, unit, {}, range, true},
                              [&r, fallback] { return ParameterValue(r ? *r : fallback()); },
                              [&r](const ParameterValue& v) {
                                  const Real x = std::get<Real>(v);
                                  if (std::isinf(x)) {
                                      r.reset();
                                  } else {
                                      r = x;
                                  }
                              });
        f.given = [&r] { return r.has_value(); };
        return f;
    }
    /// A table's points, needed where `used` (and the spring layout uses them).
    template <class T>
    void table(const std::string& prefix, T& h, const std::vector<Member<T>>& members, const Predicate& used,
               const AxleConfig& ax)
    {
        for (const Member<T>& m : members) {
            VehicleField& f = point(prefix + "." + m.name, m.at(h), m.unit);
            const int layout = m.layout;
            f.needed = [used, layout, &ax] {
                const int own = ax.spring_layout == SpringLayout::CoilOver ? 1 : 2;
                return used() && (layout == 0 || layout == own);
            };
            f.table = prefix;
            f.table_used = used;
        }
    }
    /// A right table that may be left out: each point reads as the left
    /// table's mirror image's then; writing one gives the right table, the
    /// mirror image first.
    template <class T>
    void right_table(const std::string& prefix, std::optional<T>& right, T& left, const std::vector<Member<T>>& members)
    {
        for (const Member<T>& m : members) {
            const auto at = m.at;
            VehicleField& f = add({prefix + "." + m.name, ParameterKind::Point, m.unit, {}, point_range(m.unit), false},
                                  [&right, &left, at] {
                                      T h = right ? *right : left.mirrored();
                                      return ParameterValue(at(h));
                                  },
                                  [&right, &left, at](const ParameterValue& v) {
                                      if (!right) right = left.mirrored();
                                      at(*right) = std::get<Vec3>(v);
                                  });
            f.given = [&right] { return right.has_value(); };
        }
    }
    static const std::array<std::pair<const char*, std::pair<int, int>>, 6>& entries()
    {
        static const std::array<std::pair<const char*, std::pair<int, int>>, 6> e{
            {{"xx", {0, 0}}, {"yy", {1, 1}}, {"zz", {2, 2}}, {"xy", {0, 1}}, {"xz", {0, 2}}, {"yz", {1, 2}}}};
        return e;
    }
    /// A symmetric tensor as its six entries, that may be left out: it reads
    /// as `fallback()` then. Given, its diagonal is needed.
    void optional_tensor(const std::string& prefix, std::optional<Mat3>& J, std::function<Mat3()> fallback)
    {
        for (const auto& e : entries()) {
            const int i = e.second.first, j = e.second.second;
            VehicleField& f = add({prefix + "." + e.first, ParameterKind::Number, "kg m^2", {}, Range::Any, false},
                                  [&J, fallback, i, j] { return ParameterValue((J ? *J : fallback())(i, j)); },
                                  [&J, fallback, i, j](const ParameterValue& v) {
                                      if (!J) J = fallback();
                                      (*J)(i, j) = (*J)(j, i) = std::get<Real>(v);
                                  });
            f.given = [&J] { return J.has_value(); };
            if (i == j) f.needed = [&J] { return J.has_value(); };
        }
    }
    void tensor(const std::string& prefix, Mat3& J)
    {
        for (const auto& e : entries()) {
            const int i = e.second.first, j = e.second.second;
            add({prefix + "." + e.first, ParameterKind::Number, "kg m^2", {}, Range::Any, false},
                [&J, i, j] { return ParameterValue(J(i, j)); },
                [&J, i, j](const ParameterValue& v) { J(i, j) = J(j, i) = std::get<Real>(v); });
        }
    }
    VehiclePart& curve(const std::string& path, Curve& c, const std::string& description, const std::string& x_column,
                       const std::string& x_unit, const std::string& y_column, const std::string& y_unit)
    {
        VehiclePart p;
        p.path = path;
        p.kind = VehiclePart::Kind::Curve;
        p.description = description;
        p.curve = &c;
        p.x_column = x_column;
        p.x_unit = x_unit;
        p.y_column = y_column;
        p.y_unit = y_unit;
        out.parts.push_back(std::move(p));
        return out.parts.back();
    }
};

bool yes() { return true; }

void always(VehicleField& f)
{
    f.always_needed = true;
    f.needed = yes;
}

const std::vector<std::string> suspension_names{"Simple", "DoubleWishbone", "McPherson", "FiveLink", "TrailingArm",
                                                "SolidAxle"};
const std::vector<std::string> layout_names{"CoilOver", "Pushrod"};
const std::vector<std::string> input_names{"RackTravel", "WheelAngle", "WheelTorque"};
const std::vector<std::string> drive_names{"RWD", "FWD", "AWD"};
const std::vector<std::string> adjuster_names{"SpringSeat", "Pushrod"};
const std::vector<std::string> coupling_names{"TorqueConverter", "Clutch", "Direct"};
const std::vector<std::string> differential_names{"Open", "Locked", "LimitedSlip"};

void add_axle(Lister& f, const std::string& a, AxleConfig& ax)
{
    const auto type_is = [&ax](SuspensionType t) { return Predicate([&ax, t] { return ax.suspension_type == t; }); };
    const Predicate dwb = type_is(SuspensionType::DoubleWishbone), strut = type_is(SuspensionType::McPherson),
                    five = type_is(SuspensionType::FiveLink), trailing = type_is(SuspensionType::TrailingArm),
                    solid = type_is(SuspensionType::SolidAxle), simple = type_is(SuspensionType::Simple);
    const Predicate bar = [&ax] { return ax.arb_links.enabled; };

    always(f.choice(a + ".suspension_type", ax.suspension_type, suspension_names));
    always(f.flag(a + ".is_steered", ax.is_steered));
    always(f.point(a + ".wheel_centre", ax.wheel_centre));
    f.optional_point(a + ".wheel_centre_right", ax.wheel_centre_right, [&ax] { return mirrored(ax.wheel_centre); });
    {
        VehicleField& k = f.number(a + ".k_spring", ax.k_spring, "N/m", Range::Positive);
        k.needed = [&ax] { return ax.spring_curve.is_zero(); };
        k.alternative = "spring_curve";
        k.replaced = [&ax] { return !ax.spring_curve.is_zero(); };
        VehicleField& c = f.number(a + ".c_damper", ax.c_damper, "N s/m", Range::NotNegative);
        c.needed = [&ax] { return ax.damper_curve.is_zero(); };
        c.alternative = "damper_curve";
        c.replaced = [&ax] { return !ax.damper_curve.is_zero(); };
    }
    f.number(a + ".spring_rest_length", ax.spring_rest_length, "m", Range::Positive).needed = simple;
    f.choice(a + ".spring_layout", ax.spring_layout, layout_names);
    f.limit(a + ".bump_travel", ax.bump_travel, "m");
    f.limit(a + ".rebound_travel", ax.rebound_travel, "m");
    f.number(a + ".top_mount_stiffness", ax.top_mount_stiffness, "N/m", Range::NotNegative);
    f.number(a + ".k_arb", ax.k_arb, "N/m", Range::NotNegative);
    f.number(a + ".c_arb", ax.c_arb, "N s/m", Range::NotNegative);
    f.flag(a + ".arb_links.enabled", ax.arb_links.enabled);
    const std::array<std::pair<const char*, Vec3*>, 3> bar_points{{{"bearing", &ax.arb_links.bearing},
                                                                   {"arm_end", &ax.arb_links.arm_end},
                                                                   {"link_lower", &ax.arb_links.link_lower}}};
    for (const auto& b : bar_points) {
        VehicleField& field = f.point(a + ".arb_links." + b.first, *b.second);
        field.needed = bar;
        field.table = a + ".arb_links";
        field.table_used = bar;
    }
    f.number(a + ".arb_links.arm_mass", ax.arb_links.arm_mass, "kg", Range::NotNegative).needed = bar;
    always(f.number(a + ".wheel_mass", ax.wheel_mass, "kg", Range::Positive));
    f.number(a + ".carrier_mass", ax.carrier_mass, "kg", Range::NotNegative);
    f.table(a + ".dwb", ax.dwb, dwb_members(), dwb, ax);
    f.right_table(a + ".dwb_right", ax.dwb_right, ax.dwb, dwb_members());
    f.table(a + ".mcpherson", ax.mcpherson, mcpherson_members(), strut, ax);
    f.right_table(a + ".mcpherson_right", ax.mcpherson_right, ax.mcpherson, mcpherson_members());
    f.table(a + ".five_link", ax.five_link, five_link_members(), five, ax);
    f.right_table(a + ".five_link_right", ax.five_link_right, ax.five_link, five_link_members());
    f.table(a + ".trailing_arm", ax.trailing_arm, trailing_arm_members(), trailing, ax);
    f.right_table(a + ".trailing_arm_right", ax.trailing_arm_right, ax.trailing_arm, trailing_arm_members());
    f.table(a + ".solid_axle", ax.solid_axle, solid_axle_members(), solid, ax);
    f.number(a + ".arm_mass", ax.arm_mass, "kg", Range::NotNegative).needed = [dwb, strut, trailing] {
        return dwb() || strut() || trailing();
    };
    f.optional_value(a + ".upper_arm_mass", ax.upper_arm_mass, "kg", Range::NotNegative, [&ax] { return ax.arm_mass; });
    f.number(a + ".upright_mass", ax.upright_mass, "kg", Range::NotNegative).needed = [simple, solid] {
        return !simple() && !solid();
    };
    f.number(a + ".axle_mass", ax.axle_mass, "kg", Range::NotNegative).needed = solid;
    f.number(a + ".rocker_mass", ax.rocker_mass, "kg", Range::NotNegative).needed = [dwb, &ax] {
        return dwb() && ax.spring_layout == SpringLayout::Pushrod;
    };
    const std::array<std::pair<const char*, std::array<ShimStack, 2>*>, 4> stacks{
        {{"camber", &ax.shims.camber},
         {"toe", &ax.shims.toe},
         {"pushrod", &ax.shims.pushrod},
         {"spring_seat", &ax.shims.spring_seat}}};
    for (const auto& s : stacks) {
        for (std::size_t side = 0; side < 2; ++side) {
            const std::string p = a + ".shims." + s.first + (side == 0 ? ".left" : ".right");
            f.number(p + ".design", (*s.second)[side].design, "m");
            f.number(p + ".setup", (*s.second)[side].setup, "m");
        }
    }
    f.number(a + ".shims.bar.design", ax.shims.bar.design, "m");
    f.number(a + ".shims.bar.setup", ax.shims.bar.setup, "m");

    f.curve(a + ".spring_curve", ax.spring_curve,
            "the spring's force against its compression from its free length, in place of k_spring", "compression",
            "m", "force", "N")
        .not_zero = true;
    f.curve(a + ".damper_curve", ax.damper_curve,
            "the damper's force against the unit's rate of extension, in place of c_damper: positive in rebound",
            "extension_rate", "m/s", "force", "N")
        .not_zero = true;
    f.curve(a + ".bump_stop", ax.bump_stop, "the bump stop's force against its own compression", "compression", "m",
            "force", "N")
        .needed = [&ax] { return std::isfinite(ax.bump_travel); };
    f.curve(a + ".rebound_stop", ax.rebound_stop, "the rebound stop's force against its own extension", "extension",
            "m", "force", "N")
        .needed = [&ax] { return std::isfinite(ax.rebound_travel); };
    VehiclePart tyre;
    tyre.path = a + ".tyre";
    tyre.kind = VehiclePart::Kind::Tyre;
    tyre.description = "the axle's tyres: a .tir file, a Magic Formula's parameters, or a simple tyre's";
    tyre.axle = &ax;
    tyre.always_needed = true;
    tyre.needed = yes;
    f.out.parts.push_back(std::move(tyre));
}

void add_powertrain(Lister& f, PowertrainParams& p)
{
    const std::string a = "powertrain";
    const Predicate converter = [&p] { return p.coupling == Coupling::TorqueConverter; };
    const Predicate clutch = [&p] { return p.coupling == Coupling::Clutch; };
    const Predicate automatic = [&p] { return p.automatic; };
    const Predicate isolator = [&p] { return p.isolator.stiffness > 0.0; };

    EngineMap& e = p.engine;
    f.number(a + ".engine.inertia", e.inertia, "kg m^2", Range::Positive).needed = yes;
    f.number(a + ".engine.idle_speed", e.idle_speed, "rad/s", Range::NotNegative).needed = yes;
    f.number(a + ".engine.redline_speed", e.redline_speed, "rad/s", Range::Positive).needed = yes;
    f.number(a + ".engine.idle_gain", e.idle_gain, "N m s", Range::NotNegative).needed = [&e] {
        return e.idle_speed > 0.0;
    };
    f.number(a + ".engine.max_power", e.max_power, "W", Range::NotNegative);
    {
        VehiclePart& full = f.curve(a + ".engine.full_load", e.full_load,
                                    "the torque at full throttle against the speed", "speed", "rad/s", "full_load",
                                    "N m");
        full.needed = yes;
        full.other_columns = {"drag"};
        VehiclePart& drag = f.curve(a + ".engine.drag", e.drag,
                                    "the torque at no throttle against the speed: negative, engine braking", "speed",
                                    "rad/s", "drag", "N m");
        drag.needed = yes;
        drag.other_columns = {"full_load"};
    }
    f.choice(a + ".coupling", p.coupling, coupling_names).needed = yes;
    f.number(a + ".converter_capacity", p.converter_capacity, "rad/s / sqrt(N m)", Range::Positive).needed = converter;
    f.number(a + ".converter_stall_ratio", p.converter_stall_ratio, "1", Range::Positive).needed = converter;
    f.number(a + ".converter_coupling_point", p.converter_coupling_point, "1", Range::PositiveFraction).needed =
        converter;
    f.number(a + ".clutch_capacity", p.clutch_capacity, "N m", Range::Positive).needed = clutch;
    f.number(a + ".clutch_slip_speed", p.clutch_slip_speed, "rad/s", Range::Positive).needed = clutch;
    f.out.lists.push_back(a + ".gear_ratios");
    for (std::size_t i = 0; i < p.gear_ratios.size(); ++i) {
        f.number(a + ".gear_ratios[" + std::to_string(i) + "]", p.gear_ratios[i], "1", Range::Positive).needed = yes;
    }
    f.number(a + ".final_drive", p.final_drive, "1", Range::Positive).needed = yes;
    f.number(a + ".efficiency", p.efficiency, "1", Range::PositiveFraction).needed = yes;
    f.flag(a + ".automatic", p.automatic).needed = yes;
    f.number(a + ".shift_up_speed", p.shift_up_speed, "rad/s", Range::Positive).needed = automatic;
    f.number(a + ".shift_down_speed", p.shift_down_speed, "rad/s", Range::NotNegative).needed = automatic;
    f.number(a + ".shift_time", p.shift_time, "s", Range::Positive).needed = automatic;
    f.choice(a + ".layout", p.layout, drive_names).needed = yes;
    f.number(a + ".front_share", p.front_share, "1", Range::Fraction).needed = [&p] {
        return p.layout == DriveLayout::AWD;
    };
    f.number(a + ".centre_viscous", p.centre_viscous, "N m s", Range::NotNegative);
    f.choice(a + ".differential", p.differential, differential_names).needed = yes;
    f.number(a + ".lsd_viscous", p.lsd_viscous, "N m s", Range::NotNegative);
    f.number(a + ".lsd_preload", p.lsd_preload, "N m", Range::NotNegative);
    f.number(a + ".lsd_ramp", p.lsd_ramp, "1", Range::NotNegative);
    f.number(a + ".lsd_slip_speed", p.lsd_slip_speed, "rad/s", Range::Positive).needed = [&p] {
        return p.differential == Differential::LimitedSlip;
    };
    f.number(a + ".input_inertia", p.input_inertia, "kg m^2", Range::NotNegative).needed = yes;
    f.number(a + ".carrier_inertia", p.carrier_inertia, "kg m^2", Range::Positive).needed = yes;
    f.number(a + ".side_gear_inertia", p.side_gear_inertia, "kg m^2", Range::Positive).needed = yes;
    f.number(a + ".spider_inertia", p.spider_inertia, "kg m^2", Range::Positive).needed = yes;
    f.number(a + ".shaft_stiffness", p.shaft_stiffness, "N m/rad", Range::Positive).needed = yes;
    f.number(a + ".shaft_damping", p.shaft_damping, "N m s/rad", Range::NotNegative).needed = yes;
    f.number(a + ".isolator.stiffness", p.isolator.stiffness, "N m/rad", Range::NotNegative);
    f.number(a + ".isolator.A", p.isolator.A, "1", Range::Positive).needed = isolator;
    f.number(a + ".isolator.beta", p.isolator.beta, "1/rad^n").needed = isolator;
    f.number(a + ".isolator.gamma", p.isolator.gamma, "1/rad^n").needed = isolator;
    f.number(a + ".isolator.n", p.isolator.n, "1", Range::Positive).needed = isolator;
}

void add_brake_system(Lister& f, BrakeSystemParams& b)
{
    const std::string a = "brake_system";
    const Predicate abs = [&b] { return b.abs; };
    f.number(a + ".max_pressure", b.max_pressure, "Pa", Range::NotNegative).needed = yes;
    f.number(a + ".response_time", b.response_time, "s", Range::Positive).needed = yes;
    f.number(a + ".front_gain", b.front_gain, "N m/Pa", Range::NotNegative).needed = yes;
    f.number(a + ".rear_gain", b.rear_gain, "N m/Pa", Range::NotNegative).needed = yes;
    f.limit(a + ".knee_pressure", b.knee_pressure, "Pa");
    f.number(a + ".rear_slope", b.rear_slope, "1", Range::NotNegative).needed = [&b] {
        return std::isfinite(b.knee_pressure);
    };
    f.flag(a + ".abs", b.abs);
    f.number(a + ".abs_release_slip", b.abs_release_slip, "1", Range::Positive).needed = abs;
    f.number(a + ".abs_apply_slip", b.abs_apply_slip, "1", Range::NotNegative).needed = abs;
    f.number(a + ".abs_min_speed", b.abs_min_speed, "m/s", Range::NotNegative).needed = abs;
    f.number(a + ".lock_time", b.lock_time, "s", Range::Positive);
}

} // namespace

std::string detail::nearest_name(const std::string& name, const std::vector<std::string>& names)
{
    std::string nearest;
    std::size_t best = std::string::npos;
    for (const std::string& other : names) {
        // The edit distance between the two.
        std::vector<std::size_t> row(other.size() + 1);
        for (std::size_t j = 0; j <= other.size(); ++j) row[j] = j;
        for (std::size_t i = 1; i <= name.size(); ++i) {
            std::size_t diagonal = row[0];
            row[0] = i;
            for (std::size_t j = 1; j <= other.size(); ++j) {
                const std::size_t up = row[j];
                const std::size_t change = name[i - 1] == other[j - 1] ? 0 : 1;
                row[j] = std::min({row[j] + 1, row[j - 1] + 1, diagonal + change});
                diagonal = up;
            }
        }
        if (row[other.size()] < best) {
            best = row[other.size()];
            nearest = other;
        }
    }
    return nearest;
}

std::string detail::parameter_fault(const ParameterInfo& info, const ParameterValue& v)
{
    if (!kind_fits(info.kind, v)) return "the value must be " + kind_name(info.kind);
    if (const Real* x = std::get_if<Real>(&v)) {
        const std::string it = "; it is " + shown(*x);
        const bool infinite_ok = info.may_be_infinite && *x > 0.0;
        if (std::isnan(*x) || (std::isinf(*x) && !infinite_ok)) {
            return "must be finite" + std::string(info.may_be_infinite ? ", or positive infinity" : "") + it;
        }
        if (std::isinf(*x)) return "";   // none
        switch (info.range) {
            case ParameterRange::Positive:
                if (!(*x > 0.0)) return "must be positive" + it;
                break;
            case ParameterRange::NotNegative:
                if (!(*x >= 0.0)) return "must not be negative" + it;
                break;
            case ParameterRange::Fraction:
                if (!(*x >= 0.0 && *x <= 1.0)) return "must be from 0 to 1" + it;
                break;
            case ParameterRange::PositiveFraction:
                if (!(*x > 0.0 && *x <= 1.0)) return "must be above 0 and at most 1" + it;
                break;
            case ParameterRange::Any:
            case ParameterRange::Direction: break;
        }
    }
    if (const Vec3* p = std::get_if<Vec3>(&v)) {
        if (!p->allFinite()) return "its three numbers must be finite";
        if (info.range == ParameterRange::Direction && !(p->norm() > 0.0)) return "a direction must not be zero";
    }
    if (info.kind == ParameterKind::Choice) {
        const std::string& s = std::get<std::string>(v);
        if (std::find(info.choices.begin(), info.choices.end(), s) == info.choices.end()) {
            std::string all;
            for (const std::string& n : info.choices) all += (all.empty() ? "" : ", ") + n;
            return "'" + s + "' is not one of " + all;
        }
    }
    return "";
}

VehicleFields detail::fields_of(VehicleTemplate& t)
{
    Lister f;
    always(f.text("name", t.name));

    ChassisConfig& c = t.chassis;
    const auto by_map = [&c](VehicleField& field) -> VehicleField& {
        field.alternative = "aero_map";
        field.replaced = [&c] { return c.aero_map != nullptr; };
        return field;
    };
    always(f.number("chassis.mass", c.mass, "kg", Range::Positive));
    {
        VehicleField& box = f.point("chassis.half_extents", c.half_extents);
        box.needed = [&c] { return !c.inertia.has_value(); };
        box.alternative = "inertia";
    }
    always(f.point("chassis.com", c.com));
    f.optional_tensor("chassis.inertia", c.inertia,
                      [&c] { return RigidBodyInertia::from_solid_box(c.mass, c.half_extents).I_com_B; });
    f.out.lists.push_back("chassis.lumped_masses");
    for (std::size_t i = 0; i < c.lumped_masses.size(); ++i) {
        LumpedMass& l = c.lumped_masses[i];
        const std::string p = "chassis.lumped_masses[" + std::to_string(i) + "]";
        always(f.text(p + ".name", l.name));
        always(f.number(p + ".mass", l.mass, "kg", Range::NotNegative));
        always(f.point(p + ".position", l.position));
        f.tensor(p + ".inertia", l.inertia);
    }
    const auto com = [&c] { return c.com; };
    const Predicate no_map = [&c] { return !c.aero_map; };
    by_map(f.number("chassis.CdA", c.CdA, "m^2", Range::NotNegative)).needed = no_map;
    by_map(f.number("chassis.ClA", c.ClA, "m^2", Range::NotNegative)).needed = no_map;
    by_map(f.optional_point("chassis.aero_cop", c.aero_cop, com));
    by_map(f.number("chassis.aero_h_ref", c.aero_h_ref, "m")).needed = [&c] {
        return !c.aero_map && c.aero_dClA_dh != 0.0;
    };
    by_map(f.number("chassis.aero_dClA_dh", c.aero_dClA_dh, "m", Range::NotNegative));
    f.optional_point("chassis.aero_reference_point", c.aero_reference_point, com);
    f.optional_point("chassis.aero_front_point", c.aero_front_point, com);
    f.optional_point("chassis.aero_rear_point", c.aero_rear_point, com);
    VehiclePart map;
    map.path = "chassis.aero_map";
    map.kind = VehiclePart::Kind::AeroMap;
    map.description = "a map of the aerodynamic forces and moments, in place of CdA and ClA";
    map.map = &c.aero_map;
    f.out.parts.push_back(std::move(map));

    add_axle(f, "front_axle", t.front_axle);
    add_axle(f, "rear_axle", t.rear_axle);

    SteeringConfig& s = t.steering;
    const Predicate column = [&s] { return s.input != SteeringInput::RackTravel; };
    f.number("steering.max_steer_angle", s.max_steer_angle, "rad", Range::Positive).needed = column;
    f.number("steering.steering_ratio", s.steering_ratio, "1", Range::Positive).needed = column;
    always(f.choice("steering.input", s.input, input_names));
    f.number("steering.column_stiffness", s.column_stiffness, "N m/rad", Range::Positive).needed = column;
    f.number("steering.column_damping", s.column_damping, "N m s/rad", Range::NotNegative).needed = column;
    f.number("steering.wheel_inertia", s.wheel_inertia, "kg m^2", Range::Positive).needed = column;
    f.number("steering.pinion_inertia", s.pinion_inertia, "kg m^2", Range::Positive).needed = column;
    f.point("steering.column_axis", s.column_axis, "1").needed = column;
    f.number("steering.stop_stiffness", s.stop_stiffness, "N/m", Range::NotNegative).needed = column;
    f.number("steering.rack_mass", s.rack_mass, "kg", Range::Positive).needed = [&t] {
        bool rack = false;
        for (const AxleConfig* ax : {&t.front_axle, &t.rear_axle}) {
            rack = rack || (ax->is_steered && ax->suspension_type != SuspensionType::Simple);
        }
        return rack;
    };
    f.optional_point("steering.rack_centre", s.rack_centre, com);

    // The simple drivetrain, unless the car has both systems that stand in
    // for it.
    DrivetrainParams& d = t.drivetrain;
    const Predicate simple = [&t] { return !(t.powertrain && t.brake_system); };
    f.number("drivetrain.engine.max_torque", d.engine.max_torque, "N m", Range::NotNegative).needed = simple;
    f.number("drivetrain.engine.idle_rpm", d.engine.idle_rpm, "rpm", Range::NotNegative).needed = simple;
    f.number("drivetrain.engine.peak_torque_rpm", d.engine.peak_torque_rpm, "rpm", Range::Positive).needed = simple;
    f.number("drivetrain.engine.redline_rpm", d.engine.redline_rpm, "rpm", Range::Positive).needed = simple;
    f.number("drivetrain.engine.idle_torque_fraction", d.engine.idle_torque_fraction, "1", Range::Fraction).needed =
        simple;
    f.number("drivetrain.engine.redline_torque_fraction", d.engine.redline_torque_fraction, "1", Range::Fraction)
        .needed = simple;
    // Read by EngineMap::from only: the simple drivetrain's engine turns with
    // the wheels, without an inertia of its own (D62).
    f.number("drivetrain.engine.inertia", d.engine.inertia, "kg m^2", Range::NotNegative);
    f.out.lists.push_back("drivetrain.gearbox.ratios");
    for (std::size_t i = 0; i < d.gearbox.ratios.size(); ++i) {
        f.number("drivetrain.gearbox.ratios[" + std::to_string(i) + "]", d.gearbox.ratios[i], "1", Range::Positive)
            .needed = simple;
    }
    f.number("drivetrain.gearbox.final_drive", d.gearbox.final_drive, "1", Range::Positive).needed = simple;
    f.number("drivetrain.gearbox.efficiency", d.gearbox.efficiency, "1", Range::PositiveFraction).needed = simple;
    f.number("drivetrain.gearbox.shift_up_rpm", d.gearbox.shift_up_rpm, "rpm", Range::Positive).needed = simple;
    f.number("drivetrain.gearbox.shift_down_rpm", d.gearbox.shift_down_rpm, "rpm", Range::NotNegative).needed = simple;
    f.number("drivetrain.brakes.max_torque", d.brakes.max_torque, "N m", Range::NotNegative).needed = simple;
    f.number("drivetrain.brakes.front_bias", d.brakes.front_bias, "1", Range::Fraction).needed = simple;
    f.choice("drivetrain.layout", d.layout, drive_names).needed = simple;
    f.number("drivetrain.front_torque_split", d.front_torque_split, "1", Range::Fraction).needed = [&t] {
        return !(t.powertrain && t.brake_system) && t.drivetrain.layout == DriveLayout::AWD;
    };

    // What the car is set up to (task 8.4): infinity for no target.
    SetupTargets& u = t.setup;
    const auto point = [&t](const AxleConfig VehicleTemplate::*axle) {
        return [&t, axle] { return Vec3((t.*axle).axle_centre().x(), 0.0, 0.0); };
    };
    f.optional_point("setup.front_point", u.front_point, point(&VehicleTemplate::front_axle));
    f.optional_point("setup.rear_point", u.rear_point, point(&VehicleTemplate::rear_axle));
    const auto none = [] { return std::numeric_limits<Real>::infinity(); };
    const auto as = [](const std::optional<Real>& left) {
        return [&left] { return left ? *left : std::numeric_limits<Real>::infinity(); };
    };
    f.optional_number("setup.ride_height_front", u.ride_height_front, "m", Range::Any, none);
    f.optional_number("setup.ride_height_rear", u.ride_height_rear, "m", Range::Any, none);
    f.optional_number("setup.roll", u.roll, "rad", Range::Any, none);
    f.optional_number("setup.cross_weight", u.cross_weight, "1", Range::PositiveFraction, none);
    f.optional_number("setup.camber_front", u.camber_front, "rad", Range::Any, none);
    f.optional_number("setup.camber_front_right", u.camber_front_right, "rad", Range::Any, as(u.camber_front));
    f.optional_number("setup.camber_rear", u.camber_rear, "rad", Range::Any, none);
    f.optional_number("setup.camber_rear_right", u.camber_rear_right, "rad", Range::Any, as(u.camber_rear));
    f.optional_number("setup.toe_front", u.toe_front, "rad", Range::Any, none);
    f.optional_number("setup.toe_front_right", u.toe_front_right, "rad", Range::Any, as(u.toe_front));
    f.optional_number("setup.toe_rear", u.toe_rear, "rad", Range::Any, none);
    f.optional_number("setup.toe_rear_right", u.toe_rear_right, "rad", Range::Any, as(u.toe_rear));
    f.choice("setup.adjuster_front", u.adjuster_front, adjuster_names).given = [&u] {
        return u.adjuster_front != RideHeightAdjuster::SpringSeat;
    };
    f.choice("setup.adjuster_rear", u.adjuster_rear, adjuster_names).given = [&u] {
        return u.adjuster_rear != RideHeightAdjuster::SpringSeat;
    };

    if (t.powertrain) add_powertrain(f, *t.powertrain);
    if (t.brake_system) add_brake_system(f, *t.brake_system);
    return std::move(f.out);
}

} // namespace mbd
