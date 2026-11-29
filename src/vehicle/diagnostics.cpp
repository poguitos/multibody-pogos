// Diagnostics of a car (plan task 8.5, decision D81): see
// mbd/vehicle/diagnostics.hpp.

#include "mbd/vehicle/diagnostics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "mbd/kernel/simulator.hpp"
#include "mbd/vehicle/parameters.hpp"

namespace mbd {

namespace {

const char* const corner_names[4] = {"FL", "FR", "RL", "RR"};
constexpr Real kToggle = 15.0 * pi / 180.0;   // an angle nearer 0 or pi than this is reported
constexpr Real kLargestTurn = 50.0;           // [rad/m]: a body turning faster per wheel travel is
constexpr Real kFall = 0.1;                   // a wheel rate lower than the design's by this share, 20 mm up, is

std::string number(Real x, int digits = 6)
{
    char b[40];
    std::snprintf(b, sizeof b, "%.*g", digits, x);
    return b;
}

Real angle_between(const Vec3& a, const Vec3& b)
{
    return std::atan2(a.cross(b).norm(), a.dot(b));
}

/// The lever of a point about an axis through `pivot`.
Vec3 lever(const Vec3& point, const Vec3& pivot, const Vec3& axis)
{
    const Vec3 u = axis.normalized(), r = point - pivot;
    return r - r.dot(u) * u;
}

/// A corner's links and angles by its hardpoints.
void geometry(const VehicleTemplate& spec, std::size_t c, CornerDiagnostics& out)
{
    const AxleConfig& ax = c < 2 ? spec.front_axle : spec.rear_axle;
    const bool right = c % 2 == 1;
    const std::size_t s = right ? 1 : 0;
    const AxleShims& shims = ax.shims;
    const auto link = [&](const std::string& name, const Vec3& a, const Vec3& b, Real change = 0.0) {
        out.links.push_back({name, (b - a).norm(), (b - a).norm() + change});
    };
    const auto angle = [&](const std::string& name, const Vec3& a, const Vec3& b) {
        out.angles.emplace_back(name, angle_between(a, b));
    };
    // A tie rod against the arm it turns the upright with about the kingpin.
    const auto steering = [&](const Vec3& inner, const Vec3& outer, const Vec3& low, const Vec3& high) {
        angle("tie rod to steering arm", outer - inner, lever(outer, low, high - low));
    };
    switch (ax.suspension_type) {
        case SuspensionType::Simple: break;
        case SuspensionType::DoubleWishbone: {
            const DwbHardpoints h = ax.dwb_points(right);
            const Vec3 kingpin = h.uca_outer - h.lca_outer;
            link("lower arm", h.lca_pivot, h.lca_outer);
            link("upper arm", h.uca_pivot, h.uca_outer, shims.camber[s].change());
            link("tie rod", h.tierod_inner, h.tierod_outer, shims.toe[s].change());
            angle("lower arm to kingpin", h.lca_outer - h.lca_pivot, kingpin);
            angle("upper arm to kingpin", h.uca_outer - h.uca_pivot, kingpin);
            steering(h.tierod_inner, h.tierod_outer, h.lca_outer, h.uca_outer);
            if (ax.spring_layout == SpringLayout::CoilOver) {
                link("spring unit", h.spring_chassis, h.spring_arm);
                angle("spring to lower arm", h.spring_arm - h.spring_chassis, lever(h.spring_arm, h.lca_pivot, h.lca_axis));
            } else {
                link("pushrod", h.pushrod_arm, h.rocker_pushrod, shims.pushrod[s].change());
                link("spring unit", h.rocker_spring, h.pushrod_spring_chassis);
                const Vec3 rod = h.rocker_pushrod - h.pushrod_arm;
                angle("pushrod to lower arm", rod, lever(h.pushrod_arm, h.lca_pivot, h.lca_axis));
                angle("pushrod to rocker", rod, lever(h.rocker_pushrod, h.rocker_pivot, h.rocker_axis));
                angle("spring to rocker", h.pushrod_spring_chassis - h.rocker_spring,
                      lever(h.rocker_spring, h.rocker_pivot, h.rocker_axis));
            }
            break;
        }
        case SuspensionType::McPherson: {
            const McPhersonHardpoints h = ax.mcpherson_points(right);
            link("lower arm", h.lca_pivot, h.lca_outer);
            const Vec3 moved = h.strut_top + Vec3(0.0, (right ? -1.0 : 1.0) * shims.camber[s].change(), 0.0);
            link("strut", h.strut_lower, h.strut_top, (moved - h.strut_lower).norm() - (h.strut_top - h.strut_lower).norm());
            link("tie rod", h.tierod_inner, h.tierod_outer, shims.toe[s].change());
            angle("lower arm to strut", h.lca_outer - h.lca_pivot, h.strut_top - h.strut_lower);
            steering(h.tierod_inner, h.tierod_outer, h.lca_outer, h.strut_top);
            break;
        }
        case SuspensionType::FiveLink: {
            const FiveLinkHardpoints h = ax.five_link_points(right);
            for (std::size_t i = 0; i < 5; ++i) {
                const Real change = i == 4 ? shims.toe[s].change() : i >= 2 ? shims.camber[s].change() : 0.0;
                link(i == 4 ? "toe link" : "link " + std::to_string(i + 1), h.inner[i], h.outer[i], change);
            }
            link("spring unit", h.spring_chassis, h.spring_upright);
            break;
        }
        case SuspensionType::TrailingArm: {
            const TrailingArmHardpoints h = ax.trailing_arm_points(right);
            link("arm", h.pivot, ax.centre(right));
            link("spring unit", h.spring_chassis, h.spring_arm);
            angle("spring to arm", h.spring_arm - h.spring_chassis, lever(h.spring_arm, h.pivot, h.axis));
            break;
        }
        case SuspensionType::SolidAxle: {
            const SolidAxleHardpoints& h = ax.solid_axle;
            link("lower link", h.lower_chassis, h.lower_axle);
            link("upper link", h.upper_chassis, h.upper_axle);
            link("Panhard rod", h.panhard_chassis, h.panhard_axle);
            link("spring unit", h.spring_chassis, h.spring_axle);
            break;
        }
    }
    if (ax.arb_links.enabled && ax.suspension_type != SuspensionType::Simple) {
        link("bar's drop link", ax.arb_links.arm_end, ax.arb_links.link_lower);
        angle("drop link to bar", ax.arb_links.link_lower - ax.arb_links.arm_end,
              lever(ax.arb_links.arm_end, ax.arb_links.bearing, Vec3::UnitY()));
    }
}

/// The path of the used table of an axle, "" when it has none.
std::string table_of(const AxleConfig& ax)
{
    switch (ax.suspension_type) {
        case SuspensionType::DoubleWishbone: return "dwb";
        case SuspensionType::McPherson: return "mcpherson";
        case SuspensionType::FiveLink: return "five_link";
        case SuspensionType::TrailingArm: return "trailing_arm";
        case SuspensionType::Simple:
        case SuspensionType::SolidAxle: return "";
    }
    return "";
}

} // namespace

Real detail::tyre_load_at(const VehicleTemplate& spec, const Vehicle& car, int axle, int side, Real travel)
{
    const AxleConfig& ax = axle == 0 ? spec.front_axle : spec.rear_axle;
    const VehicleCorner& c = car.corners[static_cast<std::size_t>(2 * axle + side)];
    const Real load = car.design_tyre_load[static_cast<std::size_t>(axle)];
    if (ax.suspension_type == SuspensionType::Simple) return load + ax.k_spring * travel;
    const TyreBody tyre = ax.tyre_body();
    TyreInput at_rest;
    at_rest.Fz = load;
    at_rest.Vcx = 0.0;
    const Real overturning = (tyre.side == TyreSide::Right ? -1.0 : 1.0) * ax.make_tyre()->evaluate(at_rest).Mx;
    const CornerMotion m = corner_motion(spec, axle, tyre.free_radius - load / tyre.vertical_stiffness, travel, side);
    // design_spring_force's equation, for the load: one corner's, or a solid
    // axle's two alike.
    Real springs = 0.0, contacts = 0.0;
    for (int i = 0; i < m.sides; ++i) {
        const std::size_t k = static_cast<std::size_t>(i);
        springs += c.spring->law(m.spring_length[k], 0.0).force * m.spring_rate[k];
        contacts += m.contact_rate[k];
    }
    const Real moments = m.sides == 2 ? overturning * (m.camber_rate[0] - m.camber_rate[1])
                                      : (side == 1 ? -overturning : overturning) * m.camber_rate[0];
    return (g_accel * m.weight_rate - springs - moments) / contacts;
}

Real detail::wheel_rate_at(const VehicleTemplate& spec, const Vehicle& car, int axle, int side, Real travel)
{
    const AxleConfig& ax = axle == 0 ? spec.front_axle : spec.rear_axle;
    if (ax.suspension_type == SuspensionType::Simple) return ax.k_spring;
    // Five points over 2 mm: the error is h^4 / 30 times the fifth derivative,
    // far below the sixth digit on any suspension.
    const Real h = 2e-3;
    const auto F = [&](Real z) { return tyre_load_at(spec, car, axle, side, travel + z); };
    const Real slope = (F(-2.0 * h) - 8.0 * F(-h) + 8.0 * F(h) - F(2.0 * h)) / (12.0 * h);
    const TyreBody tyre = ax.tyre_body();
    const Real load = car.design_tyre_load[static_cast<std::size_t>(axle)];
    const CornerMotion m = corner_motion(spec, axle, tyre.free_radius - load / tyre.vertical_stiffness, travel, side);
    Real contact = 0.0;
    for (int i = 0; i < m.sides; ++i) contact += m.contact_rate[static_cast<std::size_t>(i)] / m.sides;
    return slope / contact;
}

VehicleDiagnostics diagnose(const VehicleTemplate& spec)
{
    VehicleDiagnostics d;
    d.name = spec.name;

    // --- The model at rest, as set up ---
    kernel::System sys;
    const Vehicle car = build_vehicle(sys, spec, ModelOptions::rolling_chassis());
    kernel::Simulator sim(sys);
    car.place(sim);
    d.model = kernel::validate(sys, sim.q, sim.time);
    d.mass = mass_report(sim, car);
    (void)sim.acceleration(sim.q, sim.v, sim.time);
    std::array<Real, 4> load{};
    for (std::size_t c = 0; c < 4; ++c) load[c] = car.corners[c].tire->get_vertical_force();

    // The chassis's six, a travel and a spin a wheel; a column's pinion with
    // the rack, and its steering wheel when only a torque holds it.
    d.expected_freedoms = 14;
    if (car.column.pinion_body > 0) d.expected_freedoms += spec.steering.input == SteeringInput::WheelTorque ? 2 : 1;
    if (d.model.degrees_of_freedom != d.expected_freedoms) {
        d.warnings.push_back("MBD-V015: the model has " + std::to_string(d.model.degrees_of_freedom)
                             + " degrees of freedom where its suspensions and its steering give "
                             + std::to_string(d.expected_freedoms)
                             + ": links that do not hold what they should, or that hold it twice");
    }
    // The kernel's own, with their codes.
    for (const std::vector<std::string>* m : {&d.model.errors, &d.model.warnings}) {
        d.warnings.insert(d.warnings.end(), m->begin(), m->end());
    }

    // --- The corners, at the design position ---
    VehicleTemplate design = spec;
    design.front_axle.shims = design.front_axle.shims.at_design();
    design.rear_axle.shims = design.rear_axle.shims.at_design();
    kernel::System design_sys;
    const Vehicle design_car = build_vehicle(design_sys, design, ModelOptions::rolling_chassis());
    for (std::size_t c = 0; c < 4; ++c) {
        CornerDiagnostics& k = d.corners[c];
        const int axle = static_cast<int>(c / 2), side = static_cast<int>(c % 2);
        const AxleConfig& ax = axle == 0 ? design.front_axle : design.rear_axle;
        const std::string where = std::string(corner_names[c]) + ": ";
        k.name = corner_names[c];
        geometry(spec, c, k);
        k.sprung_mass = d.mass.sprung[c];
        k.unsprung_mass = d.mass.unsprung[c];
        const TyreBody tyre = ax.tyre_body();
        Real damping = ax.damper_curve.is_zero() ? ax.c_damper : ax.damper_curve.slope(0.0);
        if (ax.suspension_type == SuspensionType::Simple) {
            k.motion_ratio = 1.0;
            k.wheel_rate = {{ax.k_spring, ax.k_spring, ax.k_spring}};
        } else {
            const Real radius =
                tyre.free_radius - design_car.design_tyre_load[static_cast<std::size_t>(axle)] / tyre.vertical_stiffness;
            const detail::CornerMotion m = detail::corner_motion(design, axle, radius, 0.0, side);
            const std::size_t i = m.sides == 2 ? static_cast<std::size_t>(side) : 0;
            k.motion_ratio = -m.spring_rate[i];
            k.largest_turn = m.largest_turn;
            damping *= m.spring_rate[i] * m.spring_rate[i] / (m.contact_rate[i] * m.contact_rate[i]);
            for (std::size_t j = 0; j < 3; ++j) {
                const Real z = (static_cast<Real>(j) - 1.0) * 0.020;
                try {
                    k.wheel_rate[j] = detail::wheel_rate_at(design, design_car, axle, side, z);
                } catch (const MbdError& e) {
                    k.wheel_rate[j] = std::nan("");
                    d.warnings.push_back("MBD-V016: " + where + "the corner does not move to a wheel travel of "
                                         + number(1000.0 * z) + " mm: " + e.what());
                    continue;
                }
                if (!(k.wheel_rate[j] > 0.0)) {
                    d.warnings.push_back("MBD-V014: " + where + "the wheel rate at a travel of " + number(1000.0 * z)
                                         + " mm is " + number(k.wheel_rate[j])
                                         + " N/m: the spring does not hold the corner there (its ratio falls faster than its "
                                           "force rises)");
                }
            }
            if (k.wheel_rate[1] > 0.0 && k.wheel_rate[2] < (1.0 - kFall) * k.wheel_rate[1]) {
                d.warnings.push_back("MBD-V014: " + where + "the wheel rate falls in bump, from " + number(k.wheel_rate[1])
                                     + " to " + number(k.wheel_rate[2]) + " N/m over 20 mm");
            }
            if (k.largest_turn > kLargestTurn) {
                d.warnings.push_back("MBD-V016: " + where + "a body of the corner turns by " + number(k.largest_turn)
                                     + " rad per metre of wheel travel: near a toggle");
            }
        }
        for (const auto& [name, angle] : k.angles) {
            if (angle < kToggle || angle > pi - kToggle) {
                d.warnings.push_back("MBD-V016: " + where + name + ": " + number(angle * 180.0 / pi, 4)
                                     + " degrees: near a toggle, where the one no longer turns the other");
            }
        }
        const Real rate = k.wheel_rate[1], kt = tyre.vertical_stiffness;
        if (rate > 0.0 && k.sprung_mass > 0.0) {
            k.ride_frequency = std::sqrt(rate * kt / (rate + kt) / k.sprung_mass) / (2.0 * pi);
            k.ride_damping = damping / (2.0 * std::sqrt(rate * k.sprung_mass));
        }
        if (k.unsprung_mass > 0.0 && rate + kt > 0.0) {
            k.hop_frequency = std::sqrt((rate + kt) / k.unsprung_mass) / (2.0 * pi);
        }
        if (!(k.sprung_mass > 0.0) || !(load[c] > 0.0)) {
            d.warnings.push_back("MBD-V017: " + where + "carries " + number(load[c]) + " N at rest and a sprung mass of "
                                 + number(k.sprung_mass) + " kg: the car does not stand on this wheel");
        }
    }

    // --- The sides ---
    for (int a = 0; a < 2; ++a) {
        const std::string axle = a == 0 ? "front_axle" : "rear_axle";
        const AxleConfig& ax = a == 0 ? spec.front_axle : spec.rear_axle;
        const auto differ = [&](const std::string& name, const Vec3& left, const Vec3& right) {
            const Real e = (mirrored(left) - right).norm();
            if (e > 1e-9) d.asymmetry.emplace_back(name, e);
        };
        if (ax.wheel_centre_right) differ(axle + ".wheel_centre_right", ax.centre(false), ax.centre(true));
        const std::string table = table_of(ax);
        if (!table.empty() && ax.right_given()) {
            const std::string left = axle + "." + table + ".", right = axle + "." + table + "_right.";
            for (const ParameterInfo& p : parameters(spec)) {
                if (p.path.rfind(left, 0) != 0) continue;
                const std::string point = p.path.substr(left.size());
                differ(right + point, std::get<Vec3>(get_parameter(spec, p.path)),
                       std::get<Vec3>(get_parameter(spec, right + point)));
            }
        }
        const std::array<std::pair<const char*, const std::array<ShimStack, 2>*>, 4> stacks{
            {{"camber", &ax.shims.camber},
             {"toe", &ax.shims.toe},
             {"pushrod", &ax.shims.pushrod},
             {"spring_seat", &ax.shims.spring_seat}}};
        for (const auto& s : stacks) {
            const Real e = std::abs((*s.second)[0].change() - (*s.second)[1].change());
            if (e > 1e-9) d.asymmetry.emplace_back(axle + ".shims." + s.first, e);
        }
        const std::size_t l = static_cast<std::size_t>(2 * a);
        const Real e = std::abs(load[l] - load[l + 1]);
        if (e > 0.1) d.asymmetry.emplace_back(axle + ": the tyres' loads at rest [N]", e);
    }
    if (std::abs(d.mass.centre_of_mass.y()) > 1e-9) {
        d.asymmetry.emplace_back("centre of mass off the centre line", std::abs(d.mass.centre_of_mass.y()));
    }
    return d;
}

std::ostream& operator<<(std::ostream& os, const VehicleDiagnostics& d)
{
    char b[240];
    const auto line = [&](const char* format, auto... x) {
        std::snprintf(b, sizeof b, format, x...);
        os << b << "\n";
    };
    os << "Diagnostics of " << d.name << "\n";
    for (const std::string& w : d.warnings) os << "  WARNING " << w << "\n";
    if (d.warnings.empty()) os << "  no warnings\n";
    line("  bodies %d, velocities %d, constraint equations %d (%d redundant), degrees of freedom %d (expected %d)",
         d.model.bodies, d.model.velocities, d.model.constraint_equations, d.model.redundant_equations,
         d.model.degrees_of_freedom, d.expected_freedoms);
    os << d.mass;
    line("  %-30s %12s %12s %12s %12s", "corner", "FL", "FR", "RL", "RR");
    const auto row = [&](const char* name, auto value) {
        line("  %-30s %12.4f %12.4f %12.4f %12.4f", name, value(d.corners[0]), value(d.corners[1]), value(d.corners[2]),
             value(d.corners[3]));
    };
    row("motion ratio", [](const CornerDiagnostics& c) { return c.motion_ratio; });
    row("wheel rate at -20 mm [N/mm]", [](const CornerDiagnostics& c) { return 1e-3 * c.wheel_rate[0]; });
    row("wheel rate [N/mm]", [](const CornerDiagnostics& c) { return 1e-3 * c.wheel_rate[1]; });
    row("wheel rate at +20 mm [N/mm]", [](const CornerDiagnostics& c) { return 1e-3 * c.wheel_rate[2]; });
    row("sprung mass [kg]", [](const CornerDiagnostics& c) { return c.sprung_mass; });
    row("unsprung mass [kg]", [](const CornerDiagnostics& c) { return c.unsprung_mass; });
    row("ride frequency [Hz]", [](const CornerDiagnostics& c) { return c.ride_frequency; });
    row("ride damping, of critical", [](const CornerDiagnostics& c) { return c.ride_damping; });
    row("wheel hop frequency [Hz]", [](const CornerDiagnostics& c) { return c.hop_frequency; });
    row("largest turn [rad/m]", [](const CornerDiagnostics& c) { return c.largest_turn; });
    for (std::size_t a = 0; a < 2; ++a) {
        const CornerDiagnostics &l = d.corners[2 * a], &r = d.corners[2 * a + 1];
        if (l.links.empty()) continue;
        line("  %-30s %12s %12s   as set up: %9s %12s", a == 0 ? "front links [mm]" : "rear links [mm]", l.name.c_str(),
             r.name.c_str(), l.name.c_str(), r.name.c_str());
        for (std::size_t i = 0; i < l.links.size(); ++i) {
            line("    %-28s %12.3f %12.3f   %20.3f %12.3f", l.links[i].name.c_str(), 1e3 * l.links[i].length,
                 1e3 * r.links[i].length, 1e3 * l.links[i].setup, 1e3 * r.links[i].setup);
        }
        for (std::size_t i = 0; i < l.angles.size(); ++i) {
            line("    %-28s %12.2f %12.2f   degrees", l.angles[i].first.c_str(), l.angles[i].second * 180.0 / pi,
                 r.angles[i].second * 180.0 / pi);
        }
    }
    if (d.asymmetry.empty()) {
        os << "  left and right are mirror images\n";
    } else {
        os << "  left and right differ:\n";
        for (const auto& a : d.asymmetry) line("    %-44s %12.6g", a.first.c_str(), a.second);
    }
    return os;
}

} // namespace mbd
