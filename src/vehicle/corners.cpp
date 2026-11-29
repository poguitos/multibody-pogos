// The linkage corners of the vehicle template (plan task 7.6, decision D67):
// their mechanisms, the anti-roll bar on drop links, their motion at the
// design position, and the spring units set from it by virtual work.

#include <algorithm>
#include <cmath>
#include <string>

#include "mbd/analysis/position_kinematics.hpp"
#include "mbd/kernel/algorithms.hpp"
#include "mbd/kernel/forces.hpp"
#include "mbd/vehicle/axes.hpp"
#include "mbd/vehicle/suspension/mass.hpp"
#include "mbd/vehicle/vehicle.hpp"

namespace mbd {

namespace {

kernel::Marker at(BodyIndex body, const Vec3& point) { return kernel::Marker{body, Transform3::FromTranslation(point)}; }

/// The mass one axle adds to the chassis's (VehicleTemplate::total_mass).
Real axle_mass_of(const AxleConfig& ax, Real rack_mass)
{
    Real m = 2.0 * ax.wheel_mass;
    switch (ax.suspension_type) {
        case SuspensionType::Simple: return m + 2.0 * ax.carrier_mass;
        case SuspensionType::DoubleWishbone:
            m += 2.0 * (ax.arm_mass + ax.upper_arm_mass.value_or(ax.arm_mass) + ax.upright_mass);
            if (ax.spring_layout == SpringLayout::Pushrod) m += 2.0 * ax.rocker_mass;
            break;
        case SuspensionType::McPherson: m += 2.0 * (ax.arm_mass + ax.upright_mass); break;
        case SuspensionType::FiveLink: m += 2.0 * ax.upright_mass; break;
        case SuspensionType::TrailingArm: m += 2.0 * (ax.arm_mass + ax.upright_mass); break;
        case SuspensionType::SolidAxle: m += ax.axle_mass; break;
    }
    if (ax.arb_links.enabled) m += 2.0 * ax.arb_links.arm_mass;
    if (ax.is_steered) m += rack_mass;
    return m;
}

} // namespace

VehicleTemplate& VehicleTemplate::translate(const Vec3& d)
{
    front_axle.move_to(front_axle.wheel_centre + d);
    rear_axle.move_to(rear_axle.wheel_centre + d);
    chassis.com += d;
    for (LumpedMass& l : chassis.lumped_masses) l.position += d;
    for (std::optional<Vec3>* p : {&chassis.aero_cop, &chassis.aero_reference_point, &chassis.aero_front_point,
                                   &chassis.aero_rear_point, &steering.rack_centre, &setup.front_point,
                                   &setup.rear_point}) {
        if (*p) **p += d;
    }
    return *this;
}

Real VehicleTemplate::total_mass() const
{
    Real lumped = 0.0;
    for (const LumpedMass& l : chassis.lumped_masses) lumped += l.mass;
    return chassis.mass + lumped + axle_mass_of(front_axle, steering.rack_mass)
         + axle_mass_of(rear_axle, steering.rack_mass);
}

// ============================================================================
// Hardpoint tables (task 8.1): moved, mirrored, resolved by side
// ============================================================================

DwbHardpoints DwbHardpoints::translated(const Vec3& d) const
{
    DwbHardpoints h = *this;
    for (Vec3* v : {&h.lca_pivot, &h.lca_outer, &h.uca_pivot, &h.uca_outer, &h.tierod_inner, &h.tierod_outer,
                    &h.spring_chassis, &h.spring_arm, &h.pushrod_arm, &h.rocker_pivot, &h.rocker_pushrod,
                    &h.rocker_spring, &h.pushrod_spring_chassis}) {
        *v += d;
    }
    return h;
}

DwbHardpoints DwbHardpoints::mirrored() const
{
    DwbHardpoints h = *this;
    for (Vec3* v : {&h.lca_pivot, &h.lca_outer, &h.uca_pivot, &h.uca_outer, &h.tierod_inner, &h.tierod_outer,
                    &h.lca_axis, &h.uca_axis, &h.spring_chassis, &h.spring_arm, &h.pushrod_arm, &h.rocker_pivot,
                    &h.rocker_axis, &h.rocker_pushrod, &h.rocker_spring, &h.pushrod_spring_chassis}) {
        *v = mbd::mirrored(*v);
    }
    return h;
}

McPhersonHardpoints McPhersonHardpoints::translated(const Vec3& d) const
{
    McPhersonHardpoints h = *this;
    for (Vec3* v : {&h.lca_pivot, &h.lca_outer, &h.strut_top, &h.strut_lower, &h.tierod_inner, &h.tierod_outer}) *v += d;
    return h;
}

McPhersonHardpoints McPhersonHardpoints::mirrored() const
{
    McPhersonHardpoints h = *this;
    for (Vec3* v : {&h.lca_pivot, &h.lca_outer, &h.strut_top, &h.strut_lower, &h.tierod_inner, &h.tierod_outer,
                    &h.arm_axis}) {
        *v = mbd::mirrored(*v);
    }
    return h;
}

FiveLinkHardpoints FiveLinkHardpoints::translated(const Vec3& d) const
{
    FiveLinkHardpoints h = *this;
    for (std::size_t i = 0; i < 5; ++i) {
        h.inner[i] += d;
        h.outer[i] += d;
    }
    h.spring_chassis += d;
    h.spring_upright += d;
    return h;
}

FiveLinkHardpoints FiveLinkHardpoints::mirrored() const
{
    FiveLinkHardpoints h = *this;
    for (std::size_t i = 0; i < 5; ++i) {
        h.inner[i] = mbd::mirrored(h.inner[i]);
        h.outer[i] = mbd::mirrored(h.outer[i]);
    }
    h.spring_chassis = mbd::mirrored(h.spring_chassis);
    h.spring_upright = mbd::mirrored(h.spring_upright);
    return h;
}

TrailingArmHardpoints TrailingArmHardpoints::translated(const Vec3& d) const
{
    TrailingArmHardpoints h = *this;
    for (Vec3* v : {&h.pivot, &h.spring_chassis, &h.spring_arm}) *v += d;
    return h;
}

TrailingArmHardpoints TrailingArmHardpoints::mirrored() const
{
    TrailingArmHardpoints h = *this;
    for (Vec3* v : {&h.pivot, &h.axis, &h.spring_chassis, &h.spring_arm}) *v = mbd::mirrored(*v);
    return h;
}

SolidAxleHardpoints SolidAxleHardpoints::translated(const Vec3& d) const
{
    SolidAxleHardpoints h = *this;
    for (Vec3* v : {&h.lower_chassis, &h.lower_axle, &h.upper_chassis, &h.upper_axle, &h.panhard_chassis,
                    &h.panhard_axle, &h.spring_chassis, &h.spring_axle}) {
        *v += d;
    }
    return h;
}

AntiRollBarLinks AntiRollBarLinks::translated(const Vec3& d) const
{
    AntiRollBarLinks b = *this;
    for (Vec3* v : {&b.bearing, &b.arm_end, &b.link_lower}) *v += d;
    return b;
}

namespace {

template <class Table>
Table on_side(const Table& left, const std::optional<Table>& right_table, bool right)
{
    if (!right) return left;
    return right_table ? *right_table : left.mirrored();
}

} // namespace

Vec3 AxleConfig::centre(bool right) const
{
    if (!right) return wheel_centre;
    return wheel_centre_right ? *wheel_centre_right : mbd::mirrored(wheel_centre);
}

DwbHardpoints AxleConfig::dwb_points(bool right) const { return on_side(dwb, dwb_right, right); }
McPhersonHardpoints AxleConfig::mcpherson_points(bool right) const { return on_side(mcpherson, mcpherson_right, right); }
FiveLinkHardpoints AxleConfig::five_link_points(bool right) const { return on_side(five_link, five_link_right, right); }
TrailingArmHardpoints AxleConfig::trailing_arm_points(bool right) const
{
    return on_side(trailing_arm, trailing_arm_right, right);
}

AxleConfig& AxleConfig::move_to(const Vec3& wc)
{
    const Vec3 d = wc - wheel_centre;
    wheel_centre = wc;
    if (wheel_centre_right) *wheel_centre_right += d;
    dwb = dwb.translated(d);
    mcpherson = mcpherson.translated(d);
    five_link = five_link.translated(d);
    trailing_arm = trailing_arm.translated(d);
    solid_axle = solid_axle.translated(d);
    arb_links = arb_links.translated(d);
    if (dwb_right) dwb_right = dwb_right->translated(d);
    if (mcpherson_right) mcpherson_right = mcpherson_right->translated(d);
    if (five_link_right) five_link_right = five_link_right->translated(d);
    if (trailing_arm_right) trailing_arm_right = trailing_arm_right->translated(d);
    return *this;
}

// ============================================================================
// Hardpoints of a corner
// ============================================================================

DoubleWishboneParams detail::make_dwb_params_for_corner(const AxleConfig& ax, bool right)
{
    const DwbHardpoints h = ax.dwb_points(right);
    DoubleWishboneParams p;
    p.wheel_center = ax.centre(right);
    p.lca_pivot = h.lca_pivot;
    p.lca_outer = h.lca_outer;
    p.uca_pivot = h.uca_pivot;
    p.uca_outer = h.uca_outer;
    p.tierod_inner = h.tierod_inner;
    p.tierod_outer = h.tierod_outer;
    p.lca_axis = h.lca_axis;
    p.uca_axis = h.uca_axis;
    p.lca_mass = ax.arm_mass;
    p.uca_mass = ax.upper_arm_mass.value_or(ax.arm_mass);
    p.upright_mass = ax.upright_mass;
    p.upper_arm_change = ax.shims.camber[right ? 1 : 0].change();
    p.tierod_change = ax.shims.toe[right ? 1 : 0].change();
    return p;
}

McPhersonParams detail::make_mcpherson_params_for_corner(const AxleConfig& ax, bool right)
{
    const McPhersonHardpoints h = ax.mcpherson_points(right);
    McPhersonParams p;
    p.wheel_center = ax.centre(right);
    p.lca_pivot = h.lca_pivot;
    p.lca_outer = h.lca_outer;
    p.strut_top_mount = h.strut_top;
    p.strut_lower = h.strut_lower;
    p.tierod_inner = h.tierod_inner;
    p.tierod_outer = h.tierod_outer;
    p.arm_axis = h.arm_axis;
    p.arm_mass = ax.arm_mass;
    p.upright_mass = ax.upright_mass;
    p.top_mount_change = Vec3(0.0, (right ? -1.0 : 1.0) * ax.shims.camber[right ? 1 : 0].change(), 0.0);
    p.tierod_change = ax.shims.toe[right ? 1 : 0].change();
    return p;
}

MultilinkParams detail::make_five_link_params_for_corner(const AxleConfig& ax, bool right)
{
    const FiveLinkHardpoints h = ax.five_link_points(right);
    MultilinkParams p;
    p.wheel_center = ax.centre(right);
    for (std::size_t i = 0; i < 5; ++i) {
        p.inner[i] = h.inner[i];
        p.outer[i] = h.outer[i];
    }
    p.upright_mass = ax.upright_mass;
    p.length_change[2] = p.length_change[3] = ax.shims.camber[right ? 1 : 0].change();   // the upper links
    p.length_change[4] = ax.shims.toe[right ? 1 : 0].change();                           // the toe link
    return p;
}

TrailingArmParams detail::make_trailing_arm_params_for_corner(const AxleConfig& ax, bool right)
{
    const TrailingArmHardpoints h = ax.trailing_arm_points(right);
    TrailingArmParams p;
    p.wheel_center = ax.centre(right);
    p.pivot = h.pivot;
    p.axis = h.axis;   // the mirrored hinge line on the right
    p.arm_mass = ax.arm_mass;
    p.hub_mass = ax.upright_mass;
    return p;
}

SolidAxleParams detail::make_solid_axle_params(const AxleConfig& ax)
{
    const SolidAxleHardpoints& h = ax.solid_axle;
    SolidAxleParams p;
    // Its wheels are mirror images: its one table holds both sides.
    p.axle_center = Vec3(ax.wheel_centre.x(), 0.0, ax.wheel_centre.z());
    p.half_track = ax.wheel_centre.y();
    p.lower_chassis[0] = h.lower_chassis;
    p.lower_axle[0] = h.lower_axle;
    p.lower_chassis[1] = mbd::mirrored(h.lower_chassis);
    p.lower_axle[1] = mbd::mirrored(h.lower_axle);
    p.upper_chassis = h.upper_chassis;
    p.upper_axle = h.upper_axle;
    p.panhard_chassis = h.panhard_chassis;
    p.panhard_axle = h.panhard_axle;
    p.axle_mass = ax.axle_mass;
    return p;
}

// ============================================================================
// Mechanisms
// ============================================================================

void detail::check_adjustments(const AxleConfig& ax, const char* where)
{
    const auto set = [](const std::array<ShimStack, 2>& s) { return s[0].change() != 0.0 || s[1].change() != 0.0; };
    const bool linkage = ax.suspension_type == SuspensionType::DoubleWishbone
                      || ax.suspension_type == SuspensionType::McPherson
                      || ax.suspension_type == SuspensionType::FiveLink;
    MBD_THROW_IF(!linkage && set(ax.shims.camber),
                 std::string("MBD-V013: ") + where + ": a camber adjustment (shims.camber) is for a double wishbone, a "
                 "McPherson strut or a five-link");
    MBD_THROW_IF(!linkage && set(ax.shims.toe),
                 std::string("MBD-V013: ") + where + ": a toe adjustment (shims.toe) is for a double wishbone, a "
                 "McPherson strut or a five-link");
    MBD_THROW_IF((ax.suspension_type != SuspensionType::DoubleWishbone || ax.spring_layout != SpringLayout::Pushrod)
                     && set(ax.shims.pushrod),
                 std::string("MBD-V013: ") + where + ": a pushrod adjustment (shims.pushrod) is for a double wishbone "
                 "with a pushrod");
}

namespace {

void check_layout(const AxleConfig& ax, const char* where)
{
    detail::check_adjustments(ax, where);
    MBD_THROW_IF(ax.spring_layout == SpringLayout::Pushrod && ax.suspension_type != SuspensionType::DoubleWishbone,
                 std::string("MBD-V002: ") + where + ": a pushrod (SpringLayout::Pushrod) is for a double wishbone");
}

} // namespace

VehicleCorner detail::build_linkage_corner(kernel::System& sys, BodyIndex chassis, const AxleConfig& ax, bool right,
                                          BodyIndex tierod_body, const std::string& name)
{
    using namespace kernel;
    check_layout(ax, "build_linkage_corner");
    const Vec3 wc = ax.centre(right);
    VehicleCorner ch;
    ch.type = ax.suspension_type;
    const char* lr = right ? "_R" : "_L";
    std::string wheel_name;
    switch (ax.suspension_type) {
        case SuspensionType::DoubleWishbone: {
            const auto p = make_dwb_params_for_corner(ax, right);
            const auto dwb = build_double_wishbone_corner_dynamic(sys, chassis, p, tierod_body);
            ch.lca_body = dwb.lca_body;
            ch.uca_body = dwb.uca_body;
            ch.upright_body = dwb.upright_body;
            ch.tierod_constraint_idx = dwb.tierod_constraint_idx;
            ch.arb_link_body = dwb.lca_body;
            ch.arb_link_origin = p.lca_pivot;
            const DwbHardpoints h = ax.dwb_points(right);
            if (ax.spring_layout == SpringLayout::CoilOver) {
                // From the chassis to the lower arm, whose frame is at its pivot.
                ch.spring_end1 = at(chassis, h.spring_chassis);
                ch.spring_end2 = at(dwb.lca_body, h.spring_arm - p.lca_pivot);
            } else {
                // The rocker on a hinge on the chassis, its frame at its pivot
                // with the chassis's axes at the reference; the pushrod a
                // distance from the lower arm to it; the unit from the rocker
                // to the chassis.
                const Vec3 pivot = h.rocker_pivot;
                const Vec3 axis = h.rocker_axis;
                const Vec3 rod_arm = h.pushrod_arm;
                const Vec3 rod_rocker = h.rocker_pushrod;
                const Vec3 unit_rocker = h.rocker_spring;
                MBD_THROW_IF(!(axis.norm() > 0.0), "MBD-V002: build_linkage_corner: the rocker's axis is zero");
                const Mat3 R = detail::rotation_align_z_to(axis);
                ch.rocker_body = sys.model.add_body(
                    chassis, std::make_shared<RevoluteJointModel>(), Transform3(R, pivot), Transform3::FromRotation(R),
                    lumped_inertia(ax.rocker_mass, {Vec3::Zero(), rod_rocker - pivot, unit_rocker - pivot}),
                    name + lr + "_rocker");
                sys.constraints.push_back(std::make_shared<Distance>(at(dwb.lca_body, rod_arm - p.lca_pivot),
                                                                    at(ch.rocker_body, rod_rocker - pivot),
                                                                    (rod_rocker - rod_arm).norm()
                                                                        + ax.shims.pushrod[right ? 1 : 0].change()));
                ch.spring_end1 = at(chassis, h.pushrod_spring_chassis);
                ch.spring_end2 = at(ch.rocker_body, unit_rocker - pivot);
            }
            wheel_name = right ? "dwb_wheel_R" : "dwb_wheel_L";
            break;
        }
        case SuspensionType::McPherson: {
            const auto p = make_mcpherson_params_for_corner(ax, right);
            const auto mc = build_mcpherson_corner_dynamic(sys, chassis, p, tierod_body);
            ch.lca_body = mc.lca_body;
            ch.upright_body = mc.upright_body;
            ch.tierod_constraint_idx = mc.tierod_constraint_idx;
            ch.arb_link_body = mc.lca_body;
            ch.arb_link_origin = p.lca_pivot;
            // Along the strut: from the top mount to its lower mount on the upright.
            ch.spring_end1 = at(chassis, p.strut_top_mount + p.top_mount_change);
            ch.spring_end2 = at(mc.upright_body, p.strut_lower - p.wheel_center);
            wheel_name = right ? "mcpherson_wheel_R" : "mcpherson_wheel_L";
            break;
        }
        case SuspensionType::FiveLink: {
            const auto p = make_five_link_params_for_corner(ax, right);
            const auto ml = build_multilink_corner_dynamic(sys, chassis, p, tierod_body);
            const FiveLinkHardpoints h = ax.five_link_points(right);
            ch.upright_body = ml.upright_body;
            ch.tierod_constraint_idx = ml.link_constraint_indices[4];
            ch.arb_link_body = ml.upright_body;
            ch.arb_link_origin = wc;
            // The upright's frame is at the wheel centre with the chassis's axes.
            ch.spring_end1 = at(chassis, h.spring_chassis);
            ch.spring_end2 = at(ml.upright_body, h.spring_upright - wc);
            wheel_name = right ? "five_link_wheel_R" : "five_link_wheel_L";
            break;
        }
        case SuspensionType::TrailingArm: {
            MBD_THROW_IF(ax.is_steered, "MBD-V002: build_linkage_corner: a trailing arm cannot be steered");
            const auto p = make_trailing_arm_params_for_corner(ax, right);
            const auto ta = build_trailing_arm_corner(sys, chassis, p);
            const TrailingArmHardpoints h = ax.trailing_arm_points(right);
            ch.upright_body = ta.arm_body;
            ch.arb_link_body = ta.arm_body;
            ch.arb_link_origin = wc;
            // The arm's frame is at the wheel centre with the chassis's axes.
            ch.spring_end1 = at(chassis, h.spring_chassis);
            ch.spring_end2 = at(ta.arm_body, h.spring_arm - wc);
            wheel_name = right ? "trailing_arm_wheel_R" : "trailing_arm_wheel_L";
            break;
        }
        default:
            MBD_THROW_IF(true, "MBD-V002: build_linkage_corner: a simple corner or a solid axle is not a linkage corner");
    }
    ch.wheel_body = add_wheel(sys.model, ch.upright_body, Vec3::Zero(), ax.wheel_mass, ax.tyre_body().free_radius,
                              wheel_name);
    ch.on_rack = tierod_body != chassis && ax.suspension_type != SuspensionType::TrailingArm;
    return ch;
}

std::array<VehicleCorner, 2> detail::build_solid_axle_corners(kernel::System& sys, BodyIndex chassis,
                                                             const AxleConfig& ax, const std::string& name)
{
    MBD_THROW_IF(ax.is_steered, "MBD-V002: build_solid_axle_corners: a solid axle cannot be steered");
    MBD_THROW_IF(ax.wheel_centre_right,
                 "MBD-V002: build_solid_axle_corners: a solid axle's wheels are mirror images; it has no right wheel "
                 "centre of its own (wheel_centre_right)");
    check_layout(ax, "build_solid_axle_corners");
    const SolidAxleParams p = make_solid_axle_params(ax);
    const SolidAxle a = build_solid_axle(sys, chassis, p);
    std::array<VehicleCorner, 2> out;
    for (std::size_t s = 0; s < 2; ++s) {
        const bool right = s == 1;
        VehicleCorner& c = out[s];
        c.type = SuspensionType::SolidAxle;
        c.upright_body = a.axle_body;
        c.arb_link_body = a.axle_body;
        c.arb_link_origin = p.axle_center;
        c.wheel_center_in_upright = Vec3(0.0, right ? -p.half_track : p.half_track, 0.0);
        c.wheel_body = add_wheel(sys.model, a.axle_body, c.wheel_center_in_upright, ax.wheel_mass,
                                 ax.tyre_body().free_radius, name + (right ? "_wheel_R" : "_wheel_L"));
        // The axle's frame is at its centre with the chassis's axes.
        const Vec3 spring_chassis = right ? mbd::mirrored(ax.solid_axle.spring_chassis) : ax.solid_axle.spring_chassis;
        const Vec3 spring_axle = right ? mbd::mirrored(ax.solid_axle.spring_axle) : ax.solid_axle.spring_axle;
        c.spring_end1 = at(chassis, spring_chassis);
        c.spring_end2 = at(a.axle_body, spring_axle - p.axle_center);
    }
    return out;
}

void detail::build_anti_roll_bar_half(kernel::System& sys, BodyIndex chassis, const AxleConfig& ax,
                                      VehicleCorner& corner, bool right)
{
    using namespace kernel;
    const AntiRollBarLinks& b = ax.arb_links;
    auto point = [&](const Vec3& left) { return right ? mbd::mirrored(left) : left; };
    const Vec3 bearing = point(b.bearing);
    const Vec3 arm_end = point(b.arm_end);
    const Vec3 lower = point(b.link_lower);
    // Both halves turn about +Y (the joint's Z onto it), so that the bar's
    // twist is the difference of their angles.
    const Mat3 R = rotation_align_z_to(Vec3::UnitY());
    corner.arb_half_body = sys.model.add_body(chassis, std::make_shared<RevoluteJointModel>(), Transform3(R, bearing),
                                              Transform3::FromRotation(R),
                                              rod_inertia(b.arm_mass, Vec3::Zero(), arm_end - bearing),
                                              right ? "arb_half_R" : "arb_half_L");
    sys.constraints.push_back(std::make_shared<Distance>(at(corner.arb_half_body, arm_end - bearing),
                                                        at(corner.arb_link_body, lower - corner.arb_link_origin),
                                                        (lower - arm_end).norm()));
}

// ============================================================================
// The corner alone, and its motion at the design position
// ============================================================================

CornerRig build_corner_rig(kernel::System& sys, const VehicleTemplate& tmpl, int corner_idx)
{
    using namespace kernel;
    MBD_THROW_IF(corner_idx < 0 || corner_idx > 3, "MBD-V002: build_corner_rig: corners are 0 to 3");
    const int axle = corner_idx / 2;
    const AxleConfig& ax = axle == 0 ? tmpl.front_axle : tmpl.rear_axle;
    MBD_THROW_IF(ax.suspension_type == SuspensionType::Simple,
                 "MBD-V002: build_corner_rig: corner " + std::to_string(corner_idx)
                     + " is a simple corner: it has no linkage");
    sys.model.gravity = iso_gravity();
    CornerRig rig;
    rig.chassis_body = sys.model.add_body(0, std::make_shared<FixedJointModel>(), Transform3::Identity(),
                                          Transform3::Identity(),
                                          RigidBodyInertia::from_solid_box(10000.0, tmpl.chassis.half_extents),
                                          "rig_chassis");
    std::vector<bool> right_side;
    if (ax.suspension_type == SuspensionType::SolidAxle) {
        const auto both = detail::build_solid_axle_corners(sys, rig.chassis_body, ax, "rig_axle");
        rig.corners = {both[0], both[1]};
        right_side = {false, true};
    } else {
        const bool right = corner_idx % 2 == 1;
        rig.corners = {detail::build_linkage_corner(sys, rig.chassis_body, ax, right, rig.chassis_body, "rig")};
        right_side = {right};
    }
    for (std::size_t i = 0; i < rig.corners.size(); ++i) {
        VehicleCorner& c = rig.corners[i];
        if (ax.arb_links.enabled) detail::build_anti_roll_bar_half(sys, rig.chassis_body, ax, c, right_side[i]);
        // The wheel centre held at its design height, plus the driver's t.
        rig.drivers.push_back(sys.constraints.size());
        sys.constraints.push_back(point_height_driver(c.upright_body, c.wheel_center_in_upright, 2,
                                                      ax.centre(right_side[i]).z()));
    }
    return rig;
}

detail::CornerMotion detail::corner_motion(const VehicleTemplate& tmpl, int axle, Real loaded_radius, Real travel,
                                           int side)
{
    // The design position is that of the hardpoints: without the setup's
    // adjustments, which move the car from it.
    VehicleTemplate design = tmpl;
    design.front_axle.shims = design.front_axle.shims.at_design();
    design.rear_axle.shims = design.rear_axle.shims.at_design();
    kernel::System sys;
    const CornerRig rig = build_corner_rig(sys, design, 2 * axle + side);
    Kinematics k(sys);
    MBD_THROW_IF(!k.solve(50, 1e-12),
                 "MBD-V003: corner_motion: the corner's mechanism does not close at its design position");
    if (travel != 0.0) {
        k.t = travel;
        MBD_THROW_IF(!k.solve(50, 1e-12), "MBD-V003: corner_motion: the corner's mechanism does not close at a wheel "
                                          "travel of " + std::to_string(travel) + " m");
    }
    const VecX v = k.velocities();
    kernel::Data data(sys.model);
    kernel::forward_kinematics(sys.model, data, k.q, v);
    auto point = [&](const kernel::Marker& m) {
        const RigidBodyState s = kernel::body_state(data, m.body);
        return Vec3(s.p_WB + s.q_WB * m.X_BM.p);
    };
    auto rate = [&](const kernel::Marker& m) {
        const RigidBodyState s = kernel::body_state(data, m.body);
        return Vec3(s.v_WB + s.w_WB.cross(s.q_WB * m.X_BM.p));
    };

    CornerMotion out;
    out.sides = static_cast<int>(rig.corners.size());
    Real springs = 0.0;
    for (std::size_t i = 0; i < rig.corners.size(); ++i) {
        const VehicleCorner& c = rig.corners[i];
        const Vec3 e = point(c.spring_end2) - point(c.spring_end1);
        out.spring_length[i] = e.norm();
        out.spring_rate[i] = (rate(c.spring_end2) - rate(c.spring_end1)).dot(e / e.norm());
        springs += out.spring_rate[i];
        // The tyre's contact: the wheel circle's lowest point, loaded_radius
        // below the centre within the wheel plane, carried by the upright.
        const RigidBodyState u = kernel::body_state(data, c.upright_body);
        const Vec3 centre = u.p_WB + u.q_WB * c.wheel_center_in_upright;
        const Vec3 axis = u.q_WB * Vec3::UnitY();
        const Vec3 down = (-Vec3::UnitZ() + Vec3::UnitZ().dot(axis) * axis).normalized();
        const Vec3 contact = centre + loaded_radius * down;
        out.contact_rate[i] = (u.v_WB + u.w_WB.cross(contact - u.p_WB)).z();
        const Vec3 heading = Vec3(u.q_WB * Vec3::UnitX()).cwiseProduct(Vec3(1.0, 1.0, 0.0)).normalized();
        out.camber_rate[i] = u.w_WB.dot(heading);
        if (c.arb_half_body > 0) out.bar_rate[i] = kernel::body_state(data, c.arb_half_body).w_WB.y();
    }
    for (int b = 1; b < sys.model.nbodies(); ++b) {
        if (b == rig.chassis_body) continue;
        const RigidBodyInertia& I = sys.model.inertia[static_cast<std::size_t>(b)];
        out.weight_rate += I.mass * rate(kernel::Marker{b, Transform3::FromTranslation(I.com_B)}).z();
        bool wheel = false;
        for (const VehicleCorner& c : rig.corners) wheel = wheel || b == c.wheel_body;
        if (!wheel) out.largest_turn = std::max(out.largest_turn, kernel::body_state(data, b).w_WB.norm());
    }
    MBD_THROW_IF(!(std::abs(springs) > 1e-6),
                 "MBD-V003: corner_motion: the spring unit does not move with the wheel (motion ratio "
                     + std::to_string(springs) + ")");
    return out;
}

Real detail::design_spring_force(const CornerMotion& m, Real tyre_load, Real overturning)
{
    Real springs = 0.0, contacts = 0.0;
    for (int i = 0; i < m.sides; ++i) {
        springs += m.spring_rate[static_cast<std::size_t>(i)];
        contacts += m.contact_rate[static_cast<std::size_t>(i)];
    }
    const Real moments = overturning * (m.camber_rate[0] - (m.sides == 2 ? m.camber_rate[1] : 0.0));
    return (g_accel * m.weight_rate - tyre_load * contacts - moments) / springs;
}

void detail::add_spring_unit(kernel::System& sys, const AxleConfig& ax, VehicleCorner& c, Real design_force,
                             Real design_length, Real seat)
{
    const bool curved = !ax.spring_curve.is_zero();
    MBD_THROW_IF(!curved && !(ax.k_spring > 0.0),
                 "MBD-V004: add_spring_unit: a linkage corner's spring needs k_spring > 0");
    MBD_THROW_IF(curved && !ax.spring_curve.is_increasing(),
                 "MBD-V004: add_spring_unit: a spring_curve must rise everywhere");
    const BodyIndex b1 = c.spring_end1.body, b2 = c.spring_end2.body;
    const Vec3 a1 = c.spring_end1.X_BM.p, a2 = c.spring_end2.X_BM.p;
    const Curve damper = ax.damper_curve.is_zero() ? Curve::linear(ax.c_damper) : ax.damper_curve;
    const bool top_mount = ax.top_mount_stiffness > 0.0;

    SpringDamperParams p;
    p.spring = curved ? ax.spring_curve : Curve::linear(ax.k_spring);
    p.free_length = design_length + p.spring.inverse(design_force) + seat;
    if (!top_mount) p.damper = damper;
    auto unit = std::make_shared<SpringDamper>(b1, b2, a1, a2, p);
    c.spring = unit.get();
    sys.force_elements.push_back(std::move(unit));

    if (top_mount) {
        MaxwellDamperParams m;
        m.damper = damper;
        m.series = Curve::linear(ax.top_mount_stiffness);
        auto maxwell = std::make_shared<MaxwellDamper>(b1, b2, a1, a2, m);
        c.top_mount = maxwell.get();
        sys.force_elements.push_back(std::move(maxwell));
    }
    if (std::isfinite(ax.bump_travel) || std::isfinite(ax.rebound_travel)) {
        // The stops measured from the design length: their own free length.
        SpringDamperParams s;
        s.free_length = design_length;
        s.bump_clearance = ax.bump_travel;
        s.bump_stop = ax.bump_stop;
        s.rebound_clearance = ax.rebound_travel;
        s.rebound_stop = ax.rebound_stop;
        auto stops = std::make_shared<SpringDamper>(b1, b2, a1, a2, s);
        c.stops = stops.get();
        sys.force_elements.push_back(std::move(stops));
    }
    c.design_spring_force = design_force;
    c.design_spring_length = design_length;
}

} // namespace mbd
