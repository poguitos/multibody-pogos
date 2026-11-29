#include "mbd/vehicle/vehicle_template.hpp"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "mbd/kernel/algorithms.hpp"
#include "mbd/kernel/forces.hpp"
#include "mbd/kernel/joint_forces.hpp"
#include "mbd/kernel/state_element.hpp"
#include "mbd/vehicle/axes.hpp"
#include "mbd/vehicle/mass_properties.hpp"

namespace mbd {

namespace {

/// A driver's time function that follows a steering command: its held
/// value, or its path with the path's rate and acceleration (task 7.7).
kernel::TimeFunction follow(std::shared_ptr<const SteeringCommand> c)
{
    return kernel::TimeFunction([c](Real t) { return c->value(t); }, [c](Real t) { return c->rate(t); },
                                [c](Real t) { return c->acceleration(t); });
}

/// The torque on a steering wheel (task 7.7): the command's value about the
/// column's axis (fixed in the chassis) on the wheel, and its reaction on the
/// chassis. A state element without states, for the time of each evaluation.
class SteeringWheelTorque final : public ForceElement, public kernel::StateElement {
public:
    SteeringWheelTorque(BodyIndex chassis, BodyIndex wheel, const Vec3& axis_chassis,
                        std::shared_ptr<const SteeringCommand> command)
        : chassis_(chassis), wheel_(wheel), axis_(axis_chassis), command_(std::move(command))
    {}

    const char* name() const override { return "steering wheel torque"; }
    std::vector<BodyIndex> bodies() const override { return {chassis_, wheel_}; }

    void apply(const std::vector<RigidBodyState>& states, std::vector<RigidBodyForces>& forces) const override
    {
        const Vec3 T = command_->value(t_) * (states[static_cast<std::size_t>(chassis_)].q_WB * axis_);
        forces[static_cast<std::size_t>(wheel_)].tau_W += T;
        forces[static_cast<std::size_t>(chassis_)].tau_W -= T;
    }

    int size() const override { return 0; }
    void initial_states(kernel::VecRef) const override {}
    void begin_evaluation(const kernel::Simulator&, Real t, kernel::ConstVecRef) override { t_ = t; }
    void rates(const kernel::Simulator&, Real, kernel::ConstVecRef, kernel::VecRef) override {}

private:
    BodyIndex chassis_, wheel_;
    Vec3 axis_;
    std::shared_ptr<const SteeringCommand> command_;
    Real t_{0.0};
};

} // namespace

VehicleTemplate VehicleTemplate::DefaultSedan()
{
    VehicleTemplate t;
    t.name = "default_sedan";

    // Simple corners only: each axle's point is its springs' top mounts, at
    // the chassis's centre of mass's height (as before task 8.1), 0.49 m up:
    // the tyre's loaded radius, about 0.295 m, and the front spring's length
    // at rest, about 0.197 m, so that the frame's origin is near the ground.
    t.chassis.mass = 1400.0;
    t.chassis.com = Vec3(-1.35, 0.0, 0.49);
    t.front_axle.move_to(Vec3(0.0, 0.8, 0.49));
    t.rear_axle.move_to(Vec3(-2.7, 0.8, 0.49));

    t.front_axle.suspension_type = SuspensionType::Simple;
    t.front_axle.is_steered = true;
    t.front_axle.k_spring   = 25000.0;
    t.front_axle.c_damper   = 2000.0;

    t.rear_axle.suspension_type = SuspensionType::Simple;
    t.rear_axle.is_steered = false;
    t.rear_axle.k_spring   = 22000.0;
    t.rear_axle.c_damper   = 1800.0;

    t.drivetrain.layout = DriveLayout::RWD;

    return t;
}

VehicleTemplate VehicleTemplate::SportsCar()
{
    VehicleTemplate t;
    t.name = "sports_car";

    t.chassis.mass = 1200.0;
    t.chassis.half_extents = Vec3(1.4, 0.75, 0.25);

    // The wheel centres 0.30 m up, the front axle 1.25 m ahead of the
    // chassis's centre of mass and the rear 1.45 m behind it.
    t.chassis.com = Vec3(-1.25, 0.0, 0.30);
    t.front_axle.move_to(Vec3(0.0, 0.78, 0.30));
    t.rear_axle.move_to(Vec3(-2.7, 0.78, 0.30));

    t.front_axle.suspension_type = SuspensionType::DoubleWishbone;
    t.front_axle.is_steered = true;
    t.front_axle.k_spring   = 35000.0;
    t.front_axle.c_damper   = 2500.0;
    t.front_axle.wheel_mass = 35.0;

    t.rear_axle.suspension_type = SuspensionType::DoubleWishbone;
    t.rear_axle.is_steered = false;
    t.rear_axle.k_spring   = 40000.0;
    t.rear_axle.c_damper   = 2800.0;
    t.rear_axle.wheel_mass = 35.0;

    t.drivetrain.layout = DriveLayout::RWD;
    t.drivetrain.engine.max_torque = 450.0;

    return t;
}

VehicleTemplate VehicleTemplate::FWDHatchback()
{
    VehicleTemplate t;
    t.name = "fwd_hatchback";

    t.chassis.mass = 1100.0;
    t.chassis.half_extents = Vec3(1.2, 0.72, 0.28);

    // The wheel centres 0.30 m up, the front axle 1.0 m ahead of the
    // chassis's centre of mass and the rear 1.5 m behind it.
    t.chassis.com = Vec3(-1.0, 0.0, 0.30);
    t.front_axle.move_to(Vec3(0.0, 0.76, 0.30));
    t.rear_axle.move_to(Vec3(-2.5, 0.74, 0.30));

    t.front_axle.suspension_type = SuspensionType::McPherson;
    t.front_axle.is_steered = true;
    t.front_axle.k_spring   = 22000.0;
    t.front_axle.c_damper   = 1800.0;

    t.rear_axle.suspension_type = SuspensionType::Simple;
    t.rear_axle.is_steered = false;
    t.rear_axle.k_spring   = 20000.0;
    t.rear_axle.c_damper   = 1600.0;

    t.drivetrain.layout = DriveLayout::FWD;
    t.drivetrain.engine.max_torque = 250.0;

    return t;
}

void VehicleHandle::set_steering(Real delta)
{
    const bool straight = std::abs(delta) < Real(1e-10);
    const Real L = tmpl.wheelbase();
    const Real R = straight ? Real(0.0) : L / std::tan(delta);

    for (int axle = 0; axle < 2; ++axle) {
        const AxleConfig& ax = (axle == 0) ? tmpl.front_axle : tmpl.rear_axle;
        Real ratio_sum = 0.0;
        int n_on_rack = 0;
        for (int side = 0; side < 2; ++side) {
            CornerHandle& ch = corners[2 * axle + side];
            if (ch.type == SuspensionType::Simple) {
                Real angle = 0.0;
                if (!straight && ax.is_steered) {
                    const Real ht = ax.wheel_centre.y();
                    angle = (side == 0) ? std::atan(L / (R - ht)) : std::atan(L / (R + ht));
                }
                if (ch.tire) ch.tire->steer_angle = angle;
            } else {
                if (ch.tire) ch.tire->steer_angle = 0.0;
                if (ch.on_rack && ch.rack_per_rad != 0.0) {
                    ratio_sum += std::abs(ch.rack_per_rad);
                    ++n_on_rack;
                }
            }
        }
        if (rack[axle]) {
            rack[axle]->hold((!straight && ax.is_steered && n_on_rack > 0) ? delta * ratio_sum / n_on_rack
                                                                           : Real(0.0));
        }
    }
    if (column.command) {
        MBD_THROW_IF(tmpl.steering.input == SteeringInput::WheelTorque,
                     "MBD-V005: VehicleHandle::set_steering: this car is steered by a torque on its steering wheel; "
                     "use set_steering_torque or steer");
        column.command->hold(straight ? Real(0.0) : tmpl.steering.steering_ratio * delta);
    }
}

void VehicleHandle::steer(const kernel::TimeFunction& f)
{
    if (column.command) {
        column.command->follow(f);
        return;
    }
    MBD_THROW_IF(!rack[0], "MBD-V005: VehicleHandle::steer: the front axle is not steered by a rack");
    rack[0]->follow(f);
}

void VehicleHandle::set_steering_torque(Real torque)
{
    MBD_THROW_IF(!column.command || tmpl.steering.input != SteeringInput::WheelTorque,
                 "MBD-V005: VehicleHandle::set_steering_torque: this car is not steered by a torque on its "
                 "steering wheel (SteeringConfig::input)");
    column.command->hold(torque);
}

void VehicleHandle::set_road(const std::shared_ptr<const Road>& road)
{
    MBD_THROW_IF(!road, "MBD-F051: VehicleHandle::set_road: the road is null");
    for (auto& corner : corners) {
        if (corner.tire) corner.tire->road = road;
    }
}

std::pair<AntiRollBar*, AntiRollBar*> VehicleHandle::install_anti_roll_bars(
    kernel::System& sys,
    const std::vector<RigidBodyState>& equilibrium_states)
{
    AntiRollBar* front_arb = nullptr;
    AntiRollBar* rear_arb  = nullptr;

    if (tmpl.front_axle.k_arb > 0.0 && !detail::anti_roll_bar_on_links(tmpl.front_axle)) {
        auto arb = std::make_shared<AntiRollBar>(
            chassis_body,
            corners[0].upright_body,  // FL
            corners[1].upright_body,  // FR
            tmpl.front_axle.k_arb,
            tmpl.front_axle.c_arb);
        arb->capture_reference(equilibrium_states);
        front_arb = arb.get();
        sys.force_elements.push_back(std::move(arb));
    }

    if (tmpl.rear_axle.k_arb > 0.0 && !detail::anti_roll_bar_on_links(tmpl.rear_axle)) {
        auto arb = std::make_shared<AntiRollBar>(
            chassis_body,
            corners[2].upright_body,  // RL
            corners[3].upright_body,  // RR
            tmpl.rear_axle.k_arb,
            tmpl.rear_axle.c_arb);
        arb->capture_reference(equilibrium_states);
        rear_arb = arb.get();
        sys.force_elements.push_back(std::move(arb));
    }

    return {front_arb, rear_arb};
}

AerodynamicForce* VehicleHandle::install_aerodynamics(kernel::System& sys)
{
    if (!tmpl.chassis.aero_map && tmpl.chassis.CdA <= 0.0 && tmpl.chassis.ClA <= 0.0) {
        return nullptr;
    }

    AeroParams p;
    p.CdA = tmpl.chassis.CdA;
    p.ClA = tmpl.chassis.ClA;
    // The points not given are the chassis's centre of mass (task 8.1).
    const Vec3& com = tmpl.chassis.com;
    p.cop_offset_chassis = tmpl.chassis.aero_cop.value_or(com);
    p.h_ref = tmpl.chassis.aero_h_ref;
    p.dClA_dh = tmpl.chassis.aero_dClA_dh;
    p.map = tmpl.chassis.aero_map;
    p.reference_point = tmpl.chassis.aero_reference_point.value_or(com);
    p.front_point = tmpl.chassis.aero_front_point.value_or(com);
    p.rear_point = tmpl.chassis.aero_rear_point.value_or(com);
    p.ground_normal_W = ground_up(sys.model.gravity);

    auto aero = std::make_shared<AerodynamicForce>(chassis_body, p);
    AerodynamicForce* ptr = aero.get();
    sys.force_elements.push_back(std::move(aero));
    return ptr;
}

CornerHandle detail::build_simple_corner(
    kernel::System& sys,
    BodyIndex chassis_body,
    const Vec3& mount_pos_chassis,
    const AxleConfig& axle,
    const std::string& name)
{
    CornerHandle ch;
    ch.type = SuspensionType::Simple;

    // Prismatic joint: chassis → slider, axis = chassis -Z (downward): Rx(pi)
    // maps the joint's Z to -Z, so a positive coordinate moves the wheel down.
    // The slider is massless: the unsprung mass is the wheel's.
    const Mat3 R_susp = Eigen::AngleAxisd(pi, Vec3::UnitX()).toRotationMatrix();
    ch.upright_body = sys.model.add_body(
        chassis_body, std::make_shared<kernel::PrismaticJointModel>(),
        Transform3(R_susp, mount_pos_chassis), Transform3::FromRotation(R_susp),
        RigidBodyInertia{}, name + "_carrier");
    ch.wheel_body = add_wheel(sys.model, ch.upright_body, Vec3::Zero(), axle.wheel_mass,
                              axle.tyre_body().free_radius, name);
    ch.unsprung_mass = axle.wheel_mass;

    // Spring-damper
    sys.force_elements.push_back(std::make_shared<LinearSpringDamper>(
        chassis_body, ch.upright_body,
        mount_pos_chassis, Vec3::Zero(),
        axle.k_spring, axle.c_damper, axle.spring_rest_length));

    // Tyre
    auto tire = std::make_shared<FullTireForce>(ch.wheel_body, axle.make_tyre());
    ch.tire = tire.get();
    sys.force_elements.push_back(std::move(tire));

    return ch;
}

namespace {

/// A steering rack's inertia in its frame (the chassis frame at zero travel):
/// a bar of detail::steering_rack_mass along Y, its centre at `centre`.
RigidBodyInertia rack_inertia(const Vec3& centre)
{
    RigidBodyInertia I = RigidBodyInertia::from_solid_box(detail::steering_rack_mass, Vec3(0.02, 0.4, 0.02));
    I.com_B = centre;
    return I;
}

} // namespace

BodyIndex detail::add_steering_rack(kernel::System& sys, BodyIndex chassis_body,
                                    const std::shared_ptr<SteeringRack>& rack,
                                    const std::string& name, const Vec3& mass_centre)
{
    // Rx(-pi/2) maps the joint's Z (the sliding axis) to the chassis's Y; the
    // same rotation on both sides keeps the rack's frame along the chassis's.
    const Mat3 R_rack = Eigen::AngleAxisd(-pi / 2.0, Vec3::UnitX()).toRotationMatrix();
    const BodyIndex body = sys.model.add_body(
        chassis_body, std::make_shared<kernel::PrismaticJointModel>(),
        Transform3::FromRotation(R_rack), Transform3::FromRotation(R_rack),
        rack_inertia(mass_centre), name);
    if (rack) {
        sys.constraints.push_back(std::make_shared<kernel::JointDriver>(sys.model, body, follow(rack)));
    }
    return body;
}

SteeringColumn detail::add_steering_column(kernel::System& sys, BodyIndex chassis_body, BodyIndex rack_body,
                                           const SteeringConfig& config, Real pinion_ratio, Real rack_limit)
{
    using namespace kernel;
    MBD_THROW_IF(config.input == SteeringInput::RackTravel,
                 "MBD-V005: add_steering_column: a rack driven by its travel has no column");
    const Vec3 axis = config.column_axis;
    MBD_THROW_IF(!(axis.norm() > 0.0) || std::abs(axis.normalized().y()) > 1.0 - 1e-9,
                 "MBD-V005: add_steering_column: the column's axis must not be zero or along the rack (Y)");
    MBD_THROW_IF(!std::isfinite(pinion_ratio) || pinion_ratio == 0.0,
                 "MBD-V005: add_steering_column: the pinion's ratio must be finite and not zero (is the linkage "
                 "calibrated?)");
    SteeringColumn c;
    c.pinion_ratio = pinion_ratio;
    c.rack_limit = rack_limit;
    c.command = std::make_shared<SteeringCommand>();

    // Both on hinges about the column's axis through the chassis frame's
    // origin, their frames the chassis's at a joint angle of zero; each its
    // inertia about that axis and 0.6 of it across (a thin disc's would be
    // half: a real body's moments obey the triangle inequality), its mass
    // left out.
    const Mat3 R = rotation_align_z_to(axis);
    const Vec3 u = axis.normalized();
    auto about_axis = [&u](Real I) {
        const Mat3 along = u * u.transpose();
        return RigidBodyInertia(0.0, Vec3::Zero(), I * along + 0.6 * I * (Mat3::Identity() - along));
    };
    const auto hinge = std::make_shared<RevoluteJointModel>();
    c.pinion_body = sys.model.add_body(chassis_body, hinge, Transform3::FromRotation(R), Transform3::FromRotation(R),
                                       about_axis(config.pinion_inertia), "steering_pinion");
    c.wheel_body = sys.model.add_body(chassis_body, hinge, Transform3::FromRotation(R), Transform3::FromRotation(R),
                                      about_axis(config.wheel_inertia), "steering_wheel");

    // The pinion geared to the rack; the column's torsion between the wheel
    // and the pinion (its twist the pinion's angle less the wheel's).
    sys.constraints.push_back(std::make_shared<JointCoupler>(sys.model, rack_body, c.pinion_body, pinion_ratio));
    RotationalSpringDamperParams torsion;
    torsion.spring = Curve::linear(config.column_stiffness);
    torsion.damper = Curve::linear(config.column_damping);
    auto column = std::make_shared<RotationalSpringDamper>(c.wheel_body, Transform3::FromRotation(R), c.pinion_body,
                                                           Transform3::FromRotation(R), torsion);
    c.column = column.get();
    sys.force_elements.push_back(std::move(column));

    // The rack's stops.
    JointCoordinateForceParams stops;
    stops.lower_limit = -rack_limit;
    stops.upper_limit = rack_limit;
    stops.limit_stiffness = config.stop_stiffness;
    sys.joint_forces.push_back(std::make_shared<JointCoordinateForce>(sys.model, rack_body, stops));

    // The input.
    if (config.input == SteeringInput::WheelAngle) {
        sys.constraints.push_back(std::make_shared<JointDriver>(sys.model, c.wheel_body, follow(c.command)));
    } else {
        sys.force_elements.push_back(
            std::make_shared<SteeringWheelTorque>(chassis_body, c.wheel_body, u, c.command));
    }
    return c;
}

Real detail::calibrate_rack(const VehicleTemplate& tmpl, const AxleConfig& ax, bool is_right)
{
    if (ax.suspension_type != SuspensionType::DoubleWishbone && ax.suspension_type != SuspensionType::McPherson
        && ax.suspension_type != SuspensionType::FiveLink) {
        return 0.0;
    }
    kernel::System calib;
    const BodyIndex chassis = calib.model.add_body(
        0, std::make_shared<kernel::FixedJointModel>(), Transform3::Identity(),
        Transform3::Identity(),
        RigidBodyInertia::from_solid_box(10000.0, tmpl.chassis.half_extents), "calib_chassis");
    auto rack = std::make_shared<SteeringRack>();
    const BodyIndex rack_body = add_steering_rack(calib, chassis, rack, "calib_rack");
    const BodyIndex upright =
        build_linkage_corner(calib, chassis, ax, is_right, rack_body, "calib").upright_body;

    Kinematics k(calib);
    if (!k.solve(50, 1e-10)) return 0.0;
    const Real toe_ref = extract_toe(k.state(upright));

    const Real rack_step = 0.005;   // +5 mm toward +Y (left)
    rack->hold(rack_step);
    if (!k.solve(50, 1e-10)) return 0.0;
    const Real dtoe = extract_toe(k.state(upright)) - toe_ref;
    return std::abs(dtoe) > 1e-6 ? rack_step / dtoe : Real(0.0);
}

VehicleHandle build_vehicle(kernel::System& sys,
                            const VehicleTemplate& tmpl)
{
    VehicleHandle vh;
    vh.tmpl = tmpl;
    sys.model.gravity = iso_gravity();

    // Shims change link lengths through the assembly (task 8.4): not yet.
    for (const AxleConfig* ax : {&tmpl.front_axle, &tmpl.rear_axle}) {
        for (const std::array<ShimStack, 2>* stacks : {&ax->shims.camber, &ax->shims.toe, &ax->shims.pushrod}) {
            for (const ShimStack& s : *stacks) {
                MBD_THROW_IF(s.change() != 0.0,
                             "MBD-V010: build_vehicle: a shim stack whose setup thickness differs from its design "
                             "thickness changes a link's length, which the setup procedure of task 8.4 will apply; "
                             "it is not written yet");
            }
        }
    }

    // What a simple corner has no place for is refused, not ignored (D42).
    for (const AxleConfig* ax : {&tmpl.front_axle, &tmpl.rear_axle}) {
        MBD_THROW_IF(ax->suspension_type == SuspensionType::Simple
                         && (!ax->spring_curve.is_zero() || !ax->damper_curve.is_zero() || std::isfinite(ax->bump_travel)
                             || std::isfinite(ax->rebound_travel) || ax->top_mount_stiffness != 0.0),
                     "MBD-V011: build_vehicle: a simple corner has a straight spring and damper (k_spring, c_damper) "
                     "only; a spring or damper curve, stops or a top mount need a linkage");
    }

    // --- Chassis (body 1), with the masses it carries (task 7.11) ---
    vh.chassis_body = sys.model.add_body(
        0, std::make_shared<kernel::FreeJointModel>(),
        Transform3::Identity(), Transform3::Identity(),
        chassis_inertia(tmpl.chassis),
        tmpl.name + "_chassis");

    // --- Steering racks: driven by their travel, but the front one's when a
    // steering wheel steers it (its column is added once the linkage's
    // ratio is known, below) ---
    const std::array<const AxleConfig*, 2> axles{{&tmpl.front_axle, &tmpl.rear_axle}};
    const bool column = tmpl.steering.input != SteeringInput::RackTravel && tmpl.front_axle.is_steered
                     && tmpl.front_axle.suspension_type != SuspensionType::Simple;
    for (int a = 0; a < 2; ++a) {
        const AxleConfig& ax = *axles[static_cast<std::size_t>(a)];
        if (ax.is_steered && ax.suspension_type != SuspensionType::Simple) {
            if (!(a == 0 && column)) vh.rack[a] = std::make_shared<SteeringRack>();
            vh.rack_body[a] = detail::add_steering_rack(sys, vh.chassis_body, vh.rack[a],
                                                        a == 0 ? "rack_front" : "rack_rear",
                                                        tmpl.steering.rack_centre.value_or(tmpl.chassis.com));
        }
    }

    // --- Each corner's wheel centre in the vehicle frame (task 8.1): a
    // simple corner's mount in a car of simple corners only ---
    struct CornerDef {
        Vec3 mount_pos;
        const AxleConfig& axle;
        bool is_right;
        std::string name;
    };

    const std::array<CornerDef, 4> corner_defs = {{
        {tmpl.front_axle.centre(false), tmpl.front_axle, false, "FL"},
        {tmpl.front_axle.centre(true),  tmpl.front_axle, true,  "FR"},
        {tmpl.rear_axle.centre(false),  tmpl.rear_axle,  false, "RL"},
        {tmpl.rear_axle.centre(true),   tmpl.rear_axle,  true,  "RR"},
    }};

    const bool linkage = tmpl.front_axle.suspension_type != SuspensionType::Simple
                      || tmpl.rear_axle.suspension_type != SuspensionType::Simple;

    // --- A car of simple corners only: as before task 7.6, each corner
    // whole (slider, wheel, spring, tyre), its mount at its axle's point.
    if (!linkage) {
        for (int c = 0; c < 4; ++c) {
            const auto& cd = corner_defs[static_cast<std::size_t>(c)];
            vh.corners[c] = detail::build_simple_corner(sys, vh.chassis_body, cd.mount_pos, cd.axle, cd.name);
        }
    }

    // --- The linkage axles' mechanisms (task 7.6): a linkage corner's or a
    // solid axle's bodies, joints and constraints, and an anti-roll bar's
    // halves on drop links; their wheel centres at their axle's points at
    // the design position.
    for (int a = 0; a < 2; ++a) {
        const AxleConfig& ax = *axles[static_cast<std::size_t>(a)];
        if (ax.suspension_type == SuspensionType::Simple) continue;
        const BodyIndex rack_body = vh.rack_body[static_cast<std::size_t>(a)];
        const BodyIndex tierod_body = rack_body > 0 ? rack_body : vh.chassis_body;
        if (ax.suspension_type == SuspensionType::SolidAxle) {
            const auto both = detail::build_solid_axle_corners(sys, vh.chassis_body, ax,
                                                               a == 0 ? "front_axle" : "rear_axle");
            vh.corners[2 * a] = both[0];
            vh.corners[2 * a + 1] = both[1];
        } else {
            for (int s = 0; s < 2; ++s) {
                const auto& cd = corner_defs[static_cast<std::size_t>(2 * a + s)];
                vh.corners[2 * a + s] = detail::build_linkage_corner(sys, vh.chassis_body, ax, cd.is_right,
                                                                     tierod_body, cd.name);
            }
        }
        if (ax.arb_links.enabled) {
            for (int s = 0; s < 2; ++s) {
                detail::build_anti_roll_bar_half(sys, vh.chassis_body, ax, vh.corners[2 * a + s], s == 1);
            }
        }
    }

    // --- Each axle's tyre load at rest, from the masses made and where they
    // lie (the reference configuration, the chassis at the origin): the
    // whole weight shared between the axles' wheel centres by the lever rule
    // (detail::lever_share, as mass_report shares the sprung mass), half of
    // each axle's to each wheel. In a mixed car the simple corners are not
    // made yet: their wheels (all their mass, the slider having none) are at
    // their axle's X.
    {
        kernel::Data data(sys.model);
        kernel::forward_kinematics(sys.model, data, sys.model.neutral_configuration());
        const Real x_f = tmpl.front_axle.wheel_centre.x(), x_r = tmpl.rear_axle.wheel_centre.x();
        Real mass = 0.0, moment = 0.0;
        for (int b = 1; b < sys.model.nbodies(); ++b) {
            const RigidBodyInertia& I = sys.model.inertia[static_cast<std::size_t>(b)];
            const RigidBodyState s = kernel::body_state(data, b);
            mass += I.mass;
            moment += I.mass * (s.p_WB + s.q_WB * I.com_B).x();
        }
        if (linkage) {
            for (int a = 0; a < 2; ++a) {
                const AxleConfig& ax = *axles[static_cast<std::size_t>(a)];
                if (ax.suspension_type != SuspensionType::Simple) continue;
                mass += 2.0 * ax.wheel_mass;
                moment += 2.0 * ax.wheel_mass * (a == 0 ? x_f : x_r);
            }
        }
        const Real front = 0.5 * g_accel * detail::lever_share(mass, moment / mass, x_f, x_r);
        vh.design_tyre_load = {{front, 0.5 * g_accel * mass - front}};
    }

    // --- A mixed car's simple corners: each mount raised by its spring's
    // length under its load less its wheel's weight, so that at the design
    // position its wheel centre too is at the chassis frame's Z = 0.
    if (linkage) {
        for (int c = 0; c < 4; ++c) {
            const auto& cd = corner_defs[static_cast<std::size_t>(c)];
            const AxleConfig& ax = cd.axle;
            if (ax.suspension_type != SuspensionType::Simple) continue;
            const Real force = vh.design_tyre_load[static_cast<std::size_t>(c / 2)] - ax.wheel_mass * g_accel;
            const Real length = ax.spring_rest_length - force / ax.k_spring;
            vh.corners[c] = detail::build_simple_corner(sys, vh.chassis_body, cd.mount_pos + Vec3(0.0, 0.0, length),
                                                        ax, cd.name);
            vh.corners[c].design_spring_force = force;
            vh.corners[c].design_spring_length = length;
        }
    }

    // --- The linkage corners' spring units, set by virtual work to hold the
    // design position under those loads; an anti-roll bar's torsion on drop
    // links, set to give k_arb and c_arb at the wheels.
    for (int a = 0; a < 2; ++a) {
        const AxleConfig& ax = *axles[static_cast<std::size_t>(a)];
        if (ax.suspension_type == SuspensionType::Simple) continue;
        const Real load = vh.design_tyre_load[static_cast<std::size_t>(a)];
        const TyreBody tyre = ax.tyre_body();
        const detail::CornerMotion m = detail::corner_motion(tmpl, a, tyre.free_radius - load / tyre.vertical_stiffness);
        // The left tyre's overturning moment at rest, as the tyre on its
        // wheel evaluates it there (no slip, no inclination, no speed),
        // mirrored when its parameters describe a right tyre.
        TyreInput at_rest;
        at_rest.Fz = load;
        at_rest.Vcx = 0.0;
        const Real overturning = (tyre.side == TyreSide::Right ? -1.0 : 1.0) * ax.make_tyre()->evaluate(at_rest).Mx;
        const Real force = detail::design_spring_force(m, load, overturning);
        // The unsprung mass by virtual work (task 7.11): the weight the
        // corner's parts put on its tyre over g, per tyre (a solid axle's
        // two share its heave equally, its parts being mirror images).
        Real contacts = 0.0;
        for (int i = 0; i < m.sides; ++i) contacts += m.contact_rate[static_cast<std::size_t>(i)];
        for (int s = 0; s < 2; ++s) {
            const std::size_t k = static_cast<std::size_t>(std::min(s, m.sides - 1));
            detail::add_spring_unit(sys, ax, vh.corners[2 * a + s], force, m.spring_length[k]);
            vh.corners[2 * a + s].unsprung_mass = m.weight_rate / contacts;
        }
        if (ax.arb_links.enabled && (ax.k_arb > 0.0 || ax.c_arb > 0.0)) {
            const Real r = m.bar_rate[0];
            MBD_THROW_IF(!(std::abs(r) > 1e-9),
                         "MBD-V003: build_vehicle: the anti-roll bar on drop links does not turn with the wheel");
            RotationalSpringDamperParams tp;
            tp.spring = Curve::linear(ax.k_arb / (r * r));
            tp.damper = Curve::linear(ax.c_arb / (r * r));
            const Transform3 along_y = Transform3::FromRotation(detail::rotation_align_z_to(Vec3::UnitY()));
            auto torsion = std::make_shared<RotationalSpringDamper>(vh.corners[2 * a].arb_half_body, along_y,
                                                                    vh.corners[2 * a + 1].arb_half_body, along_y, tp);
            vh.arb_torsion[static_cast<std::size_t>(a)] = torsion.get();
            sys.force_elements.push_back(std::move(torsion));
        }
    }

    // --- Tyres of the linkage corners (a simple corner has its own) ---
    for (int c = 0; c < 4; ++c) {
        CornerHandle& corner = vh.corners[static_cast<std::size_t>(c)];
        if (corner.type != SuspensionType::Simple) {
            const AxleConfig& ax = *axles[static_cast<std::size_t>(c / 2)];
            auto tire = std::make_shared<FullTireForce>(corner.wheel_body, ax.make_tyre());
            corner.tire = tire.get();
            sys.force_elements.push_back(std::move(tire));
        }
        corner.tire->mount(corner_defs[static_cast<std::size_t>(c)].is_right);
    }

    // --- Calibrate rack travel per radian of toe, corner by corner ---
    for (int c = 0; c < 4; ++c) {
        auto& corner = vh.corners[c];
        if (!corner.on_rack) continue;
        const auto& cd = corner_defs[static_cast<std::size_t>(c)];
        corner.rack_per_rad = detail::calibrate_rack(tmpl, cd.axle, cd.is_right);
    }

    // --- The front axle's steering column (task 7.7): the pinion's ratio from
    // the linkage's mean rack travel per radian at the centre and the
    // steering ratio, so that the steering wheel turns steering_ratio times
    // the road wheels there; the rack's stops at max_steer_angle ---
    if (column) {
        const Real per_rad = 0.5 * (vh.corners[0].rack_per_rad + vh.corners[1].rack_per_rad);
        vh.column = detail::add_steering_column(sys, vh.chassis_body, vh.rack_body[0], tmpl.steering,
                                                per_rad / tmpl.steering.steering_ratio,
                                                tmpl.steering.max_steer_angle * std::abs(per_rad));
    }

    return vh;
}

void roll_wheels(kernel::Simulator& sim, const VehicleHandle& vh)
{
    for (const CornerHandle& corner : vh.corners) {
        if (corner.tire) set_free_rolling(sim, corner.wheel_body, *corner.tire);
    }
}

namespace {

/// The placement of a car of simple corners only, as it was before task 7.6
/// (see set_vehicle_equilibrium).
void legacy_vehicle_equilibrium(kernel::Simulator& sim, const VehicleHandle& vh)
{
    const auto& t = vh.tmpl;
    const kernel::Model& model = sim.system.model;

    sim.q = model.neutral_configuration();
    sim.v.setZero();

    // Per-wheel static load: the builder's, from the masses and where they
    // lie (task 7.11: a centre of mass off the chassis frame's origin, or
    // lumped masses, now count)
    const Real W_front_per = vh.design_tyre_load[0];
    const Real W_rear_per  = vh.design_tyre_load[1];

    // Per-corner world-frame wheel center height (contact at z=0)
    const Real wheel_z_front_world =
        t.front_axle.tyre_body().free_radius - W_front_per / t.front_axle.tyre_body().vertical_stiffness;
    const Real wheel_z_rear_world =
        t.rear_axle.tyre_body().free_radius - W_rear_per / t.rear_axle.tyre_body().vertical_stiffness;

    // The chassis frame's origin, unpitched, under each axle's mounts: the
    // wheel centre's height, the spring's length under its load above it,
    // less the mounts' height in the frame (the axle's point, task 8.1).
    auto chassis_height = [](const CornerHandle& corner, const AxleConfig& ax, Real wheel_z, Real W_per) {
        if (corner.type == SuspensionType::Simple) {
            const Real spring_compr = W_per / ax.k_spring;
            return wheel_z + (ax.spring_rest_length - spring_compr) - ax.wheel_centre.z();
        }
        return wheel_z - ax.wheel_centre.z();
    };
    const Real chassis_z_front = chassis_height(vh.corners[0], t.front_axle, wheel_z_front_world, W_front_per);
    const Real chassis_z_rear  = chassis_height(vh.corners[2], t.rear_axle, wheel_z_rear_world, W_rear_per);
    const Real chassis_z = 0.5 * (chassis_z_front + chassis_z_rear);

    // The free joint's coordinates start with the translation (x, y, z).
    sim.q(model.idx_q[vh.chassis_body] + 2) = chassis_z;

    // Simple corners: the prismatic coordinate is the suspension travel, from
    // the mount down to the wheel centre.
    for (int c = 0; c < 4; ++c) {
        if (vh.corners[c].type != SuspensionType::Simple) continue;
        const Real wheel_z = (c < 2) ? wheel_z_front_world : wheel_z_rear_world;
        const Real mount_z = (c < 2 ? t.front_axle : t.rear_axle).wheel_centre.z();
        sim.q(model.idx_q[vh.corners[c].upright_body]) = chassis_z + mount_z - wheel_z;
    }

    sim.refresh();
}

} // namespace

void set_vehicle_equilibrium(kernel::Simulator& sim, const VehicleHandle& vh)
{
    const auto& t = vh.tmpl;
    const bool linkage = t.front_axle.suspension_type != SuspensionType::Simple
                      || t.rear_axle.suspension_type != SuspensionType::Simple;
    if (!linkage) {
        legacy_vehicle_equilibrium(sim, vh);
        return;
    }
    const kernel::Model& model = sim.system.model;
    sim.q = model.neutral_configuration();
    sim.v.setZero();

    // Each axle's loaded radius. At the design position every wheel centre
    // is at its axle's point (build_vehicle raised a mixed car's simple
    // corners' mounts to put them there).
    std::array<Real, 2> radius{};
    for (std::size_t a = 0; a < 2; ++a) {
        const TyreBody tyre = (a == 0 ? t.front_axle : t.rear_axle).tyre_body();
        radius[a] = tyre.free_radius - vh.design_tyre_load[a] / tyre.vertical_stiffness;
    }
    // The chassis's origin at height h, pitched by theta about Y: its point
    // (x, y, z) is at h - x sin(theta) + z cos(theta). Each axle's wheel
    // centres must be at their loaded radius: h - x_a sin(theta) + z_a
    // cos(theta) = radius_a. The difference of the two, A sin(theta) - B
    // cos(theta) = radius_r - radius_f with A = x_f - x_r, B = z_f - z_r,
    // gives theta = atan2(B, A) + asin((radius_r - radius_f) / sqrt(A^2 +
    // B^2)); with the wheel centres at one height, asin((radius_r -
    // radius_f) / A), as before task 8.1.
    const Real x_f = t.front_axle.wheel_centre.x(), x_r = t.rear_axle.wheel_centre.x();
    const Real z_f = t.front_axle.wheel_centre.z(), z_r = t.rear_axle.wheel_centre.z();
    const Real A = x_f - x_r, B = z_f - z_r;
    const Real theta = std::atan2(B, A) + std::asin((radius[1] - radius[0]) / std::hypot(A, B));
    const Real h = radius[0] + x_f * std::sin(theta) - z_f * std::cos(theta);
    const int cq = model.idx_q[static_cast<std::size_t>(vh.chassis_body)];
    sim.q(cq + 2) = h;
    // The free joint's quaternion (x, y, z, w): a turn by theta about Y.
    sim.q(cq + 3) = 0.0;
    sim.q(cq + 4) = std::sin(0.5 * theta);
    sim.q(cq + 5) = 0.0;
    sim.q(cq + 6) = std::cos(0.5 * theta);
    // A simple corner's slider: the distance from its mount down to its
    // wheel centre, its spring's length at the design position.
    for (const CornerHandle& corner : vh.corners) {
        if (corner.type != SuspensionType::Simple) continue;
        sim.q(model.idx_q[static_cast<std::size_t>(corner.upright_body)]) = corner.design_spring_length;
    }
    sim.refresh();
}

std::pair<DoubleWishboneCorner, std::size_t> build_dwb_for_analysis(
    kernel::System& sys,
    const VehicleTemplate& tmpl,
    int corner_idx)
{
    const auto& ax = (corner_idx < 2) ? tmpl.front_axle : tmpl.rear_axle;
    const bool is_right = (corner_idx % 2 == 1);
    // In the vehicle frame (task 8.1; before it, the wheel centre was put at
    // a height of 0.25 m).
    auto p = detail::make_dwb_params_for_corner(ax, is_right);

    auto dwb = build_double_wishbone_corner(sys, p);
    return {dwb, dwb.bump_constraint_idx};
}

std::pair<McPhersonCorner, std::size_t> build_mcpherson_for_analysis(
    kernel::System& sys,
    const VehicleTemplate& tmpl,
    int corner_idx)
{
    const auto& ax = (corner_idx < 2) ? tmpl.front_axle : tmpl.rear_axle;
    const bool is_right = (corner_idx % 2 == 1);
    auto p = detail::make_mcpherson_params_for_corner(ax, is_right);

    auto mc = build_mcpherson_corner(sys, p);
    return {mc, mc.bump_constraint_idx};
}

} // namespace mbd
