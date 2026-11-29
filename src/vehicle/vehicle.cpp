// The car as a model (plan task 8.3): the builder, and the Vehicle it gives.

#include "mbd/vehicle/vehicle.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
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

void Vehicle::set_steering(Real delta)
{
    const bool straight = std::abs(delta) < Real(1e-10);
    const Real L = spec.wheelbase();
    const Real R = straight ? Real(0.0) : L / std::tan(delta);

    for (int axle = 0; axle < 2; ++axle) {
        const AxleConfig& ax = (axle == 0) ? spec.front_axle : spec.rear_axle;
        Real ratio_sum = 0.0;
        int n_on_rack = 0;
        for (int side = 0; side < 2; ++side) {
            VehicleCorner& ch = corners[2 * axle + side];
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
                    ratio_sum += ch.rack_per_rad;   // negative for tie rods behind the axle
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
        MBD_THROW_IF(spec.steering.input == SteeringInput::WheelTorque,
                     "MBD-V005: Vehicle::set_steering: this car is steered by a torque on its steering wheel; "
                     "use set_steering_torque or steer");
        column.command->hold(straight ? Real(0.0) : spec.steering.steering_ratio * delta);
    }
}

void Vehicle::steer(const kernel::TimeFunction& f)
{
    if (column.command) {
        column.command->follow(f);
        return;
    }
    MBD_THROW_IF(!rack[0], "MBD-V005: Vehicle::steer: the front axle is not steered by a rack");
    rack[0]->follow(f);
}

void Vehicle::set_steering_torque(Real torque)
{
    MBD_THROW_IF(!column.command || spec.steering.input != SteeringInput::WheelTorque,
                 "MBD-V005: Vehicle::set_steering_torque: this car is not steered by a torque on its "
                 "steering wheel (SteeringConfig::input)");
    column.command->hold(torque);
}

void Vehicle::set_road(const std::shared_ptr<const Road>& road)
{
    MBD_THROW_IF(!road, "MBD-F051: Vehicle::set_road: the road is null");
    for (VehicleCorner& c : corners) {
        if (c.tire) c.tire->road = road;
    }
    if (aerodynamics) aerodynamics->params.road = road;
}

namespace {

/// The aerodynamic forces of a specification, null for none.
std::shared_ptr<AerodynamicForce> make_aerodynamics(const ChassisConfig& chassis, BodyIndex body, const Vec3& gravity)
{
    if (!chassis.aero_map && chassis.CdA <= 0.0 && chassis.ClA <= 0.0) return nullptr;
    AeroParams p;
    p.CdA = chassis.CdA;
    p.ClA = chassis.ClA;
    // The points not given are the chassis's centre of mass (task 8.1).
    const Vec3& com = chassis.com;
    p.cop_offset_chassis = chassis.aero_cop.value_or(com);
    p.h_ref = chassis.aero_h_ref;
    p.dClA_dh = chassis.aero_dClA_dh;
    p.map = chassis.aero_map;
    p.reference_point = chassis.aero_reference_point.value_or(com);
    p.front_point = chassis.aero_front_point.value_or(com);
    p.rear_point = chassis.aero_rear_point.value_or(com);
    p.ground_normal_W = ground_up(gravity);
    return std::make_shared<AerodynamicForce>(body, p);
}

/// The anti-roll bar of axle `a` as a force element between its uprights,
/// untwisted at the design position; null for none, or one on drop links.
std::shared_ptr<AntiRollBar> make_anti_roll_bar(const Vehicle& car, int a)
{
    const AxleConfig& ax = a == 0 ? car.spec.front_axle : car.spec.rear_axle;
    if ((!(ax.k_arb > 0.0) && !(ax.c_arb > 0.0)) || detail::anti_roll_bar_on_links(ax)) return nullptr;
    MBD_THROW_IF(ax.suspension_type == SuspensionType::SolidAxle,
                 std::string("MBD-V012: build_vehicle: the ") + (a == 0 ? "front" : "rear")
                     + " axle's anti-roll bar (k_arb, c_arb) would act between a solid axle and itself; give it drop links "
                       "(arb_links)");
    auto bar = std::make_shared<AntiRollBar>(car.chassis_body, car.upright(2 * a), car.upright(2 * a + 1), ax.k_arb,
                                             ax.c_arb);
    // An upright's origin is its wheel centre; the links set (task 8.4), the
    // bar is untwisted where the left wheel is the stack's change higher.
    bar->z_L_ref = ax.centre(false).z() + 0.5 * ax.shims.bar.change();
    bar->z_R_ref = ax.centre(true).z() - 0.5 * ax.shims.bar.change();
    return bar;
}

/// The drive and the brakes that the options choose.
void add_drive_and_brakes(Vehicle& car)
{
    const VehicleTemplate& spec = car.spec;
    const ModelOptions& o = car.options;
    MBD_THROW_IF(o.drive == DriveModel::Powertrain && !spec.powertrain,
                 "MBD-V012: build_vehicle: the options ask for a powertrain, which the specification does not have");
    MBD_THROW_IF(o.brakes == BrakeModel::System && !spec.brake_system,
                 "MBD-V012: build_vehicle: the options ask for a brake system, which the specification does not have");
    const bool powertrain = o.drive == DriveModel::Powertrain || (o.drive == DriveModel::AsGiven && spec.powertrain);
    const bool system = o.brakes == BrakeModel::System || (o.brakes == BrakeModel::AsGiven && spec.brake_system);
    const bool simple_drive = o.drive != DriveModel::None && !powertrain;
    const bool simple_brakes = o.brakes != BrakeModel::None && !system;
    if (powertrain) car.powertrain = std::make_shared<Powertrain>(*spec.powertrain);
    if (system) car.brakes = std::make_shared<BrakeSystem>(*spec.brake_system);
    if (simple_drive || simple_brakes) {
        DrivetrainParams p = spec.drivetrain;
        if (!simple_drive) p.engine.max_torque = 0.0;
        if (!simple_brakes) p.brakes.max_torque = 0.0;
        car.drivetrain = std::make_shared<Drivetrain>(p);
    }
    // A brake decides to hold a wheel knowing the torque that drives it.
    if (system) {
        if (powertrain) {
            car.brakes->drive_torque = [p = car.powertrain.get()](int c) {
                return p->shaft_torque[static_cast<std::size_t>(c)];
            };
        } else if (simple_drive) {
            car.brakes->drive_torque = [d = car.drivetrain.get()](int c) {
                return d->drive_torque[static_cast<std::size_t>(c)];
            };
        }
    } else if (simple_brakes && powertrain) {
        car.drivetrain->other_drive_torque = [p = car.powertrain.get()](int c) {
            return p->shaft_torque[static_cast<std::size_t>(c)];
        };
    }
}

} // namespace

VehicleCorner detail::build_simple_corner(
    kernel::System& sys,
    BodyIndex chassis_body,
    const Vec3& mount_pos_chassis,
    const AxleConfig& axle,
    const std::string& name,
    Real seat)
{
    VehicleCorner ch;
    ch.type = SuspensionType::Simple;

    // Prismatic joint: chassis → slider, axis = chassis -Z (downward): Rx(pi)
    // maps the joint's Z to -Z, so a positive coordinate moves the wheel down.
    // The slider carries the unsprung mass that does not spin, a point mass
    // at the wheel centre (none by default: the wheel's is all there is).
    const Mat3 R_susp = Eigen::AngleAxisd(pi, Vec3::UnitX()).toRotationMatrix();
    ch.upright_body = sys.model.add_body(
        chassis_body, std::make_shared<kernel::PrismaticJointModel>(),
        Transform3(R_susp, mount_pos_chassis), Transform3::FromRotation(R_susp),
        RigidBodyInertia(axle.carrier_mass, Vec3::Zero(), Mat3::Zero()), name + "_carrier");
    ch.wheel_body = add_wheel(sys.model, ch.upright_body, Vec3::Zero(), axle.wheel_mass,
                              axle.tyre_body().free_radius, name);
    ch.unsprung_mass = axle.wheel_mass + axle.carrier_mass;

    // Spring-damper
    sys.force_elements.push_back(std::make_shared<LinearSpringDamper>(
        chassis_body, ch.upright_body,
        mount_pos_chassis, Vec3::Zero(),
        axle.k_spring, axle.c_damper, axle.spring_rest_length + seat));

    // Tyre
    auto tire = std::make_shared<FullTireForce>(ch.wheel_body, axle.make_tyre());
    ch.tire = tire.get();
    sys.force_elements.push_back(std::move(tire));

    return ch;
}

namespace {

/// A steering rack's inertia in its frame (the chassis frame at zero travel):
/// a bar of `mass` along Y, its centre at `centre`.
RigidBodyInertia rack_inertia(Real mass, const Vec3& centre)
{
    RigidBodyInertia I = RigidBodyInertia::from_solid_box(mass, Vec3(0.02, 0.4, 0.02));
    I.com_B = centre;
    return I;
}

} // namespace

BodyIndex detail::add_steering_rack(kernel::System& sys, BodyIndex chassis_body,
                                    const std::shared_ptr<SteeringRack>& rack,
                                    const std::string& name, const Vec3& mass_centre, Real mass)
{
    // Rx(-pi/2) maps the joint's Z (the sliding axis) to the chassis's Y; the
    // same rotation on both sides keeps the rack's frame along the chassis's.
    const Mat3 R_rack = Eigen::AngleAxisd(-pi / 2.0, Vec3::UnitX()).toRotationMatrix();
    const BodyIndex body = sys.model.add_body(
        chassis_body, std::make_shared<kernel::PrismaticJointModel>(),
        Transform3::FromRotation(R_rack), Transform3::FromRotation(R_rack),
        rack_inertia(mass, mass_centre), name);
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

Vehicle build_vehicle(kernel::System& sys, const VehicleTemplate& given, const ModelOptions& options)
{
    Vehicle vh;
    vh.spec = simplified(given, options);
    vh.options = options;
    const VehicleTemplate& tmpl = vh.spec;
    sys.model.gravity = iso_gravity();

    // What a simple corner has no place for is refused, not ignored (D42).
    for (const AxleConfig* ax : {&tmpl.front_axle, &tmpl.rear_axle}) {
        detail::check_adjustments(*ax, "build_vehicle");
        MBD_THROW_IF(ax->suspension_type == SuspensionType::Simple && ax->spring_layout == SpringLayout::Pushrod,
                     "MBD-V002: build_vehicle: a pushrod (SpringLayout::Pushrod) is for a double wishbone");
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
                                                        tmpl.steering.rack_centre.value_or(tmpl.chassis.com),
                                                        tmpl.steering.rack_mass);
        }
    }

    // --- Each corner's wheel centre in the vehicle frame (task 8.1) ---
    struct CornerDef {
        Vec3 wheel_centre;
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
        if (ax.arb_links.enabled && options.anti_roll_bars) {
            for (int s = 0; s < 2; ++s) {
                detail::build_anti_roll_bar_half(sys, vh.chassis_body, ax, vh.corners[2 * a + s], s == 1);
            }
        }
    }

    // --- Each axle's tyre load at rest, from the masses made and where they
    // lie (the reference configuration, the chassis at the origin): the
    // whole weight shared between the axles' wheel centres by the lever rule
    // (detail::lever_share, as mass_report shares the sprung mass), half of
    // each axle's to each wheel. The simple corners are not made yet: their
    // wheels and carriers are at their axle's X.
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
        for (int a = 0; a < 2; ++a) {
            const AxleConfig& ax = *axles[static_cast<std::size_t>(a)];
            if (ax.suspension_type != SuspensionType::Simple) continue;
            mass += 2.0 * (ax.wheel_mass + ax.carrier_mass);
            moment += 2.0 * (ax.wheel_mass + ax.carrier_mass) * (a == 0 ? x_f : x_r);
        }
        const Real front = 0.5 * g_accel * detail::lever_share(mass, moment / mass, x_f, x_r);
        vh.design_tyre_load = {{front, 0.5 * g_accel * mass - front}};
    }

    // --- The simple corners: each mount above its wheel centre by its
    // spring's length under its load less its unsprung weight, so that at the
    // design position its wheel centre is at its axle's point.
    for (int c = 0; c < 4; ++c) {
        const auto& cd = corner_defs[static_cast<std::size_t>(c)];
        const AxleConfig& ax = cd.axle;
        if (ax.suspension_type != SuspensionType::Simple) continue;
        const Real force = vh.design_tyre_load[static_cast<std::size_t>(c / 2)]
                         - (ax.wheel_mass + ax.carrier_mass) * g_accel;
        const Real length = ax.spring_rest_length - force / ax.k_spring;
        vh.corners[c] = detail::build_simple_corner(sys, vh.chassis_body, cd.wheel_centre + Vec3(0.0, 0.0, length),
                                                    ax, cd.name, ax.shims.spring_seat[cd.is_right ? 1 : 0].change());
        vh.corners[c].design_spring_force = force;
        vh.corners[c].design_spring_length = length;
    }

    // --- The linkage corners' spring units, set by virtual work to hold the
    // design position under those loads; an anti-roll bar's torsion on drop
    // links, set to give k_arb and c_arb at the wheels.
    for (int a = 0; a < 2; ++a) {
        const AxleConfig& ax = *axles[static_cast<std::size_t>(a)];
        if (ax.suspension_type == SuspensionType::Simple) continue;
        const Real load = vh.design_tyre_load[static_cast<std::size_t>(a)];
        const TyreBody tyre = ax.tyre_body();
        const Real radius = tyre.free_radius - load / tyre.vertical_stiffness;
        const detail::CornerMotion m = detail::corner_motion(tmpl, a, radius);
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
            const Real seat = ax.shims.spring_seat[static_cast<std::size_t>(s)].change();
            if (s == 1 && ax.right_given() && m.sides == 1) {
                // A right corner of its own (task 8.1): its own motion, its
                // tyre's overturning moment the left one's mirror image. (Until
                // task 8.5 it was given the left's length and force.)
                const detail::CornerMotion r = detail::corner_motion(tmpl, a, radius, 0.0, 1);
                detail::add_spring_unit(sys, ax, vh.corners[2 * a + 1],
                                        detail::design_spring_force(r, load, -overturning), r.spring_length[0], seat);
                vh.corners[2 * a + 1].unsprung_mass = r.weight_rate / r.contact_rate[0];
                continue;
            }
            detail::add_spring_unit(sys, ax, vh.corners[2 * a + s], force, m.spring_length[k], seat);
            vh.corners[2 * a + s].unsprung_mass = m.weight_rate / contacts;
        }
        if (ax.arb_links.enabled && options.anti_roll_bars && (ax.k_arb > 0.0 || ax.c_arb > 0.0)) {
            const Real r = m.bar_rate[0];
            MBD_THROW_IF(!(std::abs(r) > 1e-9),
                         "MBD-V003: build_vehicle: the anti-roll bar on drop links does not turn with the wheel");
            RotationalSpringDamperParams tp;
            tp.spring = Curve::linear(ax.k_arb / (r * r));
            tp.damper = Curve::linear(ax.c_arb / (r * r));
            // The bar's links set (task 8.4): no twist where the left wheel is
            // the stack's change higher, the halves' angles r times the
            // wheels' travels, the twist the right half's less the left's.
            if (ax.shims.bar.change() != 0.0) tp.reference = -r * ax.shims.bar.change();
            const Transform3 along_y = Transform3::FromRotation(detail::rotation_align_z_to(Vec3::UnitY()));
            auto torsion = std::make_shared<RotationalSpringDamper>(vh.corners[2 * a].arb_half_body, along_y,
                                                                    vh.corners[2 * a + 1].arb_half_body, along_y, tp);
            vh.arb_torsion[static_cast<std::size_t>(a)] = torsion.get();
            sys.force_elements.push_back(std::move(torsion));
        }
    }

    // --- Tyres of the linkage corners (a simple corner has its own) ---
    for (int c = 0; c < 4; ++c) {
        VehicleCorner& corner = vh.corners[static_cast<std::size_t>(c)];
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

    // --- What acts on the car besides (task 8.3) ---
    for (int a = 0; a < 2; ++a) {
        if (!options.anti_roll_bars) break;
        if (auto bar = make_anti_roll_bar(vh, a)) {
            vh.anti_roll_bar[static_cast<std::size_t>(a)] = bar.get();
            sys.force_elements.push_back(std::move(bar));
        }
    }
    if (options.aerodynamics) {
        if (auto aero = make_aerodynamics(tmpl.chassis, vh.chassis_body, sys.model.gravity)) {
            vh.aerodynamics = aero.get();
            sys.force_elements.push_back(std::move(aero));
        }
    }
    add_drive_and_brakes(vh);
    return vh;
}

// ============================================================================
// The vehicle in a simulator
// ============================================================================

void Vehicle::connect(kernel::Simulator& sim)
{
    for (const kernel::StateElement* e : sim.state_elements()) {
        const bool own = (drivetrain && e == drivetrain.get()) || (powertrain && e == powertrain.get())
                      || (brakes && e == brakes.get());
        MBD_THROW_IF(own, "MBD-V012: Vehicle::connect: the vehicle is connected to this simulator already");
    }
    MBD_THROW_IF((drivetrain && drivetrain->connected()) || (powertrain && powertrain->connected())
                     || (brakes && brakes->connected()),
                 "MBD-V012: Vehicle::connect: the vehicle is connected to another simulator; build the car again for "
                 "this one");
    if (drivetrain) drivetrain->connect(sim, *this);
    if (powertrain) powertrain->connect(sim, *this);
    if (brakes) brakes->connect(sim, *this);
    start(sim);
}

void Vehicle::start(kernel::Simulator& sim) const
{
    // Its drive and its brakes have their states in the simulator they were
    // connected to.
    const std::array<std::pair<const kernel::StateElement*, bool>, 3> parts{
        {{drivetrain.get(), drivetrain && drivetrain->connected()},
         {powertrain.get(), powertrain && powertrain->connected()},
         {brakes.get(), brakes && brakes->connected()}}};
    for (const auto& [part, connected] : parts) {
        bool here = !connected;
        for (const kernel::StateElement* e : sim.state_elements()) here = here || e == part;
        MBD_THROW_IF(!here, "MBD-V012: Vehicle::start: the vehicle is connected to another simulator; build the car "
                            "again for this one");
    }
    if (drivetrain && drivetrain->connected()) drivetrain->start(sim);
    if (powertrain && powertrain->connected()) powertrain->start(sim);
    if (brakes && brakes->connected()) brakes->start(sim);
}

void Vehicle::reset_states(kernel::Simulator& sim) const
{
    for (std::size_t i = 0; i < sim.state_elements().size(); ++i) {
        const kernel::StateElement* e = sim.state_elements()[i];
        bool own = false;
        for (const VehicleCorner& c : corners) {
            own = own || (c.tire && e == static_cast<const kernel::StateElement*>(c.tire))
               || (c.top_mount && e == static_cast<const kernel::StateElement*>(c.top_mount));
        }
        if (own) e->initial_states(sim.x.segment(sim.state_offset(i), e->size()));
    }
}

void Vehicle::roll_wheels(kernel::Simulator& sim) const
{
    for (const VehicleCorner& c : corners) {
        if (c.tire) set_free_rolling(sim, c.wheel_body, *c.tire);
    }
}

void Vehicle::set_speed(kernel::Simulator& sim, Real V) const
{
    const Quat q = sim.states()[static_cast<std::size_t>(chassis_body)].q_WB;
    Vec3 heading = q * Vec3::UnitX();
    const Vec3 up = ground_up(sim.system.model.gravity);
    heading = (heading - heading.dot(up) * up).normalized();
    sim.v.setZero();
    sim.v.segment<3>(sim.system.model.idx_v[static_cast<std::size_t>(chassis_body)] + 3) = q.conjugate() * (V * heading);
    reset_states(sim);
    sim.refresh();
    roll_wheels(sim);
    start(sim);
}

Real Vehicle::speed(const kernel::Simulator& sim) const
{
    const RigidBodyState& s = sim.states()[static_cast<std::size_t>(chassis_body)];
    return s.v_WB.dot(s.q_WB * Vec3::UnitX());
}

void Vehicle::set_throttle(Real throttle)
{
    MBD_THROW_IF(options.drive == DriveModel::None, "MBD-V012: Vehicle::set_throttle: the car was built without a drive");
    if (powertrain) {
        powertrain->throttle = throttle;
    } else if (drivetrain) {
        drivetrain->throttle = throttle;
    }
}

void Vehicle::set_brake(Real pedal)
{
    MBD_THROW_IF(options.brakes == BrakeModel::None, "MBD-V012: Vehicle::set_brake: the car was built without brakes");
    if (brakes) {
        brakes->pedal = pedal;
    } else if (drivetrain) {
        drivetrain->brake = pedal;
    }
}

void Vehicle::place(kernel::Simulator& sim) const
{
    put_at_design(sim);
    if (spec.front_axle.shims.changed() || spec.rear_axle.shims.changed()) {
        (void)assemble(sim);
        (void)settle(sim);
    } else if (spec.front_axle.wheel_centre_right || spec.rear_axle.wheel_centre_right) {
        (void)settle(sim);   // the placement is of the left wheel centres
    }
    start(sim);
}

kernel::AssemblyReport Vehicle::assemble(kernel::Simulator& sim) const
{
    put_at_design(sim);
    // The car's bodies and constraints alone, with each corner's spring unit
    // held at its length: two points of a chassis and a corner's part, or of a
    // rocker's, so a distance (a simple corner's unit is its slider).
    kernel::System linkage;
    linkage.model = sim.system.model;
    linkage.constraints = sim.system.constraints;
    kernel::AssemblyOptions o;
    o.hold_joint(linkage.model, chassis_body);
    for (const VehicleCorner& k : corners) {
        if (k.type == SuspensionType::Simple) {
            o.hold_joint(linkage.model, k.upright_body);
        } else {
            linkage.constraints.push_back(
                std::make_shared<kernel::Distance>(k.spring_end1, k.spring_end2, k.design_spring_length));
        }
    }
    // A rack that its command drives is held by it; one that the column
    // drives is held here.
    for (std::size_t a = 0; a < 2; ++a) {
        if (rack_body[a] > 0 && !rack[a]) o.hold_joint(linkage.model, rack_body[a]);
    }
    kernel::Simulator closing(linkage);
    closing.q = sim.q;
    closing.v.setZero();
    closing.time = sim.time;
    const kernel::AssemblyReport r = kernel::assemble(closing, o);
    MBD_THROW_IF(!r.positions_assembled,
                 "MBD-V013: Vehicle::assemble: the car's linkages do not close with its setup's lengths (AxleShims):\n"
                     + r.summary(linkage.model));
    sim.q = r.q;
    sim.v.setZero();
    reset_states(sim);
    sim.refresh();
    return r;
}

kernel::StaticReport Vehicle::settle(kernel::Simulator& sim) const
{
    reset_states(sim);
    start(sim);
    // Its drive and its brakes left out: an engine idles, and a closed clutch
    // or a converter would push the car it is to rest.
    struct Still {
        std::vector<bool*> acts;
        explicit Still(const Vehicle& v)
        {
            if (v.drivetrain) acts.push_back(&v.drivetrain->acts);
            if (v.powertrain) acts.push_back(&v.powertrain->acts);
            if (v.brakes) acts.push_back(&v.brakes->acts);
            for (bool* a : acts) *a = false;
        }
        ~Still()
        {
            for (bool* a : acts) *a = true;
        }
    };
    kernel::StaticReport r;
    {
        const Still still(*this);
        kernel::StaticOptions o;
        o.tolerance = 1e-8;
        if (column.wheel_body > 0 && spec.steering.input == SteeringInput::WheelTorque) {
            // A rack that nothing drives is held where it is, as on a setup
            // pad: on slip plates a car whose sides differ would turn its
            // wheels. (Its column is free, and unwinds.)
            kernel::System held = sim.system;
            const Real travel = sim.q(sim.system.model.idx_q[static_cast<std::size_t>(rack_body[0])]);
            held.constraints.push_back(std::make_shared<kernel::JointDriver>(held.model, rack_body[0],
                                                                             kernel::TimeFunction::constant(travel)));
            kernel::Simulator pad(held);
            pad.q = sim.q;
            pad.v.setZero();
            pad.time = sim.time;
            pad.refresh();
            r = kernel::static_equilibrium(pad, o);
            sim.q = pad.q;
            sim.v.setZero();
        } else {
            r = kernel::static_equilibrium(sim, o);
        }
    }
    MBD_THROW_IF(!r.converged, "MBD-V013: Vehicle::settle: the car does not settle:\n" + r.summary(sim.system.model));
    reset_states(sim);
    sim.refresh();
    return r;
}

/// The analytic placement at the design position (Vehicle::place).
void Vehicle::put_at_design(kernel::Simulator& sim) const
{
    const VehicleTemplate& t = spec;
    const kernel::Model& model = sim.system.model;
    sim.q = model.neutral_configuration();
    sim.v.setZero();

    // Each axle's loaded radius. At the design position every wheel centre
    // is at its axle's point (build_vehicle put a simple corner's mount
    // above it so that it is).
    std::array<Real, 2> radius{};
    for (std::size_t a = 0; a < 2; ++a) {
        const TyreBody tyre = (a == 0 ? t.front_axle : t.rear_axle).tyre_body();
        radius[a] = tyre.free_radius - design_tyre_load[a] / tyre.vertical_stiffness;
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
    const int cq = model.idx_q[static_cast<std::size_t>(chassis_body)];
    sim.q(cq + 2) = h;
    // The free joint's quaternion (x, y, z, w): a turn by theta about Y.
    sim.q(cq + 3) = 0.0;
    sim.q(cq + 4) = std::sin(0.5 * theta);
    sim.q(cq + 5) = 0.0;
    sim.q(cq + 6) = std::cos(0.5 * theta);
    // A simple corner's slider: the distance from its mount down to its
    // wheel centre, its spring's length at the design position.
    for (const VehicleCorner& c : corners) {
        if (c.type != SuspensionType::Simple) continue;
        sim.q(model.idx_q[static_cast<std::size_t>(c.upright_body)]) = c.design_spring_length;
    }
    reset_states(sim);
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
