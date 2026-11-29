#pragma once

// A car as a model (plan task 8.3, decisions D77 and D78): build_vehicle makes
// it in a kernel::System from its specification (VehicleTemplate,
// mbd/vehicle/vehicle_template.hpp, or a file, mbd/io/vehicle_file.hpp), as
// finely as ModelOptions say, and gives a Vehicle: its parts by name, and what
// a driver does to it.

#include "mbd/analysis/position_kinematics.hpp"
#include "mbd/forces/aerodynamics.hpp"
#include "mbd/forces/anti_roll_bar.hpp"
#include "mbd/forces/force_element.hpp"
#include "mbd/forces/hysteresis.hpp"
#include "mbd/forces/rotational_spring_damper.hpp"
#include "mbd/forces/spring_damper.hpp"
#include "mbd/forces/tire.hpp"
#include "mbd/kernel/assembly.hpp"
#include "mbd/kernel/constraints.hpp"
#include "mbd/kernel/simulator.hpp"
#include "mbd/kernel/statics.hpp"
#include "mbd/vehicle/brakes.hpp"
#include "mbd/vehicle/drivetrain.hpp"
#include "mbd/vehicle/powertrain.hpp"
#include "mbd/vehicle/suspension/double_wishbone.hpp"
#include "mbd/vehicle/suspension/mcpherson.hpp"
#include "mbd/vehicle/suspension/multilink.hpp"
#include "mbd/vehicle/suspension/solid_axle.hpp"
#include "mbd/vehicle/suspension/trailing_arm.hpp"
#include "mbd/vehicle/vehicle_template.hpp"
#include "mbd/vehicle/wheel.hpp"

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mbd {

// ============================================================================
// Steering rack
// ============================================================================

/// A steering command (task 7.7): a value held, or a function of time
/// followed. A held value changes in a step when it is set between steps (the
/// next projection moves the mechanism there); a function's rate and
/// acceleration enter the equations of motion (F10). It is a rack's travel
/// [m], a steering wheel's angle [rad] or the torque on it [N m].
struct SteeringCommand {
    Real held{0.0};
    kernel::TimeFunction path;
    bool follow_path{false};

    Real value(Real t) const { return follow_path ? path.value(t) : held; }
    Real rate(Real t) const { return follow_path ? path.rate(t) : Real(0.0); }
    Real acceleration(Real t) const { return follow_path ? path.acceleration(t) : Real(0.0); }
    /// Hold `x` from now on.
    void hold(Real x)
    {
        held = x;
        follow_path = false;
    }
    /// Follow `f` from now on.
    void follow(kernel::TimeFunction f)
    {
        path = std::move(f);
        follow_path = true;
    }
};

/// A steering rack's command: its travel [m], positive to the left.
using SteeringRack = SteeringCommand;

/// A steering column (task 7.7): the steering wheel and the pinion, each on
/// a hinge about the column's axis on the chassis, a torsion spring between
/// them, the pinion geared to the rack.
struct SteeringColumn {
    BodyIndex wheel_body{0};
    BodyIndex pinion_body{0};
    /// The rack's travel per radian of the pinion [m/rad], signed so that a
    /// positive steering wheel angle turns the car left.
    Real pinion_ratio{0.0};
    Real rack_limit{0.0};                     ///< The rack's stops [m]
    RotationalSpringDamper* column{nullptr};  ///< The compliance
    /// The steering wheel's angle [rad] (WheelAngle) or the torque on it [N m]
    /// (WheelTorque).
    std::shared_ptr<SteeringCommand> command;
};

// ============================================================================
// Per-corner data in the vehicle handle
// ============================================================================

struct VehicleCorner {
    /// The body that carries the wheel: the upright of a linkage corner, the
    /// slider of a simple one. It steers (linkage corners), takes the spring
    /// and the anti-roll bar, and the brake reacts on it. Its origin is the
    /// wheel centre; toe and camber are read from it.
    BodyIndex upright_body{0};
    BodyIndex wheel_body{0};       ///< The wheel, on its spin joint on the upright; the tyre's body
    BodyIndex lca_body{0};         ///< LCA body (0 for Simple suspension)
    BodyIndex uca_body{0};         ///< UCA body (0 for Simple/McPherson)
    FullTireForce* tire{nullptr};
    SuspensionType type{SuspensionType::Simple};

    // Steering of a linkage corner (DWB, McPherson) on a steered axle: the tie
    // rod's inner point is on the axle's rack. Simple corners steer the tyre.
    bool on_rack{false};                   ///< Tie rod attached to a steering rack
    Real rack_per_rad{0.0};                ///< Rack travel per radian of toe, calibrated
    std::size_t tierod_constraint_idx{0};  ///< Index in System::constraints (linkage corners)

    // The spring unit of a linkage corner (task 7.6, D67)
    /// The wheel centre in the upright's frame: zero but for a solid axle,
    /// whose frame is at its centre.
    Vec3 wheel_center_in_upright{Vec3::Zero()};
    BodyIndex rocker_body{0};     ///< The pushrod's rocker (SpringLayout::Pushrod), 0 otherwise
    /// Where the anti-roll bar's drop link meets the corner: the lower arm of
    /// a double wishbone or McPherson, else the upright (trailing arm, axle).
    BodyIndex arb_link_body{0};
    /// That body's frame's origin at the reference, in the chassis's frame
    /// (its axes are the chassis's there).
    Vec3 arb_link_origin{Vec3::Zero()};
    BodyIndex arb_half_body{0};   ///< This side's half of an anti-roll bar on drop links, 0 otherwise
    /// The unit's ends, each a point in its body's frame: the chassis's (or
    /// the rocker's frame's carrier) first, the corner's second.
    kernel::Marker spring_end1, spring_end2;
    SpringDamper* spring{nullptr};       ///< The unit's spring and, without a top mount, its damper
    SpringDamper* stops{nullptr};        ///< Its bump and rebound stops, when it has any
    MaxwellDamper* top_mount{nullptr};   ///< Its damper in series with its top mount, when it has one
    Real design_spring_force{0.0};       ///< The spring's force at the design position, pushing apart [N]
    Real design_spring_length{0.0};      ///< The unit's length there [m]

    /// The corner's unsprung mass [kg] (task 7.11, D72): the weight its tyre
    /// carries from the corner's own parts, the chassis held and the spring
    /// taken away, over g. By virtual work at the design position: each part's
    /// mass times the rise of its centre of mass per rise of the tyre's
    /// contact (corner_motion's weight_rate over its contact_rate). A wheel
    /// and an upright count about whole, an arm about half. A simple corner's
    /// is its wheel's mass.
    Real unsprung_mass{0.0};
};

// ============================================================================
// How finely to model a car (task 8.3, D77)
// ============================================================================

/// What drives the car.
enum class DriveModel {
    AsGiven,      ///< The specification's powertrain if it has one, else its drivetrain
    None,
    Simple,       ///< The drivetrain without states (Drivetrain)
    Powertrain    ///< The powertrain with states; MBD-V012 if the specification has none
};

/// What brakes it.
enum class BrakeModel {
    AsGiven,      ///< The specification's brake system if it has one, else its drivetrain's brakes
    None,
    Simple,       ///< The drivetrain's brakes
    System        ///< The brake system with line pressures; MBD-V012 if the specification has none
};

/// How an axle's suspension is modelled.
enum class SuspensionModel {
    AsGiven,
    Simple   ///< A simple corner on each side, derived from the linkage (simplified)
};

/// How an axle's tyres are modelled.
enum class TyreFidelity {
    AsGiven,
    Linear   ///< The linear tyre with saturation, derived from the axle's tyre (simplified)
};

/// How build_vehicle models a specification: the car is the specification's,
/// the model's fidelity is chosen here, subsystem by subsystem.
struct ModelOptions {
    std::array<SuspensionModel, 2> suspension{{SuspensionModel::AsGiven, SuspensionModel::AsGiven}};  ///< Front, rear
    std::array<TyreFidelity, 2> tyres{{TyreFidelity::AsGiven, TyreFidelity::AsGiven}};                ///< Front, rear
    DriveModel drive{DriveModel::AsGiven};
    BrakeModel brakes{BrakeModel::AsGiven};
    bool aerodynamics{true};     ///< The aerodynamic forces (none if the car has no map and no areas)
    bool anti_roll_bars{true};   ///< The anti-roll bars, as force elements or on drop links

    /// The car without its drive, brakes and aerodynamics: the chassis on
    /// its suspension, tyres and steering.
    static ModelOptions rolling_chassis()
    {
        ModelOptions o;
        o.drive = DriveModel::None;
        o.brakes = BrakeModel::None;
        o.aerodynamics = false;
        return o;
    }
};

/// The specification of the simpler car that `options` ask for (their
/// suspension and tyres; the others are the builder's), derived from the full
/// one: what build_vehicle builds. With both as given, `spec` itself.
///
/// A **simple suspension** has, at the design position, the linkage's
///   - wheel rate: the tyre load's change per rise of the contact, by virtual
///     work at wheel travels about the design position, so that the change
///     of the motion ratio and the parts' weight count with the spring;
///   - wheel damping: the damper's slope at rest times the motion ratio
///     squared (a top mount is left out);
///   - unsprung mass, its wheel spinning as before, the rest on the carrier;
///   - anti-roll stiffness (k_arb, whether on drop links or not);
/// and the parts' other mass on the chassis, so that the car's mass, its
/// centre of mass and its inertia at the design position are the full car's.
/// What a simple corner cannot have is gone: camber and toe change, scrub,
/// the roll centre and anti-dive of the linkage (its wheels move straight
/// down in the chassis), the stops, the curves away from the design position,
/// the compliance of rack and column (the tyres steer by Ackermann's angles).
/// MBD-V012 for a solid axle, whose wheels do not move apart.
///
/// A **linear tyre** has, at the axle's load at rest, the tyre's slip
/// stiffnesses, relaxation lengths, pneumatic trail at small slip and rolling
/// resistance (at 16.7 m/s), and the geometric mean of its two peak
/// frictions; its radius, vertical stiffness and damping are the tyre's. What
/// it leaves out: load sensitivity, camber, combined slip but for the
/// friction circle, the overturning moment, the shifts at zero slip.
VehicleTemplate simplified(const VehicleTemplate& spec, const ModelOptions& options);

// ============================================================================
// The vehicle (task 8.3, D77)
// ============================================================================

enum class Corner { FL = 0, FR = 1, RL = 2, RR = 3 };

/// A car built in a System by build_vehicle: where its parts are, the parts
/// themselves (its drive, brakes, aerodynamics, bars), and what a driver does
/// to it. It owns its drivetrain or powertrain and its brakes; the System's
/// force elements share them, so that they live as long as either does.
/// Copies share them too.
///
///     System sys;
///     Vehicle car = build_vehicle(sys, io::load_vehicle("car.json"));
///     Simulator sim(sys);
///     car.connect(sim);         // its parts with states of their own
///     car.place(sim);           // at rest on the road
///     sim.initialize();
///     car.set_throttle(0.3);
///     sim.run(5.0, 1e-3);
struct Vehicle {
    VehicleTemplate spec;        ///< What the car was built from: the specification given, simplified as asked
    ModelOptions options;        ///< How it was modelled

    BodyIndex chassis_body{1};
    std::array<VehicleCorner, 4> corners; ///< FL=0, FR=1, RL=2, RR=3

    /// Steering racks of the front and rear axles: present when the axle is
    /// steered and has linkage suspension (rack body index 0 otherwise).
    std::array<BodyIndex, 2> rack_body{{0, 0}};
    std::array<std::shared_ptr<SteeringRack>, 2> rack;

    /// Each axle's tyre load at rest, per wheel [N], from the masses the
    /// builder made and where they lie (task 7.6): what the linkage
    /// corners' springs were set to carry at their design position.
    std::array<Real, 2> design_tyre_load{{0.0, 0.0}};
    /// The torsion of each axle's anti-roll bar on drop links (front, rear;
    /// null without one): its stiffness and damping are those that give the
    /// axle's k_arb and c_arb at the wheels.
    std::array<RotationalSpringDamper*, 2> arb_torsion{{nullptr, nullptr}};
    /// Each axle's anti-roll bar as a force element (null without one).
    std::array<AntiRollBar*, 2> anti_roll_bar{{nullptr, nullptr}};
    /// The aerodynamic forces (null without them).
    AerodynamicForce* aerodynamics{nullptr};

    /// The front axle's steering column, when the specification's steering
    /// input is the steering wheel's angle or a torque on it (task 7.7);
    /// empty (bodies 0) otherwise.
    SteeringColumn column;

    /// What drives and brakes the car, by its options; null when it has not.
    /// The simple drivetrain is there for a simple drive, simple brakes, or
    /// both (its engine or its brakes without torque when only one is).
    std::shared_ptr<Drivetrain> drivetrain;
    std::shared_ptr<Powertrain> powertrain;
    std::shared_ptr<BrakeSystem> brakes;

    // --- Named access ---

    VehicleCorner& corner(Corner c) { return corners[static_cast<std::size_t>(c)]; }
    const VehicleCorner& corner(Corner c) const { return corners[static_cast<std::size_t>(c)]; }
    FullTireForce* tire(int c) { return corners[static_cast<std::size_t>(c)].tire; }
    const FullTireForce* tire(int c) const { return corners[static_cast<std::size_t>(c)].tire; }
    BodyIndex wheel(int c) const { return corners[static_cast<std::size_t>(c)].wheel_body; }
    BodyIndex upright(int c) const { return corners[static_cast<std::size_t>(c)].upright_body; }

    // --- In a simulator ---

    /// Attach the car's drive and brakes to a simulator of its System (once:
    /// MBD-V012 the second time) and start them from its state. The other
    /// parts are in the System since build_vehicle.
    void connect(kernel::Simulator& sim);

    /// Place the car at rest at its static equilibrium, its drive and brakes
    /// started there: the simulator's state is set and its kinematics
    /// refreshed.
    ///
    /// Each linkage corner at its design position, which its spring was set to
    /// hold under design_tyre_load, each simple corner at its spring's length
    /// under its load less its wheel's weight, the chassis raised and pitched
    /// so that every wheel centre is at its tyre's loaded radius above the
    /// road. At rest there to within the gravity's small turn into the pitched
    /// chassis's axes.
    ///
    /// A car whose setup differs from its design (AxleShims, task 8.4) does
    /// not stand there: it is assembled from that position (assemble) and
    /// settled (settle). A car with a right wheel centre of its own is settled.
    void place(kernel::Simulator& sim) const;

    /// Close the car's linkages with its setup's lengths (task 8.4, D51): from
    /// the design position, the chassis's pose, the racks and each corner's
    /// installed coordinate, its spring unit's length (a simple corner's
    /// slider), held, the rest assembled by the kernel (kernel::assemble). To
    /// look at what the adjustments do to the corners before the car settles on
    /// its springs. Throws MBD-V013 when the linkages do not close.
    kernel::AssemblyReport assemble(kernel::Simulator& sim) const;

    /// Settle the car by statics from where it is: its steering held where it
    /// is (a rack that a torque steers too: the setup clamps it, task 8.4), its
    /// drive and its brakes applying nothing (an idling engine behind a closed
    /// clutch would push the car that is settled), its tyres not holding their
    /// contacts (as on slip plates).
    /// Throws MBD-V013 when it does not settle.
    kernel::StaticReport settle(kernel::Simulator& sim) const;

    /// Give the car, where it stands, the speed V [m/s] along its heading in
    /// the horizontal plane: the chassis's velocity, its wheels rolling
    /// freely, its drive and brakes started there. Its other speeds are zero.
    void set_speed(kernel::Simulator& sim, Real V) const;

    /// Set every wheel spinning at its free-rolling rate for the simulator's
    /// present state (set_free_rolling): after giving the chassis a speed, so
    /// that the tyres do not start by skidding.
    void roll_wheels(kernel::Simulator& sim) const;

    /// Start the drive and the brakes from the simulator's present state, if
    /// they are connected: the gear, the engine's and the driveline's speeds,
    /// no line pressure, no wheel locked.
    void start(kernel::Simulator& sim) const;

    /// The chassis's velocity along its own X axis [m/s].
    Real speed(const kernel::Simulator& sim) const;

    /// The states of its elements (the tyres' deflections, the top mounts')
    /// as a simulator starts them: place and set_speed call it.
    void reset_states(kernel::Simulator& sim) const;

    /// Put the car at its design position (place, without its setup's
    /// adjustments, which its linkages then do not close with).
    void put_at_design(kernel::Simulator& sim) const;

    // --- What a driver does ---

    /// 0 to 1; MBD-V012 for a car without a drive.
    void set_throttle(Real throttle);
    /// 0 to 1, the pedal; MBD-V012 for a car without brakes.
    void set_brake(Real pedal);

    /// Steer by delta, the angle of a single front wheel at the axle's centre
    /// (bicycle model). Simple corners get their Ackermann angle directly as
    /// tyre steer angle. Linkage axles move their rack by delta times the
    /// axle's mean calibrated ratio; the toe of each wheel then follows from
    /// the linkage geometry. Takes effect at the next step's projection.
    ///
    /// With a steering wheel (task 7.7): its angle is held at steering_ratio
    /// delta (WheelAngle), a step that the column passes on to the pinion and
    /// the rack dynamically; a steered rear axle's rack as before. A car
    /// steered by a torque (WheelTorque) throws MBD-V005: use
    /// set_steering_torque or steer.
    void set_steering(Real delta);

    /// Steer the front axle by a function of time (task 7.7): its rack's
    /// travel [m] (RackTravel), its steering wheel's angle [rad] (WheelAngle)
    /// or the torque on it [N m] (WheelTorque). Its rate and acceleration
    /// enter the equations of motion. Throws MBD-V005 for a car whose front
    /// axle is not steered by a rack.
    void steer(const kernel::TimeFunction& f);

    /// Hold a torque on the steering wheel [N m], positive turning it left
    /// (WheelTorque; MBD-V005 otherwise).
    void set_steering_torque(Real torque);

    void clear_steering()
    {
        set_steering(0.0);
    }

    /// Put every tyre, and the aerodynamics' ride heights, on `road`
    /// (mbd/forces/road.hpp); they start on a level road at height 0.
    void set_road(const std::shared_ptr<const Road>& road);
};

// ============================================================================
// Builder: internal helpers
// ============================================================================

namespace detail {

/// Throws MBD-V013 for an adjustment (AxleShims) that the axle's suspension
/// does not have.
void check_adjustments(const AxleConfig& ax, const char* where);

/// Mirror a hardpoint for the right side of the vehicle: ISO 8855 has +Y to
/// the left, so right side hardpoints have Y negated (mbd::mirrored).
inline Vec3 mirror_y(const Vec3& v) { return mirrored(v); }

/// Build a simple (prismatic) corner.
VehicleCorner build_simple_corner(
    kernel::System& sys,
    BodyIndex chassis_body,
    const Vec3& mount_pos_chassis,
    const AxleConfig& axle,
    const std::string& name,
    Real seat = 0.0);

/// A corner's mechanism parameters from its axle's hardpoints, on one side:
/// a double wishbone, a McPherson strut, a five-link, a trailing arm, and a
/// solid axle (the whole axle), all in the vehicle frame.
DoubleWishboneParams make_dwb_params_for_corner(const AxleConfig& ax, bool is_right_side);
McPhersonParams make_mcpherson_params_for_corner(const AxleConfig& ax, bool is_right_side);
MultilinkParams make_five_link_params_for_corner(const AxleConfig& ax, bool is_right_side);
TrailingArmParams make_trailing_arm_params_for_corner(const AxleConfig& ax, bool is_right_side);
SolidAxleParams make_solid_axle_params(const AxleConfig& ax);

/// The mechanism of one linkage corner (double wishbone, McPherson,
/// five-link, trailing arm) on `chassis_body`, as build_vehicle makes it
/// (task 7.6): its bodies, joints and constraints, its wheel, a pushrod's
/// rocker, and where its spring unit's ends and its drop link are; not its
/// spring unit nor its tyre. The tie rod's (toe link's) inner point is on
/// `tierod_body`. Throws MBD-V002 for a steered trailing arm.
VehicleCorner build_linkage_corner(kernel::System& sys, BodyIndex chassis_body, const AxleConfig& ax,
                                  bool is_right_side, BodyIndex tierod_body, const std::string& name);

/// A solid axle's mechanism, its two wheels and its spring units' ends (left
/// corner first); not its spring units nor its tyres. Throws MBD-V002 for a
/// steered solid axle.
std::array<VehicleCorner, 2> build_solid_axle_corners(kernel::System& sys, BodyIndex chassis_body,
                                                     const AxleConfig& ax, const std::string& name);

/// One half of an anti-roll bar on drop links, on the side of `corner` (the
/// right side mirrored): the half on a hinge about Y at its bearing on the
/// chassis, its frame there with the chassis's axes at the reference, and its
/// drop link to the corner. The torsion between the halves is added by
/// build_vehicle, once the bar's motion is known.
void build_anti_roll_bar_half(kernel::System& sys, BodyIndex chassis_body, const AxleConfig& ax,
                              VehicleCorner& corner, bool is_right_side);

/// True when the axle's anti-roll bar acts through drop links: asked for,
/// on a linkage (a simple corner has nothing for a drop link to meet).
inline bool anti_roll_bar_on_links(const AxleConfig& ax)
{
    return ax.arb_links.enabled && ax.suspension_type != SuspensionType::Simple;
}

/// How a linkage corner's parts move with its wheel at the design position,
/// per unit of wheel-centre travel up (task 7.6): one side, or a solid axle's
/// two in heave.
struct CornerMotion {
    int sides{1};
    std::array<Real, 2> spring_length{{0.0, 0.0}};   ///< Each spring unit's length [m]
    std::array<Real, 2> spring_rate{{0.0, 0.0}};     ///< Its rate of extension [m/m]: the motion ratio
    std::array<Real, 2> contact_rate{{0.0, 0.0}};    ///< The rate of rise of each tyre's contact point [m/m]
    /// Each upright's turn about its tyre's heading [rad/m]: the camber's
    /// rate, along which the tyre's overturning moment does work.
    std::array<Real, 2> camber_rate{{0.0, 0.0}};
    std::array<Real, 2> bar_rate{{0.0, 0.0}};        ///< Each anti-roll bar half's turn about Y [rad/m]
    /// sum of m_i dz_i/dt over the moving bodies: the rate at which their
    /// weight does work, over g [kg].
    Real weight_rate{0.0};
    /// The fastest turn of any of the corner's bodies [rad/m], the wheels'
    /// spins left out.
    Real largest_turn{0.0};
};

/// The motion of axle `axle`'s left corner (0 front, 1 rear; or of a solid
/// axle) of `tmpl` at its design position, the tyres at `loaded_radius`, from
/// the velocities of build_corner_rig's mechanism (Kinematics). Throws
/// MBD-V003 when the mechanism does not solve or its spring unit does not
/// move with the wheel.
/// With `travel` [m], at that rise of the wheel centre from its design
/// position; with `side` 1 the right corner (a solid axle is one).
CornerMotion corner_motion(const VehicleTemplate& tmpl, int axle, Real loaded_radius, Real travel = 0.0, int side = 0);

/// The force (pushing apart, [N]) each spring unit must carry for the
/// corner to rest at its design position with each tyre carrying
/// tyre_load, by virtual work along the motion: the springs' power, the
/// tyres' and the weights' add to zero,
///     F sum(spring_rate) + tyre_load sum(contact_rate)
///       + overturning (camber_rate[0] - camber_rate[1]) - g weight_rate = 0,
/// overturning the left tyre's moment about its heading at rest (the right
/// one's is its mirror image).
Real design_spring_force(const CornerMotion& m, Real tyre_load, Real overturning);

/// Add the corner's spring unit between its ends: the spring (free length
/// so that it pushes with design_force at design_length), the damper (or a
/// MaxwellDamper with the top mount), and the stops, each measured from
/// design_length; its seat moved by `seat` [m] towards the spring. Fills the corner's spring, stops, top_mount and design
/// values.
void add_spring_unit(kernel::System& sys, const AxleConfig& ax, VehicleCorner& corner, Real design_force,
                     Real design_length, Real seat = 0.0);

/// A steering rack: a bar of `mass` [kg] sliding along the chassis Y (lateral)
/// axis, positive travel to the left, its frame the chassis frame at zero
/// travel, driven by its command when `rack` is not null.
BodyIndex add_steering_rack(kernel::System& sys, BodyIndex chassis_body,
                                   const std::shared_ptr<SteeringRack>& rack,
                                   const std::string& name, const Vec3& mass_centre = Vec3::Zero(),
                                   Real mass = 1.0);

/// A steering column on `chassis_body` for the rack `rack_body` (task 7.7):
/// the pinion and the steering wheel, each on a hinge about the column's
/// axis through the chassis frame's origin; the pinion geared to the rack by
/// a JointCoupler, rack travel = pinion_ratio times the pinion's angle; the
/// column's torsion spring between them; the rack's stops at +-rack_limit; and
/// the input: a driver on the steering wheel's hinge (WheelAngle) or a torque
/// on it (WheelTorque), each following the column's command. Throws MBD-V005
/// for RackTravel, a column axis along the rack, or a ratio of zero.
SteeringColumn add_steering_column(kernel::System& sys, BodyIndex chassis_body, BodyIndex rack_body,
                                   const SteeringConfig& config, Real pinion_ratio, Real rack_limit);

/// Rack travel per radian of toe for one corner: the corner alone on a fixed
/// chassis, its rack moved by 5 mm, the toe measured before and after.
/// Returns 0 if the mechanism cannot be solved or is not on a rack.
Real calibrate_rack(const VehicleTemplate& tmpl, const AxleConfig& ax, bool is_right);

} // namespace detail

// ============================================================================
// Main builder function
// ============================================================================

/// Build a complete vehicle on a kernel system from a template.
///
/// The builder creates:
///   - Chassis on a free joint (the System's next body)
///   - A steering rack for each steered axle with linkage suspension
///   - 4 corners with suspension, springs, dampers, and tires, each wheel on
///     its spin joint on the corner's upright (task 7.3)
///   - its anti-roll bars and aerodynamic forces, and its drive and brakes,
///     as `options` say; Vehicle::connect attaches the last two to a simulator
///
/// The vehicle layer uses ISO 8855 axes (X forward, Y left, Z up; plan task
/// 7.1, mbd/vehicle/axes.hpp): the model's gravity is set to -Z. The tyres
/// start on a level road at height 0; Vehicle::set_road gives them another.
Vehicle build_vehicle(kernel::System& sys, const VehicleTemplate& spec, const ModelOptions& options = ModelOptions());

// ============================================================================
// Kinematic analysis helper: build standalone corner for sweep
// ============================================================================

/// Build a standalone DWB corner (ground-mounted) for kinematic analysis,
/// with its bump driver (see Kinematics). Returns the corner handle and the
/// index of the bump driver.
std::pair<DoubleWishboneCorner, std::size_t> build_dwb_for_analysis(
    kernel::System& sys,
    const VehicleTemplate& tmpl,
    int corner_idx);

/// Build a standalone McPherson corner for kinematic analysis.
std::pair<McPhersonCorner, std::size_t> build_mcpherson_for_analysis(
    kernel::System& sys,
    const VehicleTemplate& tmpl,
    int corner_idx);

/// A linkage corner of a template alone on a fixed chassis, for analysis
/// (task 7.6): what build_corner_rig made.
struct CornerRig {
    BodyIndex chassis_body{1};                ///< On a fixed joint at the world's origin
    std::vector<VehicleCorner> corners;        ///< One, or a solid axle's two (left first)
    std::vector<std::size_t> drivers;         ///< The bump drivers, one per corner, in sys.constraints
};

/// The corner `corner_idx` (FL = 0, FR, RL, RR) of `tmpl` as build_vehicle
/// makes its mechanism, on a fixed chassis, its tie rod on the chassis, with
/// a bump driver per wheel holding the wheel centre's height at its design
/// value plus t; no spring unit,
/// tyre or anti-roll bar torsion, but an anti-roll bar's half and drop link
/// if the axle has them. A solid axle comes whole, both drivers +t (heave).
/// Throws MBD-V002 for a simple corner.
CornerRig build_corner_rig(kernel::System& sys, const VehicleTemplate& tmpl, int corner_idx);

} // namespace mbd
