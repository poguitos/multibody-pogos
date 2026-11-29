#pragma once

// A car's specification (plan tasks 2.7 and 8.1): its chassis, axles,
// steering, drivetrain, and what it may have besides. Data only: build_vehicle
// (mbd/vehicle/vehicle.hpp) makes the model from it.

#include "mbd/forces/aerodynamics.hpp"
#include "mbd/forces/curve.hpp"
#include "mbd/forces/tire.hpp"
#include "mbd/vehicle/brakes.hpp"
#include "mbd/vehicle/drivetrain_params.hpp"
#include "mbd/vehicle/powertrain.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mbd {

// ============================================================================
// Suspension type enum
// ============================================================================

enum class SuspensionType {
    Simple,         ///< Single prismatic joint (simplest, fastest)
    DoubleWishbone, ///< DWB with loop constraints (kinematically accurate)
    McPherson,      ///< McPherson strut with loop constraints
    FiveLink,       ///< A free upright held by five links (task 7.6)
    TrailingArm,    ///< One arm hinged to the chassis carries the hub (task 7.6); not steered
    SolidAxle       ///< One axle carries both wheels, on four links (task 7.6); not steered
};

/// How a linkage corner's spring unit (its spring, damper and stops) meets
/// the suspension (task 7.6). A McPherson strut's unit is always along the
/// strut, a solid axle's and a trailing arm's always between the chassis
/// and the axle or arm.
enum class SpringLayout {
    CoilOver,   ///< Between the chassis and an arm or the upright
    Pushrod     ///< Double wishbone: a pushrod from the lower arm turns a rocker on the chassis, the unit between rocker and chassis
};

// ============================================================================
// The vehicle frame and the hardpoint tables (plan task 8.1, D74)
// ============================================================================
//
// Every point of a vehicle is given in the vehicle frame: ISO 8855's axes (X
// forward, Y left, Z up), its origin on the ground below the middle of the
// front axle at the design ride height. The chassis body's frame is the
// vehicle frame. A hardpoint table holds a left corner's points; the right
// corner's are their mirror images in the X-Z plane unless the axle gives a
// table of its own for the right (AxleConfig's *_right members). The default
// tables are an example corner whose wheel centre is at
// example_wheel_centre; `translated` moves a table, AxleConfig::move_to an
// axle with all its tables.

/// The default tables' wheel centre: a front left wheel 0.8 m from the centre
/// line, 0.30 m above the ground [m].
inline const Vec3 example_wheel_centre{0.0, 0.8, 0.30};

/// A point's (or a direction's) mirror image in the vehicle's X-Z plane.
inline Vec3 mirrored(const Vec3& v) { return Vec3(v.x(), -v.y(), v.z()); }

/// Double wishbone (left corner): a point of each arm's axis on the chassis
/// with the axis's direction (each arm its own, task 8.6), the arms' outer ball
/// joints, the tie rod's ends, and the spring unit's mounts, coil-over or
/// pushrod and rocker.
struct DwbHardpoints {
    Vec3 lca_pivot{0.0, 0.40, 0.25};
    Vec3 lca_outer{0.0, 0.72, 0.20};
    Vec3 uca_pivot{0.0, 0.47, 0.43};
    Vec3 uca_outer{0.0, 0.70, 0.40};
    Vec3 tierod_inner{0.10, 0.38, 0.27};
    Vec3 tierod_outer{0.10, 0.72, 0.25};
    Vec3 lca_axis{Vec3::UnitX()};   ///< A direction
    Vec3 uca_axis{Vec3::UnitX()};   ///< A direction

    // The coil-over (SpringLayout::CoilOver): from the chassis to the lower arm.
    Vec3 spring_chassis{0.0, 0.72, 0.50};
    Vec3 spring_arm{0.0, 0.72, 0.20};

    // The pushrod (SpringLayout::Pushrod): from the lower arm to the rocker,
    // which turns about rocker_axis through rocker_pivot on the chassis; the
    // spring unit from the rocker to the chassis.
    Vec3 pushrod_arm{0.0, 0.68, 0.23};
    Vec3 rocker_pivot{0.0, 0.35, 0.48};
    Vec3 rocker_axis{Vec3::UnitX()};   ///< A direction
    Vec3 rocker_pushrod{0.0, 0.40, 0.51};
    // (The rocker's spring point outside its pivot, so that its lever on the
    // spring grows as the wheel rises; until task 8.3 it was inside, at 0.32,
    // and the falling lever outweighed the spring: a negative wheel rate.)
    Vec3 rocker_spring{0.0, 0.38, 0.55};
    Vec3 pushrod_spring_chassis{0.0, 0.08, 0.55};

    DwbHardpoints translated(const Vec3& d) const;
    DwbHardpoints mirrored() const;
};

/// McPherson strut (left corner): the lower arm's pivot (on arm_axis) and
/// ball joint, the strut's top mount on the chassis and a point of its axis
/// on the upright, the tie rod's ends.
struct McPhersonHardpoints {
    Vec3 lca_pivot{0.0, 0.40, 0.25};
    Vec3 lca_outer{0.0, 0.70, 0.20};
    Vec3 strut_top{0.0, 0.60, 0.70};
    Vec3 strut_lower{0.0, 0.77, 0.43};
    Vec3 tierod_inner{0.10, 0.38, 0.27};
    Vec3 tierod_outer{0.10, 0.73, 0.25};
    Vec3 arm_axis{Vec3::UnitX()};   ///< A direction

    McPhersonHardpoints translated(const Vec3& d) const;
    McPhersonHardpoints mirrored() const;
};

/// Five-link (left corner): each link's inner point (on the chassis; the
/// fifth, the toe link, on the rack of a steered axle) and outer point (on
/// the upright), and the coil-over from the chassis to the upright.
struct FiveLinkHardpoints {
    std::array<Vec3, 5> inner{{Vec3(-0.35, 0.40, 0.17), Vec3(0.00, 0.30, 0.17), Vec3(-0.25, 0.45, 0.44),
                               Vec3(0.05, 0.35, 0.44), Vec3(0.20, 0.35, 0.24)}};
    std::array<Vec3, 5> outer{{Vec3(-0.05, 0.77, 0.17), Vec3(0.00, 0.77, 0.14), Vec3(-0.05, 0.75, 0.42),
                               Vec3(0.05, 0.75, 0.42), Vec3(0.10, 0.77, 0.22)}};
    Vec3 spring_chassis{0.0, 0.68, 0.55};
    Vec3 spring_upright{0.0, 0.68, 0.20};

    FiveLinkHardpoints translated(const Vec3& d) const;
    FiveLinkHardpoints mirrored() const;
};

/// Trailing arm (left corner): the arm's hinge (a point on it and its
/// direction), and the coil-over from the chassis to the arm.
struct TrailingArmHardpoints {
    Vec3 pivot{0.45, 0.45, 0.32};
    Vec3 axis{Vec3::UnitY()};   ///< A direction
    Vec3 spring_chassis{-0.05, 0.65, 0.62};
    Vec3 spring_arm{-0.05, 0.65, 0.30};

    TrailingArmHardpoints translated(const Vec3& d) const;
    TrailingArmHardpoints mirrored() const;
};

/// Solid axle: the whole axle in one table (no right table). The lower
/// trailing links and the coil-overs are given on the left and mirrored for
/// the right; the central upper link and the Panhard rod (its chassis end on
/// the right, its axle end on the left) as they are.
struct SolidAxleHardpoints {
    Vec3 lower_chassis{0.50, 0.45, 0.25};
    Vec3 lower_axle{0.0, 0.45, 0.20};
    Vec3 upper_chassis{0.35, 0.0, 0.45};
    Vec3 upper_axle{0.0, 0.0, 0.42};
    Vec3 panhard_chassis{0.0, -0.55, 0.35};
    Vec3 panhard_axle{0.0, 0.55, 0.35};
    Vec3 spring_chassis{0.0, 0.55, 0.60};
    Vec3 spring_axle{0.0, 0.55, 0.30};

    SolidAxleHardpoints translated(const Vec3& d) const;
};

/// An anti-roll bar acting through drop links (task 7.6): a torsion bar
/// across the car in two halves, each turning in a bearing on the chassis
/// about the bar's lateral axis and pressed by a drop link from its arm's
/// end to the corner (the lower arm of a double wishbone or McPherson, else
/// the upright, the trailing arm or the axle); the bar's torsional
/// stiffness between the halves. The left half's points; the right half
/// mirrors them (the bar is one part: no right table).
struct AntiRollBarLinks {
    bool enabled{false};   ///< Off: AxleConfig::k_arb acts between the uprights, as a force element
    Vec3 bearing{-0.25, 0.40, 0.35};
    Vec3 arm_end{-0.05, 0.40, 0.35};
    Vec3 link_lower{-0.05, 0.50, 0.22};
    Real arm_mass{1.0};    ///< Each half, a rod from its bearing to its arm's end [kg]

    AntiRollBarLinks translated(const Vec3& d) const;
};

/// A stack of shims, or any adjustment given by a length (task 8.1, D51): its
/// thickness at the design position, where the hardpoints describe the car,
/// and in the car's setup [m]. The difference lengthens (or shortens) a link
/// by as much.
struct ShimStack {
    Real design{0.0};
    Real setup{0.0};
    Real change() const { return setup - design; }
};

/// An axle's adjustments, as the hardware sets them, on its left and right
/// corner (tasks 8.1 and 8.4). They change lengths in the model, and the
/// assembly and the statics find the car that has them (D51); one that its
/// suspension does not have is refused (MBD-V013).
struct AxleShims {
    /// Camber: the upper arm of a double wishbone lengthens along itself, at
    /// its ball joint; a McPherson's top mount moves outward (a camber plate);
    /// a five-link's two upper links (the third and fourth) lengthen.
    std::array<ShimStack, 2> camber{};
    /// Toe: the tie rod (a five-link's toe link) lengthens.
    std::array<ShimStack, 2> toe{};
    /// The pushrod lengthens (a double wishbone's, SpringLayout::Pushrod).
    std::array<ShimStack, 2> pushrod{};
    /// The spring's seat moves so as to compress the spring (a simple corner's,
    /// and any spring unit's): its free length grows by as much.
    std::array<ShimStack, 2> spring_seat{};
    /// The anti-roll bar's links: the bar carries nothing where the left wheel
    /// is this much higher than the right one, from the design position.
    ShimStack bar{};

    /// True when any setup differs from its design.
    bool changed() const
    {
        for (const std::array<ShimStack, 2>* s : {&camber, &toe, &pushrod, &spring_seat}) {
            if ((*s)[0].change() != 0.0 || (*s)[1].change() != 0.0) return true;
        }
        return bar.change() != 0.0;
    }
    /// The same stacks, each set as its design.
    AxleShims at_design() const
    {
        AxleShims d = *this;
        for (std::array<ShimStack, 2>* s : {&d.camber, &d.toe, &d.pushrod, &d.spring_seat}) {
            for (ShimStack& k : *s) k.setup = k.design;
        }
        d.bar.setup = d.bar.design;
        return d;
    }
};

// ============================================================================
// Axle configuration
// ============================================================================

struct AxleConfig {
    SuspensionType suspension_type{SuspensionType::Simple};
    bool is_steered{false};

    /// The left wheel's centre at the design position, in the vehicle frame
    /// [m]: the axle's place and half its track. Every corner's, whatever its
    /// suspension: a simple corner's top mount is above it by the spring's
    /// length under its load (task 8.3).
    Vec3 wheel_centre{example_wheel_centre};
    std::optional<Vec3> wheel_centre_right;   ///< The right wheel's, when not the left's mirror image

    // Spring-damper
    Real k_spring{25000.0};
    Real c_damper{2000.0};
    /// The spring's force against its compression from its free length [N
    /// against m], in place of k_spring's straight line when not zero (task
    /// 8.2): it must rise everywhere. The builder finds the free length that
    /// gives the design force at the design length on the curve. Linkage
    /// corners only (MBD-V011), as the damper's curve, the top mount and the
    /// stops below.
    Curve spring_curve;
    /// A simple corner's spring's free length [m]. A linkage corner's is
    /// found by the builder instead (task 7.6): the length at which its
    /// spring holds the corner at its design position under the car's
    /// weight (detail::design_spring_force).
    Real spring_rest_length{0.35};

    // The spring unit of a linkage corner (task 7.6, D67)
    SpringLayout spring_layout{SpringLayout::CoilOver};
    /// The damper's force against the unit's rate of extension [N against
    /// m/s], in place of c_damper's straight line when not zero: a table
    /// may differ in bump and rebound.
    Curve damper_curve;
    /// The bump stop engages once the unit has shortened by bump_travel from
    /// its length at the design position [m]; then bump_stop gives its force
    /// against its own compression. Infinite: none.
    Real bump_travel{std::numeric_limits<Real>::infinity()};
    Curve bump_stop;
    /// The rebound stop, once the unit has lengthened by rebound_travel.
    Real rebound_travel{std::numeric_limits<Real>::infinity()};
    Curve rebound_stop;
    /// Above zero, the damper acts in series with its top mount of this
    /// stiffness [N/m] (a MaxwellDamper, D66) and the spring alone in the
    /// unit; zero, the damper is in the unit, rigidly mounted.
    Real top_mount_stiffness{0.0};

    // Anti-roll bar
    Real k_arb{0.0};        ///< Roll stiffness [N/m]: the force at each wheel per unit difference of their travels.
    Real c_arb{0.0};        ///< Roll damping [Ns/m]. Both zero: no bar.
    /// Through drop links (enabled), the bar's torsional stiffness and
    /// damping are those that give k_arb and c_arb at the wheels at the
    /// design position; otherwise the bar is a force element between the
    /// uprights (not on a solid axle, which has one: MBD-V012).
    AntiRollBarLinks arb_links;

    /// The wheel's mass [kg], a uniform disc of the tyre's free radius
    /// (wheel_inertia), on its spin joint. On a simple corner it and
    /// carrier_mass are the unsprung mass; a linkage corner adds its upright
    /// and arms.
    Real wheel_mass{40.0};
    /// A simple corner's carrier [kg], at the wheel centre: the unsprung mass
    /// that does not spin (task 8.3).
    Real carrier_mass{0.0};

    /// The axle's tyres (task 7.4): their Magic Formula, and their free
    /// radius, vertical stiffness and damping (UNLOADED_RADIUS,
    /// VERTICAL_STIFFNESS, VERTICAL_DAMPING); Pacejka's Appendix 3 tyre, a
    /// 205/60R15, unless set (mbd/io/tir_file.hpp reads one from a file).
    MagicFormulaParameters tyre{pacejka_appendix3_tyre()};
    /// A tyre model in place of `tyre`'s Magic Formula (task 7.5: a simple
    /// tyre, mbd/forces/simple_tyres.hpp); null, the Magic Formula of `tyre`.
    std::shared_ptr<const TyreModel> tyre_model;

    /// The tyre's radius, vertical stiffness, damping and low speed: the
    /// model's if there is one, else the Magic Formula's.
    TyreBody tyre_body() const { return tyre_model ? tyre_model->body() : MagicFormulaTyre::tyre_body(tyre); }

    /// The tyre's law: `tyre_model`, else the Magic Formula of `tyre`.
    std::shared_ptr<const TyreModel> make_tyre() const
    {
        return tyre_model ? tyre_model : std::make_shared<MagicFormulaTyre>(tyre);
    }

    // Hardpoints (used only when suspension_type != Simple): the left
    // corner's, in the vehicle frame; the right corner's are their mirror
    // images unless a right table is given.
    DwbHardpoints dwb;
    McPhersonHardpoints mcpherson;
    FiveLinkHardpoints five_link;
    TrailingArmHardpoints trailing_arm;
    SolidAxleHardpoints solid_axle;
    std::optional<DwbHardpoints> dwb_right;
    std::optional<McPhersonHardpoints> mcpherson_right;
    std::optional<FiveLinkHardpoints> five_link_right;
    std::optional<TrailingArmHardpoints> trailing_arm_right;

    /// The wheel centre and the tables of one side (right: the right table,
    /// or the left's mirror image).
    Vec3 centre(bool right) const;
    DwbHardpoints dwb_points(bool right) const;
    McPhersonHardpoints mcpherson_points(bool right) const;
    FiveLinkHardpoints five_link_points(bool right) const;
    TrailingArmHardpoints trailing_arm_points(bool right) const;
    /// The axle's centre: midway between its wheel centres.
    Vec3 axle_centre() const { return 0.5 * (centre(false) + centre(true)); }

    /// True when the right corner's geometry is given, not the left's mirror
    /// image: its wheel centre, or its suspension's table.
    bool right_given() const
    {
        return wheel_centre_right.has_value()
            || (suspension_type == SuspensionType::DoubleWishbone && dwb_right.has_value())
            || (suspension_type == SuspensionType::McPherson && mcpherson_right.has_value())
            || (suspension_type == SuspensionType::FiveLink && five_link_right.has_value())
            || (suspension_type == SuspensionType::TrailingArm && trailing_arm_right.has_value());
    }

    /// Move the axle so that its left wheel centre is at `wc`: the wheel
    /// centres and every table (right ones included) by the same amount.
    AxleConfig& move_to(const Vec3& wc);

    // Masses of the linkage's parts [kg] (task 7.6, F9: where each lies
    // follows from its joints, mbd/vehicle/suspension/mass.hpp). An arm (a
    // wishbone, a McPherson's lower arm, a trailing arm) is a rod from its
    // pivot to its outer joint; an upright (a trailing arm's hub carrier
    // with it) has its mass among its joints and its wheel centre. A
    // five-link's links have none: their share belongs in the upright's.
    Real arm_mass{5.0};
    std::optional<Real> upper_arm_mass;   ///< A double wishbone's upper arm's, when not arm_mass (task 8.6)
    Real upright_mass{15.0};
    Real axle_mass{60.0};     ///< A solid axle with its hubs, a rod between its wheel centres
    Real rocker_mass{1.5};    ///< A pushrod's rocker, among its three points

    AxleShims shims;          ///< Adjustments (tasks 8.1 and 8.4)
};

// ============================================================================
// Steering configuration
// ============================================================================

/// What steers a steered linkage axle at the front (task 7.7, D68).
enum class SteeringInput {
    /// The rack's travel is prescribed, as an actuator or a robot would: no
    /// column. As before task 7.7.
    RackTravel,
    /// The steering wheel's angle is prescribed; the column, compliant,
    /// turns the pinion, which moves the rack.
    WheelAngle,
    /// A torque on the steering wheel: wheel, column, pinion and rack move as
    /// the forces on them decide.
    WheelTorque
};

struct SteeringConfig {
    /// The rack's stops, with a steering wheel: at the travel that turns a
    /// road wheel at the axle's centre by this angle [rad] (task 7.7).
    Real max_steer_angle{0.6};
    /// Steering wheel angle per road wheel angle at the centre: sets the
    /// pinion's radius from the linkage's rack travel per radian (task 7.7).
    Real steering_ratio{15.0};
    SteeringInput input{SteeringInput::RackTravel};
    Real column_stiffness{2000.0};   ///< Torsional, between the steering wheel and the pinion [N m/rad]
    Real column_damping{2.0};        ///< [N m s/rad]
    /// The steering wheel with the column above its compliance, and the
    /// pinion with the column below it, about the column's axis [kg m^2];
    /// across it 0.6 of that. Their masses are left out (their centres of
    /// mass on the axis).
    Real wheel_inertia{0.04};
    Real pinion_inertia{2e-4};
    /// The column's direction in the chassis frame, across the rack (Y):
    /// from the pinion up and back to the steering wheel.
    Vec3 column_axis{-0.906, 0.0, 0.423};
    Real stop_stiffness{1e6};        ///< The rack's stops [N/m]
    /// A steering rack's mass, a bar 0.8 m long across the car [kg].
    Real rack_mass{1.0};
    /// Where the rack's mass is, in the vehicle frame [m]; not given: the
    /// chassis's centre of mass, where the template has put it since task
    /// 7.6 (the rack's frame, and the tie rods' inner points on it, are the
    /// chassis frame's at zero travel either way).
    std::optional<Vec3> rack_centre;
};

// ============================================================================
// Chassis configuration
// ============================================================================

/// A mass the chassis carries (task 7.11, D72): a driver, fuel, payload,
/// ballast. It moves with the chassis: the builder adds it to the chassis
/// body (mbd/vehicle/mass_properties.hpp, chassis_inertia).
struct LumpedMass {
    std::string name;
    Real mass{0.0};                    ///< [kg], not negative
    Vec3 position{Vec3::Zero()};       ///< Its centre of mass in the vehicle frame [m]
    /// Its rotational inertia about its centre of mass, in the chassis's axes
    /// [kg m^2]; zero for a point mass.
    Mat3 inertia{Mat3::Zero()};
};

// The chassis body's frame is the vehicle frame (task 8.1): ISO 8855's axes,
// its origin on the ground below the middle of the front axle at the design
// ride height.
struct ChassisConfig {
    /// The chassis body's own mass [kg], without lumped_masses.
    Real mass{1400.0};
    /// The solid box whose inertia the chassis has when `inertia` is not
    /// given: half its lengths along X, Y and Z [m].
    Vec3 half_extents{1.5, 0.8, 0.3};
    /// The chassis body's centre of mass in the vehicle frame [m] (task
    /// 7.11): by default midway along the default wheelbase, at the default
    /// wheel centres' height.
    Vec3 com{-1.35, 0.0, 0.30};
    /// The chassis body's rotational inertia about `com`, in the chassis's
    /// axes [kg m^2], products of inertia included (off the diagonal, with
    /// their minus signs: I_xz = -sum(m x z)). Not given: the solid box.
    std::optional<Mat3> inertia;
    /// The driver, fuel, payload: carried by the chassis body.
    std::vector<LumpedMass> lumped_masses;

    // Aerodynamics (optional)
    Real CdA{0.7};                       ///< Drag area [m^2]
    Real ClA{0.0};                       ///< Downforce area [m^2]
    /// The centre of pressure in the vehicle frame [m]; not given: the
    /// chassis's centre of mass.
    std::optional<Vec3> aero_cop;
    Real aero_h_ref{0.10};
    Real aero_dClA_dh{0.0};
    /// A map of the forces and moments (task 7.10, mbd/forces/aerodynamics.hpp);
    /// when set it replaces the constant model above.
    std::shared_ptr<const AeroMap> aero_map;
    /// Where the air's velocity is taken, and what the map's moments are
    /// about; the front and rear ride heights are those of the other two
    /// (vehicle frame) [m]; each not given: the chassis's centre of mass.
    std::optional<Vec3> aero_reference_point;
    std::optional<Vec3> aero_front_point;
    std::optional<Vec3> aero_rear_point;
};

// ============================================================================
// Setup targets
// ============================================================================

/// What sets an axle's ride height.
enum class RideHeightAdjuster {
    SpringSeat,   ///< Its spring seats
    Pushrod       ///< Its pushrods' lengths (a double wishbone's, SpringLayout::Pushrod)
};

/// What a car is to be set up to (task 8.4, D80): solve_setup
/// (mbd/vehicle/setup.hpp) finds the adjustments. A target not given is not
/// sought. Toe is positive towards the car's centre line, camber when the
/// wheel's top leans away from it, on both sides; a right wheel's target is
/// the left one's unless given.
struct SetupTargets {
    /// The points whose heights above the road are the ride heights, vehicle
    /// frame [m]; not given: on the ground plane below each axle's middle, so
    /// that a ride height of 0 is the design's.
    std::optional<Vec3> front_point, rear_point;
    std::optional<Real> ride_height_front, ride_height_rear;   ///< [m]
    /// The chassis's roll [rad], positive left side up: 0 unless given, once
    /// a ride height or a cross weight is.
    std::optional<Real> roll;
    /// The share of the weight on the front left and the rear right tyre: the
    /// one thing about the four corner weights that adjustments can change,
    /// the axles' and the sides' shares being the masses'.
    std::optional<Real> cross_weight;
    std::optional<Real> camber_front, camber_front_right, camber_rear, camber_rear_right;   ///< [rad]
    std::optional<Real> toe_front, toe_front_right, toe_rear, toe_rear_right;               ///< [rad]
    /// What sets each axle's ride height and share of the cross weight.
    RideHeightAdjuster adjuster_front{RideHeightAdjuster::SpringSeat};
    RideHeightAdjuster adjuster_rear{RideHeightAdjuster::SpringSeat};
};

// ============================================================================
// Complete vehicle template
// ============================================================================

struct VehicleTemplate {
    std::string name{"default_vehicle"};

    ChassisConfig chassis;
    AxleConfig front_axle;
    AxleConfig rear_axle;
    SteeringConfig steering;
    DrivetrainParams drivetrain;
    /// The powertrain with states of its own (task 7.8) and the brakes with
    /// line pressures (task 7.9), when the car has them (task 8.2): their
    /// data, for a Powertrain and a BrakeSystem made from them.
    std::optional<PowertrainParams> powertrain;
    std::optional<BrakeSystemParams> brake_system;
    SetupTargets setup;   ///< What solve_setup sets the car up to (task 8.4)

    /// The rear axle by default 2.7 m behind the front (each axle's place is
    /// its wheel_centre).
    VehicleTemplate() { rear_axle.move_to(Vec3(-2.7, 0.8, 0.30)); }

    /// From the rear wheel centres to the front ones along X [m] (the
    /// left's; the right's when they differ are not averaged in).
    Real wheelbase() const { return front_axle.wheel_centre.x() - rear_axle.wheel_centre.x(); }

    /// Move every point of the car by d [m]: its axles with their tables,
    /// the chassis's centre of mass, its lumped masses, its aerodynamic points
    /// and its rack's centre when given. The same car in a frame whose origin
    /// is -d from the old one (a hardpoint table measured from another
    /// origin, for instance).
    VehicleTemplate& translate(const Vec3& d);

    /// The mass of every body the builder makes [kg]: the chassis with its
    /// lumped masses, the wheels, the linkages' arms, uprights, rockers and
    /// axles, the steering racks and the halves of anti-roll bars on drop
    /// links (tasks 7.6 and 7.11, F9). mass_report gives it from the built
    /// model, with where it lies.
    Real total_mass() const;

    // --- Presets ---

    static VehicleTemplate DefaultSedan();

    static VehicleTemplate SportsCar();

    static VehicleTemplate FWDHatchback();
};

} // namespace mbd
