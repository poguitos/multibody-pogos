// The preset cars.

#include "mbd/vehicle/vehicle_template.hpp"

namespace mbd {

VehicleTemplate VehicleTemplate::DefaultSedan()
{
    VehicleTemplate t;
    t.name = "default_sedan";

    // Simple corners only. The wheel centres at the default points, 0.30 m
    // up, the chassis's centre of mass 0.20 m above them: the springs' lengths
    // at rest are 0.213 m in front and 0.194 m behind, their top mounts that
    // much above the wheel centres.
    t.chassis.mass = 1400.0;
    t.chassis.com = Vec3(-1.35, 0.0, 0.50);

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

} // namespace mbd
