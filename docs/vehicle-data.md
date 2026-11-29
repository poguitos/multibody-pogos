# The vehicle data model

Plan task 8.1 (decisions D74, D75): how a car is described, the frame its
points are given in, how the right side follows from the left, and how its
parameters are addressed, overlaid and adjusted. The file format
(`docs/vehicle-files.md`, task 8.2) is built on this.

| What | Where |
|---|---|
| The data: chassis, axles, steering, drivetrain | `VehicleTemplate` and its parts, `mbd/vehicle/vehicle_template.hpp` |
| Parameters by path, parameter sets | `parameters`, `parameter_values`, `get_parameter`, `set_parameter`, `ParameterSet`, `with_parameter_sets` (`mbd/vehicle/parameters.hpp`) |
| Tests | `tests/vehicle/test_parameters.cpp`; the frame's move: the journal of 28 November 2026 |

## The vehicle frame

ISO 8855's axes (X forward, Y left, Z up), the origin on the ground below
the middle of the front axle at the design ride height. The chassis body's
frame is the vehicle frame, and every point of a car is given in it: the
hardpoints, each axle's `wheel_centre` (its place and half its track; the
wheelbase follows from them), the chassis's centre of mass, the lumped
masses, the aerodynamic points, the rack's centre.

The design ride height is where the hardpoints describe the car; at rest on
its tyres (`set_vehicle_equilibrium`) a car stands a few millimetres from
it. An axle of simple corners in a car of simple corners only gives its
springs' top mounts as its point, its wheels hanging below them (as before
task 8.1; the setup procedure of task 8.4 will place such a car like the
others).

## Left and right

Each hardpoint table (`dwb`, `mcpherson`, `five_link`, `trailing_arm`)
holds a left corner's points. The right corner's are their mirror images in
the X-Z plane, directions included, unless the axle is given a right table
(`dwb_right`, ...; `wheel_centre_right` for the wheel centre). A solid
axle's one table holds the whole axle; an anti-roll bar's, the left half of
a bar that is its own mirror image.

Tables move: `translated` moves a table, `AxleConfig::move_to` an axle with
its tables, `VehicleTemplate::translate` the whole car (a table measured
from another origin, for instance). The default tables are an example
corner whose wheel centre is at (0, 0.8, 0.30).

## Parameters by path

Every parameter has a path: the names leading to it, joined by dots.

```cpp
mbd::VehicleTemplate t = mbd::VehicleTemplate::SportsCar();
mbd::set_parameter(t, "front_axle.k_spring", 38000.0);
mbd::set_parameter(t, "front_axle.dwb.uca_outer", mbd::Vec3(0.0, 0.68, 0.40));
mbd::set_parameter(t, "rear_axle.wheel_centre.x", -2.75);         // a point's component
mbd::set_parameter(t, "steering.input", std::string("WheelAngle")); // a choice by its name
for (const mbd::ParameterInfo& p : mbd::parameters(t)) std::cout << p.path << " [" << p.unit << "]\n";
```

- Kinds: numbers, points (three numbers), flags, choices (by name), texts.
  Each number and point has its unit (SI; "1" for a pure number or a
  direction). Lists are indexed: `drivetrain.gearbox.ratios[2]`,
  `chassis.lumped_masses[0].mass`.
- **A value left out reads as the one used**: an aerodynamic point or the
  rack's centre as the chassis's centre of mass, a right table as the
  left's mirror image, the chassis's tensor as its box's. Writing it gives
  it, starting from that value: a right table written at one point keeps
  the mirror image at the others.
- **Refusals** (MBD-V009): a path that is not one, named with the nearest
  path; a value of another kind or outside its range (task 8.2: a mass that
  is not positive, a share above 1); a choice that is not one of its names.
- **Not by path**: the tyre's parameters, curves (springs, dampers, stops,
  the engine's), the aerodynamic map. Vehicle files hold them
  (`docs/vehicle-files.md`).
- **The powertrain and the brake system** (`powertrain`, `brake_system`, task
  8.2) have paths when the car has them.

## Parameter sets

A `ParameterSet` is a named list of values by path: a circuit's setup, a
wet race's, a variant, an optimiser's trial. `with_parameter_sets(base,
{a, b})` applies them in order, a later value at a path replacing an
earlier one; a refusal names the set.

```cpp
const mbd::ParameterSet circuit{"circuit", {{"front_axle.k_spring", 40000.0}}};
const mbd::ParameterSet wet{"wet", {{"front_axle.k_spring", 32000.0}, {"front_axle.c_damper", 2200.0}}};
mbd::VehicleTemplate car = mbd::with_parameter_sets(mbd::VehicleTemplate::SportsCar(), {circuit, wet});
```

## Adjustments: shims

Shims are given as the hardware sets them (D51): each axle's
`shims.camber`, `shims.toe` and `shims.pushrod`, on the left and right
corner, each a stack with a design thickness (where the hardpoints describe
the car) and a setup thickness. Their difference lengthens a link by as
much: a camber shim the upper arm of a double wishbone (between its ball
joint and the arm), a toe shim the tie rod, a pushrod shim the pushrod.

Applying a change needs an assembly with the installed coordinates held
(task 8.4). Until then `build_vehicle` refuses a setup unlike its design
(MBD-V010) rather than ignore it.

## How it was checked

- **Each path reads what it writes and holds a value of its own.** On a
  car with every optional value given, for each of its paths, a changed
  value reads back exactly, and every other path's value is unchanged: the
  paths address distinct fields.
- Values left out read as the ones used; one point of a right table gives
  the table, and the builder's right corner uses it.
- Sets apply in order and the built car carries them; refusals name the
  path (and the nearest), the set, the kind or the choices; shims build when
  their thicknesses agree and are refused when they do not.
- The move to the vehicle frame (part 1): every preset translated back to
  the old origin reproduces the old regression references bitwise or within
  4.8e-5 of their tolerance (the journal of 28 November 2026).
