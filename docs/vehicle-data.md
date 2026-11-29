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
its tyres (`Vehicle::place`) a car stands a few millimetres from
it. An axle's `wheel_centre` is its wheel centre whatever its suspension: a
simple corner's top mount is above it by its spring's length under its load
(task 8.3; until then a car of simple corners only gave its top mounts).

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
- **Curves** (springs, dampers, stops, the engine's) have paths too, with
  functions of their own: `curve_paths`, `get_curve`, `set_curve` (task 8.7).
- **Not by path**: the tyre's parameters and the aerodynamic map. Vehicle files
  hold them (`docs/vehicle-files.md`).
- `set_parameters` sets several values with one list of parameters made, for an
  optimiser's many trials. From Python: `car[path]`, and `ParameterVector` for
  optimisers ([the Python interface](python.md), task 8.7).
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

## Simpler models of a car

A specification describes the car; `ModelOptions` say how finely
`build_vehicle` models it (task 8.3, D77 to D79). One car serves analysis and
real time:

```cpp
mbd::ModelOptions fast;
fast.suspension = {mbd::SuspensionModel::Simple, mbd::SuspensionModel::Simple};   // front, rear
fast.tyres = {mbd::TyreFidelity::Linear, mbd::TyreFidelity::Linear};
fast.drive = mbd::DriveModel::Simple;
fast.brakes = mbd::BrakeModel::Simple;
mbd::Vehicle car = mbd::build_vehicle(sys, spec, fast);
```

The simpler suspension and tyres are derived from the full ones by
`simplified(spec, options)` (`mbd/vehicle/vehicle.hpp` says what each keeps
and loses), a function from one specification to another, so that the
simpler car can also be looked at, or saved as a file of its own.

- **Simple corners** keep the linkage's wheel rate at the design position (the
  change of the motion ratio and the parts' weight count, not only k MR^2),
  its damping, its unsprung mass and its anti-roll stiffness; the rest of the
  parts' mass goes to the chassis, so that the car's mass, centre of mass and
  inertia are the full car's. They lose camber and toe change, the roll
  centre, anti-dive, the stops and everything away from the design position.
- **A linear tyre** keeps the slip stiffnesses, relaxation lengths, trail and
  rolling resistance at the axle's load at rest.

Checked (`tests/vehicle/test_simplified.cpp`): the masses and the inertia
tensor against the full car's roll-up (1e-12 of them); every linkage's wheel
rate against its corner's energy, from positions alone (4e-8); a car without
bump steer settles under a load as the full car does (2.9e-5); cars with it
within 1.3 %, the moment of their contacts' moving fore and aft.

## Adjustments and setup targets

Adjustments are given as the hardware sets them (D51): each axle's `shims`, a
stack for each side with a design thickness (where the hardpoints describe
the car) and a setup thickness. Their difference is a length in the model.
`setup` holds what the car is to be set up to, and `solve_setup` finds the
adjustments that meet it ([setup](setup.md), task 8.4).

## Looking a car over

`diagnose(spec)` (`mbd/vehicle/diagnostics.hpp`, task 8.5, D81) builds the car
and reports, as a table, its model's freedoms against what they should be, its
masses, every link's length as designed and as set up, the angles at which
its parts could toggle, its wheel rates at travels of -20, 0 and +20 mm with
the ride and hop frequencies and damping they give, and whatever differs
between its left and right sides. What is probably not meant comes first, as
warnings (MBD-V014 to V017).

## Every parameter is read

`tests/vehicle/test_parameter_reach.cpp` (task 8.6, D82) moves every parameter
of the reference cars (`cars/`) up and down and requires the built car to
answer differently: its accelerations, its constraints' residuals and its
elements' rates at fixed states far apart, the decisions of its gearbox and
its anti-lock controller. What changes nothing is listed there with the
reason (another suspension's table, a converter's numbers with a clutch), and
together the cars reach every parameter but the names and
`drivetrain.engine.inertia`, which only `EngineMap::from` reads.

## How it was checked

- **Each path reads what it writes and holds a value of its own.** On a
  car with every optional value given, for each of its paths, a changed
  value reads back exactly, and every other path's value is unchanged: the
  paths address distinct fields.
- Values left out read as the ones used; one point of a right table gives
  the table, and the builder's right corner uses it.
- Sets apply in order and the built car carries them; refusals name the
  path (and the nearest), the set, the kind or the choices.
- The move to the vehicle frame (part 1): every preset translated back to
  the old origin reproduces the old regression references bitwise or within
  4.8e-5 of their tolerance (the journal of 28 November 2026).
