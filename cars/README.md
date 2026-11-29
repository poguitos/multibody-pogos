# Reference cars

Plan task 8.6 (decision D82). Four cars as vehicle files
(`docs/vehicle-files.md`), for the tests, the examples and the analyses to
come. Load one with

```cpp
mbd::VehicleTemplate car = mbd::io::load_vehicle("cars/sedan/sedan.json");
```

| Car | Suspension | Drive | Besides |
|---|---|---|---|
| `sedan` | McPherson in front, five-link behind | front, torque converter, six gears | anti-roll bars on drop links, top mounts, stops, ABS and a proportioning valve |
| `sports_car` | double wishbones with coil-overs | rear, clutch, limited slip, shifted by the driver | spring and damper curves, downforce that grows near the ground, steered by a torque, targets for its setup |
| `formula` | double wishbones with pushrods and rockers | rear, clutch, eight gears, limited slip, a power limit | an aerodynamic map over both ride heights and the yaw angle, bars on drop links, set up to its targets |
| `hmmwv` | double wishbones, each arm about an axis of its own | all wheels, the simple drivetrain | the benchmark's data, Fiala tyres, steered by its rack's travel |

## Where the numbers come from

**The sedan, the sports car and the formula car are invented.** Their
numbers were chosen to be ordinary for such a car and to fit together. They
are no maker's and no real car's, nothing in them was measured, and a result
computed with them says nothing about any real car. Their tyres:

- The sedan's is the passenger car tyre 205/60R15 of Pacejka, *Tire and
  Vehicle Dynamics*, 3rd ed. (2012), Appendix 3, a real tyre's published
  parameters.
- The sports car's and the formula car's are scaled from it, with sizes,
  stiffnesses and scale factors that were invented: no real tyres.

**The HMMWV's** geometry, masses, springs and dampers are those of the
benchmark in `tests/kernel/hmmwv.hpp`, which takes them from Project Chrono's
HMMWV (BSD-3-Clause, `hmmwv/CHRONO_LICENSE.txt`), and its tyres' vertical
stiffness and damping from the paper (Haug, Negrut, Serban and Solis, 1999);
`docs/hmmwv.md` gives the sources. What the benchmark does not have was
invented, as round numbers for such a vehicle: the tyres' other numbers, the
drivetrain, the brakes, the drag.

The benchmark stays what it is, a model of fourteen bodies made from the
kernel's parts, which the paper and Chrono are compared with. This car is its
data through the vehicle layer, and differs where the vehicle layer does:

- its wheels turn (the benchmark's tyres roll on frictionless contacts), each
  a uniform disc of the spindle's, the wheel's and the tyre's mass;
- an arm is a rod between its joints and an upright's mass lies among its
  points, where Chrono gives centres of mass and moments;
- a corner has one spring unit: the damper is on the spring's line, where
  Chrono's has a top mount 0.13 m higher on nearly the same line;
- the wheel centres are at one height, 0.4486 m, the tyres' mean loaded
  radius, so that the car stands within 0.7 mm of its vehicle frame.

How near the two are is tested: the linkages move alike (five distances kept
to 2e-15 m over 160 mm of travel), the masses are equal, the axles' loads
agree within 0.01 %, and the springs' free lengths, which the benchmark found
by statics and the builder finds by virtual work, within 0.03 mm.

## Running them

The cars run with RK4 at 0.5 ms with their whole drives (1 ms for the sedan and
the sports car, 2 ms as rolling chassis): their clutches' and differentials'
smoothing speeds and their side gears' inertias were chosen so (task 8.7,
`docs/powertrain.md`).

## What is tested

`tests/vehicle/test_reference_cars.cpp`: each car stands as it is drawn, with
the loads of its masses, and the diagnostics have nothing to warn of; the
formula car is set up to its targets; at walking pace each turns as its
geometry says, and under its own power each accelerates as its drive force
over its mass; the HMMWV against the benchmark.
`tests/vehicle/test_parameter_reach.cpp`: every parameter of every car, moved
up and down, changes what its model does, or is listed there with the reason
why it does not.

A change to a file is a change to what those tests and later analyses compute:
its commit says what changed and why.
