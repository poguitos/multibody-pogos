# Setting a car up

Plan task 8.4 (decisions D80 and D51): a car's ride heights, cross weight, toe
and camber, met by the adjustments its hardware has.

```cpp
#include "mbd/vehicle/setup.hpp"

mbd::VehicleTemplate car = mbd::io::load_vehicle("car.json");
car.setup.ride_height_front = 0.060;                  // [m], at the points below
car.setup.ride_height_rear = 0.085;
car.setup.cross_weight = 0.505;                       // of the weight, on FL and RR
car.setup.camber_front = -2.5 * mbd::pi / 180.0;      // [rad]
car.setup.toe_front = -0.1 * mbd::pi / 180.0;         // toe-out

mbd::SetupReport report;
car = mbd::solve_setup(car, &report);                 // the same car, its adjustments found
std::cout << report;
mbd::Vehicle v = mbd::build_vehicle(sys, car);        // builds what it is given
v.place(sim);                                         // assembled and settled: at its targets
```

| What | Where |
|---|---|
| The adjustments | `AxleShims`, `AxleConfig::shims` (`mbd/vehicle/vehicle_template.hpp`) |
| The targets | `SetupTargets`, `VehicleTemplate::setup` |
| Solving, measuring, the report | `mbd/vehicle/setup.hpp` |
| Assembling and settling a car | `Vehicle::assemble`, `Vehicle::settle`, `Vehicle::place` (`mbd/vehicle/vehicle.hpp`) |
| Tests | `tests/vehicle/test_setup.cpp` |

## The adjustments

Each is a stack with a design thickness and a setup thickness; their
difference is a length in the model.

| Adjustment | What its change does | Suspensions |
|---|---|---|
| `camber` (left, right) | a double wishbone's upper arm lengthens along itself at its ball joint (a shim there); a McPherson's top mount moves outward (a camber plate); a five-link's third and fourth links lengthen together | double wishbone, McPherson, five-link |
| `toe` (left, right) | the tie rod, or the toe link, lengthens | the same |
| `pushrod` (left, right) | the pushrod lengthens | double wishbone with a pushrod |
| `spring_seat` (left, right) | the spring's seat moves so as to compress it: its free length grows | every one |
| `bar` | the anti-roll bar's links: it carries nothing where the left wheel is this much higher than the right one | an axle with a bar |

An adjustment that a suspension does not have is refused (MBD-V013): a
trailing arm, a solid axle and a simple corner have their spring seats only.

The lengths change in the model's constraints; the car that has them is found
by the model's own assembly and statics, never by turning an upright (D51).
`Vehicle::assemble` closes the linkages from the design position with the
chassis, the racks and every spring unit's length held: what the adjustments
do to the corners, to be looked at (`measure_setup`) before any force acts.
`Vehicle::settle` lets the car settle, its drive and its brakes applying
nothing and its rack held where it is, a torque-steered one too (task 8.7 and
Phase 8's gate: until then an idling engine behind a closed clutch pushed a car
that was settled with it, and a car that its driver steers by a torque turned
its own wheels on the pad). `Vehicle::place` does both for a car
whose setup differs from its design, and leaves any other car where it
always was, at its design position.

The springs' forces at the design position, which the builder finds (D67),
are the design's: an adjustment moves the car away from it, as on a real one.

## The targets

| Target | What it is |
|---|---|
| `ride_height_front`, `ride_height_rear` | the height above the road of `front_point` and `rear_point`, vehicle frame; those not given are on the ground plane below each axle's middle, so that a ride height of 0 is the design's |
| `roll` | the chassis's roll, positive left side up; 0 unless given, once another of these four is |
| `cross_weight` | the share of the weight on the front left and the rear right tyre |
| `camber_front`, `camber_rear` | positive when the wheel's top leans away from the car; both wheels', unless `camber_front_right` or `camber_rear_right` is given |
| `toe_front`, `toe_rear` | positive when the wheel points towards the centre line (toe-in); both wheels', unless `toe_front_right` or `toe_rear_right` is given |
| `adjuster_front`, `adjuster_rear` | what sets the axle's ride height: its spring seats, or its pushrods |

**Why one number for the corner weights.** The four tyres' loads have three
sums that no adjustment changes: the weight, the axles' shares and the
sides' shares (the centre of mass's place). One freedom is left, and the cross
weight is it. The report gives all four loads.

A target not given is not sought. Where the targets leave adjustments free
(two ride heights and a roll, and four spring seats), the least change is
taken, so that a car that is its own mirror image stays it.

## How it is solved

As on a setup pad. The steering is clamped straight ahead. The tyres slide
freely on their contacts: at rest an undeflected tyre pushes nothing, and
the statics hold the tyres' deflections at zero, so the car settles as if on
slip plates. The bars are disconnected (their halves and links keep their
weight), and their links are set afterwards so that they carry nothing.

Each evaluation builds the car and settles it by statics, from where it last
settled. The adjustments' effect on the targets is taken by differences of
settled cars (0.1 mm), and Newton's method takes the least change that meets
them, shortened to 20 mm a step and halved while the targets do not come
nearer. It ends when every height is within 1e-6 m, every load within 0.01 N
and every angle within 1e-7 rad of its target, or says which target is not
met and by how much (MBD-V013).

Toe, camber and ride heights depend on each other (a spring seat moves the
wheel through its camber curve), so they are solved together.

## How it was checked

- **The plan's test:** five cars, of every suspension, each set up; the result
  built with every part it has, placed, and measured by the test's own
  points. The heights are within 0.1 mm and the loads within 1 N of their
  targets, the angles within 1e-5 rad, there and after two seconds of
  simulation, and the bars carry nothing.
- **Simple corners by hand:** a sedan with a driver on the left, set level and
  higher with a cross weight of 0.52: the four loads from statics alone, and
  the four seats from them.
- **The assembled lengths:** every link, arm and spring unit of double
  wishbones with pushrods and of five-links measured between the bodies'
  points: the design's, and the change where there is one, to 1e-9 m.
- **A camber shim's angle** by the law of cosines on a planar double wishbone.
- A column-steered car; the pushrods; the least change; the file; the simpler
  models of a car set up (within 0.0013 mm of the full one); the refusals.

## What it leaves out

- Compliance of the links and the mounts: bushings are not in the linkages.
- Caster and its adjustment (a double wishbone's arms shimmed fore and aft).
- The statics of a car on its tyres' carcasses: a car that has been driven
  and stopped stands on tyres that hold its contacts where they stopped.
