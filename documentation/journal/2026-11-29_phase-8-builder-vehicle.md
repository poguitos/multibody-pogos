# Phase 8: the builder, part 2 (the Vehicle)

- **Dates:** 29 November 2026
- **Plan:** task 8.3 (part 2); D78, F16
- **Commits:** see git log
- **Written:** at the time

## Goal

One `Vehicle` handle with named access, which owns its parts and connects
them in one call (D77); `VehicleModel` and `VehicleHandle` removed.

## Starting point

Part 1 made one kind of car. The two handles were used in 29 test and bench
files; the how-to guide wired every part by hand.

## What was done

1. `mbd/vehicle/vehicle.hpp`: `Vehicle`, `ModelOptions`, `build_vehicle`;
   `vehicle_template.hpp` is data only. `CornerHandle` is `VehicleCorner`.
2. The bars and the aerodynamics made by the builder; the drive and the
   brakes by the options, wired to each other.
3. `Drivetrain`, `Powertrain` and `BrakeSystem`: `start` (from the simulator's
   present state), `connected`, and a force element that can hold its part.
   The drivetrain's brakes take another drive's torque.
4. `Vehicle::connect`, `place`, `set_speed`, `start`, `reset_states`.
5. `VehicleModel`, `VehicleParams` and the simple builder removed; the test
   support's `SimpleCar`; the tests migrated by a script, the ones about
   bars, aerodynamics and the how-to guide by hand.
6. `BicycleModelParams::FromVehicle` from a specification.

## Decisions

- D78.

## What went wrong, and how it was found

- **Tyres would have kept their deflections when a car was placed again.**
  Seen when the test of placing again was designed (`place` had only ever
  been called on a fresh simulator), before it ran: the tyres' and the top
  mounts' states belong to the simulator, and setting q and v leaves them.
  `reset_states` puts them back. Taking it out on purpose moves the second
  drive's end by 6.8 mm.
- **An anti-roll bar that did nothing.** Writing the builder's version of
  the bar between the two uprights showed that a solid axle has one upright:
  its `k_arb` without drop links acted between a body and itself. No test or
  preset had one. Refused now.
- **A test's guess:** "the car moved" was checked by its speed after it had
  braked; its distance is checked instead (0.077 m and 0.407 m).

## Verification

- The twelve fast regression scenarios: differences exactly 0.
- `tests/vehicle/test_vehicle_handle.cpp` (8 cases): every drive with every
  brake, on a car with all the data and one with the simple drivetrain's;
  the Vehicle's one call against the parts wired by hand (bit for bit, both
  kinds of drive); placed again, at rest and at 25 m/s, bit for bit; the
  parts alive after the Vehicle's end, and gone with the System; the speed
  given to a pitched car level (1e-13) and its wheels without slip; the
  simple brakes against the powertrain (368 N m held at 420, let go at 300:
  0.2579 m/s after a second, 0.2574 by hand); the refusals.
- Three faults put in on purpose are caught: the states not put back; the
  simple brakes not told of the powertrain's torque (the wheels slip through
  at 0.014 m/s); the System not holding the powertrain.
- The bicycle model's axle distances off the middle, by hand (1e-12).

## Measurements

In `data/2026-11-29_phase-8-builder-vehicle.md`.

## Lessons

- Change the interface or what is computed, not both. Every old test asked
  for the car it had had (`rolling_chassis`), so every number had to stay,
  and all did.
- "It can be done again" finds state that "it works" does not.

## Open ends

- Part 3: fidelity of the suspension and the tyres, derived from the full
  data.
- `Vehicle::steer`, the racks and the column are as they were.

## For the book

Ownership in a simulation: what a force element points to, and who keeps it;
restarting as a test of knowing one's own state.
