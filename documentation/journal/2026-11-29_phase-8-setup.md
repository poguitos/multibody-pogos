# Phase 8: the setup procedure

- **Dates:** 29 November 2026
- **Plan:** task 8.4; D80, D51
- **Commits:** see git log
- **Written:** at the time

## Goal

A car set up to targets (ride heights, corner weights, toe, camber) by its
adjustments, found through the assembly and the statics. Done when targets
are met to 0.1 mm and 1 N.

## Starting point

Shims had been in the data since 8.1 and were refused by the builder
(MBD-V010). The springs' forces came from virtual work at the design position
(7.6); the kernel had the assembly (3.4) and the statics (3.5).

## What was done

1. The data: `AxleShims` with spring seats and the bar's links;
   `SetupTargets` in the specification; both by path, in the files and the
   schema.
2. The adjustments in the builders: the tie rods', links' and pushrods'
   lengths, a double wishbone's upper ball joint, a McPherson's top mount, the
   springs' free lengths, the bars' neutral position. `corner_motion` is at
   the design whatever the setup.
3. `Vehicle::assemble`, `settle`, and `place` with them when the setup differs
   from the design.
4. `mbd/vehicle/setup.hpp`: `measure_setup`, `solve_setup`, the report.
5. `simplified` carries a setup over to its simple corners' seats.
6. `tests/vehicle/test_setup.cpp` (8 cases); `docs/setup.md`.

## Decisions

- D80, with the author's three answers.

## What went wrong, and how it was found

- **Holding a five-link's height held nothing of the kind.** The installed
  coordinate was first a tree coordinate per suspension; for a five-link the
  third linear one of its free joint. The assembly did not close, and its
  report said why twice: the five links' equations could not hold together,
  and with the held coordinates their rank was 20 of 21. A free joint's
  coordinates are those of the point of the upright that coincides with the
  car's origin at the design, 0.8 m away from the wheel: its height changes
  with the upright's every turn. The spring unit's length is held instead, as
  a constraint in a copy of the linkage, one definition for every
  suspension.
- **The simpler model of a car set up stood 0.30 mm too high in front.** Its
  seats had been set so that its springs carry what the full car's do with
  the wheels where the full car's are. But a wheel leaning by 2.5 degrees has
  its centre R (1 - cos) = 0.28 mm lower than an upright one under the same
  load. With that in the seats the two cars differ by 0.0013 mm.
- **A test of task 8.1 failed on the new targets:** a right wheel's target reads
  as the left's until it is given, so its path does not hold a value of its
  own on a car without targets. That is D75's rule for values left out, and
  the test's car must have every one given; it has the targets now.
- **A fault that hid another.** Of four faults put in on purpose in one build,
  three showed at once; the fourth (the bar's links set the wrong way round)
  could not be told, because another had stopped its case first. Alone, it
  fails (the car built with its bars rolls by 1.3e-3 rad).

## Verification

- **The plan's test**, on five cars: double wishbones with a driver on the
  left and a bar; a pushrod front with a bar on links and a five-link rear,
  the two front cambers unlike; McPherson and trailing arm, rolled; a solid
  axle; simple corners. Measured by the test's own points of the rims and
  the chassis: heights 0.1 mm, cross weight 1 N, angles 1e-5 rad, the bars
  below 0.1 N, and two seconds of simulation on the Magic Formula tyres with
  their lag (the heights change by up to 7e-10 mm).
- Simple corners by hand: four loads from statics, four seats from them (the
  same to the 1e-4 mm printed; allowed 5e-3 mm).
- The assembled lengths (1e-9 m), a camber shim's angle by the law of
  cosines (-1.76442 deg by both), a camber plate's line through its mount.
- A car with a steering wheel: its toe with the wheel held, -0.100003 and
  -0.0999951 deg for -0.1; hands off, -0.1221 and -0.0779, the same sum.
- The least change on a car that is its own mirror image; the pushrods; set
  up again from where it is, no iteration.
- The refusals: a target without an adjustment, the same point twice, a
  camber of -60 degrees, a linkage that does not close.
- Four faults put in on purpose, each caught.

## Measurements

In `data/2026-11-29_phase-8-setup.md`.

## Lessons

- A joint's coordinates are the joint's, not the mechanism's: "its height"
  needs the question "of which point".
- A physical definition (the spring's length) covered five suspensions where
  a computational one (a coordinate of the tree) needed a case for each, and
  was wrong in one.
- Faults put in to test the tests are put in one at a time, or each result is
  attributed only if the case ran to its end.

## Open ends

- Caster has no adjuster.
- The statics of a car stopped on its tyres' carcasses is not what `settle`
  does.
- Each evaluation builds a car; the case of three setups of twelve targets
  took 1.06 s on mains. An optimiser that solves a setup for every trial (8.7) may want
  the adjustments changed in place.

## For the book

A setup pad in equations: what is clamped, what slides, what is disconnected;
why four corner weights are one number; installed coordinates and whose
coordinates they are.
