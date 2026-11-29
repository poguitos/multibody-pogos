# Phase 8: reference cars

- **Dates:** 29 November 2026
- **Plan:** task 8.6; D82
- **Commits:** see git log
- **Written:** at the time

## Goal

Four cars as files for everything that comes: a sedan, a sports car, a
formula-style car with pushrods and an aerodynamic map, and the HMMWV. And
a test that no parameter of theirs is stored and never read.

## Starting point

Presets in code (8.1), vehicle files (8.2), one builder (8.3), the setup
(8.4), diagnostics (8.5), the HMMWV benchmark made from the kernel's parts
(5.4). The author was asked whether the formula car's data should be invented
and whether the HMMWV should be a car beside the benchmark, and said to keep
going: both were done as proposed.

## What was done

1. The template got what the HMMWV needs: an axis for each wishbone, the
   upper arm's mass, the rack's mass.
2. `cars/`: the four files with their tables and tyres, and a README that says
   what each number is worth. Designed by hand, looked over with `diagnose`:
   no warning from the first build.
3. `tests/vehicle/test_reference_cars.cpp`: loads by hand, at rest as drawn,
   the formula car at its setup, turning at walking pace, the HMMWV against
   the benchmark.
4. `tests/vehicle/test_parameter_reach.cpp`: every parameter moved.

## Decisions

- D82. The HMMWV's and the formula car's questions are the author's to change.

## What went wrong, and how it was found

- **A car steered the wrong way.** The walking-pace check, yaw rate against V
  tan(delta) / L, was written to have something derived by hand to say of
  each car. The sedan, the sports car and the formula car were within 1.2 %;
  the HMMWV was at -199.8 %. `set_steering` took the absolute value of the
  rack's travel per radian, which is negative where the tie rods are behind
  the axle: such a car, its rack driven, turned right when told left. In the
  code since Phase 2. The sedan's tie rods are behind its axle too, but its
  column takes the ratio with its sign; the template's own tables, which the
  tests' cars with a driven rack had, all have theirs in front.
- **What the moves found**, read off the first list of parameters that
  changed nothing:
  - `c_arb` without `k_arb`: the bar as a force element was made only for a
    stiffness, the bar on drop links for either.
  - `wheel_centre_right` of a solid axle: x and y read by nothing, z moved the
    design position it was drawn at. It has one table for both sides and is
    refused now.
  - A pushrod layout on a simple corner: refused on every linkage but a
    double wishbone since 7.6, and ignored there.
  - `powertrain.shift_time` of a gearbox that the driver shifts, and
    `drivetrain.engine.inertia`: required in a file (8.2's rule: what the car
    uses must be there) and read by nothing. The rule's list was wrong, not
    the rule.
- **The first states did not reach everything**, and the list said which:
  stops on one side of the travel (added: every joint moved one way, then
  the other), an engine between its red line and 5 % above (a sweep), a
  clutch near its lock-up (the engine within 2 rad/s of its input), the
  first gear at a low speed, a height below which downforce grows on a car
  whose point is 0.69 m up (the body put on the road). None of them was a
  fault of the model, and each looked like one.
- **The threshold was a guess, and wrong.** At 1e-7 a 1 mm move of an
  aerodynamic point came out at 7.8e-8, uncounted. Looked at: every
  parameter that nothing reads changed the answer by exactly 0, not by
  rounding; the smallest real change was 5.7e-8. The threshold is 1e-9, and
  a listed exception must be exactly 0.
- **Moving a direction along itself** changes nothing, and is no fault:
  directions are turned about the two axes across them.
- **A rocker that pushes, a wishbone that toggles:** none, for once. The
  formula car's pushrods were drawn with task 8.3's lesson (the spring's
  lever growing in bump), and 8.5's report had nothing to say.

## Evidence

- Moves: the sedan 1495, the sports car 1508, the formula car 1489, the
  HMMWV 1341, the truck 1355, the electric car 1417, in 0.7 to 3.1 s a car.
  358 of 381 parameters (the axles' and the lists' entries as one) reached by
  one car or another; the rest the setup's targets (20, their points'
  components counted), the two names and the engine's inertia. The smallest
  change counted 6.5e-8, the largest not counted 0.
- Curves, the map and the simple tyres: 122 moves, the smallest change 5e-5.
  The tyres' 190 coefficients, on five tyres of MF 6.1 and one of MF 5.2.
- Setup targets: 75 moves on two cars, the smallest change of an adjustment
  8.1e-7 m (1 mm along a floor raked by 1.3 mrad, times it 1.3e-6 m of height).
- The HMMWV against the benchmark: five distances on each axle kept to
  2e-15 m over 160 mm of travel; masses equal (2576.924 kg); loads within
  0.0073 %; spring free lengths 294.729 and 332.925 mm against 294.734 and
  332.951.
- Walking pace: -0.96, -1.2, +0.89 and -0.18 %.
- Seven faults put in on purpose, all named by the tests: the upper arms on the
  lower ones' axis, the rack's mass ignored, the rear ride height's point
  taken as the front's, the bar's damping ignored, the steering's absolute
  value, the proportioning valve's slope and the anti-lock's apply slip as
  constants.
- 727 tests pass on mains; all 15 regression scenarios, the long ones too,
  unchanged (difference 0).

## Open ends

- A spring unit with the damper on mounts of its own, and a wheel's inertia of
  its own (a disc now), are not in the template; the HMMWV shows both.
- The formula car's setup targets are moved by hand only (26 s), the sports
  car's in the suite.
- The four cars are not regression scenarios yet: with Phase 9's manoeuvres.
- 8.7: parameters by path from Python.

## For the book

- A test that a parameter is read, as a test of behaviour: move it, ask the
  model, expect a different answer; and why the program's own list of what it
  uses must not be the list of exceptions.
- The check against one line of geometry that found a car steering the wrong
  way in code that had passed for eight weeks; which cars the other tests had.
- Exactly zero and nearly zero, and what a threshold between them is for.
- Reference data that says it is invented.
