# Phase 8: diagnostics

- **Dates:** 29 November 2026
- **Plan:** task 8.5; D81
- **Commits:** see git log
- **Written:** at the time

## Goal

What a car's specification makes, told before it is run: constraint count,
mass roll-up, link lengths, joint angles, left-right symmetry, and the wheel
rates that task 8.3 found wrong in the library's own example.

## Starting point

`kernel::validate` counts a model's equations; `mass_report` rolls up its
masses; 8.3 derives a wheel rate by virtual work. Nothing put them together,
or said what the numbers should be.

## What was done

1. `mbd/vehicle/diagnostics.hpp`: `diagnose`, its report as a table; warnings
   MBD-V014 to V017.
2. The wheel rate and the tyre load at a travel as functions of their own
   (`detail::wheel_rate_at`), used by `simplified` too; `corner_motion` for
   either side, with the fastest turn.
3. Each side's spring from its own motion when the right corner is given
   (below).
4. `tests/vehicle/test_diagnostics.cpp` (5 cases).

## Decisions

- D81.

## What went wrong, and how it was found

- **A right corner of its own had the left one's spring, since task 8.1.**
  Seen while reading `build_vehicle` to see what "left and right" is there:
  the spring units of both sides were set from the left corner's motion.
  Tried before it was mended: a sports car whose front right coil-over is
  60 mm further in began, placed, at 62.8 m/s^2, its right unit at 0.3027 m
  where it had been told 0.3000. 8.1's test of a right table looked at the
  mechanism's parameters and not at the car standing on it. The right side
  has its own motion now, and two such cars are in the test that every car
  is placed at rest.
- **Two of the test's wrong cars were wrong in another way than meant**: a
  spring twice as stiff was not stiff enough to keep the old rocker's rate
  positive 20 mm up; a spring laid along its arm on the wrong side of it has
  to pull, and the builder refuses it (a free length below zero).

## Verification

- Nine cars (the presets, every suspension, a pushrod with a bar on links, a
  column by angle and by torque): freedoms 14, 15 and 16 as counted by hand,
  no redundant equation, no warning.
- Link lengths as set up against the assembled bodies' points (1e-9 m);
  angles by hand from the coordinates (1e-12).
- The sedan's ride and hop frequencies and damping by hand; the wheel rates
  at three travels against the corner's energy from positions alone, on a
  right corner of its own and on a solid axle in heave (1e-6).
- Each warning on a car made wrong on purpose; a sound car has none.
- The sides: nothing on a mirrored car, a right table that is the mirror image
  included; a point 2 mm off, a seat and a driver, each with its size.
- Three faults put in on purpose, one to a case, each caught.

## Measurements

In `data/2026-11-29_phase-8-diagnostics.md`.

## Lessons

- A feature is tested where it is used, not where it is stored: right tables
  were tested as tables, and stood wrong.
- A diagnostic earns its place by what it compares with: 14 freedoms against
  14, the right point against the left one's image.

## Open ends

- Ball joints' own angles (their swing against their housings) need the
  housings' axes, which the data does not have.
- The placement is of the left wheel centres; a car with a right wheel centre
  of its own is settled by statics instead.

## For the book

What to tell a user about a model before it runs, and what to compare each
number with.
