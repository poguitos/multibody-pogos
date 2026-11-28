# Phase 8: the vehicle data model, part 1 (the vehicle frame and the tables)

- **Dates:** 28 November 2026
- **Plan:** task 8.1 (part 1 of 2); D74
- **Commits:** see git log
- **Written:** at the time

## Goal

Task 8.1: the data model of a vehicle, with hardpoint tables in vehicle
axes (left side given, right side mirrored unless overridden), parameter
sets and adjustments (shims). This part: the vehicle frame and the tables.
Part 2: parameters by path, parameter sets and shims.

## Starting point

`VehicleTemplate` gave every hardpoint as an offset from its wheel centre,
each axle's place as a distance from the chassis frame's origin
(`front_axle_x`, `rear_axle_x`) and a half track; the origin lay between the
axles at the wheel centres' height. The author answered three questions
before the work began (D74): hardpoints absolute in ISO 8855 axes from an
origin on the ground below the middle of the front axle; `VehicleTemplate`
reshaped in place, its tests migrated now; parameter sets as named overlays
by path.

Before the task, Phase 8's branch began with a fix found by the first
nightly on `main` since `v0.7.0`: its mutation 9 had gone stale in task 7.4
(it now targets the Magic Formula; the Phase 7 retrospective records it).
With the author's go-ahead `main` was fast-forwarded to that fix.

## What was done

1. The hardpoint tables hold absolute points; `translated`, `mirrored`,
   `AxleConfig::move_to`, `VehicleTemplate::translate`; right tables
   optional; each axle's `wheel_centre` (and `wheel_centre_right`).
2. The chassis body's frame is the vehicle frame; the chassis's centre of
   mass, the lumped masses, the aerodynamic points (defaulting to the centre
   of mass) and the rack's centre (likewise) are given in it.
3. The builder, the corner rig, the calibration of the rack and the two
   placements at rest read the points; the placement solves for the pitch
   with the wheel centres at any height.
4. The presets moved point for point; the tests migrated (about a dozen
   files); the regression scenarios record the chassis at the old origin's
   point and stand the car where the references had it.
5. Seven references written again, after an experiment showed why they
   moved (below).

## Decisions

- D74 (with the author's three answers).

## What went wrong, and how it was found

- **A car moved 1.35 m.** After the move, only one channel of the sedan's
  scenario differed: the chassis's X, by 1.35 m, every other within 0.2 %
  of its tolerance. The placement puts the frame's origin at world X = 0,
  now the front axle: the whole car stood 1.35 m further back. On the
  rough road that put it on another stretch of the profile. The scenarios
  now stand each car with the old origin's point at X = 0.
- **References that moved by more than rounding.** Then four vehicle
  scenarios still differed by more than rounding gives: the rough road by
  0.91 of its tolerance (a change near 1.5e-9, by the sensitivity table),
  the slalom by 3.4 times it. The hypothesis: RK4's truncation error
  depends on the point the chassis's free joint follows, which moved 1.35 m
  from the centre of mass, so pitch and roll add terms of size L omega to
  that point's path. The experiment: every preset translated back
  (`VehicleTemplate::translate` by minus its centre of mass), so that the
  frame's origin is the old point. Then the sedan's four scenarios matched
  their old references bitwise, the sports car's and the hatchback's within
  4.8e-5 of the tolerance (their tables carry the translations' rounding).
  The cars are the same; the references were written again for the new
  coordinates.
- **Wheel centres held at height 0.** The corner rig, two steering tests and
  two suspension tests held wheel centres at Z = 0, the old frame's design
  height; found by reading every driver before the build. They take the
  design height now.
- **A chassis height in the old frame.** Two template tests checked the
  frame's origin's height (0.2 to 0.6 m); in a sedan made of double
  wishbones the origin now sits below the road. They check the chassis's
  centre of mass's height, the quantity meant.
- **A heredoc with apostrophes** stopped the shell again; the edit scripts
  went to files.

## Verification

- The experiment above: bitwise for `sedan-drive`, `sedan-modes`,
  `sedan-rough-road`, `sedan-slalom`; 4.8e-5 and 1.3e-5 of the tolerance
  for `sports-car-turn` and `hatchback-brake`.
- The references written again, against the old ones (each change over the
  channel's largest value): sedan-drive 1.9e-11, sedan-modes 3.4e-10,
  sports-car-turn 1.9e-10, hatchback-brake 1.9e-9, sedan-rough-road
  9.1e-9, sedan-slalom 3.4e-8 (two tyre deflections); wishbone-sweep's
  height 0.05 m higher at every point within 7e-17, its camber and toe
  within 7e-14. The sensitivity probe afterwards: the table's digits but
  for sedan-modes (7.7e-3, from 1.0e-2).
- The suite: 665 tests, all passing (data file).

## Measurements

In `data/2026-11-28_phase-8-data-model.md`.

## Lessons

- A frame's origin is not only a convention: an integrator's error follows
  the coordinates, so moving the origin of a free body changes its
  numerical trajectory at the level of the truncation error. A regression
  harness held to 1e-8 sees it; a translation back, reproducing the old
  numbers bitwise, separates it from a change of the model.
- Read every place a frame's old origin was assumed (drivers at height
  zero, placements, analysis helpers) before the build, not after.

## Open ends

- Part 2: parameters by path, parameter sets, shims.
- A car of simple corners only is still placed by its springs' mounts
  (task 8.4).
- The steering column's hinge passes through the vehicle frame's origin
  (its bodies have no mass, so no motion depends on it).

## For the book

The vehicle frame as the data's frame; a mirror that includes directions;
why an integrator's error is not frame-invariant, and the translation that
proved the car unchanged.
