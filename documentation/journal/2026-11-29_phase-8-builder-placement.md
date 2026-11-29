# Phase 8: the builder, part 1 (one placement for every car)

- **Dates:** 29 November 2026
- **Plan:** task 8.3 (part 1); D77
- **Commits:** see git log
- **Written:** at the time

## Goal

Task 8.3 makes one function from specification to model and one `Vehicle`.
Its first obstacle is that there were two kinds of car: a car of simple
corners only took its axles' points to be its springs' top mounts and was
placed unpitched by a rule of its own (kept in 7.6 and 8.1 for its
references), and every other car's points were its wheel centres. The author
chose to unify them now (D77).

## Starting point

8.1 had every point in the vehicle frame; 7.6 already put a mixed car's
simple corners so that their wheel centres are at the axle's point.

## What was done

1. `build_vehicle`: the mixed car's rule for every simple corner; the branch
   for cars of simple corners only removed.
2. `set_vehicle_equilibrium`: one placement; the older one removed.
3. The sedan preset: wheel centres at the default points, 0.30 m up, its
   centre of mass at 0.50 m.
4. Experiments on the old car (below), then the sedan's four references and
   its stored file written again, and the sensitivity measured.

## Decisions

- D77: the author's answers on ownership, fidelity and placement, and part 1.

## What went wrong, and how it was found

- Nothing failed that was not expected: at the first run the suite failed in
  the sedan's three fast references and its stored file, and nowhere else.

## Verification

- **The old car, from the new builder.** With each axle's wheel centre put
  below the centre of mass's height by its spring's length under its load,
  the top mounts are level with the centre of mass, as the old sedan's were.
  Its modes at static equilibrium are the old reference's within 1.8e-10
  (damping ratio), 1.8 % of the tolerance. Started from the old placement
  (copied into the scenario for the experiment), it reproduces sedan-drive,
  sedan-modes and sedan-rough-road with a difference of exactly 0. So the
  builder makes the same car, and the references move because of the new
  starting state and the preset's new points alone. Both changes reverted
  before the references were written.
- A new test: the sedan is in equilibrium where it is placed (accelerations
  below 1e-10), every wheel centre is at its axle's point and its tyre's
  loaded radius, also with the centre of mass 0.3 m forward, with the loads
  by hand. The tyre loads of an older test, allowed 5 % until now, are
  allowed 1e-12.

## Measurements

In `data/2026-11-29_phase-8-builder-placement.md`.

## Lessons

- A reference that must change is an opportunity to prove the change: build
  the old case out of the new code and compare with the old reference before
  writing the new one. It cost two builds, and turned "the numbers moved, as
  expected" into "nothing else moved".

## Open ends

- Parts 2 (the `Vehicle`) and 3 (fidelity as build options).

## For the book

Two rules for one thing, kept for the sake of references, and how a
reference is retired: by reproducing it bit for bit with the new code first.
