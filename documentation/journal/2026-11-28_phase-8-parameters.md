# Phase 8: the vehicle data model, part 2 (parameters by path)

- **Dates:** 28 November 2026
- **Plan:** task 8.1 (part 2 of 2); D75
- **Commits:** see git log
- **Written:** at the time

## Goal

Task 8.1's remainder: parameter sets and adjustments. By the author's
choice (D74), a parameter set is a named overlay of values addressed by
path; the adjustments are shims, given as the hardware sets them (D51).

## Starting point

Part 1 (the same day) put every point of a car in the vehicle frame and
reshaped `VehicleTemplate`. Nothing addressed its fields by name; task 8.2's
file format, 8.6's parameter-reach test and 8.7's optimisers will all need
to.

## What was done

1. `mbd/vehicle/parameters.hpp`: `parameters`, `parameter_values`,
   `get_parameter`, `set_parameter` over one list of the template's fields
   (`src/vehicle/parameters.cpp`), each with its kind, unit and a choice's
   names; points' components as paths; values left out reading as the ones
   used; `ParameterSet` and `with_parameter_sets`.
2. `AxleConfig::shims`: camber, toe and pushrod stacks on each side, a
   design and a setup thickness each; `build_vehicle` refuses a difference
   (MBD-V010) until task 8.4.
3. MBD-V009 for paths, kinds and choices, naming the nearest path.
4. `docs/vehicle-data.md`; `tests/vehicle/test_parameters.cpp` (5 cases).

## Decisions

- D75: the list by hand, with units and choices beside each field; values
  left out read as used and written from there; shims refused, not
  approximated, until the assembly can apply them.

## What went wrong, and how it was found

- **Nothing failed.** The five cases passed at their first build.
- **A test that would have been wrong for an indirect reason.** The check
  that each path holds a value of its own fails, rightly, on a car whose
  optional values are left out: moving the chassis's centre of mass moves
  every aerodynamic point that reads as it. The check runs on a car with
  every value given first (written as it reads), which makes the property
  exact; found while writing the check, before the build.

## Verification

- On the sports car with a driver, all 296 paths: with every optional value
  given, a changed value at each path reads back exactly and leaves the 295
  others as they were (87 945 checks in 0.4 s).
- Values left out read as the ones used; a right table given by one point
  is the mirror image elsewhere, and the builder's right corner uses it.
- Parameter sets in both orders; the built car's chassis mass from a set.
- Refusals: a misspelt path names `front_axle.k_spring` as the nearest; a
  point for a number; a choice that is not one; a set's refusal names the
  set; a shim's change refused by the builder, equal thicknesses built.
- The suite: see the data file.

## Measurements

In `data/2026-11-28_phase-8-parameters.md`.

## Lessons

- A property about addressing (each path its own value) holds only once
  nothing reads through a fallback; state the property for the case where
  it is exact, and test that.

## Open ends

- Not by path yet: the tyre's coefficients, curves, the aerodynamic map,
  tyre models (task 8.2's files).
- Shims are applied by task 8.4.
- The list is kept by hand; task 8.6's test, which moves every parameter
  and requires the built model to change, will find a field the list
  misses only if the field is in the list. A field added to the template
  must be added to the list (`src/vehicle/parameters.cpp`).

## For the book

A car's parameters as paths: one list that files, overlays, tests and
optimisers share; a value left out read as the one used; an adjustment
given as the hardware sets it, and refused until it can be applied as the
hardware applies it.
