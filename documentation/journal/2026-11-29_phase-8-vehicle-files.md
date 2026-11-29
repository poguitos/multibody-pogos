# Phase 8: vehicle files

- **Dates:** 29 November 2026
- **Plan:** task 8.2; D76
- **Commits:** see git log
- **Written:** at the time

## Goal

A file format for cars: JSON with a schema, units and a version; curve files
for dampers, springs, the engine's map, the tyre and the aerodynamic map; an
unknown key an error, never ignored. Done when an invalid file, or an unknown
key, gives a message naming the field.

## Starting point

Task 8.1 left one list of a template's fields by path, with kinds and units.
Model files (D56) had the JSON machinery, inside one source file. The
template had no place for a spring's curve, nor for the powertrain's and the
brakes' data (they were given in code beside it).

## What was done

1. What model files and vehicle files share (numbers, curves, the printer,
   the checks of keys and values) moved to `src/io/json_text.hpp`.
2. The list of fields moved to `src/vehicle/vehicle_fields.cpp`, with each
   field's range and when the car needs it.
3. The template: `AxleConfig::spring_curve`, `VehicleTemplate::powertrain` and
   `brake_system`; MBD-V011 for what a simple corner would have ignored.
4. `mbd/io/vehicle_file.hpp`: `vehicle_to_json`, `vehicle_from_json`, `save_vehicle`,
   `load_vehicle`, `vehicle_schema`, and parameter sets as files.
5. `mbd/io/table_file.hpp`: CSV tables with units, aerodynamic maps.
6. `docs/vehicle-files.md`, `docs/schema/vehicle.schema.json` (generated), an
   example car with every kind of file (`tests/vehicle/data/example_car/`),
   four written files kept (`data/written/`).
7. `tests/vehicle/test_vehicle_files.cpp` (16 cases) and
   `python/tests/test_vehicle_schema.py` (12), the latter with `jsonschema`,
   added to `python/environment.yml` and the CI's Windows job.

## Decisions

- D76. The main one: what a car uses must be in its file. The plan asks that
  a misspelt key not fall back to a default; a forgotten one would do the
  same, so a default of some other car is never taken.

## What went wrong, and how it was found

- **A misspelt key that was reported as missing.** A tyre's `type` misspelt
  gave "the key 'type' is missing", which is true and does not name the
  mistake. Found by misspelling every key of a file in turn. The reader now
  names a key no tyre has before it looks for the type.
- **Four wrong expectations in the new tests,** each found by its first
  run: a lumped mass changed into one whose inertia no real body has (the
  reader refused it, rightly); a key missing from the list of those that may
  be left out; a check on a file without the table it was about; a count of
  range checks guessed at 200 (196).
- **A test that printed the wrong coordinate.** The drive of the car read
  from a file was compared bit for bit, with "travelled 0.003 m" beside it,
  for a car at 20 m/s over 0.2 s. The comparison was sound (the car did move
  3.945 m); the printed value was not the distance. It was noticed only
  because the number was read. The test now asserts the distance, against
  an estimate by hand.
- **The schema's test took 92 s**, validating the whole car after each of
  its changes. It now validates the changed object only, which is
  equivalent for closed objects and is itself checked against the whole on
  samples: 19 s in the suite.
- **A shell's here-document halved a backslash** in a script that moved
  code, which broke one line; the compiler found it. Scripts with escapes
  are written to files.

## Verification

- Every key of a file that has every key (635) misspelt; removed; every
  parameter (358) given three values of another kind, and values outside its
  range (196): each refused, naming its place. The nearest key named is the
  one meant in 615 of the 635.
- The 254 keys whose removal is accepted are allowed one by one by a list
  in the test; 127 removals are refused.
- Every parameter changed in turn reads back exactly; ten kinds of car
  write themselves again, parameters and tyre forces bit for bit; 0.2 s of
  driving is bit for bit the original's (3.945 m; estimate by hand: between
  3.85 and 4).
- The example car's tables against values converted by hand (the map's mean
  of four rows to the 1e-13 allowed, its mass 1544 kg by hand to the 1e-12 allowed); a spring
  curve that is a straight line gives the straight spring's free length
  exactly (allowed 1e-13), a stiffening one carries the design force within
  1.4e-16 (allowed 1e-12).
- The schema with `jsonschema` 4.26.0: accepts the five files, refuses every
  key misspelt and every value of another kind.
- Five faults put in on purpose, in one build (the wheel's mass not needed; unknown keys
  in list items ignored; mm taken for cm; the arm's mass bound to the
  upright's; fractions unchecked): eight cases fail, each fault seen by a
  case meant for it.
- No regression reference moved. The suite: see the data file.

## Measurements

In `data/2026-11-29_phase-8-vehicle-files.md`.

## Lessons

- "Names the field" is a property of every field; testing it on examples
  leaves the ones not chosen. Deriving the cases from the file itself cost
  less to write than the examples would have, and found the one defect.
- Read the numbers that a passing test prints. A wrong one next to a sound
  check is how the next check becomes unsound.

## Open ends

- `powertrain` and `brake_system` are data; task 8.3's builder makes the
  parts.
- The suite grew from 127 s to 187 s on battery. A car with everything takes
  about 18 ms to change, write and read there (358 in 6.3 s); how much of it
  is the list of fields, which each `set_parameter` makes anew too, was not
  measured, and is to be with the optimisers (task 8.7).
- Paths do not reach into curves, maps and tyres yet (8.7).
- The schema does not say what a car needs because of its other values.

## For the book

A file format that shares its list of names with the parameters, so that
the reader, the writer, the schema and the paths cannot differ; why a
forgotten value is as dangerous as a misspelt one; units converted in one
place, where measured data enters; a property tested on every key instead
of on examples.
