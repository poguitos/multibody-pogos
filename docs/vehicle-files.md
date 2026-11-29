# Vehicle files

Plan task 8.2 (decision D76): a car (`VehicleTemplate`) as a JSON file, and
back; the files of its curves, its aerodynamic map and its tyres; parameter
sets as files. This page describes the format, version 1.

```cpp
#include "mbd/io/vehicle_file.hpp"

mbd::VehicleTemplate car = mbd::io::load_vehicle("cars/sedan/sedan.json");
mbd::io::save_vehicle(car, "car_copy.json");
std::string text = mbd::io::vehicle_to_json(car);      // and vehicle_from_json(text, folder)
```

| What | Where |
|---|---|
| Reading and writing | `mbd/io/vehicle_file.hpp`, `src/io/vehicle_file.cpp` |
| Table files (curves, maps) | `mbd/io/table_file.hpp` |
| The list of keys, units and ranges | `src/vehicle/vehicle_fields.cpp` |
| The schema | `docs/schema/vehicle.schema.json` |
| Whole cars | `cars/` (task 8.6, `cars/README.md`) |
| An example, with every kind of file | `tests/vehicle/data/example_car/` |
| Tests | `tests/vehicle/test_vehicle_files.cpp`, `python/tests/test_vehicle_schema.py` |

## The rules

1. **A key is a parameter's path.** `front_axle.dwb.lca_outer` is the member
   `lca_outer` of the member `dwb` of `front_axle`. What can be set by path
   (`docs/vehicle-data.md`) can be given in a file, under the same name, and
   the other way round: the reader, the writer, the schema and the paths all
   go through one list.
2. **An unknown key is an error, never ignored** (MBD-I004). The message
   names the place, the key, and the nearest key there. A key given twice is
   an error too.
3. **What the car uses must be in the file** (MBD-I005). The program has
   default values for everything, but they describe some other car: a
   missing wheel mass is not filled in from it. What may be left out is in
   "What may be left out" below.
4. **A value that would have no effect is refused where another takes its
   place** (MBD-I010): `k_spring` beside `spring_curve`, `CdA` beside
   `aero_map`.
5. **Every value has its kind, its unit and its range**, and a message names
   the path of the one that is wrong (MBD-I006, MBD-I009).
6. **A car survives its file unchanged.** Every number is written so that it
   reads back as the same double; a car read from a file drives as the
   original, bit for bit.

## The file

| Key | Value |
|---|---|
| `format` | `"multibody vehicle"`, required |
| `version` | `1`, required |
| `units` | `"SI"`: m, kg, s, rad, N. May be left out; nothing else is read |
| `$schema` | The schema's place, for an editor; not read |
| `name` | text |
| `chassis` | mass, centre of mass, inertia, lumped masses, aerodynamics |
| `front_axle`, `rear_axle` | suspension, springs, dampers, bar, tyres, masses, shims |
| `steering` | what steers the car, the column |
| `drivetrain` | the simple drivetrain and brakes |
| `powertrain` | the powertrain with its own states (`docs/powertrain.md`), if the car has it |
| `brake_system` | the brakes with line pressures (`docs/brakes.md`), if the car has them |
| `setup` | what the car is set up to (`docs/setup.md`), if anything |

Every key with its unit and range is in the schema, and in the headers
(`mbd/vehicle/vehicle_template.hpp` and the headers it includes), under the
same names. All points are in the vehicle frame (`docs/vehicle-data.md`).
The few keys in other units say so: `idle_rpm`, `shift_up_rpm` and their
like are in revolutions per minute.

- **A point** is three numbers, `[x, y, z]`.
- **A choice** is its name in C++: `"DoubleWishbone"`, `"RWD"`.
- **Infinity**, where a value may be infinite (`bump_travel`,
  `rebound_travel`, `knee_pressure`: none; a setup target that is not sought),
  is the text `"inf"`.
- **A list** of the car's (`chassis.lumped_masses`, `gear_ratios`) has as
  many entries as the car has; `five_link.inner` and `outer` have five.
- **A symmetric tensor** is an object of `xx`, `yy`, `zz` and the products
  `xy`, `xz`, `yz`, with their minus signs (`docs/mass-properties.md`).

Whether the geometry makes a mechanism is found when the car is built, by
the builder's own messages (area V).

## What may be left out

- **Features that are off**: `setup` and each of its targets, `k_arb`,
  `arb_links`, stops, `top_mount_stiffness`, `carrier_mass`, `shims`, `lumped_masses`, `aero_dClA_dh`, `powertrain.isolator`, the limited
  slip differential's terms, `brake_system.abs`.
- **Values that follow from others**: a right table or `wheel_centre_right`
  (the left's mirror image), the aerodynamic points and `rack_centre` (the
  chassis's centre of mass), `chassis.inertia` (the box's: then
  `half_extents` is needed), a lumped mass's inertia (a point mass),
  `upper_arm_mass` (the lower arm's).
- **What the car does not use**: the hardpoint tables of other suspensions;
  `spring_rest_length` on a linkage, `axle_mass` without a solid axle,
  `rocker_mass` and the rocker's points without a pushrod, the steering
  column's numbers when the rack is driven, `rack_mass` without a steered
  linkage; a clutch's with a converter, the shifting's when the driver shifts;
  the simple drivetrain's engine inertia, which its engine does not have;
  `drivetrain` when the car has both a `powertrain` and a `brake_system`.
- **Settings of the numerics**: `brake_system.lock_time`.

A file written by the program gives everything, but for the tables of other
suspensions where they are still the template's example.

## Curves

`spring_curve`, `damper_curve`, `bump_stop` and `rebound_stop` of an axle,
`full_load` and `drag` of `powertrain.engine`. Each is given in the file, as
in a model file (`docs/model-files.md`), or by a table file's name:

```json
"spring_curve": {"x": [0, 0.1, 0.2], "y": [0, 3000, 7000]}
"damper_curve": {"file": "front_damper.csv"}
"bump_stop": {"slope": 100000}
```

File names are relative to the vehicle file's folder.

| Curve | Columns | What it is |
|---|---|---|
| `spring_curve` | `compression` [m], `force` [N] | the spring's force against its compression from its free length, in place of `k_spring`; it must rise everywhere |
| `damper_curve` | `extension_rate` [m/s], `force` [N] | the damper's force against the unit's rate of extension, in place of `c_damper`: bump is a negative rate and a negative force |
| `bump_stop` | `compression` [m], `force` [N] | against the stop's own compression |
| `rebound_stop` | `extension` [m], `force` [N] | against the stop's own extension |
| `engine.full_load` | `speed` [rad/s], `full_load` [N m] | one file may hold both engine curves |
| `engine.drag` | `speed` [rad/s], `drag` [N m] | negative: engine braking |

Between its points a curve is a monotone cubic, beyond them a straight line
(`Curve::table`). The builder finds the spring's free length that makes the
curve carry the design force at the design length, as it does for
`k_spring`.

## Table files

```
# multibody table, version 1
# An example damper: bump is a negative rate.
extension_rate [mm/s], force [N]
-300, -800
0, 0
300, 1200
```

The first line names the format and its version. Other lines beginning with
`#`, and empty lines, are skipped. The headings give each column's name and,
in brackets, its unit; the columns may be in any order. A column the table
does not have is refused, as is one that is missing or in a unit its quantity
does not have:

| Quantity | Units |
|---|---|
| length | `m`, `mm`, `cm` |
| speed | `m/s`, `mm/s` |
| force | `N`, `kN` |
| torque | `N m` (or `Nm`), `kN m` |
| angular speed | `rad/s`, `rpm` |
| angle | `rad`, `deg` |
| aerodynamic coefficients | `m^2`, `m^3` |

The separator is a comma, or a semicolon or a tab if the headings have one
(a spreadsheet's export in many countries). Decimals are written with a
point. Messages name the file and the line (MBD-I030 to MBD-I034).

## The aerodynamic map

`chassis.aero_map` (`docs/aerodynamics.md`): a table file with a column for
each variable it depends on, any of `front_height`, `rear_height` [m],
`pitch`, `roll`, `yaw` [rad], and the six coefficients `A_x`, `A_y`, `A_z`
[m^2], `B_x`, `B_y`, `B_z` [m^3]. The rows give every combination of the
variables' values, once each, in any order (MBD-I034 names the first
combination that is missing or repeated). Or in the file itself:

```json
"aero_map": {"front_height": [0.08, 0.12],
             "coefficients": [[-0.75, 0, -1.6, 0, 0.3, 0], [-0.7, 0, -1.2, 0, 0.22, 0]]}
```

with one row of six per point of the grid, the first variable changing
fastest.

## Tyres

`front_axle.tyre` and `rear_axle.tyre`, one of:

- `{"file": "tyre.tir"}`: a tyre property file (`docs/tyres.md`). A key that
  no Magic Formula tyre has, probably a misspelling whose coefficient would
  stay at its default, is refused (MBD-I011); the keys of MF-Swift, the
  fitted ranges and the headers, which .tir files carry and the tyre does
  not use, are accepted. (`read_tir` on its own lists such keys and refuses
  none.)
- `{"type": "magic_formula", "FITTYP": 61, "FNOMIN": 4000,
  "UNLOADED_RADIUS": 0.3135, ...}`: the same parameters by their .tir names;
  those left out take a .tir file's defaults (no effect, or a scale of 1).
  This is what the program writes.
- `{"type": "linear", ...}`, `"fiala"` or `"brush"`: a simple tyre
  (`mbd/forces/simple_tyres.hpp`), every number given.

## Parameter sets

```json
{"format": "multibody parameter set", "version": 1, "units": "SI", "name": "wet",
 "values": {"front_axle.k_spring": 32000, "front_axle.dwb.uca_outer": [0, 0.68, 0.41]}}
```

`load_parameter_set` and `save_parameter_set`; `with_parameter_sets` applies
them (`docs/vehicle-data.md`). Paths, kinds and ranges are checked when a
set is applied to a car (MBD-V009), since which paths there are depends on
the car.

## The schema

`docs/schema/vehicle.schema.json` (JSON Schema, draft 2020-12) is written by
the program from the same list the reader uses, and a test keeps it so. An
editor that knows JSON schemas (VS Code does) completes keys, shows units
and marks mistakes while typing, when the file begins with a line such as

```json
"$schema": "../../docs/schema/vehicle.schema.json",
```

The schema knows every key, kind and range, and what every car needs. What a
car needs because of its other values, and what must fit together, only the
reader checks: it is the judge.

## How it was checked

- **Done when:** on a file with every key, each key in turn was misspelt,
  removed, and given values of other kinds and outside its range; every
  message names the place. The keys that a file may leave out are listed
  one by one in the test.
- Every parameter, changed in turn, reads back exactly; files of every
  suspension, tyre and curve write themselves again; a car from its file
  drives as the original, bit for bit.
- The example car's curves, map and tyre against values converted by hand.
- The schema against an independent validator (Python's `jsonschema`): it
  accepts what the program writes and the example car, and refuses each key
  misspelt and each value of another kind.
