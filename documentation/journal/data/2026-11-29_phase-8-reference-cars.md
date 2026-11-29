# Data: Phase 8, reference cars (task 8.6)

The author's laptop (Windows 11, MSVC, RelWithDebInfo through
`scripts\build.ps1`, one compiler), on mains.

## The moves

`test_vehicle "[reach]"`, as printed:

```
sedan: 1495 moves in 2.4 s; smallest change counted 7.77605e-08 (chassis.aero_reference_point.x up), largest not counted 0; refused with MBD-V002: 4; MBD-V008: 12; MBD-V011: 2; MBD-V013: 16
sports_car: 1508 moves in 1.9 s; smallest change counted 6.46546e-08 (chassis.aero_reference_point.x up), largest not counted 0; refused with MBD-V002: 2; MBD-V008: 25; MBD-V011: 2; MBD-V012: 1; MBD-V013: 16
formula: 1489 moves in 3.1 s; smallest change counted 6.64923e-05 (rear_axle.arb_links.bearing.y up), largest not counted 0; refused with MBD-V008: 2; MBD-V013: 12
hmmwv: 1341 moves in 1.6 s; smallest change counted 1.60615e-07 (chassis.aero_reference_point.x up), largest not counted 0; refused with MBD-V002: 2; MBD-V011: 2; MBD-V013: 16
truck: 1355 moves in 1.1 s; smallest change counted 8.84784e-08 (chassis.aero_reference_point.x up), largest not counted 0; refused with MBD-V002: 10; MBD-V011: 2; MBD-V012: 1; MBD-V013: 48
electric: 1417 moves in 0.7 s; smallest change counted 1.03762e-07 (chassis.aero_reference_point.x up), largest not counted 0; refused with MBD-V002: 4; MBD-V011: 6; MBD-V012: 1; MBD-V013: 48
reached by one car or another: 358 of 381 parameters
```

The curves, the map and the Fiala tyre:

```
sedan: 16 moves; smallest change counted 8.82324e-05 (front_axle.damper_curve up)
sports_car: 20 moves; smallest change counted 0.00424561 (front_axle.rebound_stop up)
formula: 30 moves; smallest change counted 0.000108649 (rear_axle.bump_stop up)
hmmwv: 56 moves; smallest change counted 5.00219e-05 (rear_axle.tyre.friction_min up)
```

The setup's targets (the sports car's in the suite, the formula car's by hand):

```
sports_car: 37 moves of targets; smallest change 3.08206e-06 m (setup.toe_front up)
formula: 38 moves of targets; smallest change 8.10444e-07 m (setup.rear_point.x down)
```

The moves refused are of choices and flags (a McPherson with a pushrod's
layout, a steered trailing arm), of a tensor's single entries (a box's moments
or a point mass's, which are then no body's), and of what a suspension does
not have (shims, stops, a right wheel centre of a solid axle).

## At a threshold of 1e-7

The first run's smallest differences, with other states; everything that
nothing reads came out at exactly 0:

```
5.66086e-08 powertrain.clutch_slip_speed down (formula)
6.46546e-08 chassis.aero_reference_point.x up (sports_car)
7.77605e-08 chassis.aero_reference_point.x up (sedan)
1.26554e-07 powertrain.clutch_slip_speed up (formula)
1.60615e-07 chassis.aero_reference_point.x up (hmmwv)
5.79966e-07 chassis.aero_reference_point.z down
6.45179e-07 powertrain.isolator.gamma
```

## The cars

`diagnose`, no warnings on any; the left corners:

| | sedan | sports car | formula car | HMMWV |
|---|---|---|---|---|
| total mass [kg] | 1511.5 | 1479.0 | 788.9 | 2576.924 |
| wheel rate, front, rear [N/mm] | 25.5, 24.7 | 29.9, 32.4 | 75.8, 67.8 | 83.8, 102.5 |
| motion ratio | 0.940, 0.968 | 0.647, 0.667 | 0.607, 0.585 | 0.452, 0.439 |
| ride frequency [Hz] | 1.20, 1.37 | 1.45, 1.43 | 3.12, 2.59 | 1.72, 1.92 |
| ride damping, of critical | 0.33, 0.42 | 0.47, 0.46 | 0.67, 0.57 | 0.28, 0.48 |
| hop frequency [Hz] | 13.0, 12.6 | 14.1, 13.7 | 17.8, 16.7 | 9.6, 9.9 |
| axle loads, built and by hand [kg] | 855.783, 856.46; 655.717, 655.04 | 700.527, 700.749; 778.473, 778.251 | 340.480, 340.613; 448.420, 448.287 | 1329.24, 1329.07; 1247.68, 1247.85 |
| the frame's origin at rest [mm] | -0.022 | -0.016 | set up | -0.70 |

solve_setup: the sports car's 12 targets in 2 iterations (27 settled cars, 0.33
s), the formula car's 12 in 2 (27, 0.64 s). From its file, rounded to 1 um, the
formula car stands at ride heights 28.0003 and 52.0008 mm, camber -0.052401 and
-0.0261983 rad.

## At walking pace (2 m/s, 0.04 rad, 3 s)

```
sedan: 1.77829 m/s, yaw rate 0.026107 rad/s, predicted 0.0263591 (-0.96 %)
sports_car: 1.7821 m/s, yaw rate 0.0276401 rad/s, predicted 0.0279695 (-1.2 %)
formula: 1.69393 m/s, yaw rate 0.0227982 rad/s, predicted 0.0225977 (+0.89 %)
hmmwv: 1.64918 m/s, yaw rate 0.0199538 rad/s, predicted 0.0199891 (-0.18 %)
```

Before, with the rack's ratio's absolute value:

```
hmmwv: 1.64918 m/s, yaw rate -0.0199538 rad/s, predicted 0.0199891 (-199.823 %)
```

## The HMMWV against the benchmark

```
largest change of a distance 1.05471e-15 m
corner 0: load 6519.62 N, the benchmark's 6520.07 (-0.00685 %); spring's free length 294.729 mm, 294.734
corner 2: load 6120.19 N, the benchmark's 6119.75 (0.00730 %); spring's free length 332.925 mm, 332.951
```

## Faults on purpose, seven in one build

Each named where it should be: `uca_axis` (all three double-wishbone cars, and
the HMMWV's distances by 6.7 mm), `steering.rack_mass` (every steered car, and
the masses), `chassis.aero_rear_point` (the formula car), `c_arb` (the HMMWV),
`brake_system.rear_slope` (the sedan), `brake_system.abs_apply_slip` (the sedan
and the sports car), and the steering's sign by the walking pace. The union of
what is reached fell from 358 to 350.

## The suite

727 tests pass, 131.0 s, on mains (the suite before: 717 tests, 107.7 s). Regression
scenarios, the long ones included: every difference 0.
