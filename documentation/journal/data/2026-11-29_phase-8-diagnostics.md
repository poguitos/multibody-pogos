# Data: Phase 8, diagnostics (task 8.5)

The author's laptop (Windows 11, MSVC, RelWithDebInfo through
`scripts\build.ps1`, one compiler), on mains.

## A right corner of its own, before (a scratch case, placed)

```
mirrored    0.0190684 m/s^2; spring lengths 0.3 0.3, design 0.3 0.3 forces 3250.02 3250.02
right table 62.8383 m/s^2; spring lengths 0.3 0.302655, design 0.3 0.3 forces 3250.02 3157.1
```

After:

```
sports car, its front right coil-over further in: largest acceleration as placed 0.0190684, statics 1 iterations, the chassis moved 7.94731e-06 m
hatchback, its front right strut leaning further: largest acceleration as placed 0.0215035, statics 2 iterations, the chassis moved 1.54343e-05 m
```

## A report

A sports car with a driver on the left, a front right tie rod 2 mm up and a
rear right seat 1 mm in:

```
Diagnostics of sports_car
  no warnings
  bodies 18, velocities 31, constraint equations 17 (0 redundant), degrees of freedom 14 (expected 14)
  (the mass report)
  corner                                   FL           FR           RL           RR
  motion ratio                         0.9896       0.9896       0.9896       0.9896
  wheel rate at -20 mm [N/mm]         33.2045      33.2068      38.5896      38.5896
  wheel rate [N/mm]                   32.3790      32.3822      37.5061      37.5061
  wheel rate at +20 mm [N/mm]         31.6813      31.6857      36.6263      36.6263
  sprung mass [kg]                   355.7109     336.3933     310.8245     293.9468
  unsprung mass [kg]                  54.7816      54.7796      54.7816      54.7816
  ride frequency [Hz]                  1.4132       1.4533       1.6102       1.6558
  ride damping, of critical            0.3607       0.3709       0.4016       0.4130
  wheel hop frequency [Hz]            10.5788      10.5791      10.6903      10.6903
  largest turn [rad/m]                 4.2916       4.2916       4.2916       4.2916
```

## Faults on purpose, one to a case

The pushrod's adjustment left out of its length; a solid axle's load a
thousandth low; the sides compared without mirroring, in one build:

```
test_diagnostics.cpp(135): FAILED    (the links)
test_diagnostics.cpp(224): FAILED    six times (the solid axle's rates)
test_diagnostics.cpp(301), (317), (325): FAILED    (the sides)
test cases:   5 |   2 passed |  3 failed
assertions: 388 | 378 passed | 10 failed
```

## The suite

```
100% tests passed, 0 tests failed out of 717
Total Test time (real) = 107.65 sec
```

The run before it had one failure, the catalogue's rule that a warning pushed
carries a code (the kernel's own were forwarded one by one). Every fast
regression scenario: difference 0.
