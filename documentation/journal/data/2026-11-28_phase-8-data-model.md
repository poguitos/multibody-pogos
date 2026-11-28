# Data: Phase 8, the vehicle data model, part 1 (task 8.1)

The author's laptop (Windows 11, MSVC, RelWithDebInfo through
`scripts\build.ps1`, one compiler), on battery (Win32_Battery.BatteryStatus
1 before and after the suite): the suite, 665 tests, all passing, 110.9 s.

## The first run after the move

`scripts\build.ps1 -Test`: 658 of 665 passing; failing two template tests
(the chassis origin's height) and five regression scenarios. The sedan's
scenario, `build\tests\test_regression.exe "Regression: the sedan driving"
-s`, every channel but one within 0.2 % of its tolerance:

```
chassis x [m]: 1.35 (tolerance 3.59e-08, 3.76e+07 of it)
state 0: 4.15e-15 (tolerance 2.2e-12, 0.00189 of it)
```

With each car stood at its old origin's point, each scenario's worst
channel (`test_regression.exe -s`):

```
sedan-drive          state 0: 4.16e-15 (tolerance 2.2e-12, 0.00189 of it)
sedan-modes          damping ratio: 3.39e-10 (tolerance 1e-08, 0.0339 of it)
sports-car-turn      RL Fy [N]: 5.19e-08 (tolerance 2.76e-06, 0.0188 of it)
hatchback-brake      FR Fy [N]: 1.01e-06 (tolerance 5.29e-06, 0.191 of it)
sedan-rough-road     RL Fy [N]: 1.03e-05 (tolerance 1.13e-05, 0.911 of it)
wishbone-sweep       wheel centre height [m]: 0.05 (tolerance 3e-09, 1.67e+07 of it)
sedan-slalom         state 2: 1.21e-11 (tolerance 3.53e-12, 3.43 of it)
```

## The experiment: the frame's origin translated back

Each preset of the vehicle scenarios built as
`VehicleTemplate::X().translate(-com)` (a temporary change to
`tests/regression/scenarios.cpp`, removed afterwards), against the old
references, each scenario's worst channel:

```
the sedan driving               | state 7: 0 (tolerance 1.38e-11, 0 of it)
the sedan's modes at rest       | wheel spin decay rate [1/s]: 0 (tolerance 1e-08, 0 of it)
the sports car turning          | FL camber [rad]: 7.17e-16 (tolerance 1.48e-11, 4.83e-05 of it)
the hatchback braking in a turn | RR camber [rad]: 1.05e-16 (tolerance 8.22e-12, 1.28e-05 of it)
the sedan on a rough road       | state 7: 0 (tolerance 1.33e-10, 0 of it)
the sedan's slalom              | state 7: 0 (tolerance 3.29e-10, 0 of it)
```

(A worst channel of 0 means every channel is 0: bitwise.)

## The references written again

`MBD_REGRESSION_UPDATE=1`, each of the seven scenarios by name (the slalom
among them; the HMMWV's were not touched). Old against new, the three
largest changes over each channel's largest magnitude (a Python script in
the session's scratch folder, reading both CSV files):

```
sedan-drive       state 0 1.89e-11 (4.16e-15); state 2 1.88e-11 (4.32e-15); chassis vz [m/s] 5.62e-12 (4.99e-13)
sedan-modes       damping ratio 3.39e-10 (3.39e-10); natural frequency [rad/s] 2.08e-11 (3.46e-09); wheel spin decay rate [1/s] 0.00e+00 (0.00e+00)
sports-car-turn   RL Fy [N] 1.88e-10 (5.19e-08); FR Fy [N] 1.84e-10 (6.15e-08); chassis vz [m/s] 1.32e-10 (8.11e-13)
hatchback-brake   FR Fy [N] 1.91e-09 (1.01e-06); FL Fy [N] 1.78e-09 (1.01e-06); RR Fy [N] 3.70e-10 (2.53e-08)
sedan-rough-road  RL Fy [N] 9.11e-09 (1.03e-05); RR Fy [N] 5.84e-09 (6.30e-06); FL Fy [N] 3.96e-09 (4.65e-06)
sedan-slalom      state 2 3.43e-08 (1.21e-11); state 0 2.95e-08 (1.00e-11); state 4 7.75e-10 (4.09e-12)
wishbone-sweep    wheel centre height [m] 1.67e-01 (5.00e-02); camber [rad] 7.14e-14 (9.65e-16); toe [rad] 3.58e-14 (1.96e-15)
   height shift min 0.049999999999999933 max 0.050000000000000072
```

## The sensitivity probe afterwards

`build\tests\test_regression.exe "[sensitivity]" -s`:

```
four-bar             gravity                                  0.000693          693  rocker rate [rad/s]
heavy-top            gravity                                  0.000811          809  x [m]
bushed-pendulum      gravity                                  0.000168          177  link 2 x [m]
hmmwv-joints         gravity                                  5.95e-05         59.7  pitch [rad]
hmmwv-bushings       gravity                                  0.000238         59.7  pitch [rad]
sedan-drive          gravity                                  0.000992          992  chassis vz [m/s]
sedan-modes          gravity                                   0.00766         66.5  damping ratio
sports-car-turn      gravity                                    0.0108     1.08e+04  chassis vz [m/s]
sedan-rough-road     gravity                                   0.00061          610  chassis vz [m/s]
hatchback-brake      gravity                                   0.00311     3.11e+03  chassis vz [m/s]
wishbone-sweep       the upper ball joint's hardpoint         0.000686          682  camber [rad]
lap-oval             the friction                             4.16e-05         41.1  lap time [s]
hmmwv-joints-5s      gravity                                  6.56e-05         62.5  pitch [rad]
hmmwv-bushings-5s    gravity                                  7.17e-05         62.4  pitch [rad]
sedan-slalom         gravity                                  0.000989          990  chassis vz [m/s]
```

## The suite

```
100% tests passed, 0 tests failed out of 665
Total Test time (real) = 110.92 sec
```
