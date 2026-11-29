# Data: Phase 8, the Python front end (task 8.7)

The author's laptop (Windows 11, MSVC, RelWithDebInfo through
`scripts\build.ps1`, one compiler), on mains; conda `mbd-python` (Python
3.12.16, NumPy 2.5.4, SciPy 1.18.1).

## The steps RK4 can take (15 m/s, throttle 0.3, 0.4 s)

Before (8.6's numbers), the longest of 2, 1, 0.5, 0.25, 0.1 and 0.05 ms that
runs:

```
sedan       whole 1 ms      rolling chassis 2 ms
sports_car  whole 0.25 ms   rolling chassis 2 ms
formula     whole 0.1 ms    rolling chassis 2 ms
hmmwv       whole 2 ms      rolling chassis 2 ms
```

After: the sports car 1 ms, the formula car 0.5 ms. What was changed: the
sports car's clutch_slip_speed 2 to 20, lsd_slip_speed 1 to 20,
side_gear_inertia 0.005 to 0.02; the formula car's clutch_slip_speed 3 to 30,
lsd_slip_speed 1 to 40, lsd_ramp 0.3 to 0.15, input_inertia 0.01 to 0.02,
side_gear_inertia 0.002 to 0.015.

Speeds [m/s] after 1.2 s at 0.5 ms and at 0.1 ms (start, throttle, brake):

```
             8, 0.4, 0         30, 1, 0          30, 0, 1          0, 0.5, 0
sedan        9.4922  9.4922    30.7197 30.7226   19.6037 19.5886   2.5939 2.5939
sports_car   10.6083 10.6083   27.7510 27.7510   16.7519 16.7172   3.7864 3.7834
formula      15.0481 15.0481   42.4901 42.4889   13.0986 13.0991   9.5340 9.5383
hmmwv        9.2990  9.2992    30.4439 30.4439   21.4110 21.4110   1.3420 1.3420
```

(The differences under the brakes are the anti-lock controller's decisions, at
the steps' ends.)

## Under its own power (8 m/s, throttle 0.4, after 1 s)

With one radius, the rolling one, in the prediction:

```
sedan       acceleration 1.30826 m/s^2, predicted 1.27017 (+3.00 %)   half the depth over the radius 3.4 %
sports_car  2.21296, 2.16705 (+2.12 %)                                2.1 %
formula     4.85100, 4.76540 (+1.80 %)                                1.5 %
hmmwv       1.04121, 1.01647 (+2.43 %)                                2.4 %
```

With the loaded radius for the force and the rolling one for the speed:

```
sedan       1.31002 (-0.135 %)
sports_car  2.22356 (-0.477 %)
formula     4.85949 (-0.175 %)
hmmwv       1.04019 (+0.098 %)
```

## Settling the sports car, set up (settle.py, scratch)

```
rolling chassis, WheelTorque  4 iterations, chassis 0.003 mm from its height, rack -1.65 mm
whole, WheelTorque, before    not found: largest acceleration 136 -> 1.05e-03 after 7 iterations
whole, WheelTorque, after     4 iterations, as the rolling chassis
```

(The rack of a car steered by a torque, none here, moves by 1.65 mm on slip
plates: the driver sits on the left.)

## The suite

730 tests pass, 151.6 s, on mains (the suite before: 727, 131.0 s). Regression
scenarios, the long ones included: every difference 0.
