# Data: Phase 8, the setup procedure (task 8.4)

The author's laptop (Windows 11, MSVC, RelWithDebInfo through
`scripts\build.ps1`, one compiler), on mains (Win32_Battery.BatteryStatus 2).

## The tests (`test_vehicle.exe "[setup]" -s`, `-d yes`)

```
All tests passed (239 assertions in 8 test cases)
Setup: 12 targets met in 2 iterations (the car settled 27 times)
Setup: 12 targets met in 3 iterations (the car settled 40 times)
Setup: 6 targets met in 2 iterations (the car settled 15 times)
Setup: 7 targets met in 2 iterations (the car settled 19 times)
Setup: 4 targets met in 3 iterations (the car settled 16 times)
after 2 s: front -9.02056e-14 mm, rear -2.51535e-13 mm
after 2 s: front -3.92811e-10 mm, rear 7.05862e-10 mm
after 2 s: front -2.56739e-13 mm, rear 5.55112e-14 mm
after 2 s: front -2.32453e-13 mm, rear -1.21431e-13 mm
after 2 s: front -1.17961e-13 mm, rear -9.19403e-14 mm
corner 0: load 4249.47 N, by hand 4249.47; seat 36.7362 mm, by hand 36.7362
corner 1: load 3751.13 N, by hand 3751.13; seat 14.4253 mm, by hand 14.4253
corner 2: load 3971.31 N, by hand 3971.31; seat 22.1427 mm, by hand 22.1427
corner 3: load 4116.49 N, by hand 4116.49; seat 29.4347 mm, by hand 29.4347
camber -1.76442 deg, by hand -1.76442
the simple model: front -0.00128615 mm, rear 0.00118304 mm, roll 1.53826e-05
  corner 0: 4054.9 N, simple 4054.3     corner 1: 3809.2 N, simple 3809.89
  corner 2: 3552.42 N, simple 3551.99   corner 3: 3455.44 N, simple 3455.78
angle: toe -0.100003, -0.0999951 deg
torque: toe -0.122135, -0.0778663 deg
```

## A report (the pushrod car)

```
  Setup: 12 targets met in 3 iterations (the car settled 40 times)
    target                                      asked            met
    setup.ride_height_front                    -0.008         -0.008 m
    setup.ride_height_rear                      0.004          0.004 m
    setup.roll                                      0  -1.442646e-13 rad
    setup.cross_weight                            0.5            0.5 1
    setup.camber_front                    -0.05235988    -0.05235988 rad
    setup.camber_front_right              -0.03490659    -0.03490659 rad
    setup.camber_rear                     -0.01745329    -0.01745329 rad
    setup.camber_rear_right               -0.01745329    -0.01745329 rad
    setup.toe_front                       0.001745329    0.001745329 rad
    setup.toe_front_right                 0.001745329    0.001745329 rad
    setup.toe_rear                        0.003490659    0.003490658 rad
    setup.toe_rear_right                  0.003490659    0.003490658 rad
    adjustment                                    change [mm]
    front_axle.shims.pushrod.left.setup                3.1404
    front_axle.shims.pushrod.right.setup              -2.5718
    front_axle.shims.camber.left.setup               -10.1935
    front_axle.shims.camber.right.setup               -6.7958
    front_axle.shims.toe.left.setup                   -2.9757
    front_axle.shims.toe.right.setup                  -1.8848
    rear_axle.shims.spring_seat.left.setup            11.4295
    rear_axle.shims.spring_seat.right.setup            6.2482
    rear_axle.shims.camber.left.setup                 -5.1524
    rear_axle.shims.camber.right.setup                -5.1422
    rear_axle.shims.toe.left.setup                    -1.9734
    rear_axle.shims.toe.right.setup                   -1.9477
    front_axle.shims.bar.setup                        -2.4064
    before: ride heights -5.34 and -2.76 mm, roll -0.2137, pitch 0.0549 deg,
  cross weight 49.814 %
             load [N]  toe [deg] camber [deg]  spring [mm]   spring [N]
      FL       4026.1     0.1308     0.1938       298.20       4911.6
      FR       3884.3    -0.1355    -0.1957       301.82       4785.0
      RL       3505.6     0.0570     0.2165       347.55       3008.2
      RR       3308.9    -0.0556    -0.2165       352.44       2812.6
    after: ride heights -8.00 and 4.00 mm, roll -0.0000, pitch 0.2546 deg,
  cross weight 50.000 %
             load [N]  toe [deg] camber [deg]  spring [mm]   spring [N]
      FL       4043.1     0.1000    -3.0000       297.72       4928.6
      FR       3868.6     0.1000    -2.0000       303.08       4740.7
      RL       3493.9     0.2000    -1.0000       359.29       2995.9
      RR       3319.3     0.2000    -1.0000       358.46       2821.9
```

## The times

```
0.002 s: Setup: the assembled car has the lengths its shims give, its installed coordinates held
0.002 s: Setup: a camber shim's angle on a planar double wishbone, and a camber plate's
0.017 s: Setup: spring seats on simple corners, by hand
3.990 s: Setup: the targets are met to 0.1 mm and 1 N, on the car built of the result
1.063 s: Setup: a car with a steering wheel is set up with its steering clamped
0.361 s: Setup: the least change, the pushrods, and a car without targets
0.402 s: Setup: targets and adjustments in a file, and a simpler model of the car set up
3.840 s: Setup: what cannot be is refused, and says what
```

## The assembly with a five-link's height coordinate held (before)

```
Constraints: 21 equations of rank 21; velocities 35; degrees of freedom 14.
Held: 10 in position, 8 in velocity; degrees of freedom left 5.
Positions: |phi| 7.64e-03 -> 1.61e-04, 50 projection and 0 refinement iterations.
Warning: MBD-K063: Assembly: the coordinates held in position are not independent of the constraints: with them held
the constraint equations have rank 20 instead of 21
```

## Faults on purpose

Three and a fourth in one build (the camber shim across the arm; the right
McPherson mount moved inward; the installed lengths not held; the bar's links
the wrong way round): 8 cases, 6 failed, 17 of 78 assertions (cases stopped by
exceptions ran no further). The last alone:

```
placed.roll: -0.00134874489061719 is within 0.00001 of 0.0
placed.load[0] + placed.load[3]: 7290.35213181537437777 is within 1.0 of 7362.40500000003066816
assertions: 239 | 216 passed | 23 failed
```

## The suite

```
100% tests passed, 0 tests failed out of 712
Total Test time (real) = 107.20 sec
```
