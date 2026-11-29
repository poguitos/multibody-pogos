# Data: Phase 8, the builder, part 1 (task 8.3)

The author's laptop (Windows 11, MSVC, RelWithDebInfo through
`scripts\build.ps1`, one compiler), on battery.

## The suite before the references were written

```
99% tests passed, 4 tests failed out of 687
    418 - Vehicle files: the stored files are what the program writes, and read as they were (Failed)
    668 - Regression: the sedan driving (Failed)
    669 - Regression: the sedan's modes at rest (Failed)
    672 - Regression: the sedan on a rough road (Failed)
```

## The old sedan from the new builder (MBD_REGRESSION_REPORT: channel, ratio, difference, tolerance)

The old car, the new placement:

```
sedan-drive,chassis vz [m/s],1.00043e+08,0.0887255,8.86876e-10
sedan-modes,damping ratio,0.0176282,1.76282e-10,1e-08
sedan-rough-road,chassis vz [m/s],7.88435e+07,0.113728,1.44245e-09
```

The old car, the old placement:

```
sedan-drive,chassis x [m],0,0,3.59315e-08
sedan-modes,natural frequency [rad/s],0,0,1.66629e-06
sedan-rough-road,chassis x [m],0,0,3.12422e-07
```

## The references, the new preset against the old ones

```
sedan-drive: chassis x 0.00878, y 0.000217, z 0.0135 m; vx 0.00637, vy 0.000443, vz 0.0887 m/s; wx 0.00031, wy 0.0535 rad/s
sedan-modes: natural frequency 0.0396 rad/s, damping ratio 0.00132
sedan-rough-road: chassis x 0.000815, y 0.000256, z 0.0126 m; vx 0.005, vy 0.00122, vz 0.0889 m/s; wx 0.00179, wy 0.0535 rad/s
```

`sedan-slalom` (the long suite's; compared afterwards, the old file from git):

```
sedan-slalom: chassis x 0.0125, y 0.00144, z 0.00974 m; vx 0.00182, vy 0.00235, vz 0.089 m/s; wx 0.00189, wy 0.0532, wz 0.000779 rad/s
```

## Sensitivity (1e-12 and 1e-6 change, over the tolerance)

```
sedan-drive          gravity                                    0.0261     2.61e+04  chassis vz [m/s]
sedan-modes          gravity                                  0.000526         66.5  damping ratio
sedan-rough-road     gravity                                  0.000802          802  chassis vz [m/s]
sedan-slalom         gravity                                   0.00278     2.78e+03  chassis vz [m/s]
```

## The suite

```
100% tests passed, 0 tests failed out of 688
Total Test time (real) = 174.18 sec
```

The new placement test's largest acceleration: 3.58e-13 (allowed 1e-10).
