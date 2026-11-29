# Data: Phase 8, the builder, part 3 (task 8.3)

The author's laptop (Windows 11, MSVC, RelWithDebInfo through
`scripts\build.ps1`, one compiler), on battery.

## The wheel rates (`test_vehicle.exe "[simplified]" -s`)

```
wheel rate 32420.5 N/m, from the energy 32420.5 (-1.25436e-09)     sports car, front
wheel rate 37561.2 N/m, from the energy 37561.2 (-2.01804e-09)     sports car, rear
wheel rate 26267.9 N/m, from the energy 26267.9 (3.64815e-08)      pushrod, front
wheel rate 40038.4 N/m, from the energy 40038.4 (3.29905e-09)      five-link, rear
wheel rate 18419.4 N/m, from the energy 18419.4 (-5.89839e-10)     McPherson, front
wheel rate 18503.9 N/m, from the energy 18503.9 (-5.76005e-10)     McPherson, front, with a driver
wheel rate 24657.7 N/m, from the energy 24657.7 (1.8435e-09)       trailing arm, rear
```

The labels were added by hand from the order of the cars and their numbers.
The example pushrod before its rocker was changed, on linear tyres: energy
-1620.79 N/m, derived -1620.788514 N/m, design spring force 4602.87 N; its
motion ratio along the travel:

```
z -0.004 MR -0.719705
z -0.002 MR -0.711691
z  0     MR -0.703576
z  0.002 MR -0.695348
z  0.004 MR -0.686994
```

The sports car with the old example pushrod in front and with the new one,
settled by statics, linearised, then put 1 mm down and run for 3 s (RK4,
0.5 ms); the height's change [mm] from there at each half second (1.0 is back
where it stood). "Five-link": with a five-link rear. "No lag": the tyres'
`lag` off:

```
old                largest real part 0.929702    1.141795 1.150961 1.056936 1.014905 1.002109 0.999012
old, five-link     largest real part 0.935339    1.137575 1.151458 1.058002 1.015481 1.002289 0.999015
old, no lag        largest real part 0.455777    0.951679 0.927507 0.908743 0.884941 0.854786 0.816492
new                largest real part 4.9e-10     0.836505 1.181663 1.030714 0.975761 0.994400 1.003039
new, five-link     largest real part 6.0e-10     0.836281 1.177788 1.030597 0.976912 0.994524 1.002814
new, no lag        largest real part 2.1e-11     0.983995 1.016696 0.998863 0.999917 1.000018 0.999999
```

Rolling at 20 m/s, started 1 mm down against not, the difference of the heights
[mm] each half second:

```
old   0.541568 -0.146166 0.018987 0.007450 -0.007021 0.003349 -0.001121 0.000266
new  -0.368506 0.109912 0.108116 0.020803 -0.012273 -0.008583 -0.000981 0.001234
```

## Settling under +-20 N (the simple car against the full)

```
double wishbones without bump steer   sinks -2.93222e-05 more   pitches -3.3435e-05 more
double wishbones                      sinks 0.00535953 more     pitches 0.0104688 more
the other three cars: sinking 0.00533444, -0.00163419, -0.00148271; pitching 0.0127085, 0.00288282, 0.00275064
(the three pitching numbers are listed without their car: the filter that printed them kept no order)
```

The full sports car at F = 0 and -20 N, tyre loads: 3754.960362, 3313.144638
and 3762.708307, 3315.396693; the simple one's: 3754.959238, 3313.145762 and
3762.736725, 3315.368275. The full car's front wheel centre, chassis frame, at
-20 N: x 1.8857e-5 m, y 0.780032735, z 0.300231766.

## The masses and the tyres

```
inertia differs by 2.04636e-12 of 1542.87, 5.68434e-13 of 1232.75, 9.09495e-13 of 1142.37, 9.09495e-13 of 1580.23
longitudinal 0.000444755, lateral 0.000444762, aligning 0.000444762
longitudinal 9.52899e-06, lateral 0.000583705, aligning 0.000583705
```

## The suite

```
100% tests passed, 0 tests failed out of 704
Total Test time (real) = 249.20 sec
```

The laptop ran slower than in part 2's suite (170.5 s for 696 tests) on the
same day; the 8 new cases take a few seconds.
