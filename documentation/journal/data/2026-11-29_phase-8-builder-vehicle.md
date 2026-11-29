# Data: Phase 8, the builder, part 2 (task 8.3)

The author's laptop (Windows 11, MSVC, RelWithDebInfo through
`scripts\build.ps1`, one compiler), on battery.

## The regression scenarios after the restructuring (channel, ratio, difference, tolerance)

```
four-bar,crank [rad],0,0,3.65075e-08
heavy-top,x [m],0,0,9.58559e-10
bushed-pendulum,tip x [m],0,0,1.99986e-08
hmmwv-joints,chassis x [m],0,0,5.2884e-08
hmmwv-bushings,chassis x [m],0,0,5.28845e-08
sedan-drive,chassis x [m],0,0,3.60193e-08
sedan-modes,natural frequency [rad/s],0,0,1.66605e-06
sports-car-turn,chassis x [m],0,0,3.88265e-08
hatchback-brake,chassis x [m],0,0,4.16811e-09
sedan-rough-road,chassis x [m],0,0,3.1243e-07
wishbone-sweep,camber [rad],0,0,1.3503e-10
lap-oval,speed [m/s],0,0,3.72083e-07
```

## The new tests' numbers

```
pitch 0.00359446 rad
shaft torque 368 N m
speed 0.257896
travelled 0.0772426 m
travelled 0.407086 m
All tests passed (268 assertions in 8 test cases)
```

## Three faults on purpose, in one build

```
placed again:    CHECK( start[0] == start[1] ) failed; (end[0].q - end[1].q) 0.00675232113068908
simple brakes:   shaft torque 367.0914 against 368 (1e-3); speed 0.01420135327133479 against 1e-3
keeps alive:     CHECK_FALSE( powertrain.expired() ) failed, then a fatal error
```

## The suite

```
100% tests passed, 0 tests failed out of 696
Total Test time (real) = 170.46 sec
```

`mbd_bench` and `mbd_verify` (not in the suite) build; they were not run.
