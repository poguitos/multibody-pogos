# Data: Phase 8, vehicle files (task 8.2)

The author's laptop (Windows 11, MSVC, RelWithDebInfo through
`scripts\build.ps1`, one compiler), on battery (Win32_Battery.BatteryStatus 1
before and after the suite).

## The tests

`build\tests\test_vehicle.exe "[files],[parameters]" -d yes`:

```
0.542 s: Parameters: each path reads what it writes, and holds a value of its own
0.253 s: Vehicle files: a car read back is the same car, and writes the same text
6.344 s: Vehicle files: every parameter reaches the file and comes back
0.220 s: Vehicle files: a car from its file drives exactly as the original
6.224 s: Vehicle files: every key misspelt is refused, naming its place and the nearest key
12.854 s: Vehicle files: every value of another kind, or outside its range, is refused by name
4.413 s: Vehicle files: what a car needs and its file does not give is refused, not taken from another car
All tests passed (101207 assertions in 21 test cases)
```

`[files] -s`, the counts printed beside the checks:

```
635 keys, the one meant named for 615
127 keys needed, 254 that may be left out
358 parameters, 196 values outside a range
travelled 3.9452 m
0.39285770937853437 and 0.39285770937853437 are within 1e-11% of each other
3250.01982824870356126 and 3250.01982824870310651 are within 1e-10% of each other
```

The schema: `python -m pytest python/tests/test_vehicle_schema.py`, 12 passed
(92.6 s before the changed object alone was validated, 23.1 s after).

## Five faults on purpose, in one build

```
test cases:     21 |     13 passed |  8 failed
assertions: 101207 | 101151 passed | 56 failed
```

## The suite

```
100% tests passed, 0 tests failed out of 687
Total Test time (real) = 186.52 sec
```

The first full run, before the drive's distance was asserted: 687 passed,
192.76 s. No compiler warning. `test_regression.exe`: 13 cases passed, no
reference written.
