# Data: Phase 8, the vehicle data model, part 2 (task 8.1)

The author's laptop (Windows 11, MSVC, RelWithDebInfo through
`scripts\build.ps1`, one compiler), on battery (Win32_Battery.BatteryStatus
1 before and after the suite): the suite, 670 tests, all passing, 127.3 s.

## The tests

`build\tests\test_vehicle.exe "[parameters]"`:

```
All tests passed (87945 assertions in 5 test cases)
real    0m0.384s
```

The number of paths, from `-s` on the first case: `296 paths`.

## The suite

```
100% tests passed, 0 tests failed out of 670
Total Test time (real) = 127.30 sec
```

CI on part 1 (`da070b8`), run 46168556280: every job passed (Windows,
Linux with sanitizers, no-malloc, docs, the comparison, both Python
packages).
