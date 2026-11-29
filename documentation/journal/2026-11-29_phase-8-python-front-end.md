# Phase 8: the Python front end

- **Dates:** 29 November 2026
- **Plan:** task 8.7; D83
- **Commits:** see git log
- **Written:** at the time

## Goal

Cars from Python: their parameters by path, for use by optimisers.

## Starting point

The bindings of Phase 6 had the kernel and nothing of the vehicle layer, left
out while Phases 7 and 8 rebuilt it. The paths (8.1), the files (8.2), the
builder (8.3), the setup (8.4), the diagnostics (8.5) and four cars (8.6) were
there in C++.

## What was done

1. `set_parameters`, and curves by path, in C++.
2. `python/src/bind_vehicle.cpp`: the specification, the files, the built car,
   its parts, its reports, a corner alone.
3. `python/multibody/_vehicle.py`: `ParameterVector` and `parameter_table`.
4. `python/tests/test_vehicle.py` (51 cases), one more parity case, the
   notebook `car.ipynb`; SciPy 1.18.1 in the suite's environment.
5. What these found in the cars and in the builder (below).

## Decisions

- D83. The author took the defaults of three questions asked beforehand.

## What went wrong, and how it was found

- **The reference cars could not be driven.** The first test that put the
  sports car under its brakes from Python ended in NaN at the twelfth step of
  0.5 ms. Measured: RK4 needed 0.25 ms for the sports car and 0.1 ms for the
  formula car, against 2 ms for all four as rolling chassis. The rates, by
  hand: a clutch of 650 N m smoothed over 2 rad/s is a damper of 325 N m s/rad
  on 0.16 kg m^2 of engine and, through the ratio, on the carriers: 8,500 1/s,
  and RK4's limit 2.8 / 8,500 = 0.33 ms. The formula car's, 37,500 1/s. Task
  8.6 had checked its cars without their drives, all of them, and called them
  finished; "run" was not among the things a reference car was tested for.
  The numbers are invented and were chosen again (the smoothing speeds and the
  side gears' inertias); all four run at 0.5 ms, within 2e-3 of a run at 0.1
  ms.
- **A missing test written late finds more than it was written for.** Each
  car's acceleration under its own power against (T / R - drag - rolling) / m
  came out 1.8 to 3.0 % too high, all four to the same side. The excess was
  half the tyre's depth over its radius on every car: the tyre's force acts at
  the loaded radius and the wheel rolls at the free radius less half the
  depth. Written with both radii, the formula agrees within 0.13, 0.48, 0.17
  and 0.10 %. The two radii are a property of the tyre model as it stands, and
  they make power: F V exceeds T w by half the depth over the radius. Left as
  it is, recorded in D83 for the author: it moves every reference.
- **A car settled under its own thrust.** The parity case set the sports car up
  and placed it, whole: "does not settle", the chassis 53 mm up. The settling
  (8.4) had the drive's torque in it: the engine idles at 94 rad/s behind a
  closed clutch, and pushes with 7.6 kN m. The formula car, whose file has
  adjustments, had been placed so too and did converge, to somewhere. 8.4's
  tests were all of rolling chassis. Settling leaves the drive and the brakes
  out now; the formula car stands whole as it stands without them, to the
  last bit.
- **And with its wheels turning by themselves** (found at the gate, by the
  how-to guide's example): the sports car is steered by a torque, its driver
  sits on the left, and on the settling's slip plates its free rack moved by
  1.65 mm: camber 1.5 mrad from its targets. The settling holds such a rack,
  as the setup's solver does.
- **Reading past a list's end.** `Vehicle::start` looked for its powertrain
  among a simulator's elements without asking if it was there. A second
  simulator of the same system, the obvious thing to make in Python, would have
  read past the end; found while binding it, and tried by a test. An error now.
- **A duplicate in a list of paths** disappeared in a dict before it could be
  refused; caught by the case that expects the refusal.
- **A notebook's check was too tight**: 2.3e-2 N/m against 1e-2 allowed. The
  sprung mass is taken as the car stands, and the formula car stands on its
  setup, which its springs change by micrometres: 1e-6 of the mass. Allowed
  1 N/m, with the reason.

## Evidence

- Parity: 231 numbers identical in C++ and Python (set up, looked over, driven
  0.6 s with throttle, steering by a Python function of time, a torque, the
  brakes); 747 with the ten earlier cases.
- The optimisers' answers: springs for 1.45 and 1.65 Hz within 1e-8 of the
  closed form; the tie rod without bump steer within 1e-7 m of the line
  through the instant centre; in the notebook, a front bump steer of 2.02
  mrad over 30 mm taken to 0.0004 mrad by two coordinates.
- The power test: accelerations of 1.308, 2.213, 4.851 and 1.041 m/s^2.
- Five faults put in on purpose, all found: a tyre's slip angle bound to its
  slip, a flag taken for a number, a point's array left writable, toe bound to
  camber, a vector's bounds not scaled.
- 730 tests pass on mains; all 15 regression scenarios unchanged.

## Open ends

- The tyre's power balance (D83): for the author.
- Roads, tyre models and maps as objects are not bound; Phase 9's manoeuvres
  will want the roads.
- Cars built and placed with a closed clutch start by being pushed: the
  driver's clutch is `powertrain.clutch`.

## For the book

- The same test suite, twice blind in one place: every car of it was a rolling
  chassis, and the driveline's stiffness, the settling under thrust and the
  tyre's power were all behind that one choice.
- An excess of 2 % on four cars, and how the same fraction on each gave it
  away.
- Why an array that cannot be written is kinder than one that can.
