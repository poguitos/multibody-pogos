# Phase 8: the builder, part 3 (fidelity)

- **Dates:** 29 November 2026
- **Plan:** task 8.3 (part 3 of 3); D79
- **Commits:** see git log
- **Written:** at the time

## Goal

Fidelity chosen per subsystem, with the simpler models derived from the full
data (D77).

## Starting point

Parts 1 and 2: one kind of car, one builder, options for the drive and the
brakes. The spring units' forces come from virtual work at the design
position (D67), the unsprung masses too (D72).

## What was done

1. `simplified(spec, options)` (`src/vehicle/simplified.cpp`): simple corners
   from a linkage, a linear tyre from any tyre; `ModelOptions::suspension` and
   `tyres`, per axle. `build_vehicle` builds what it gives.
2. `corner_motion` at a wheel travel; `AxleConfig::carrier_mass`, in the list
   of fields, the schema and the stored files.
3. The example pushrod's rocker changed (below).
4. `tests/vehicle/test_simplified.cpp` (8 cases); `docs/vehicle-data.md`.

## Decisions

- D79.

## What went wrong, and how it was found

- **The example pushrod corner had a negative wheel rate, and had had it
  since task 7.6.** Its derived wheel rate came out at -1561 N/m. Energy from positions alone
  gave the same (-1620.79 by both, on linear tyres): the derivation was
  right. The rocker's spring point lay inside its pivot, so that its lever
  on the spring shortened as the wheel rose, by 4.1 per metre under 4.6 kN:
  18.9 kN/m less than the spring's 17.3 kN/m at the wheel. The spring point
  is 0.06 m further out now, and the old one is a test's example of what is
  refused.
- **The first explanation of why no test had seen it was wrong.** It was
  written down as an instability (growing at about 2 per second) too slow for
  7.6's test of a second at rest, and that was an estimate. Measured before
  the commit, on the old car: at rest, pushed down by 1 mm, it comes back (the
  tyres' carcasses hold the contacts sideways); rolling at 20 m/s it comes
  back too (its bump steer turns the tyres against the motion); only with
  tyres that do not hold the contacts (`lag` off, at rest) does it drift away,
  at 0.46 per second, 0.18 mm in 3 s. So the whole car was stable, on its
  tyres and not on its springs, and no test of the car at rest could have
  seen it at any length. `linearize`, which holds the tyres' deflections
  fixed, shows an eigenvalue of +0.93 per second at rest on lagged tyres,
  where the motion is stable: it does not linearise the elements' states.
- **The full car settled by 0.5 % less than the simple one**, where 1e-4 had
  been expected. The corner's rates were checked first (equal to nine
  digits), then the loads of the settled cars: the full car's load had moved
  rearward by 0.06 N of 20, a moment of 0.16 N m. Its front wheel centres
  move 1.9e-5 m fore and aft as it settles, by bump steer (0.08 per metre of
  travel), with 7.5 kN on them: 0.14 N m, and the rear's 0.03. A linkage can
  do this and a simple corner cannot. The test now has a car whose tie rods
  move with its lower arms, which settles within 2.9e-5, and allows the
  others 2 %, with the reason.
- **The list of what a file may leave out** (task 8.2's test) failed on the
  new `carrier_mass`, as it is meant to: a new key that is not needed must
  be allowed by name.

## Verification

- The rolled-up mass, centre of mass, inertia tensor (differences up to
  2.0e-12 of 1543 kg m^2), unsprung and sprung masses and loads of four cars,
  of every linkage but the solid axle, against the full cars'.
- A trailing arm's wheel rate, damping and unsprung mass by hand from its
  geometry (1.8e-9 of the rate); every linkage's rate from its corner's
  energy at five positions (up to 3.7e-8).
- Cars settling under +-20 N on the chassis, full and simple.
- The linear tyre against the Magic Formula and the brush tyre it is derived
  from (forces at a slip of 1e-4 within 5.9e-4, which is their curvature).
- The simple car written to a file and read back, built, against the one
  from the options; the refusals; nothing changed when nothing is asked.

## Measurements

In `data/2026-11-29_phase-8-builder-fidelity.md`.

## Lessons

- That a car stays at rest does not say what holds it. A rate, by contrast,
  has a sign.
- An explanation of a defect is a claim like any other: the one written
  first here was an estimate, plausible, and wrong twice.
- A derivation checked against something independent of it finds defects in
  the thing it is derived from.
- When two models differ by more than expected, the first question is which
  of them is right at the level where both can be checked.

## Open ends

- A corner whose wheel rate falls, or is negative, should be reported when a
  car is built: task 8.5 (diagnostics).
- `linearize` takes the elements' states as fixed, so that a car's modes at
  rest on lagged tyres are not the motion's (task 9.1 and on will need them).
- A solid axle has no simple form; nor has a corner curves of its own over
  travel (camber, toe, force).
- The simple model's cost against the full one's was not measured.

## For the book

The wheel rate as the slope of a load, not k times a ratio squared; a
corner that its spring did not hold, in a car that stood on its tyres; a difference of half a
per cent followed to the fore and aft motion of a contact patch.
