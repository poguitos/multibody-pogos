# Phase 8 retrospective

- **Dates:** 28 and 29 November 2026 (the phase and this entry)
- **Plan:** Phase 8, tasks 8.1 to 8.7; documentation track H, task H.6 for
  this phase; decisions D74 to D83
- **Commits:** `26b8f51` (the nightly's mutation list mended) to the commit
  that adds this entry, on branch `phase-8`, which starts from `v0.8.0`
- **Written:** at the time

## What the phase achieved, against its goal

Goal: "a car defined in files and built in one call."

- **Data** (8.1, D74, D75): one vehicle frame, left hardpoint tables mirrored
  unless a right one is given, every parameter by a path.
- **Files** (8.2, D76): JSON keyed by the same paths, tables with units, a
  schema; what a car uses must be in its file, and what is wrong with it is
  named by its field. Every key misspelt, removed and spoilt in turn.
- **Builder** (8.3, D77 to D79, finding F16): `build_vehicle` makes all of a
  car and gives one `Vehicle`; fidelity is an option beside the
  specification, simpler cars derived from full ones.
- **Setup** (8.4, D80): targets in the car, met by its own adjustments as
  lengths in the constraints, within 0.1 mm, 1 N and 1e-5 rad.
- **Diagnostics** (8.5, D81): what a specification makes, with warnings, before
  it is run.
- **Reference cars** (8.6, D82): four as files, and a test that moves every
  parameter of theirs.
- **Python** (8.7, D83): the same cars by the same paths, with a vector for
  optimisers.
- **Help** (H.6 for this phase): [the cars how-to
  guide](../../docs/help/howto/cars.md), five C++ examples and two Python ones,
  each checked against a hand calculation.

Finding F16 is closed. 737 tests at this gate, against 665 at the end of
Phase 7. Of the regression scenarios only those that a change meant to move
were written again (8.1's frame, 8.3's placement of the sedan); all 15 differ by
0 since.

## What the phase found in older work

More than any phase before it, because it built whole cars and asked
everything of them. By age:

| What | Since | Found by |
|---|---|---|
| A car with its tie rods behind the axle and a driven rack steered the wrong way | Phase 2 | a yaw rate by hand (8.6) |
| The example pushrod corner had a negative wheel rate: the car stood on its tyres' sideways hold | 7.6 | the derived simple car (8.3) |
| A tyre's force and its rolling act at two radii, and a driven tyre makes power (open) | 7.3 | an acceleration by hand (8.7) |
| A bar with damping only and no drop links was left out | before Phase 1 | the parameter test (8.6) |
| A right corner of its own had the left one's spring | 8.1 | reading, for the diagnostics (8.5) |
| A solid axle's right wheel centre was half read; a pushrod on a simple corner ignored | 8.1 | the parameter test (8.6) |
| Two values required in a file that nothing read | 8.2 | the parameter test (8.6) |
| A car settled with its drive pushing it, and with a torque-steered rack let go | 8.4 | a car driven whole from Python (8.7), the how-to guide (this gate) |
| The reference sports and formula cars could not be run whole at 0.5 ms | 8.6 | a car driven whole from Python (8.7) |

## What went well

- **The author's answers before the work.** 8.1, 8.3 and 8.4 each began with three
  questions on what is hard to change later (the frame, the
  files' rules, who owns a part, where targets live); none was reopened.
- **One list of fields** for paths, files, schema and checks: 8.4, 8.6 and 8.7
  added to it in one place, and a new parameter that nothing reads fails.
- **Old results reproduced by the new code before they were retired** (8.1, 8.3):
  bit for bit, so that "refactoring" had a meaning.
- **One formula by hand per car** (mass, loads, a yaw rate, an acceleration):
  four lines of mechanics found what hundreds of tests had not.

## What to do differently

- **Run a thing as it is used.** From 8.3 to 8.6 every test of a whole car was
  of a rolling chassis, for speed and for exactness, and three faults lived
  behind that one choice. A model has its full configuration in the suite at
  least once, driven.
- **An example is a test of the interface.** The how-to guide, the notebook
  and the first Python test each met something that the unit tests beside
  them had not. They are to be written with the task, not at the gate.
- **Invented numbers need the checks of real ones**: stiffness, steps, power.
- **Explanations are measured before they are written** (8.3's first
  explanation of the pushrod corner was wrong, and was about to be committed).
- **A negative check** (a list of exceptions, an allowance) **is exact where it
  can be**: "changes no bit" separated unread parameters from weak ones where
  a threshold had not (8.6).

## Open ends carried forward

- **For the author:** the tyre's power balance (D83, `docs/tyres.md`): 1.5 to
  3.4 % on the reference cars. Mending it moves every vehicle reference, and
  Phase 9 compares vehicles with other codes: it should be decided before.
- `linearize` holds the state elements' states fixed (the tyres' lag, the
  powertrain): Phase 9's modes and frequency responses need them in.
- A corner has one spring unit, the damper on the spring's line; a wheel is a
  disc. The HMMWV shows both.
- The reference cars are not regression scenarios yet, and the vehicle tests
  are compiled by CI on Windows only.
- Roads, tyre models and aerodynamic maps are not objects in Python.
- H.6 expects a command-line `--help` "with the model files of Phase 8": no
  task asked for a program, and there is none. For the author: wanted or not.
- Checked in direction only: the anti-lock controller.

## The gate

The phase's work, this entry, the cars how-to guide and version 0.9.0 are in the
commit that adds this entry, on `phase-8`. CI, the author's go-ahead, the merge
into `main` and the tag `v0.9.0` are recorded here when they happen. The tasks'
own commits were green: 8.1 (`da070b8`, run 46168556280), 8.2 (`8d55f7b`,
46270624226), 8.3 (`9247afb`, 46281209772; `1da2ec0`, 46285090193; `d355625`,
46288858132), 8.4 (`f631c80`, 46292616392), 8.5 (`54d2379`, 46294555699), 8.6
(`de9a2be`, 46299203109), 8.7 (`60a166e`, 46306515244).

Run by hand at the gate, on the laptop: the long kernel tests, the long
regression scenarios and the formula car's setup targets pass. The nightly's
nine mutations are all in the sources as it lists them (the list had gone
stale unseen in Phase 7).
