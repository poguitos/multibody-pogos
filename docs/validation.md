# Validation report

Version 1, 9 November 2026: the end of Phase 5, milestone M1 ("a trustworthy
core"). The evidence that the solver computes what it should, gathered from
the tests, the benchmarks and the comparisons with other codes, each with
how independent its reference is, the agreement measured, and where to find
and repeat it. What is not validated yet is listed at the end.

The kernel's design is in [the kernel](kernel.md), its integrators' own
verification in [the integrators, verified](integrators.md), the HMMWV's
costs in [the HMMWV benchmark](hmmwv.md). Every number below comes from a
test or a program in the repository; the decisions (D-numbers) and the
journal entries (`documentation/`) say how each was obtained.

## Summary

| Area | Reference | How independent | Agreement | Where |
|---|---|---|---|---|
| Tree dynamics | Pinocchio 4.1.0, 40 random trees, 563 bodies, all eight joint types | Another code, other authors | ABA 2.1e-13, RNEA 1.4e-15, mass matrix 1.1e-15, placements 6.2e-16 (relative) | `crosscheck/`, CI |
| Closed mechanisms | Project Chrono 10.0, 12 random closed mechanisms | Another code, other formulation (absolute coordinates) | At rest 1.4e-12; in motion Chrono converges to ours at its order, within 6.2e-9 m | `crosscheck/`, CI |
| Closed-form motions | Jacobi's elliptic functions, a heavy top's precession and nod, pendulum periods, a bead on a spinning rod, a spring-mass | Mathematics | 1e-8 to 1e-14 | `test_kernel_analytic.cpp`, `test_kernel_joints_physics.cpp` |
| Manufactured motions | Smooth motions prescribed for trees of every joint type and for loops | Inverse dynamics against forward dynamics | Accelerations 2e-13, constraint forces 1e-15; every integrator at its order | `test_kernel_manufactured.cpp` |
| Benchmark mechanisms | IFToMM A01 to A05: closed forms, the Test Set for IVP Solvers, the library's published results | Published references | 1e-8 to 1e-15 against closed forms; 1.4e-9 rad against the test set; 2e-6 to 3e-5 m against library results | `test_kernel_iftomm.cpp` |
| Invariants | Finite differences, energy, momentum, d'Alembert, gravity as a potential's gradient | Mathematics | 1e-10 to rounding | `test_kernel_invariants.cpp`, `test_kernel_constraints.cpp` |
| Integrators | Exact solutions of each method's recurrence; measured orders | Mathematics | Every method at its order; energies equal to their recurrences' to 3e-11 | [integrators.md](integrators.md) |
| Statics, assembly, linearisation, kinematics | Closed forms; eig(K, M) in closed form | Mathematics | 1e-11 to 1e-16 | `test_kernel_statics.cpp`, `test_kernel_assembly.cpp`, `test_kernel_linearization.cpp` |
| Force elements, contact, events | Finite differences of each law; closed-form motions | Mathematics | Derivatives 1e-6; motions 1e-5 to 1e-15 | `tests/forces/`, `test_kernel_events.cpp` |
| The Magic Formula tyre | MFeval 4.3.1: three tyres (MF 6.1, with and without scaling factors; MF 5.2), 1812 points, 13 channels | Another code, another author, compared by him with TNO's solver | 3.5e-12 of each channel's largest magnitude; the trail and Mz 2.1e-7 and 1.1e-7 (a form of cos alpha) | `test_magic_formula_mfeval.cpp`, [tyres.md](tyres.md) |
| A vehicle-sized stiff model | The HMMWV of Haug et al. (1999): explicit against implicit methods | Two families of method, one model | With joints 2.2e-7 m; with bushings 2e-6 to 4e-6 m (explicit) and 2.4e-7 m (implicit) | `test_kernel_hmmwv.cpp`, [hmmwv.md](hmmwv.md) |
| Change detection | Stored references; deliberate mutations of the physics | The code's own past | A change of 1e-6 fails by 30 to 996 times the tolerance; 9 of 9 mutations caught | `tests/regression/`, nightly |

## 1. Tree dynamics against Pinocchio

Plan task 5.3, D46. `crosscheck/compare_pinocchio.py` rebuilds 40 random trees
of 2 to 24 bodies, every new body hung from a random earlier one on a random
joint of each of the eight kinds, gravity in a random direction, and
compares three random states each with Pinocchio 4.1.0 (conda-forge):

| Quantity | Largest relative difference |
|---|---|
| Accelerations, articulated-body algorithm | 2.1e-13 |
| Generalized forces, recursive Newton-Euler | 1.4e-15 |
| Mass matrix, composite-rigid-body algorithm | 1.1e-15 |
| Every body's placement | 6.2e-16 |

The plan asked for 1e-8. The comparison runs in CI (job `crosscheck`). It
needed Pinocchio's joints added depth first: its mass matrix assumes that
numbering, ours any parents-first one
([the note for its developers](../documentation/upstream/pinocchio_depth_first.md)).

## 2. Closed mechanisms against Project Chrono

Plan task 5.3, D46. `crosscheck/compare_chrono.py` rebuilds 12 random trees
of 3 to 8 bodies closed by one to three constraints of six kinds (spherical,
revolute, universal, cylindrical, prismatic, distance) in PyChrono 10.0.0,
every body on its own and every joint a link:

- **At rest**: accelerations, the closures' loads on each body and each
  joint's reaction within 1.4e-12 of Chrono's own equations (solved from the
  matrices its assembly sets up; its assembled accelerations carry the
  constraints' residual over its 1e-6 s step squared, about 1e-4).
- **In motion**, from rest for 0.5 s: Chrono's HHT at two steps converges to
  our motion at its second order (ratios 3.98 to 4.02), its Richardson
  extrapolation within 1.4e-12 to 6.2e-9 m of ours.

A change of one part in a million in one inertia fails both parts.

## 3. Closed-form motions

Tasks 2.7b and 5.1 (D43), and the analytic cases of Phase 1:

| Motion | Agreement |
|---|---|
| A torque-free body with three unequal moments (Jacobi's elliptic functions) | 1.7e-12 rad/s over 5 s; repeats with their period |
| A heavy top's steady precession (the smaller root of m g l = Omega (C w3 - A Omega cos theta)) | 2e-12 rad after 1.5 s |
| A heavy top's nod, released with spin only (the root of its energy cubic) | 2.6e-14 in cos theta |
| Pendulums on revolute, spherical and universal joints; the slow mode of a double pendulum | Periods to their closed forms |
| A pendulum's hinge reaction, m a - m g | 3e-14 N |
| A bead on a spinning rod; a slider on a spring; sliders on inclines | Closed forms |

## 4. Manufactured motions

Task 5.1 (D42, D43). A smooth motion prescribed in closed form for two
random trees using every joint type, two twin chains tied by a distance
constraint and a parallelogram four-bar, its driving forces from inverse
dynamics (with the constraint multipliers for the loops): the forward
dynamics returns the accelerations to 2e-13 and the constraint forces to
1e-15 relative; one step from the exact state is accurate to order p + 1 for
every one-step method, and every method returns the motion after 0.5 s at its
order.

## 5. The IFToMM benchmarks

Task 5.2 (D44), group A of the IFToMM library of computational benchmark
problems:

| Problem | Reference | Agreement |
|---|---|---|
| A01 simple pendulum | Closed form (Jacobi) | 1.1e-9 m over 10 s on a joint, 1.4e-8 m on a constraint |
| A02 N-four-bar | Closed form, one parallelogram | 2e-8 rad over 10 s and 19 singular positions; 40 loops 1.7e-7 to 1.6e-6 rad, the constraints' rounding amplified near the separatrix |
| A03 Andrews' mechanism | The Test Set for IVP Solvers at 0.03 s | 1.4e-9 rad, a time shift of 1e-12 s |
| A04 Bricard's mechanism (a redundant equation) | Its path in closed form (derived here); its dynamics reduced to one coordinate; three results from the library | 9e-15 rad; 2e-9 rad; 2.5e-5 m from the one that does not drift |
| A05 flyball governor (stiff) | Angular momentum and energy balance; three integrators; two results from the library | 1e-10; 1.4e-9; 2.0e-6 and 6.8e-6 m |

## 6. Invariants

Tasks 1.1, 2.2, 2.5. Every joint, as root and as child of every other and in
branching trees, passes one shared suite: velocities and Jacobians against
finite differences of the placements, d'Alembert's principle, the agreement
of the recursive algorithms, gravity as the gradient of the potential,
energy and momentum conserved, a bead on a spinning rod. Every constraint
primitive and closure passes finite-difference checks of its Jacobian and
both right-hand sides on random trees, and each closure allows exactly its
joint's motions. Before the Phase 1 fixes these checks failed 315 of 845
assertions, all where the review's findings F1 to F4 predicted.

## 7. Integrators

Tasks 4.1 to 4.9 ([the integrators, verified](integrators.md), D40, D41):
on an oscillator whose numerical solution is known per step, every method's
step equals its stability function to 2e-16 and its energy after 1000 s its
recurrence's to 3e-11; on the spatial models every method converges at its
order (RK4 4, Dormand-Prince 5, generalised-alpha 2, SDIRK4 4 on smooth
models, Radau IIA 5, the Euler steps 1), through the projection onto the
constraints; the explicit methods' step limits match the eigenvalues of each
model's linearisation; over 1000 s the constraints' residuals stay within
1e-10 for a four-bar and a heavy top (task 4.7, D38).

## 8. Statics, assembly, linearisation and kinematics

Tasks 3.4 to 3.7 and 5.1:

- Assembly: a four-bar given a loop open by 3.6 cm comes to the closed-form
  configuration and loop velocities to 1e-16; the least correction meets
  its optimality condition to 8e-14. Constraints that contradict each other
  are named, and only they, from each of 48 starting positions (D50).
- Statics: a pendulum, a spring, a four-bar against its energy minimum, a
  driven slider and a block landing on a stop give their closed-form
  equilibria; the sedan settles in 4 iterations to 3e-12; two springs a
  millionfold apart in stiffness settle in one Newton step (D47).
- Linearisation: the quarter car's two frequencies to 1e-11 relative and its
  shapes to 5e-10; a 68.5 kg engine on three tilted bushings against eig(K,
  M) in closed form to 2e-11 in frequency, 3e-10 in shape and 2e-10 in each
  mode's kinetic energy shares; a line of four masses to 4e-12 to 4e-11.
- Kinematics: a double wishbone's bump motion and its velocities against
  finite differences of the configurations to 1.5e-8 relative.

## 9. Force elements, contact and events

Tasks 3.1, 3.8, 3.9: every element's force law and its derivatives match
central differences to 1e-6, and each reproduces a closed-form motion: a
preloaded spring's static deflection exactly, a torsion-spring pendulum's
period to 2.3e-6, friction's stopping distance to 8e-6 m, a bushing's two
periods to 3e-11 s; a block slides down an incline with a = g (sin theta -
mu cos theta) to 5e-15; a bouncing ball meets the ground at the closed-form
times to 1.8e-14 s.

The wheel (task 7.3, D62; `tests/vehicle/test_wheel.cpp`,
`tests/forces/test_full_tire.cpp`): a wheel spinning on a pivot with its
axle horizontal precesses at m g l / (I_s omega_s), exact for the heavy
symmetric top at that angle, to 9e-15 rad after 3 s; a wheel turned about
its axle keeps its contact point, depth, forces and slips to 1e-12; leaning
and on an inclined plane, its contact point is the closed form's to 1e-12.

The tyre (task 7.4, D63, D64; [tyres.md](tyres.md)): the Magic Formula
against MFeval 4.3.1, an independent implementation whose author compared
it with TNO's solver, on three tyres (the book's Appendix 3 tyre, the same
with every scaling factor other than 1, a synthetic MF 5.2 tyre): 1812
points over load, both slips, combined slip, inclination, speed and
pressure, thirteen channels, every one within 3.5e-12 of its largest
magnitude but the trail and Mz (2.1e-7 and 1.1e-7, MFeval's cos(alpha') =
Vcx / (Vc + 1e-6)); each of the book's printed forms put back fails it. On
a wheel: the lag's steady state is the steady-state tyre to 1e-13, a step's
deflection reaches 1 - 1/e in one relaxation length to 1e-9, and at rest the
tyre is the carcass's spring; a car held on its brakes on a 10 % slope
stays put (no drift over 5 s to 1e-5 m), rolled back by a hand calculation's
3.38 mm (3.50 measured), where without the lag it creeps at the hand
calculation's 4.64 mm/s (4.68). MF 5.2's rolling resistance and relaxation
lengths have MFeval as their only source; rolling backwards is not
compared. The simple tyres (task 7.5, D65): each against its closed forms to
rounding (the linear tyre's circle; the Fiala tyre's two branches and the
brush model's pure side slip it shares; the brush model's (3.11) to (3.14)
and (3.48) to (3.50), its torque's peak, isotropy, the locked wheel), and a
car on each held on the slope; not against another code (Chrono's Fiala
needs PyChrono's vehicle module).

Hysteresis (task 7.6, D66; `tests/forces/test_hysteresis.cpp`), on the
virtual damper dyno: a damper with a stiffness in series follows its
closed-form response from rest within 7.8e-8 N of 2666 N, and its loop is
the closed-form steady state within 4.6e-6 N (the transient's exp(-20)),
its in-phase and quadrature parts and its energy a cycle to 1e-8; Radau IIA
at steps of ten time constants is within 1.748e-7 N, the error its own
coefficients give; with a tabulated damper, the rig's work equals the
damper's loss and the mount's energy to 1.7e-4 J of 195 J. A Bouc-Wen
bushing's force follows the exact branches of its equation (n = 1 and 2)
within 2.4e-6 N of 250 N, the same at 0.1 and 10 Hz. A bushing's shaped
curve against its closed forms and its derivatives to rounding.

The suspensions (task 7.6, D67; [suspensions.md](suspensions.md),
`tests/vehicle/test_suspensions.cpp`): for the double wishbone (coil-over and
pushrod), McPherson, five-link, trailing arm and solid axle, the motion ratio
from the geometry equals the one from virtual work (constraint multipliers
against a known spring force) within 8.9e-16; a trailing arm's is its
levers' ratio, a pushrod's its rocker's, and a solid axle rolls about a
point on its Panhard rod's line, all to rounding; an anti-roll bar on drop
links gives 4 k_arb in roll at the wheels; every linkage car is placed
within 0.028 m/s^2 of rest by springs set from virtual work. Not compared
with another code yet (task 9.1 plans suspension-explorer-core).

The steering (task 7.7, D68; `tests/vehicle/test_steering_system.cpp`):
the linkage's toes are the planar closed form's within 9e-12 rad for three
steering-arm geometries, from which its Ackermann behaviour follows; the
rack moves as one piece, geared to its pinion to rounding, its rate its
travel's rate of change; the column's statics and its two modes against
their closed forms. The gear (`JointCoupler`) passes the constraints'
derivative checks and turns a rack and pinion through 15.6 turns as one
inertia, to rounding.

The powertrain (task 7.8, D69; [powertrain.md](powertrain.md)): anti-squat
from the constraint multipliers equals its geometric value to rounding,
the drive's reaction on the chassis or on the arm; a torque converter's
stall, the differentials' rigid limits and engine braking against closed
forms.

The brakes (task 7.9, D70; [brakes.md](brakes.md)): the stopping distance
from 20 m/s against the closed form with the pressure's lag and the
wheels' inertia, to 8.4e-4; locked wheels sliding at mu g, to 3.3e-4. The
anti-lock controller's effect (a shorter stop, no wheel locked) is checked
only in direction.

The aerodynamic element (task 7.10, D71; [aerodynamics.md](aerodynamics.md)):
a synthetic map over the ride heights, pitch, roll and yaw, with wind,
reproduced through the element to 4.6e-13 N on 946 N; the constant model
equal to its map to 1e-12.

Mass properties (task 7.11, D72; [mass-properties.md](mass-properties.md)):
the roll-up of a built car against the same numbers computed from its
inputs part by part: the total mass exactly, the centre of mass to 4.2e-17
m, the inertia to 4.5e-13 kg m^2 of 3044, the height of the centre of mass
and the unsprung masses exactly, the sprung masses to 5.7e-14 kg; a double
wishbone's unsprung mass by virtual work against central differences of
its positions, to 1.4e-9 kg. The split of the sprung mass side to side is a
convention, not a result.

Phase 7's subsystems, each with its analytic check (task 7.12, D73). The
numbers are in the paragraphs above and in each subsystem's page; the rows
marked "task 7.12" were added by that task, in
`tests/vehicle/test_subsystems.cpp`, to close the gaps the table showed.

| Subsystem (task) | Analytic check | Where |
|---|---|---|
| Axes (7.1) | None needed: a convention. Every vehicle scenario gives the same results in the legacy frame and in ISO 8855's (D60) | `tests/regression/` |
| Road (7.2) | Ramp, bump, kerb and sine against their formulas; ISO 8608's spectra, every class; a gridded road reproduces a plane | `tests/forces/test_road.cpp` |
| Wheel (7.3) | A thin disc's inertia; gyroscopic precession at m g l / (I_s omega_s); the contact point of a wheel turned, leaning, on an incline | `tests/vehicle/test_wheel.cpp`, `tests/forces/test_full_tire.cpp` |
| The template's drivetrain and brakes (7.3) | Braking deceleration by hand; a car held on its brakes on a slope stays put | `tests/test_drivetrain.cpp` |
| Magic Formula tyre (7.4) | Slip stiffnesses the curves' slopes, peaks mu Fz, a step's deflection 1 - 1/e after one relaxation length (and MFeval, another code) | `tests/forces/test_magic_formula.cpp`, `test_full_tire.cpp` |
| Simple tyres (7.5) | Fiala's and the brush model's forces against Pacejka's (3.11) to (3.14) and (3.48) to (3.50) | `tests/forces/test_simple_tyres.cpp` |
| Hysteresis (7.6) | The damper on a top mount against its closed-form response; Bouc-Wen against its exact branches | `tests/forces/test_hysteresis.cpp` |
| Suspension linkages (7.6) | The motion ratio from the geometry against virtual work; a trailing arm's lever arms; a solid axle's roll about its Panhard rod's line | `tests/vehicle/test_suspensions.cpp` |
| Suspension linkages (task 7.12) | The camber gain and the wheel centre's sideways path against the front-view instant centre (double wishbone, McPherson); a five-link laid out as a double wishbone moves as it | `tests/vehicle/test_subsystems.cpp` |
| Springs, dampers, stops, anti-roll bars (7.6) | Stops from the design length; 4 k_arb in roll at the wheels; the quarter car's frequencies and mode shapes | `test_suspensions.cpp`, `tests/test_quarter_car.cpp`, `tests/forces/test_anti_roll_bar.cpp` |
| Steering (7.7) | The rack as one piece; Ackermann against a planar linkage's closed form; the column's statics and two modes | `tests/vehicle/test_steering_system.cpp` |
| Powertrain (7.8) | Anti-squat against its geometric value; a converter at stall; the differentials' rigid limits; engine braking; the shift | `tests/vehicle/test_powertrain.cpp` |
| Brakes (7.9) | The stopping distance in closed form; locked wheels sliding at mu g | `tests/vehicle/test_brakes.cpp` |
| Brakes with the powertrain (task 7.12) | The brakes hold the car while the drive torque at each wheel is below theirs, carrying the half-shafts' closed-form torque, and give their whole torque once it is above | `tests/vehicle/test_subsystems.cpp` |
| Aerodynamics (7.10) | A multilinear map reproduced exactly; the constant model; a terminal velocity | `tests/forces/test_aerodynamics.cpp` |
| Mass properties (7.11) | The roll-up against the inputs, part by part; the unsprung mass from velocities against positions | `tests/vehicle/test_mass_properties.cpp` |

Checked only in direction: the anti-lock controller (a shorter stop, no
wheel locked), and a car driving off once its brakes let go.

The suspensions' instant centre (task 7.12): with the arms' axes along X
and the joints in the wheel centre's front-view plane, the double wishbone's
camber gain (0.1294 rad/m, its centre 7.7 m inboard) and the McPherson's
(1.239 rad/m, 0.81 m) equal the inverse of the front-view swing arm within
9e-16, the wheel centre's sideways path likewise; a five-link laid out as
the double wishbone moves as it within 5.1e-15. The brakes against the
powertrain: a motor's 100 N m through a ratio of 8 at 0.92 gives each rear
half-shaft 368 N m. Brakes of 1.2 times that hold the car (it moves 0.16 mm
over the throttle's ramp and 4 s), the shafts within 6.6e-10 of 368 N m and
each brake carrying their torque within 3.2e-7 (it also carries the tyre's
moment); at 0.8 times the wheels turn, and each brake gives its 294.4 N m
within 1e-9.

## 10. A vehicle-sized stiff model: the HMMWV

Task 5.4 (D47, D48; [the HMMWV benchmark](hmmwv.md)). The fourteen-body HMMWV
of Haug, Negrut, Serban and Solis (1999), its data from Project Chrono's
HMMWV with two corrections, run for 5 s over a half-cylinder bump by every
integrator against Radau IIA at 1e-10:

- With joints, Dormand-Prince at 1e-8 within 2.2e-7 m, Radau IIA at 1e-8
  within 6.4e-10 m; run again with events, and so with other steps, the
  reference moves by 1.6e-11 m.
- With the paper's bushings (fastest mode -2.06e6 s^-1), RK4 at 1.25e-6 s and
  Dormand-Prince within 3.6e-6 and 2.0e-6 m, taking 1,060 and 1,520 s, Radau
  IIA within 2.4e-7 m in 0.78 s.
- At rest the tyres carry the weight within 1e-3 N (the test's bound); the
  chassis rests at 0.6875 m (the paper: about 0.71 m) and settles after the
  bumps within about 3.5 s (the paper: about 4 s).

This is agreement between methods on one model, not a comparison with the
paper's numbers, which it does not give.

The same vehicle through the vehicle layer, from its file (`cars/hmmwv`, task
8.6, D82; `tests/vehicle/test_reference_cars.cpp`): each axle's upright keeps
the benchmark's five distances to 2e-15 m over 160 mm of travel, the masses
are equal, the tyres' loads at rest agree within 0.0073 %, and the springs'
free lengths, by virtual work here and by statics there, within 0.03 mm.

## 11. Change detection

Task 5.5 (D49; `tests/regression/README.md`). Nine deterministic scenarios
(the kernel, the force elements, the vehicle template with its tyres and
drivetrain, statics and linearisation, kinematics, the lap model) against
stored references, each channel within 1e-8 of its largest magnitude, on
every commit; a relative change of 1e-6 in one physical parameter fails each
by 26 to 997 times that tolerance, one of 1e-12 moves none by more than 5e-3
of it. (Since Phase 7 there are twelve fast scenarios and three long ones;
after task 7.3, 30 to 996 times, and at most 1.4e-2; after task 7.4, 41
to 992 times, and at most 1.0e-2; after task 7.6, 41 to 10800 times, and
at most 1.1e-2: the table in `tests/regression/README.md`.) Nightly, nine one-line mutations of the physics must each make a test
fail; all nine do.

## 12. Platforms and memory safety

Every push is built and tested on Windows (MSVC, the developer's build) and
on Linux (GCC, without the precompiled header) with the address and
undefined-behaviour sanitizers, any report failing its test (D45); a Debug
build checks that a step allocates nothing (Eigen's run-time check and an
allocation counter); the API reference is built with every Doxygen warning
an error. The regression scenarios' differences between the two platforms
are reported on every run. Nightly, the tests also run in GCC's Release
build (-O3), which found D50.

## What is not validated yet

- **Tyres beyond MFeval.** Against measured tyres, TNO's own solver, or
  Pacejka's chapter 4 figures (fits of tyres whose parameters the book does
  not give); the transient model against measured relaxation; rolling
  backwards.
- **The vehicle against measurements or another vehicle code.** Task 9.6
  (the bicycle model, the quarter car, Chrono's HMMWV in step steer and lane
  change). The HMMWV benchmark here compares methods, not vehicles.
- **The comparisons' coverage.** Pinocchio covers trees; Chrono covers
  gravity and constraints, not force elements, drivers or contact.
- **Aerodynamics against a wind tunnel or CFD.** Task 7.10's map is checked
  for its arithmetic (a synthetic map reproduced to rounding), not against
  any measured map.
- **Real time, flexible bodies**: later phases.
- **Known limits, documented where they apply:**
  - SDIRK4 loses its order beside stiff bushings and does not converge
    across force jumps without events.
  - The linearly implicit step gains energy on stiff springs between
    turning bodies when k h^2 / m exceeds about 25.
  - Generalised-alpha fails with events on the HMMWV.
  - Dormand-Prince locates events on its continuous extension, which
    assumes smooth dynamics across the crossing.
  - Statics counts a direction as stiff only above 1e-7 of the stiffest.
  - Events that go out and back within one step are not seen.
  - Long runs of chaotic models depend on rounding.

## Repeating it

```powershell
scripts\build.ps1 -Test                                  # every test (530), about a minute
build\tests\test_kernel.exe "[long]"                     # the long kernel tests (the drift over 1000 s), minutes
build\tests\test_regression.exe "[long]"                 # the long regression scenarios
build\tests\test_regression.exe "[sensitivity]" -s       # the regression tolerance's evidence
scripts\build.ps1 -Target mbd_crosscheck                 # then crosscheck\README.md: Pinocchio and Chrono
scripts\build.ps1 -Target mbd_verify                     # then build\bench\mbd_verify.exe docs\integrators
scripts\build.ps1 -Target mbd_hmmwv                      # then build\bench\mbd_hmmwv.exe (about 45 minutes)
python scripts\mutation_test.py --build "..." --test ... # the mutations (see the script's header)
```

## Versions of this report

| Version | Date | What |
|---|---|---|
| 1 | 9 November 2026 | The end of Phase 5 (milestone M1): sections 1 to 12 |
| 1.1 | 9 November 2026 | The nightly's first runs: A02's 40 loops measured on both platforms; contradicting constraints named from 48 starts (D50) |
| 1.2 | 27 November 2026 | Phase 7's subsystems (tasks 7.1 to 7.12) in section 9, with the table of their analytic checks |
| 1.3 | 29 November 2026 | Task 8.6: the HMMWV from its vehicle file against the benchmark (section 10) |
| 1.2 | 25 November 2026 | Task 7.3: the wheel's precession and contact (section 9); change detection's figures after the wheels became bodies (section 11) |
