# The book: outline

A working outline for the account of the project, a thesis or a book. It
changes as the project does: when a journal entry adds a topic worth a
section, the topic is added here with its sources. Each chapter lists where
its material is: journal entries (`J:`), decisions (`D`), project documents,
code and tests.

Working title: *Building a vehicle multibody solver: from a failing prototype
to a validated engine.*

## Part I. The problem

1. **Why build a multibody solver for vehicles.** Goals: an ADAMS-class
   solver, a vehicle builder, lap-time optimisation, aerodynamics from CFD,
   real time, a Python and AI layer. What exists, and why this project.
   *J: before the review. Master plan, section 2.*
2. **Background: rigid multibody dynamics.** Joint coordinates on a tree and
   constraints to close loops; spatial vector algebra; recursive algorithms;
   differential-algebraic equations and their stabilisation.
   *Featherstone 2008; Haug 1989; Shabana 2010; Baumgarte 1972; `docs/kernel.md`.*
3. **Background: vehicle dynamics.** Suspensions as mechanisms, tyres,
   aerodynamics, drivetrain, the standard manoeuvres and axis systems.
   *Blundell and Harty; Pacejka 2012; Popp and Schiehlen 2010; ISO 8855.*

## Part II. The first version and its review

4. **The first version, December 2025 to September 2026.** Its design, what it
   could do, and the solver error found in May. *J: before the review.*
5. **How to find out whether a solver is right.** Finite differences of
   position-level quantities, closed-form solutions, conservation laws; the
   bead on a spinning rod. *J: the review; Phase 1. D11.
   `documentation/review_2026-10-02/`.*
6. **The findings.** Four disagreeing copies of one formula (F1 to F4); the
   vehicle layer (F5 to F12); missing capabilities (F13 to F18); hygiene (F19
   to F21). *Master plan, section 3.*
7. **A plan to the end.** Findings, decisions, phases with "done when"
   conditions. *Master plan; D1 to D8.*

## Part III. Making the core trustworthy

8. **Builds that cannot hurt the machine.** One compiler, presets, pinned
   dependencies, the code-page failure, precompiled headers, CI with
   sanitizers. *J: Phase 0. D9, D10.*
9. **Invariant tests and the fixes.** Tests first; 315 of 845 assertions; the
   four fixes; brakes and the implicit wheel-spin step; derived tolerances.
   *J: Phase 1. D11.*

## Part IV. The kinematics kernel (Phase 2)

10. **Spatial algebra and joint models.** Motion and force vectors, frame
    changes, the joint interface (`X_J`, `S`, `c`, `G`), quaternions and why a
    Runge-Kutta step must not normalise its stages. *J: the kinematics kernel.
    D1, D2, D12. `docs/kernel.md`.*
11. **Recursive algorithms.** Forward kinematics, RNEA, CRBA, ABA; gravity as
    an accelerating ground; Model and Data. *J: the kinematics kernel.*
12. **Constraints.** Markers, five primitives, closures, Jacobian rows as
    wrenches. *J: constraints. D13.*
13. **The constrained solve.** Range-space method, redundancy, projection,
    Baumgarte. *J: constraints. D14.*
14. **The simulator and the vehicles on the kernel.** The force bridge,
    drivers, kinematic analysis with t as a parameter, the steering rack.
    *J: the simulator and the vehicles. D15, D16, D17.*
15. **One library, and checks that stay on.** Moving code by script, the
    anatomy of a C++ build, argument checks, `validate()`.
    *J: library and checks. D18, D19.*
16. **Performance.** The benchmark that misled, hybrid cores and pinning, one
    kinematics pass, `Z = L^-1 J^T`, proving "no allocation".
    *J: performance. D20, D21. `docs/performance.md`.*

## Part V. Solver completeness (Phase 3)

17. **Prescribed motion and kinematic analysis.** Drivers as constraints;
    velocities and accelerations of a motion (motion ratios). *J: prescribed
    motion and kinematic analysis. D15.*
18. **The force library.** Characteristics as monotone cubics; the
    spring-damper with stops; forces on joint coordinates and regularised
    friction; rotational springs and bushings; force laws with their
    derivatives. *J: the force library. D24.*
    *Outputs: J: output requests.* Joint reactions by recursive Newton-Euler
    with external forces; constraint forces per body from the rows that build
    the Jacobian; energies; the recorder.
19. **Assembling initial conditions.** The least correction subject to the
    constraints and the holds; its optimality conditions; why Gauss-Newton
    reaches the constraints but not the nearest point, and the iteration
    anchored at the given values that does; the choice of metric (a pendulum
    outside the loop under the full and the diagonal mass matrix); holds that
    over-determine a mechanism, found by comparing ranks. *J: initial-condition
    assembly. D25.*
20. **Static equilibrium.** Newton on the accelerations at rest; frozen
    drivers; a Jacobian by differences through projections; least-norm
    steps and the neutral directions of a vehicle on tyres; increment limits
    and relaxation on the static forces; what "not rank-revealing" means and
    how it showed; the folded suspension as a finding about the model.
    *J: static equilibrium. D26.*
21. **Linearisation.** Reduced coordinates on the constraints from the
    projector's pivoted columns; the state matrix; modes, damping ratios and
    shapes; the quarter car checked against its closed forms and its
    characteristic determinant; what the tyre's regularisation does to a
    vehicle's modes at rest. *J: linearisation. D27.*
22. **Contact.** Penalty contact with the IMPACT law; regularised friction
    with static and dynamic levels; the creep speed as a prediction; the
    friction angle as the test. *J: simple contact. D28.*
23. **Events.** Zero crossings located by root finding on the step length;
    just past the crossing; what endpoint detection cannot see (the bouncing
    ball near its end); the guard against endless chains. *J: events. D29.*

## Part VI. Time integration (Phase 4)

24. **States beyond the bodies.** First-order states owned by elements and
    integrated with the bodies in every stage; the order a lag shows when it
    is, and is not; the drivetrain's wheel spins as a hybrid system,
    continuous spins with discrete decisions (lock, gear) at the ends of
    steps; why a brake's hold is a lock and not a steep friction curve; the
    chatter of dry friction inside RK4's stages, and the lock on a wheel
    about to stop; the braking result that became independent of the step.
    *J: the integrator interface and state elements. D30.*
25. **Error control and dense output.** The Dormand-Prince pair; the
    stability polynomial as an exact test (an oscillator whose numerical
    solution is known to the last digit); tolerance proportionality and a
    global-error constant derived from the coefficients; output steps against
    integrator steps when inputs change between them; events on the
    continuous extension; a discontinuity that error control cannot cross,
    and the brake that keeps its direction through a step. *J: the
    Dormand-Prince pair. D31.*
26. **Stiffness and the implicit method.** Stability against accuracy;
    generalised-alpha and its one parameter; the recurrence as the test; the
    transient of a non-normal step matrix; Newton against rounding; a lock
    that must hold exactly whatever the tolerance; RK4 past its limit that
    does not blow up but chatters, bounded by a tyre's saturation, and the
    estimate on the wrong side of the limit that a test exposed. *J:
    generalised-alpha. D32 (and D30's correction).*
27. **Higher order for stiff mechanical models.** SDIRK4 and Radau IIA on the
    stacked state; stage order, and why a fourth-order method falls towards
    first order as bushings stiffen into joints (the stiffness sweep; the
    index-3 limit), while its error estimate does not notice; the bushed
    pendulum as a benchmark; a Jacobian that turns within a step, and the
    quaternion explanation an experiment refuted; Newton's error inside an
    integrator and RADAU5's tolerance-dependent stop; rounding amplified by
    stiff forces; a plan's "done when" overturned by measurement, and the
    author's decision. *J: SDIRK4 and Radau IIA. D33, D34.*
28. **A real-time step.** Why the same cost every step matters more than the
    average; linearly implicit Euler as a W-method; derivatives element by
    element, and what they leave out (the geometric stiffness of the tree);
    the stiff couplings a W-method must keep (the car that accelerated a
    fifth too slowly) and a hidden one it must not (the tyre's rolling
    radius); timing a step's spread, and telling the method's from the
    operating system's. *J: the fixed-cost step. D35.*
29. **Two rates in one step.** Fast and slow parts of a vehicle (spins and
    bodies); slowest first and fastest first, and what each needs from the
    slow integrator; three couplings measured on one car; extrapolate the
    smooth part, never the stiff one; a chatter that single rate averages
    and a sampled slow step turns into drift; each part inside its own
    stability. *J: multirate. D36.*
30. **Keeping a mechanism closed.** Drift from an index-1 formulation and
    its two cures: projection after the step, and solving the step on the
    constraints (the GGL stabilized index-2 form); why a one-step method does
    not mind the first and generalised-alpha, with its lagging acceleration,
    does; the price of holding that method on the constraints at all; a
    choice made on a small model and reversed by its cost on the car
    (measure on the model a choice is for);
    Newton's contraction as a diagnosis (two missing terms found by printing
    it); a drift channel as an output; and a long run that found an
    unrelated limit (gyroscopic terms taken explicitly blow up a spinning
    top). *J: constraints per integrator. D37.*
31. **Spinning bodies in a cheap step.** The inertia's velocity products in
    joint coordinates; their exact derivative by a linearized RNEA; three
    treatments and their energy (explicit, the exact derivative, a frozen
    Coriolis matrix) and what a closed loop adds (the constraints' own
    velocity terms, and velocities put on the constraints); the minor-axis
    rule as a numerical artefact; a green test suite near an instability.
    *J: the inertia's velocity products implicit. D38.*
32. **Sparsity from topology.** Why a tree's mass matrix has the tree's
    pattern and why numbering parents first leaves no fill-in; the
    factorization along the tree and its work count; one algorithm written
    three ways (the book's storage, vector operations, plain loops) and
    timed on a chain and on trees, with what a cache line and a vector
    operation's fixed cost do to an operation count; where the crossover
    with a dense, blocked factorization lies, and setting a threshold after
    the measurement. *J: the mass matrix along the tree. D39.*
33. **Choosing an integrator by measurement.** Work-precision diagrams; an
    oscillator on which every method's answer is known in closed form; step
    limits read from a model's eigenvalues; what the sedan's are (smooth
    bodies, stiff wheel spins: the implicit methods with error control win);
    a claim checked on the wrong kind of model (stable for linear springs,
    divergent on a bushing carrying a rotation) and a workaround that
    outlived its reason; a fix that left a second limit, found by a bound
    derived from the physics (a single linearization per step on stiff
    springs between turning bodies); chaos found by the smallest
    perturbation at hand. *J: the integrators verified. D40, D41.*

## Part VII. Validation (Phase 5)

- **What "validated" means here.** The evidence sorted by its reference's
  independence: another code by other authors, mathematics, published
  results, the code's own past; what each covers and what nothing covers
  yet. The validation report's summary table opens the part. *J: Phase 5,
  the validation report; `docs/validation.md`.*
- **Analytic cases.** Closed forms chosen to exercise one thing each: Jacobi's
  elliptic functions for a body with three unequal moments, the heavy top's
  precession and nod, the modes of a body on three mounts from eig(K, M)
  written out, a line of masses. *J: Phase 5, analytic cases. D43.*
- **Manufactured trajectories.** Any smooth motion is an exact solution of
  the dynamics with the forces inverse dynamics gives it; the motion in
  closed form (a product of exponentials for each rotation, with its rates),
  loops driven at some joints with the constraint forces solved alongside,
  and the two measures of order: one step (order p + 1, untouched by the
  motion's instability) and a span (order p, only where the forced motion's
  instability leaves the errors in range). The figure: the error tables, one
  model per panel. *J: Phase 5, analytic cases. D42, D43.*
- **Modal energy shares.** Each mode's kinetic energy by coordinate, with
  the whole mass matrix rather than its diagonal; the engine on its mounts.
  *D43.*
- **The IFToMM benchmarks.** References of our own while the published
  files were out of reach: closed forms (the N-four-bar as one
  parallelogram, a pendulum turning over), a reduced model from geometry
  (Bricard's path, derived by machine algebra, and its one-coordinate
  dynamics), conserved quantities and an energy balance (the governor).
  Then the library's own results, three for Bricard's mechanism and two for
  the governor: against a model checked independently, the differences
  measure those results' errors (an offset, a drift with the result's own
  energy, a phase error), and each test bound follows from how that error
  behaves. Two mistakes to show: a comparison that could not fail (a file
  in UTF-16 read as no rows), and a swing of 1 s printed every 2 s and read
  as one of 40 s (aliasing). Singular positions: the confirmed
  cause (a rank cut dropping equations) that was not the cause, and the
  imperfect parallelogram, its coupler turning at delta theta' / (L
  theta^2). Contradictory constraints named by a deletion filter at the
  least-squares point, and the search for that point which had reached it
  only by chance: Marquardt's scaling, each direction damped by its own
  diagonal entry, stalls where the columns across the contradiction
  vanish; Levenberg's damping, the same in every direction, does not. The
  figure: the distance from the point against the tries, for both. *J:
  Phase 5, the IFToMM benchmarks; the nightly's first runs. D44, D50.*
- **Comparison with independent codes.** Pinocchio for tree dynamics,
  Project Chrono for closed mechanisms: mapping conventions between codes
  (frames, joint coordinates, the order of velocities); a numbering
  assumption in the other code (Pinocchio's mass matrix, depth first),
  found by comparing that code with itself; measuring the other code on a
  closed form before trusting it (Chrono's assembly without velocity
  products, its residual over the step squared, its integrators started
  from zero accelerations); solving the other code's own equations from its
  matrices; Richardson's extrapolation as the test that a second code
  converges to the first, so that no tolerance is guessed. The figure:
  Chrono's difference from ours against its step, falling as h^2, and the
  extrapolated difference far below. *J: Phase 5, comparison with
  independent codes. D46.*
- **The HMMWV benchmark.** A benchmark rebuilt from a paper that gives no
  data, with a data set from a descendant code checked before use (inertias
  no body can have, springs that lifted the vehicle onto its stops). A
  stiffness ratio of a million: what it does to an explicit method (the
  step set by a bushing's damping on an arm of 1 kg) and to a static solver
  (the normal equations square the ratio and lose the soft directions; the
  singular values measured to set the new cut). A road whose bump makes the
  tyre forces jump: fixed steps that converge irregularly, an error
  estimate (SDIRK4's) that misses it, and what events can and cannot do.
  Figures: the chassis height through both bumps; cost against accuracy
  for every method, with joints and with bushings. *J: Phase 5, the HMMWV
  benchmark. D47, D48.*

## Part VIII onwards: one part per phase still to come

Python
(6), vehicle subsystems (7), the vehicle builder (8), vehicle analyses (9),
lap time (10), aerodynamics and CFD, including the in-house CFD solver (11),
real time on Windows and Linux (12), optimisation and AI (13), flexible bodies
and FMI (14), documentation and release (15). Each part follows its phase's
journal entries and retrospective.

Already marked for the Python interface (6): the copy trap at a language
boundary (every list or array that crosses is a copy unless made a view)
and how each case was designed out, with views, handles that close after
their call, and tuples that refuse a write; the stage against the step in a
callback; lifetimes decided at the binding. *J: Phase 6, the bindings. D52.*
Packaging a CMake project for pip: the same build serving the suite and the
package, a build folder kept between installs, and the editable install's
finder that comes before `PYTHONPATH`, so that a test suite can test the
wrong copy without a sign. *J: Phase 6, packaging. D53.* Tuning an
interface with its user where changes are cheapest: a survey as the
evidence for the proposal, the user's choices, and conveniences kept
general by tests that every class shows itself and every function says
what it does. *J: Phase 6, the interface tuned with the author. D54.*
Instructions tried by the one they are for: the author's first install
failed on a build folder two routes shared, and on steps written for the
assistant's shell rather than the author's. *J: Phase 6, the author's first
install. D53 (amended).* Parity as identity rather than agreement: why one
library, the same inputs and IEEE arithmetic without contraction make it
achievable, how an input one ulp apart breaks it, the C++ test writing its
numbers for its reproduction to read, and mutations as the evidence that a
comparison can fail. *J: Phase 6, parity tests. D55.* A file format that
is exact and strict: shortest round-trip numbers, every key checked and
every error placed, what cannot be written refused by name; the round trip
as its test, and a dropped setting or a one-ulp number as the evidence that
the test sees. *J: Phase 6, files. D56.* Showing a model that has no
shapes: a body as the box of its inertia, its joints as lines; a viewer
tested through what it is given to draw; a hidden library in an environment
found only when new code first used it. *J: Phase 6, viewing. D57.*
Notebooks that check themselves: worked examples run as tests; a symplectic
integrator's modified energy as a check, and an event that broke it; a
quarter car on a shaker, checked linearly by its transmissibility and
nonlinearly by the momentum of a car in the air. *J: Phase 6, examples.
D58.* A viewer that is a web program inside the notebook: a 70 MB
download, a network dependency, a wait for readiness. *J: Phase 6, the
viewer in notebooks. D59.* The phase in review, and its case study: the
author's first install, instructions that passed in one shell and failed in
another. *J: Phase 6 retrospective.*

Already marked for vehicle subsystems (7): a frame that was a mirror image of
the car its labels named, and why keeping the labels made the move to ISO
8855 exact; a regression harness used as a before-and-after instrument for a
change of coordinates, and the one data error it caught that no test could.
*J: Phase 7, axes. D60.* A road as an interface (height, normal, friction)
and a tyre that sees nothing else; random roads from a spectrum, and why
fixed amplitudes with random phases make each road's spectrum exact rather
than right on average; a regression channel that measured rounding. *J:
Phase 7, the road. D61.* The wheel as a body on its spin joint: the contact
point as geometry (a circle's lowest point against the road's normal) rather
than a point of a body; a gyroscope as a test with an exact answer at one
angle; a brake's stick as a state change, not a force; and how moving the
spins from first-order states into the bodies moved their stiffness into
every vehicle and took away an integrator's purpose. *J: Phase 7, the wheel.
D62.* The tyre:
which Magic Formula to implement when the textbook, the paper and the
industry's solver disagree, and how an independent implementation that was
compared with that solver settles it; a comparison that catches every one
of the book's forms put back (a table of what each changes); reference
curves that cannot be redrawn without their tyres' parameters, and what to
check instead; the tyre's lag as a state of the tread, a spring at rest and
a first-order lag in distance when rolling, and the car on a slope that
crept for a lack of it; why a fitted curve's shifts must fade at rest, and
why a car's right tyres are mirrored. *J: Phase 7, the tyre. D63, D64.*
Simple tyres beside it: the brush model of chapter 3 as running code, the
theoretical slip that makes combined slip one-dimensional, a central
difference that is not the slope; what "Fiala" means in the books and in
the codes; and what a simple tyre saves in a vehicle's step (a tenth). *J:
Phase 7, the simple tyres. D65.* Suspensions: the motion ratio two ways,
the mechanism's velocities and the constraint forces, one identity seen
from both sides of the constraint equations; springs set by virtual work to
hold the design the hardpoints describe; a mixed car whose geometry pitched
it by 4.5 degrees. Hysteresis: a damper on its top mount as a complex
stiffness, an integrator's error on it computed from its coefficients,
Bouc-Wen's loop as exact branches. *J: Phase 7, the suspensions. D66,
D67.* Steering: a gear as one equation between two joints, read on the
branch nearest the other side; why a steering input must carry its rate
into the equations (F10); Ackermann behaviour as a property of a planar
linkage, not a formula (the textbook's rule for a track rod behind the axle
gives half of it with a rack ahead); a column's compliance as a freedom of
its own. *J: Phase 7, the steering. D68.* The powertrain: a driveline as
states beside the bodies, and why inertias reflected through a gear ratio
decide which integrator can carry it; anti-squat as virtual work, where
the reaction of a torque goes deciding between the wheel centre's path and
the contact's. *J: Phase 7, the powertrain. D69.* The brakes: the
stopping distance as v^2 / (2 d) corrected in closed form by the pressure's
lag and the wheels' inertia; dry friction that locks a wheel; an anti-lock
controller's gain on a tyre whose friction falls past its peak. *J: Phase
7, the brakes. D70.* Aerodynamics: a map over ride heights and attitude
as CFD gives it, multilinear interpolation and why a multilinear test
function makes it exact; the constant model as a one-node map, and what
moving its forces into the body's axes changed. *J: Phase 7, the
aerodynamic element. D71.* Mass properties: sprung and unsprung mass as
statics, not a list of parts; virtual work gives an arm's share (half,
when its centre of mass is midway) and how an upright's turning changes
it; four supports and the convention that splits a car's weight across
them; why a lever rule must be measured along the road once the car
pitches. *J: Phase 7, mass properties. D72.* Checking subsystems: a
table of what each is checked against, and the gaps it shows; the
front-view instant centre as an exact statement about a mechanism's
velocities; two links to one point as an arm; a brake's threshold against a
compliant driveline, and an allowance that failed because its estimate
left out an inertia multiplied by a gear ratio squared. *J: Phase 7,
subsystem tests. D73.* (Phase 8) The vehicle data model: a car's points
in one frame, the right side as a mirror that includes directions; why an
integrator's error follows a free body's coordinates, and the translation
that proved a moved frame changed no car; a car's parameters as paths that
files, overlays, tests and optimisers share. *J: Phase 8, the vehicle data
model, parts 1 and 2. D74, D75.* Vehicle files: one list of names for the
reader, the writer, the schema and the paths; why a forgotten value is as
dangerous as a misspelt one; units converted where measured data enters; a
property tested on every key of a file instead of on examples. *J: Phase 8,
vehicle files. D76.* The builder: a reference retired by reproducing it bit
for bit with the new code first; who owns a part that a force element points
to, and restarting as a test of knowing one's own state; the wheel rate as
the slope of a load, and a corner that its spring did not hold in a car
that stood on its tyres. *J: Phase 8, the builder, parts 1 to 3. D77, D78, D79.*
The setup: a setup pad in equations, what is clamped, what slides, what is
disconnected; why four corner weights are one number; installed coordinates
and whose coordinates they are. *J: Phase 8, the setup procedure. D80.* What
to tell a user about a car before it runs, and what to compare each number
with. *J: Phase 8, diagnostics. D81.* Reference cars that say they are
invented; a test that a parameter is read, by moving it and asking the model;
the car that steered the wrong way and the one line of geometry that said so.
*J: Phase 8, reference cars. D82.* Cars in Python: one name for a thing in code,
files and messages; a vector for optimisers, checked where the optimum is
known; what a suite of rolling chassis could not see (a driveline too stiff to
run, a car settled under its own thrust, a tyre that makes power). *J: Phase 8,
the Python front end. D83.*

Already marked for vehicle analyses (9): the virtual kingpin, the steering
axis of a five-link as the screw axis of a motion, decided by what is held,
with the axodes as the figure; points with distance residuals against joint
coordinates with loop closures, two formulations of one problem; a
validation procedure from ISO 19364 and 19365. For optimisation (13):
vehicle targets cascaded to subsystem requirements. *J: ideas from external
sources, second review. D51.*

## Part X. Engineering practice

- **Testing a numerical code.** Invariants, derived tolerances, tests that must
  be able to fail, hidden tests for special builds. *D11; working rules 2, 3.*
  Three kinds of check: against what is known (closed forms, other codes),
  against what was (stored references, the tolerance placed between what a
  change the size of rounding does and what the smallest change worth
  catching does), and against what a mutation breaks (nine changes to the
  physics, and which tests notice each; two algorithms the simulator never
  uses). The sensitivity table as a figure. *J: Phase 5, the regression
  harness. D49.* Two ways a test passes by luck: a search tested from one
  start (one start tests one path), and a bound set from one sample of a
  quantity that rounding moves (a tolerance is a claim about a spread);
  an optimisation level as one more platform. *J: the nightly's first
  runs. D50.* A bound carried from a tolerance through a Jacobian that loses
  rank along the motion: the parallelogram's change points, where a
  departure costs only second order, met on the first Linux run of the
  Python tests (2e-15 on Windows, 4e-9 on Linux, against a bound of 3e-9
  derived without them). A worked example of a bound in two regimes, linear
  away from the singularity and square-root through it. *J: Phase 6,
  packaging.*
- **Measuring performance.** *D21; `docs/performance.md`.* Compile time as
  well as run time: the decomposition that cost 31 s per file (journal:
  initial-condition assembly).
- **Keeping a record.** This journal, the decision log, and how they fed this
  book. *D22.*
- **Help and diagnostics.** Messages written for the reader, codes and a
  catalogue, `validate()`; `describe()`, the state dump and the step trace,
  and the signature of conflicting constraints in a trace. *D19, D23; J:
  debugging aids.* Report, don't guess: contradictions named instead of a
  residual (D44, D50), and sensitivities reported as unavailable where they
  are not unique instead of returned at least norm (D51).
- **A number in a comment comes from a measurement.** Five test comments in
  task 6.1 stated errors written before they were measured; all five were
  off, one by a factor of 160,000. *J: Phase 6, the bindings.*
- **Working with an AI assistant.** The March 2026 rewrite from an AI proposal,
  the review, and the collaboration since: what worked, what had to be
  checked, and why every claim was tied to a measurement. With it, the
  book's statement on the use of AI (what was written with the assistant, how
  it was specified and checked, what remained the author's), as Díaz Rivera's
  2026 thesis has one; Barba's numerical-methods course (its appendix on
  working with agents) as the vocabulary: task specification, acceptance
  evidence decided first, independent expectations. *All journal entries;
  J: ideas from external sources; D42.*
- **Weighing outside work.** Sixteen sources read against the program,
  each with a verdict and a place in the plan or a reason for none; the
  strongest ideas came from outside vehicle dynamics. *J: ideas from external
  sources; D42.*

## Appendices

Conventions (`docs/conventions.md`); the equations of every element (the
theory manual, task 15.1); the test catalogue; benchmark tables
(`journal/data/`); glossary; bibliography (`references.bib`).
