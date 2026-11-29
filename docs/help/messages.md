# Messages

Every error and warning the program reports starts with a code: `MBD-`, a
letter for the area, and three digits. Search this page for the code.

| Letter | Area | How it reaches you |
|---|---|---|
| K | The kernel: building models, the algorithms, constraints, the solver, the simulator | Errors: an exception `mbd::MbdError`, whose `what()` is the message. Warnings: the diagnostic sink, see below |
| M | `kernel::validate()`: findings in a model | Lines of the report: `errors`, `warnings` and `notes`, and `summary()` |
| F | Force elements | Errors, when the element is constructed |
| A | Analysis: tracks and lap simulation | Errors |
| V | The vehicle layer: the template's builder and its suspensions | Errors, when a vehicle or a corner is built |
| I | Model files: reading and writing them (`mbd/io/model_file.hpp`, `docs/model-files.md`) | Errors, when a file is written or read; in Python a `multibody.MbdError` |
| P | The Python interface: values given from Python that the C++ engine would take without a check | Errors: the exception `multibody.MbdError`. In Python every error of the engine is a `multibody.MbdError` and every warning a `multibody.MbdWarning`, each with the code in `.code` |

**Warnings** go through one replaceable sink, `mbd::diagnostic_sink()`. By
default it writes `[mbd warning] <message>` to standard error;
`mbd::init_logging()` (`mbd/core/logging.hpp`) sends them to the logger
instead, and a program may install its own sink.

**Errors are thrown where they are detected**, before anything is computed
with the bad input, so the stack trace points at the call that passed it.
The checks behind them stay on in release builds.

A test (`tests/core/test_message_catalogue.cpp`) checks that every code in the
sources has an entry here and every entry here is used, and that every error
and warning in the sources carries a code.

## K: the kernel

### MBD-K001

`<function>: <argument> has <n> entries, but the model has <nq or nv> = <m>.`

- **Means:** a vector passed to a kernel function has the wrong size for the
  model: coordinates must have `nq` entries; velocities, accelerations and
  forces `nv`.
- **Usual causes:** a velocity vector passed as coordinates or the reverse;
  they differ in size when the model has spherical or free joints (a
  quaternion is four coordinates for three velocities). A vector made for
  another model, or before the last bodies were added. `Simulator::q` or `v`
  resized by user code.
- **What to do:** start coordinates from `model.neutral_configuration()`,
  velocities and forces from `VecX::Zero(model.nv)`, after the model is
  complete.

### MBD-K002

`<function>: the Data was made for another model (<b> bodies, nv = <n>; this model has <b'> bodies, nv = <n'>).`

- **Means:** the working storage `kernel::Data` was sized for a different
  model.
- **Usual causes:** `Data` constructed before more bodies were added; one
  `Data` shared between two models.
- **What to do:** construct `Data data(model)` once the model is complete; one
  `Data` per model, and per thread.

### MBD-K003

`<function>: there is no body <i>; the bodies are 0 to <n>.`

- **Means:** a body index out of range. Body 0 is the ground.
- **What to do:** use the indices returned by `Model::add_body`.

### MBD-K004

`kernel::q_dot: qd must not be q itself`

- **Means:** the output vector of `q_dot` is the input vector.
- **What to do:** pass a separate vector for the result.

### MBD-K005

`kernel::generalized_forces: <n> forces given, but the model has <m> bodies.`

- **Means:** the force list needs one `RigidBodyForces` per body, the ground
  (index 0) included.

### MBD-K006

`kernel::joint_reactions: <n> external wrenches given, but the model has <m> bodies.`

- **Means:** the external wrenches need one entry per body, the ground (index
  0) included. `compute_loads(sim)` assembles them for a simulator.

### MBD-K010

`kernel::Model::add_body: parent body does not exist` or `no joint model` or
`joint has an invalid number of coordinates`

- **Means:** the body cannot be added as asked.
- **Usual causes:** a parent index from another model or not yet added (a
  parent must come before its children); a null joint model; a custom joint
  model with more than six velocities, or fewer coordinates than velocities.

### MBD-K011

`kernel::Model::add_body: negative mass`

- **What to do:** masses are zero or positive. A massless body is allowed if
  what it carries gives every joint inertia; `validate()` checks that
  (MBD-M021).

### MBD-K012

`RigidBodyInertia::from_solid_box: mass must be > 0` or `half extents must be > 0`

- **Means:** a box needs a positive mass and positive half extents. The
  arguments are half the box's dimensions, not the dimensions.

### MBD-K020

`kernel constraint: axis must be 0 (X), 1 (Y) or 2 (Z)`

- **Means:** a dot-1 or dot-2 constraint was given a marker axis other than 0,
  1 or 2.

### MBD-K021

`TimeFunction: the function and both derivatives are needed`

- **Means:** a prescribed target s(t) was given without ds/dt or d²s/dt². The
  constraint's velocity and acceleration equations need both, and a wrong
  derivative makes the motion drift from the target.
- **What to do:** give all three, or use `TimeFunction::constant(value)`.

### MBD-K022

`kernel::Distance: the nominal length must be positive`

- **Means:** the distance constraint divides by its nominal length, so that its
  value is a length to first order.

### MBD-K023

`kernel::JointDriver: no such body` or `the joint must be revolute or
prismatic`; `kernel::JointCoupler: no such body`, `the joints must be
revolute or prismatic`, `a joint cannot be coupled to itself` or `the ratio
must be finite and not zero`

- **Means:** a joint driver prescribes one coordinate of a revolute or
  prismatic joint, given by the joint's child body; a joint coupler (task
  7.7) gears two such joints, q_a = ratio q_b, and needs two different ones
  and a ratio it can divide by.
- **What to do:** to prescribe the motion of another joint or of a point, use
  the primitives with a time-dependent target (`Dot1`, `Dot2`, `Distance`).

### MBD-K024

`kernel::ConstraintSet::add: no constraint`

- **Means:** a null pointer was added to a set of constraints.

### MBD-K026

`kernel::JointCoordinateForce: no such body` or `the joint must have one coordinate (revolute or prismatic)`

- **Means:** a joint coordinate force acts on the coordinate of a joint with
  one coordinate, given by the joint's child body.
- **What to do:** for joints with more coordinates, use force elements between
  bodies (`SpringDamper`, or a bushing when it exists).

### MBD-K027

`kernel::JointCoordinateForce: friction, stop stiffness and damping must be >= 0, the friction velocity > 0, and the lower limit not above the upper`

- **Means:** a parameter of `JointCoordinateForceParams` is out of range. The
  friction velocity is the rate over which friction builds up; it must be
  positive (see the parameter's comment for how to choose it).

### MBD-K030

`kernel::ConstraintSolver: constraint <k> is empty`

- **Means:** entry `k` of the system's constraint list is a null pointer.

### MBD-K031

`kernel::ConstraintSolver: constraint <k> (<name>) refers to body <b>, but the model's bodies are 0 to <n>.`

- **Means:** one of the constraint's markers is on a body that does not exist.
- **Usual causes:** markers built with indices of another model, or before the
  bodies were added.
- **What to do:** `validate(system)` lists every such constraint at once
  (MBD-M031).

### MBD-K040

`kernel::Simulator: force element <k> is empty`

- **Means:** entry `k` of the system's force elements is a null pointer.

### MBD-K041

`kernel::Simulator: force element <k> (<name>) refers to body <b>, but the model's bodies are 0 to <n>.`

- **Means:** the force element acts on a body that does not exist; its forces
  would be written out of bounds. See also MBD-M034.

### MBD-K042

`kernel::Simulator: joint force <k> is empty`

- **Means:** entry `k` of the system's joint forces is a null pointer.

### MBD-K043

`kernel::Simulator: joint force <k> (<name>) refers to body <b>, but the model's jointed bodies are 1 to <n>.`

- **Means:** the joint force acts on the joint of a body that does not exist.
  The ground (body 0) has no joint. See also MBD-M036.

### MBD-K044

`kernel::Simulator::attach: the state element (<name>) is attached already`
or `... has <n> states`

- **Means:** a state element (task 4.1) was attached to the same simulator
  twice, which would integrate its states twice over, or reports a negative
  number of states.
- **What to do:** attach each element once, after building the simulator and
  before stepping.

### MBD-K045

Warning: `kernel::Simulator: at t = <t> s the <linearly implicit or semi-implicit Euler> step's matrix M - h C - h^2 K + h D is not positive definite; steps like it drop the forces' stiffness, then all the derivatives, and are less stable. Further cases are not reported.`

- **Means:** in a linearly implicit Euler step (task 4.5) or a semi-implicit
  Euler step, the matrix built from the mass matrix, the applied forces'
  derivatives (see `Simulator::force_jacobian`; none in semi-implicit Euler)
  and D, the derivative of the inertia's velocity products (Coriolis,
  centrifugal and gyroscopic terms, D38), had a direction in which it was
  not positive (in its symmetric part: the matrix is not symmetric, D and
  the force derivatives entering whole, D40): some force
  pushes away from where it is, or speeds up what moves, or a body spins so
  fast for the step that its gyroscopic terms do, more strongly than the
  inertia holds it at this step. That step, and any like it, is taken with
  the stiffness left out (explicit in it), or, if that is not enough, with
  every derivative left out (explicit in all). Reported once.
- **Usual causes:** a spring or table of negative slope (a curve that
  softens past a peak, a tyre beyond its peak slip); a compressed, preloaded
  element turned sideways (its geometric stiffness is negative); a damper
  table with a negative slope; rarely, a body tumbling fast beside the step
  (spin about an axis of symmetry leaves D's symmetric part zero).
- **What to do:** if the model is meant to be unstable there, a shorter step
  keeps h^2 K within the inertia; otherwise check the element's curves. A
  step with the derivatives left out is explicit in them and may need a step
  as short as an explicit method's.

### MBD-K046

`kernel::Simulator: multirate needs a value of 1 or more, and above 1 Integrator::RK4; it is <m>.`

- **Means:** `Simulator::multirate` (task 4.6) is below 1, or above 1 with a
  method other than RK4. Multirate integration advances the state elements'
  states in several RK4 steps within each RK4 step of the bodies; the other
  methods have their own ways with stiff states (generalised-alpha, Radau
  IIA and the linearly implicit step take them implicitly).
- **What to do:** set `multirate` to 1 with the other methods, or use RK4.

### MBD-K047

`kernel::Simulator: constraint_tolerance needs a positive value; it is <tol>.`

- **Means:** `Simulator::constraint_tolerance` (task 4.7), how closely the
  state is held on the loop constraints, is zero, negative or not a number.
  No projection can reach a residual of zero, and generalised-alpha solving
  its steps on the constraints would never stop iterating.
- **What to do:** set a positive value; 1e-10 (the default) holds a
  mechanism of metre size to a tenth of a nanometre. To let the constraints
  drift instead, set `enforce_constraints` to false.

### MBD-K050

Warning: `Redundant constraints: <m> equations of rank <r>. The motion is unaffected; the multipliers of the redundant equations are set to zero.`

- **Means:** some constraint equations repeat others at the current state. The
  solver keeps an independent subset; the motion and the total constraint
  forces are unaffected, but the forces cannot be split uniquely among the
  redundant equations. Reported once per simulator.
- **Usual causes:** a planar loop closed with a three-dimensional joint (a
  four-bar closed by a revolute: 5 equations of rank 2), or a joint closed
  twice. Both are often harmless and intended.
- **When to look closer:** when the rank is lower than the mechanism should
  have, a closure may be degenerate (aligned points, parallel axes).
  `validate()` gives the counts (MBD-M051).

### MBD-K051

Warning: `Constraint projection did not converge at t = <t> s: residual <r> after <n> iterations (constraint_tolerance <tol>). <the equations that cannot all hold together, or that the linearised equations can all hold>. Further failures are counted, not reported.`

- **Means:** after a step, the state could not be brought back onto the
  constraints to the tolerance (`Simulator::constraint_tolerance`, 1e-10 by
  default). Every method projects after its steps, unless generalised-alpha
  solves them on the constraints (`implicit_control.stabilized_index2`): a
  step it cannot solve there stops with MBD-K058 instead. The message then
  names a smallest set of constraint equations that cannot all hold
  together where the constraints come closest to being met (task 5.2): each
  as "constraint <k> (<kind>), its equation <j> of <n> (<part>), on <bodies>",
  the constraint's index in `System::constraints`. When it says instead that
  the linearised equations can all hold, nothing contradicts: the projection
  ran out of iterations or started too far away.
- **Usual causes:** contradictory constraints (two drivers asking for
  different values of one quantity: the message names both); a mechanism
  driven through a singular position; a driver target that jumps; a step
  too long for the motion; a tolerance below what rounding allows for the
  model's size (about 1e-12 m for coordinates of tens of metres).
- **What to do:** `Simulator::projection_failures()` counts the failures and
  `last_projection()` gives the last residual. Run `validate(system, sim.q)`
  at the state of the first failure; check the drivers' targets and their
  derivatives (MBD-K021); try a shorter step.

### MBD-K052

Warning: `<n> events in one step at t = <t> s; the rest of the step ignores events. An action that sends its function back across zero makes a chain that never ends unless only one direction is watched. Further chains are not reported.`

- **Means:** within one step, events fired `Simulator::max_events_per_step`
  times (100 by default), and the step finished without watching them.
- **Usual causes:** an action that moves the state back across its own
  function's zero while `Event::direction` is 0, so that every crossing
  causes the next; or two events whose actions undo each other.
- **What to do:** watch one direction (`direction = -1` or `+1`), or make
  the action move the state clear of the crossing.
- **Related:** a function that goes out and back within one step (a bounce
  shorter than the step, as a ball bouncing ever lower makes near the end)
  is not seen at all, because only the signs at the ends of each stretch are
  compared: shorten the step, or give the action a rest condition.

### MBD-K053

`Simulator::write_trace: cannot open "<path>" for writing` or `writing "<path>" failed`

- **Usual causes:** a folder in the path that does not exist, a file open in
  another program (a spreadsheet keeps CSV files locked on Windows), or a full
  disk.

### MBD-K054

`kernel::Simulator: step_control needs absolute_tolerance > 0, relative_tolerance >= 0, min_step >= 0 and max_steps >= 1; it has <values>.`

- **Means:** `Simulator::step_control`, the settings of the Dormand-Prince
  integrator (task 4.2), holds a value it cannot work with. An absolute
  tolerance of zero would divide by zero wherever an entry of the state is
  zero.
- **What to do:** keep `absolute_tolerance` positive; to control the relative
  error mainly, make it small against the entries' sizes (1e-9 for a state
  of order one).

### MBD-K055

`kernel::Simulator: <Dormand-Prince, SDIRK4 or Radau IIA> needs a step of <h> s at t = <t> s, below step_control.min_step (<min> s); the error measure of the last try was <e>. The model is stiff or discontinuous here.`

- **Means:** to meet its tolerances the integrator would have to take a step
  shorter than `step_control.min_step` (1e-12 s by default), or so short that
  the time no longer changes. The state is the last one reached, before t.
  For the implicit methods an infinite measure means Newton failed even at
  the shortened step.
- **Usual causes:** a stiff force (a very stiff spring or contact, a tyre at
  low speed on a light wheel), whose stability limit is far shorter than the
  motion needs; a force that jumps (a sign that flips with a velocity, a
  table without interpolation) or a kink taken with very tight tolerances;
  a state that has become NaN or infinite (the measure is then infinite); a
  closed mechanism passing a singular position (a parallelogram folding flat)
  with its constraints held loosely: positions left off the constraints by
  as little as 1e-13 make it act as a slightly wrong mechanism, which must
  turn ever faster as the singular position nears (task 5.2).
- **What to do:** look at the forces at that time (`dump_state`, the step
  trace); make a jump continuous (regularise it, or decide it at the end of a
  step as the drivetrain's brake does); for a stiff model use an implicit
  method (`RadauIIA` with the same step control, or `GeneralizedAlpha`);
  loosen the tolerances if they are tighter than the model deserves. For a
  mechanism that passes singular positions, hold the constraints near
  rounding: `constraint_tolerance` 1e-14 for a model of metre size, 1e-12 for
  one of tens of metres.

### MBD-K056

`kernel::Simulator: <Dormand-Prince, SDIRK4 or Radau IIA> took <n> steps within one step of <dt> s and reached only t = <t> s (step_control.max_steps). The model is stiff or discontinuous here, or the tolerances are too tight for it.`

- **Means:** within one call to `step(dt)` the integrator tried more steps,
  accepted or rejected, than `step_control.max_steps` (100000 by default).
  The state is the last one reached.
- **Usual causes:** as for MBD-K055, short of reaching `min_step`: a stiff
  model takes steps at its stability limit, which may be thousands of times
  shorter than `dt`. Also a `dt` much longer than the motion's time scale.
- **What to do:** as for MBD-K055; `integrator_stats()` gives the steps and
  rejections so far, and the step length reached.

### MBD-K057

`kernel::Simulator::interpolate: t = <t> s is outside the last Dormand-Prince step (<t0> to <t1> s)` or `(none taken yet)`

- **Means:** the continuous extension exists only within the last step the
  Dormand-Prince integrator took (task 4.2). That step may be much shorter
  than the last `step(dt)`: the error control chooses it.
- **What to do:** call `interpolate` right after `step`, for times within the
  step just taken; for other times, step there.

### MBD-K058

`kernel::Simulator: the <generalised-alpha, SDIRK4 or Radau IIA> step of <h> s from t = <t> s did not converge within <n> Newton iterations, or its corrections stopped falling, even with an iteration matrix just built there.` or `...: the iteration matrix is singular.`, then `The forces change too fast across the step, or are not finite.`

- **Means:** an implicit method (tasks 4.3, 4.4; SDIRK4 and Radau IIA only
  with `step_control.adaptive` off, since with error control they shorten
  the step instead) could not solve a step: Newton's corrections did not
  fall below the tolerance within `implicit_control.max_iterations`, or
  stopped falling, even with an iteration matrix just rebuilt there (at the
  step's start; for SDIRK4 at the stage that failed); or that matrix has a
  zero pivot. The state is the one at the start of the step.
- **Usual causes:** a force that is NaN or infinite (the matrix built from
  it has no pivot); a force that jumps within the step (contact that starts,
  a friction sign, a table without interpolation), which Newton on a smooth
  model of it cannot follow; a step so long that the forces change their
  character across it (a tyre leaving the ground, a mechanism passing a
  singular position). With SDIRK4 and Radau IIA, whose stages span the
  whole step, also a step long beside how fast the stiff forces' directions
  turn: on the bushed pendulum (k = 1e8 N/m) Radau IIA solves fixed steps of
  2 ms but not of 4 ms once the links swing fast, while generalised-alpha,
  one evaluation point per step, needs shorter steps for its accuracy anyway.
  With generalised-alpha solving its steps on the loop constraints
  (`implicit_control.stabilized_index2`, task 4.7), also constraints that
  cannot be met there: two drivers asking for different values of one
  quantity, a mechanism driven past a position it cannot reach, a
  `constraint_tolerance` below what rounding allows for the mechanism's size
  (a projection warns with MBD-K051 for the same causes and goes on).
- **What to do:** check the forces at that state (`dump_state`); shorten
  the step there, or use error control, which shortens it where needed;
  make a jump continuous or decide it at the end of a step; raise
  `max_iterations` only if the corrections were still falling.

### MBD-K059

`kernel::Simulator: implicit_control needs rho_infinity from 0 to 1 and max_iterations >= 1; it has <rho> and <n>.` or, from SDIRK4 and Radau IIA, `implicit_control needs max_iterations >= 1; it has <n>.`

- **Means:** a setting of an implicit method is out of range. Generalised-
  alpha's parameters follow from `rho_infinity`, and outside [0, 1] the
  method loses its stability or its order.

### MBD-K060

`kernel::assemble: cannot hold velocity <k>; the model's velocities are 0 to <n>.`
or `AssemblyOptions::hold_joint: there is no jointed body <b>; the jointed bodies are 1 to <n>.`

- **Means:** a hold names no coordinate of the model. Holds are velocity
  indices (`model.idx_v[body]` is the first of a joint's), not coordinate
  indices: they differ after a spherical or free joint, whose orientation has
  four coordinates and three velocities. The ground (body 0) has no joint.
- **What to do:** use `AssemblyOptions::hold_joint(model, body)` to hold a
  whole joint by its body.

### MBD-K061

`<function>: velocity <k> (body <b>) moves no mass, so its correction cannot be weighed (mass matrix entry <w>). validate() names such joints.`

- **Means:** assembly and statics (`kernel::assemble`,
  `kernel::static_equilibrium`) weigh each coordinate's change by its
  diagonal entry of the mass matrix, and this one is zero (or not a number):
  the joint moves nothing with mass or inertia.
- **What to do:** run `validate()` (MBD-M021 names the joint); give the bodies
  below it a mass and an inertia.

### MBD-K062

Warning, in `AssemblyReport::warnings`: `Assembly: the positions were not assembled: |phi| = <r> after <n> iterations (tolerance <tol>). <the equations that cannot all hold together, or that the linearised equations can all hold>`, or the same for the velocities with `|J v - nu|` (without the second sentence).

- **Means:** the constraints could not be met with the coordinates held. The
  assembled state is still written to the simulator, the nearest that was
  found; the given one is in the report (`q_given`, `v_given`). For the
  positions the message names a smallest set of constraint equations that
  cannot all hold together, at the positions that come closest to meeting
  them with the held coordinates kept (task 5.2), as for MBD-K051; the
  report has their rows in `conflicting_equations`. Empty, with the message
  saying the linearised equations can all hold, means nothing contradicts:
  more iterations, or a start nearer an assembled configuration, will do.
- **Usual causes:** held coordinates that over-determine the mechanism (then
  MBD-K063 comes with it); given values too far from any assembled
  configuration, for instance a linkage on the wrong side of a dead centre;
  constraints that cannot all be met (two drivers asking for different
  values of one quantity, links too short to close the loop).
- **What to do:** read `report.summary(model)`; release held coordinates; start
  closer to an assembled configuration; run `validate(system, q)`.

### MBD-K063

Warning, in `AssemblyReport::warnings`: `Assembly: the coordinates held in position are not independent of the constraints: with them held the constraint equations have rank <rh> instead of <r>, so <n> of them are already determined by the others. Hold fewer, or give them consistent values.`, or the same for the velocities held.

- **Means:** the held coordinates fix something the constraints and the other
  held coordinates already fix. Holding both the crank and the rocker of a
  four-bar is an example: the crank alone determines the rocker. When the
  held values happen to agree, the state is assembled and this is the only
  warning; when they do not, MBD-K062 follows.
- **What to do:** hold only the coordinates you mean to prescribe, as many as
  the mechanism has degrees of freedom at most (`report.degrees_of_freedom`).

### MBD-K064

Warning, in `AssemblyReport::warnings`: `Assembly: the smallest correction was not found (<the steps grew | no convergence> after <n> iterations, last step <s>). The positions satisfy the constraints but may be farther from the given ones than necessary.`

- **Means:** the second stage of the position assembly, which makes the
  correction the smallest, did not converge; the result of the first stage is
  kept. The state is assembled, but some coordinates may have moved more than
  they needed to.
- **Usual causes:** a correction large against the curvature of the
  constraints (the second stage converges the faster the smaller the
  correction), or a configuration near a singular position of the mechanism.
- **What to do:** usually nothing; if the assembled values matter, start
  closer to them, or hold the coordinates you care about.

### MBD-K070

Warning, in `StaticReport::warnings`: `Static equilibrium not found: largest acceleration <a> after <n> Newton iterations and <m> relaxation steps (tolerance <tol>).`

- **Means:** `static_equilibrium` stopped before the accelerations at rest
  fell below the tolerance. The positions it reached are written to the
  simulator, at rest; the given ones are in the report (`q_given`).
- **Usual causes:** a force with nothing to resist it (a body on a free or
  sliding joint with no spring, a wheel that never reaches the ground), so
  that no equilibrium exists; a relaxation budget too small for the distance
  to fall (`max_relaxation_steps`); a relaxation step too long for the
  stiffest element (`relaxation_step`, which must stay below 2 / omega for
  the highest natural frequency omega); forces that are not smooth near the
  equilibrium (a stop or a contact switching on and off).
- **What to do:** read `report.summary(model)`: the history of the largest
  acceleration shows whether Newton stalled or relaxation ran out. Check
  that every degree of freedom with a force on it has something to hold it.

### MBD-K071

Warning, in `StaticReport::warnings`: `Static equilibrium: the given positions could not be brought onto the constraints (|phi| = <r>). assemble() reports why.`

- **Means:** before looking for an equilibrium, statics moves the given
  positions onto the constraints, and could not.
- **What to do:** run `assemble(sim)` on the same state: its report explains
  the failure (MBD-K062, MBD-K063).

### MBD-K072

Note, in `StaticReport::notes`: `<n> of the <d> degrees of freedom have no stiffness at the equilibrium: it is neutral along them, and the Newton steps leave them alone, so they keep their given values but for effects of second order in the other changes.`

- **Means:** along these directions nothing pushes back and nothing pushes:
  any position along them is an equilibrium, and statics does not move along
  them. A vehicle on tyres at rest has three: its position on the ground and
  its heading, because a tyre gives no horizontal force without slip.
  "Second order": a body that both rises and pitches moves its origin
  sideways by about half the product of the two (the rigid motion of the
  free joint is an exponential), so a sedan that rises 2 cm and pitches
  1.2 mrad moves 1.3e-5 m forward.
- **What to do:** nothing, unless you expected stiffness there; then look for
  the element that should provide it.

### MBD-K073

Note, in `StaticReport::notes`: `Dynamic relaxation took <m> steps in <r> runs, where Newton's method could not reduce the accelerations.`
With `; <u> of them ended with larger accelerations than they began with and were undone (relaxation_step too long for the stiffest element?).` when some runs were undone.

- **Means:** at some point no Newton step reduced the accelerations, usually
  because a force had no stiffness against it (a wheel above the ground), and
  the motion under the forces, with kinetic damping, was used to find the
  support before Newton resumed. Relaxation is explicit: a run that ends
  worse than it began, usually because `relaxation_step` is longer than about
  2 sqrt(m / k) for the stiffest element, is undone
  (`StaticReport::relaxation_undone`), and the positions go back to where it
  started.
- **What to do:** if runs were undone, shorten `StaticOptions::relaxation_step`
  below 2 / (the highest natural frequency in rad/s), or start nearer the
  equilibrium.

### MBD-K080

Warning, in `LinearModel::warnings`: `Linearisation: the operating point did not satisfy the constraints (|phi| = <r>, |J v - nu| = <s>); it was linearised at the nearest point that does.`

- **Means:** the simulator's state was not on the constraints, so the
  linearisation moved it there first (positions by the least change in the
  weights of the mass matrix's diagonal, then velocities) and linearised
  about that point, which `LinearModel::q` and `v` hold.
- **What to do:** start from an assembled state (`assemble()`) or a static
  equilibrium (`static_equilibrium()`).

### MBD-K081

Warning, in `LinearModel::warnings`: `Linearisation: the operating point is at rest but not in equilibrium (largest acceleration <a>): the model describes motion about a point the system leaves. static_equilibrium() finds one.`

- **Means:** frequencies and damping describe small motions about an
  equilibrium; about a point where the system at rest accelerates, they
  describe a linear model of a motion that does not stay there.
- **What to do:** run `static_equilibrium(sim)` before `linearize(sim)`.

## M: findings of `validate()`

`validate(system)` checks a system at its neutral configuration, or
`validate(system, q, t)` at a given state, and reports without throwing.
Errors mean the system cannot be simulated as it is; warnings that it can,
but probably not as meant; notes are facts worth knowing.

### MBD-M001

Error: `The model's per-body arrays do not all have one entry per body: the model was changed other than through Model::add_body.`

- **Means:** the per-body vectors of `kernel::Model` were edited by hand.
  Build models through `add_body` only.

### MBD-M002

Error: `body <i> (<name>): its parent is body <p>, which does not come before it. Bodies must be in topological order, every parent before its children.`

### MBD-M003

Error: `body <i> (<name>): it has no joint model.`

### MBD-M004

Error: `body <i> (<name>): the coordinate and velocity indices of its joint do not match the joint model.`

- **Means:** `idx_q`, `idx_v`, `nqs` or `nvs` were edited by hand.

### MBD-M005

Error: `The model's totals (nq = <a>, nv = <b>) do not match its joints (<c> coordinates, <d> velocities).`

### MBD-M006

Error: `Gravity is not a finite vector.`

### MBD-M010

Error: `body <i> (<name>): its mass, centre of mass or rotational inertia is not a finite number.`

- **Usual causes:** a NaN or infinity from a division by zero where the
  inertia was computed.

### MBD-M011

Error: `body <i> (<name>): its mass is negative (<m> kg).`

### MBD-M012

Error: `body <i> (<name>): its rotational inertia is not symmetric.`

### MBD-M013

Error: `body <i> (<name>): its rotational inertia has a negative principal moment (<value> kg m^2).`

- **Usual causes:** products of inertia with the wrong sign convention (the
  inertia tensor has minus the products of inertia off the diagonal), or the
  parallel-axis theorem applied the wrong way.

### MBD-M014

Error: `body <i> (<name>): its principal moments of inertia (<a>, <b>, <c> kg m^2) break the triangle inequality: no real body has them.`

- **Means:** for any real body the two smaller principal moments add up to at
  least the largest. Moments typed in by hand are the usual source.

### MBD-M015

Error: `body <i> (<name>): its inertia was changed after the body was added, and the algorithms still use the old one. Give the inertia to Model::add_body.`

- **Means:** `model.inertia[i]` was edited, but the spatial inertia the
  algorithms use was computed when the body was added.

### MBD-M016

Error: `body <i> (<name>): its child-side joint frame X_CJ was changed after the body was added, and the algorithms still use the old one.`

### MBD-M020

Error: `The mass matrix is not finite at this configuration.`

### MBD-M021

Error: `body <i> (<name>): its joint can move in a direction in which neither this body nor the bodies it carries have mass or inertia, so the mass matrix is singular.`

- **Usual causes:** a massless body at the end of a chain on a sliding or
  rotating joint; a spherical joint carrying a point mass (no inertia about
  the axes through the point).
- **What to do:** give the body, or a body it carries, mass or inertia in that
  direction, or replace the joint by one with fewer freedoms.

### MBD-M022

Error: `The mass matrix is not positive definite at this configuration (smallest eigenvalue <a>, largest <b>).`

- **Means:** as MBD-M021, but no single joint could be named.

### MBD-M030

Error: `Constraint <k> is empty (a null pointer).`

### MBD-M031

Error: `constraint <k> (<name>): it refers to body <b>, but the model's bodies are 0 to <n>.`

- See MBD-K031.

### MBD-M032

Error: `constraint <k> (<name>): all its markers are on body <i> (<name>), so it cannot restrain anything.`

- **Usual causes:** the same body index given for both markers.

### MBD-M033

Error: `Force element <k> is empty (a null pointer).`

### MBD-M034

Error: `force element <k> (<name>): it refers to body <b>, but the model's bodies are 0 to <n>.`

### MBD-M035

Error: `Joint force <k> is empty (a null pointer).`

### MBD-M036

Error: `joint force <k> (<name>): it refers to body <b>, but the model's jointed bodies are 1 to <n>.`

### MBD-M040

Warning: `The constraints are not satisfied at this configuration: the largest residual, <r>, is in constraint <k> (<name>). Simulator::initialize moves the bodies onto the constraints.`

- **Means:** the configuration checked is not assembled. `Simulator::initialize`
  projects it onto the constraints; if the residual is large, check the
  geometry first: the projection finds the nearest assembled state, which may
  not be the one meant.

### MBD-M041

Error: `The configuration has <n> entries, or entries that are not finite; the model has nq = <m>.`

### MBD-M050

Note: `body <i> (<name>) floats freely: it is on a free joint to the ground, and no constraint or force element acts on it or on the bodies it carries.`

- **Means:** under gravity this body simply falls. Usually a connection or a
  force element was forgotten; for a probe or a projectile it is intended.

### MBD-M051

Note: `<n> of the <m> constraint equations are redundant at this configuration (a loop closed twice, or a planar loop closed in three dimensions). The solver drops them and gives them no force.`

- See MBD-K050.

## F: force elements

### MBD-F001

`SpringDamper parameters must be non-negative`

- **Means:** a `LinearSpringDamper` needs stiffness, damping and rest length of
  zero or more.

### MBD-F002

`Curve::table: x and y need the same length, at least 2`, `the points must be finite` or `x must be strictly increasing`

- **Means:** a tabulated characteristic needs at least two finite points with
  strictly increasing abscissae.
- **Usual causes:** a repeated x value, or a table sorted the wrong way.

### MBD-F003

`SpringDamper: free length and stop clearances must be >= 0`

- **Means:** a stop clearance is the travel before the stop engages; leave it
  at its default (infinite) for no stop.

### MBD-F004

`UserForce: no function given`

- **Means:** a user force needs the function that computes its forces.

### MBD-F010

`TireContactForce: stiffness must be >= 0`, `damping must be >= 0` or
`free radius must be > 0`

### MBD-F011

`FullTireForce: free radius must be > 0`, `vertical stiffness must be >= 0`,
`vertical damping must be >= 0`, `VXLOW must be > 0` or `the tyre model is null`

- **Means:** the tyre on a wheel was given a model whose body (radius,
  vertical stiffness and damping, low speed) cannot carry a wheel, or no
  model (task 7.5: `FullTireForce(wheel, model)`).
- **What to do:** check the tyre's parameters (UNLOADED_RADIUS,
  VERTICAL_STIFFNESS, VERTICAL_DAMPING, VXLOW of a .tir file; the fields of a
  simple tyre's parameters), and pass a model.

### MBD-F020

`AerodynamicForce: CdA must be non-negative`, `ClA must be non-negative`,
`dClA_dh must be non-negative` or `air_density must be positive`

- **Means:** the constant model's drag and downforce areas are zero or
  positive (downforce is counted positive), its downforce grows as the ride
  height falls (since task 7.10, which made the model a map, D71), and the
  air density is positive.

### MBD-F030

`AntiRollBar: stiffness must be >= 0` or `damping must be >= 0`

### MBD-F040

`PlaneContact: needs radius, stiffness, damping and friction coefficients >= 0, exponent >= 1, damping depth > 0 and 0 < v_static < v_dynamic`

- **Means:** a contact parameter is out of range. The exponent of the
  penetration must be at least 1 so that the stiffness is finite at first
  contact; the damping must ramp over a depth greater than zero; the friction
  coefficient rises to its static value at `v_static` and falls to its
  dynamic one at `v_dynamic`, so the second must exceed the first.

### MBD-F041

`PlaneContact: the spheres and the plane are on the same body`

- **Means:** a contact between a body and itself, which can never act.

### MBD-F050

`<road>: <what is wrong>`, such as `RampRoad: the length must be > 0`, `KerbRoad: the chamfer must be > 0 and at most half the kerb's width`, `GridRoad: the heights need nx * ny values`, `Iso8608Road: it needs 0 < n_min < n_max` or `TrackSurfaceRoad: the track has no segment`

- **Means:** a road (`mbd/forces/road.hpp`, `mbd/analysis/track_surface.hpp`)
  was given a parameter out of range: a length, wavelength or spacing that is
  not positive, a kerb narrower than its two chamfers, a grid whose heights
  do not fill it, a frequency band that is empty, a friction below zero, or a
  track with no segment.
- **What to do:** the message names the road and the parameter.

### MBD-F051

`tyre: its road is null; ...` or `Vehicle::set_road: the road is null`

- **Means:** a tyre was left without a road. Every tyre starts on a level road
  at height 0, and takes the ground only from its road (task 7.2); its `road`
  member, or a vehicle's `set_road`, was given a null pointer.
- **What to do:** give it a road (`FlatRoad` for level ground).

### MBD-F052

`Drivetrain: each corner needs its tyre, and a wheel on a spin joint of one coordinate on the corner's upright`

- **Means:** `Drivetrain::initialize` or `connect` was given a corner
  without its tyre, or whose wheel is not a body on a joint of one
  coordinate (its spin joint) on the corner's upright. Since task 7.3 the
  drivetrain drives and brakes the wheels' spin joints.
- **What to do:** connect it to a vehicle from `build_vehicle`; for a vehicle
  of your own, give each
  `Drivetrain::Corner` its tyre, the wheel made with `add_wheel`
  (`mbd/vehicle/wheel.hpp`) and the body that wheel turns on.

### MBD-F053

`Magic Formula tyre: <parameter> must be > 0`

- **Means:** a Magic Formula tyre (`mbd/forces/magic_formula.hpp`, task 7.4)
  was given a parameter set it cannot evaluate: a nominal load, unloaded
  radius, reference speed, nominal pressure (MF 6.1) or load scaling factor
  that is not positive. Each is a divisor in the equations.
- **What to do:** check the .tir file's [VERTICAL], [DIMENSION], [MODEL],
  [OPERATING_CONDITIONS] and [SCALING_COEFFICIENTS] values.

### MBD-F054

`FullTireForce: the tyre's relaxation lengths at its nominal load are <a> and <b> m; the lag needs both positive`

- **Means:** a tyre on a wheel (`FullTireForce`, `mbd/forces/tire.hpp`, task
  7.4) lags its slips over its relaxation lengths, and its parameter set gives
  none at its nominal load: for MF 6.1 the carcass's stiffnesses
  LONGITUDINAL_STIFFNESS and LATERAL_STIFFNESS of [STRUCTURAL] are missing or
  zero, for MF 5.2 PTX1, or PTY1 and PTY2.
- **What to do:** use a .tir file that has them, or give them (a measured
  relaxation length sigma gives a stiffness of the slip stiffness over sigma).

### MBD-F055

`<model> tyre: <parameter> must be > 0` or `must be >= 0`

- **Means:** a simple tyre (`LinearTyre`, `FialaTyre`, `BrushTyre`,
  `mbd/forces/simple_tyres.hpp`, task 7.5) was given a parameter it cannot
  use: a radius, nominal load, low speed, slip stiffness, friction, half
  contact length or carcass stiffness that is not positive, or a stiffness,
  damping, rolling resistance, trail or width that is negative.
- **What to do:** correct the parameter the message names.

### MBD-F056

`Curve::bushing: the stiffnesses, linear range and stop must be finite and >= 0`
or `the stop must not come before the end of the linear range`

- **Means:** a bushing's curve given by its shape (`Curve::bushing`,
  `BushingShape`, task 7.6) was given a negative or non-finite number, or a
  stop (where the slope reaches the stop's stiffness) closer to zero than the
  end of the linear range.
- **What to do:** give linear_range <= stop; a stop equal to the linear
  range changes the slope at once.

### MBD-F057

`Curve::inverse: the curve must rise everywhere (...)`

- **Means:** a curve was inverted (a damper's force against its rate, by a
  `MaxwellDamper`) that does not rise everywhere: the zero curve, a line
  whose slope is not positive, a table whose values do not rise or whose
  interpolation is flat at an end, or a bushing shape with a zero stiffness.
  `Curve::is_increasing()` says whether a curve can be inverted.
- **Usual causes:** a damper table whose force falls off quickly toward its
  ends: the interpolation's end slope, extrapolated from the last two
  secants, comes out negative and is set to zero, so the curve stops rising
  past its last point. Add a point further out, or make the last secants
  fall more gently.

### MBD-F058

`MaxwellDamper: the damper's curve must rise everywhere (...)` or `the
series stiffness's curve must rise everywhere`

- **Means:** a damper with a stiffness in series (`MaxwellDamper`,
  `mbd/forces/hysteresis.hpp`, task 7.6) inverts its damper's curve at every
  evaluation, and its series stiffness must give a force that grows with its
  extension; one of the two does not rise everywhere (see MBD-F057).
- **What to do:** as for MBD-F057.

### MBD-F059

`BoucWenBushing: <axis>: Bouc-Wen needs A > 0, beta + gamma > 0, beta >= gamma
and n >= 1`, or `the stiffness must be finite and >= 0, and the parameters
finite`

- **Means:** an axis of a Bouc-Wen bushing (`BoucWenBushing`, task 7.6) with
  hysteresis (a stiffness above zero) has parameters outside the class this
  program accepts. With A > 0, beta + gamma > 0 and beta >= gamma the
  hysteretic variable stays bounded for any motion (Ikhouane, Manosa and
  Rodellar, 2007); n >= 1 keeps its rate defined where z is zero.
- **What to do:** correct the axis the message names; a stiffness of zero
  leaves an axis without hysteresis, its other parameters unread.

### MBD-F060

`AeroMap: a variable has no nodes`, `a variable's nodes are not finite and
strictly increasing`, `the number of coefficient sets is not the product of
the variables' numbers of nodes` or `a coefficient is not finite`

- **Means:** an aerodynamic map (`AeroMap`, `mbd/forces/aerodynamics.hpp`,
  task 7.10) cannot be read as a grid: each of its five variables needs at
  least one node, in increasing order, and the coefficients one set of six
  per node of the grid.
- **What to do:** give a variable the map does not depend on one node; order
  the values with the first variable (front ride height) changing fastest,
  as `AeroMap::values` says.

## A: analysis

### MBD-A001

`Track::add_straight: length must be positive`, and the like for `add_arc`,
`add_arc_by_angle` and `add_clothoid`

- **Means:** a track segment needs a positive length, a non-zero radius and a
  non-zero sweep angle. A positive radius or sweep turns left.

### MBD-A002

`Track::from_polyline: need at least 2 points` or `zero-length segment`

- **Usual causes:** repeated points in the input.

### MBD-A003

`Track::query: empty track`

- **Means:** the track has no segments yet.

### MBD-A010

`sample_vmax_profile: n_samples must be >= 2` or `simulate_lap: n_samples must be >= 2`

### MBD-A020

`Recorder::add: channel "<name>" needs a name not used before, and a function`

### MBD-A021

`Recorder::add: channel "<name>" added after sampling began; add every channel first`

- **Means:** every channel must have a value at every sample, so all channels
  are added before the first `sample()`.

### MBD-A022

`Recorder::column: no channel named "<name>"`

- **What to do:** `names()` lists the channels.

### MBD-A023

`Recorder::write_csv: cannot open "<path>" for writing` or `writing "<path>" failed`

- **Usual causes:** a folder in the path that does not exist, a file open in
  another program (a spreadsheet keeps CSV files locked on Windows), or a full
  disk.

### MBD-A030

`run_damper_dyno: the amplitude and frequency must be > 0, ...`, `no element
to test`, `the element maker returned no element`, or `DynoRecord::energy:
no cycle <k> in the record`

- **Means:** the virtual damper dyno (`run_damper_dyno`,
  `mbd/analysis/damper_dyno.hpp`, task 7.6) was given settings it cannot run
  (a stroke, frequency or length out of range, a zero axis, fewer than one
  cycle or four steps a cycle) or nothing to test, or a record was asked for
  a cycle it does not hold (cycles count from 0).

## V: the vehicle layer

### MBD-V001

`rod_inertia: the mass must be > 0` or `lumped_inertia: the mass must be >
0, with points`

- **Means:** a suspension part (an arm, an upright, a hub carrier, a rocker,
  an axle, a bar's half: `mbd/vehicle/suspension/mass.hpp`, task 7.6) was
  given a mass that is not positive. Its inertia comes from its mass and the
  points it joins.
- **What to do:** give the part's mass in the `AxleConfig` (`arm_mass`,
  `upper_arm_mass`, `upright_mass`, `axle_mass`, `rocker_mass`, `arb_links.arm_mass`).

### MBD-V002

`<builder>: a pushrod (SpringLayout::Pushrod) is for a double wishbone`, `a
trailing arm cannot be steered`, `a solid axle cannot be steered`, `the
rocker's axis is zero`, `a solid axle's wheels are mirror images; it has no
right wheel centre of its own (wheel_centre_right)`, `the hinge axis must not be zero, nor the pivot on
the wheel centre`, `the half track must be > 0`, `a link has zero length`,
or `corner <c> is a simple corner: it has no linkage`

- **Means:** the template asks for a suspension the builder cannot make
  (task 7.6): a pushrod and rocker on anything but a double wishbone; a
  steered trailing arm or solid axle (their wheels have no steering axis
  here; steer the front axle, or use a double wishbone, McPherson or
  five-link there); a right wheel centre of a solid axle's own (until task 8.6
  it was half read: its height moved the design position, its place nothing);
  a geometry with a zero axis or link; or an analysis
  (`build_corner_rig`) of a simple corner, which has no linkage.
- **What to do:** correct the axle's `suspension_type`, `is_steered`,
  `spring_layout`, `wheel_centre_right` or hardpoints as the message says.

### MBD-V003

`corner_motion: the corner's mechanism does not close at its design
position`, `the spring unit does not move with the wheel (motion ratio
<x>)`, or `build_vehicle: the anti-roll bar on drop links does not turn with
the wheel`

- **Means:** the builder sets each linkage corner's spring by virtual work
  along the corner's motion at its design position (task 7.6), and could not:
  the hardpoints do not close the mechanism there, or the spring unit (or a
  bar's drop link) is placed where the wheel's travel does not move it, so
  no force in it can hold the wheel.
- **Usual causes:** hardpoints that do not describe one mechanism (a link's
  ends swapped, a point given for the wrong side); a spring unit's ends both
  on the chassis, or on a point of the arm on its hinge's axis.
- **What to do:** check the corner with `build_corner_rig` and `Kinematics`,
  as `tests/vehicle/test_suspensions.cpp` does.

### MBD-V004

`add_spring_unit: a linkage corner's spring needs k_spring > 0` /
`add_spring_unit: a spring_curve must rise everywhere`

- **Means:** a linkage corner's spring is set to carry its load at the
  design position, which a spring without stiffness, or whose force does not
  rise with its compression, cannot do.
- **What to do:** give the axle's `k_spring`, or a `spring_curve` whose values
  and end slopes rise.

### MBD-V005

`Vehicle::set_steering: this car is steered by a torque on its steering
wheel; use set_steering_torque or steer`, `Vehicle::steer: the front
axle is not steered by a rack`, `Vehicle::set_steering_torque: this car
is not steered by a torque on its steering wheel`, or `add_steering_column:
...`

- **Means:** a steering command that does not fit the car's steering (task
  7.7, `SteeringConfig::input`): an angle for a car steered by a torque, a
  torque for one steered by its rack's travel or its wheel's angle, a
  function of time for a car whose front axle has no rack (simple corners,
  or an axle not steered); or a column that cannot be built (for a rack
  driven by its travel, a column axis along the rack, a pinion ratio of
  zero, which a linkage whose calibration failed gives).
- **What to do:** choose the input when building the car
  (`VehicleTemplate::steering.input`) and command it with its own call:
  `set_steering` (an angle) or `steer` (a function of time) for the rack's
  travel or the wheel's angle, `set_steering_torque` or `steer` for a torque.

### MBD-V006

`Powertrain: a ratio, inertia, stiffness, capacity or time that is not
positive, an efficiency outside (0, 1], a front share outside [0, 1], or a
converter's stall ratio below 1 or coupling point outside (0, 1)`

- **Means:** the powertrain (`Powertrain`, `mbd/vehicle/powertrain.hpp`, task
  7.8) was given settings it cannot use; the message lists the bounds.
- **What to do:** correct `PowertrainParams` (an empty list of gear ratios
  is refused too).

### MBD-V007

`BrakeSystem: a pressure, gain, slope or time that is negative (a response
or lock time that is not positive), or an anti-lock release slip not above
its apply slip` / `BrakeSystem: each corner needs its tyre, and a wheel on a
spin joint on its upright` / `BrakeSystem: end_step from a simulator it is
not connected to`

- **Means:** the brakes (`BrakeSystem`, `mbd/vehicle/brakes.hpp`, task 7.9)
  were given settings they cannot use, connected to corners that are not a
  wheel spinning on its upright with a tyre, or stepped by a simulator other
  than the one they were connected to.
- **What to do:** correct `BrakeSystemParams` (the anti-lock controller
  needs `abs_release_slip > abs_apply_slip >= 0`); connect the brakes to a
  vehicle from `build_vehicle`, or give
  corners whose wheel's parent is the upright named; one `BrakeSystem` per
  simulator.

### MBD-V008

`chassis_inertia: the chassis's mass must be positive and finite, and its
centre of mass finite` / `chassis_inertia: <the chassis or the lumped mass
'<name>'>: its rotational inertia is not symmetric` (or `has a negative
principal moment`, or `its principal moments of inertia (<a>, <b>, <c> kg
m^2) break the triangle inequality: no real body has them`) /
`chassis_inertia: the lumped mass '<name>': its mass must be finite and not
negative, its position and inertia finite` / `mass_report: corner <FL, FR,
RL or RR> has no tyre`

- **Means:** the chassis's mass properties (`ChassisConfig`'s `mass`, `com`,
  `inertia` and `lumped_masses`, task 7.11, `docs/mass-properties.md`) are
  not those of a real body, or the vehicle given to `mass_report` was not
  built by `build_vehicle`. `build_vehicle` raises the first ones when it
  makes the chassis.
- **What to do:** give the inertia about the centre of mass, in the chassis's
  axes, with the products of inertia as the tensor holds them (minus the
  sums of m x y, m x z, m y z); for any real body the two smaller principal
  moments add up to at least the largest. A lumped mass without inertia of
  its own takes a zero matrix.

### MBD-V009

`'<path>' is not a parameter of the vehicle; the nearest is '<path>'` (or `is
not a curve of the vehicle`) / `<path>: the value must be <a number, a point (three numbers), true or false,
one of its names, a text>` / `<path>: must be positive; it is <x>` (or: must
not be negative, must be from 0 to 1, must be above 0 and at most 1, must be
finite, a direction must not be zero) / `<path>: '<name>' is not one of
<names>`, each followed by `(in the parameter set '<name>')` when a set gave it

- **Means:** a vehicle parameter was addressed by a path that is not one
  (usually a misspelling: the message names the nearest path), given a value
  of another kind or outside its range, or a choice that is not one of its
  names (task 8.1; ranges, task 8.2;
  `mbd/vehicle/parameters.hpp`, `docs/vehicle-data.md`).
- **What to do:** correct the path or the value; `parameters(t)` lists every
  path with its kind, unit and choices. A point's components are paths of
  their own (`front_axle.wheel_centre.x`).

### MBD-V011

`build_vehicle: a simple corner has a straight spring and damper (k_spring,
c_damper) only; a spring or damper curve, stops or a top mount need a linkage`

- **Means:** an axle of simple corners was given a `spring_curve`, a
  `damper_curve`, a finite `bump_travel` or `rebound_travel`, or a
  `top_mount_stiffness`, which a simple corner has no place for. They are
  refused rather than ignored.
- **What to do:** leave them at their defaults, or choose a linkage
  suspension.

### MBD-V012

`build_vehicle: the options ask for a powertrain, which the specification does
not have` (or a brake system) / `simplified: the <front, rear> axle is a solid
axle, whose wheels cannot be modelled as simple corners that move apart` /
`simplified: the <front, rear> suspension's wheel rate is not positive` (or its
unsprung mass is below its wheels') / `simplified: the <front, rear> axle has a
right corner of its own, and simple corners are one another's mirror images` / `build_vehicle: the <front, rear> axle's
anti-roll bar (k_arb, c_arb) would act between a solid axle and itself; give it drop
links (arb_links)` / `Vehicle::connect: the vehicle is connected to this
simulator already` / `Vehicle::connect: the vehicle is connected to another
simulator; build the car again for this one` (or `Vehicle::start: ...`, which
placing a car and setting its speed call) / `Vehicle::set_throttle: the car
was built without a drive` / `Vehicle::set_brake: the car was built without
brakes`

- **Means:** a car was asked for a part it does not have (`ModelOptions`, task
  8.3), or connected twice: its drive and brakes belong to one simulator. An
  anti-roll bar without drop links acts between the two uprights, and a
  solid axle has one, so the bar would do nothing. `SuspensionModel::Simple`
  asks for simple corners that have a linkage's wheel rate and unsprung mass,
  which a solid axle's wheels, a wheel rate that falls with the travel, or an
  unsprung mass below the wheel's do not allow.
- **What to do:** give the specification what the options ask for
  (`VehicleTemplate::powertrain`, `brake_system`), or choose other options;
  connect once, after making the simulator; give a solid axle's bar drop
  links.

### MBD-V013

`<build_vehicle, build_linkage_corner, ...>: a <camber, toe, pushrod>
adjustment (shims.<...>) is for <the suspensions that have it>` /
`Vehicle::assemble: the car's linkages do not close with its setup's lengths
(AxleShims): <the assembly's report>` / `Vehicle::settle: the car does not
settle: <the statics' report>` / `solve_setup: setup.<target>: the <front, rear>
axle's suspension has no adjustment for it` / `solve_setup: setup.adjuster_<axle>
asks for the pushrods, which the <axle> axle does not have` / `solve_setup: the
targets depend on each other: <m> targets, of which <k> can be met
independently` / `solve_setup: the targets are not met after <n> iterations:
<target> <value> for <target's value>; ...` / `solve_setup: the targets cannot be
approached further: ...`

- **Means:** an adjustment or a setup target that the car cannot have (task 8.4,
  `docs/setup.md`): its suspension has no such adjuster, the lengths asked for
  do not let its linkage close, or the targets contradict each other or are
  out of reach (a camber the arms do not allow, a cross weight that lifts a
  wheel).
- **What to do:** for an adjuster, see the table in `docs/setup.md`. For targets
  out of reach, the message gives each target's nearest value: compare it
  with what was asked, and remember that toe is positive towards the car's
  centre line and camber when the wheel's top leans away from it. For targets
  that depend on each other, leave one out, or check the ride height points.

### MBD-V014

`<corner>: the wheel rate at a travel of <z> mm is <k> N/m: the spring does not
hold the corner there` / `<corner>: the wheel rate falls in bump, from <k> to <k>
N/m over 20 mm` (a warning of `diagnose`)

- **Means:** the tyre load that holds the corner (by virtual work) falls as the
  wheel rises, or rises much less than at the design position: the motion
  ratio falls faster than the spring's force rises, usually a rocker or an
  inclined spring whose lever shortens in bump. The car may still stand, on
  its tyres' sideways hold (task 8.3's example pushrod did).
- **What to do:** look at the spring's and the pushrod's levers (the angles in
  the same report); a lever that grows in bump needs its point on the other
  side of the pivot. A rate that falls on purpose is no fault.

### MBD-V015

`the model has <n> degrees of freedom where its suspensions and its steering
give <m>` (a warning of `diagnose`)

- **Means:** the built model's freedoms are not 6 for the chassis, a travel and
  a spin for each wheel, and the steering column's: a corner whose links do
  not determine its motion (two links in one line), or determine it twice.
- **What to do:** look at the corner's hardpoints for points that coincide or
  links that are parallel and should not be.

### MBD-V016

`<corner>: <the one> to <the other>: <angle> degrees: near a toggle` / `<corner>: a
body of the corner turns by <w> rad per metre of wheel travel` / `<corner>: the
corner does not move to a wheel travel of <z> mm: <why>` (warnings of `diagnose`)

- **Means:** two parts of a corner are so nearly in line that the one hardly
  turns the other any more, or the corner's travel ends within 20 mm of its
  design position.
- **What to do:** check the points named; a pushrod's and a spring's line
  should be well across their levers.

### MBD-V017

`<corner>: carries <F> N at rest and a sprung mass of <m> kg: the car does not
stand on this wheel` (a warning of `diagnose`)

- **Means:** the centre of mass is so far out, or the setup such, that a wheel
  is not loaded at rest.
- **What to do:** check the chassis's centre of mass, the lumped masses and the
  spring seats.

## I: files

Model files (`docs/model-files.md`), vehicle files and parameter sets
(`docs/vehicle-files.md`), and the files a vehicle file names. Every message
names its place in the file, as a path from the top:
`bodies[2].x_pj.quaternion` is the quaternion of the third body's parent-side
joint frame (lists count from 0). `(at <place> in the file)` after a message
says where the file gave what the message is about.

### MBD-I001

`cannot write the <model, vehicle, parameter set> file <path>` / `cannot read
the <model, vehicle, parameter set> file <path>`

- **Means:** the file could not be opened: the folder does not exist, the
  name is wrong, or the file is open elsewhere or protected.
- **What to do:** check the path; when writing, that the folder exists.

### MBD-I002

`not valid JSON: <the parser's message, with the line and column>`

- **Means:** the text is not JSON: a missing comma or bracket, a comment, a
  trailing comma, single quotes.
- **What to do:** fix the text at the line and column given.

### MBD-I003

`the file: not a <model, vehicle, parameter set> file: it must begin with
"format": "multibody <model, vehicle, parameter set>"` /
`version: this program reads version 1; the file has <...>` /
`units: this program reads SI units (m, kg, s, rad, N), "units": "SI"`

- **Means:** the file is JSON but not a model file this program reads: it
  lacks the format's name, is of another version, or states other units.
- **What to do:** a model file starts with `"format": "multibody model"` and
  `"version": 1`; values are in SI units.

### MBD-I004

`<place>: unknown key '<key>'; the keys here are <keys>` / `<place>: unknown
key '<key>'; the nearest here is '<key>'; the keys here are <keys>` (vehicle
files) /
`the key '<key>' is given twice in one object`

- **Means:** a key the format does not have at that place, usually a
  misspelling, or a key written twice. Neither is ignored: a misspelt
  setting would otherwise leave its default in place without a word.
- **What to do:** use one of the keys listed, once.

### MBD-I005

`<place>: the key '<key>' is missing` / `<place>: the key '<key>' is missing
(or '<other>' in its place)`

- **Means:** a key without a default is not given: a body's `parent`,
  `joint` or `inertia.mass`, an entry's `type`, a marker's `body`, and the
  like. In a vehicle file: a value that this car uses, which is never taken
  from the template's defaults, some other car's.
- **What to do:** add it (`docs/model-files.md` lists what each entry needs,
  `docs/vehicle-files.md` what a vehicle file may leave out).

### MBD-I006

`<place>: expected <what>, found <what was there>` / `<place>: there is no
body <n> (...)` / `<place>: a rotation's quaternion must have unit length;
its length is <n>` / `<place>: a curve is either a table (x, y) or a line
(slope, offset)` / `<place>: expected a list of <n>, found one of <m>`

- **Means:** a value of the wrong kind (a text where a number belongs, two
  numbers where three do), a body that does not exist, a quaternion further
  than 1e-6 from unit length, or a curve given both ways.
- **What to do:** correct the value at the place named. A quaternion within
  1e-6 of unit length is normalised; one written by the program is kept
  exactly.

### MBD-I007

`<place>: unknown joint '<name>'; the joints are <names>` / `<place>: unknown
constraint type '<type>'; the types are <types>` (and the same for force
elements, joint forces and a vehicle file's tyres)

- **Means:** a joint or a type the format does not know.
- **What to do:** use one of the names listed. A file names joints by their
  kind (`revolute`) and everything else by its class or function in C++ and
  Python (`Bushing`, `revolute_closure`).

### MBD-I008

`<place>: <what> cannot be written to a file`

- **Means:** the system holds something a file cannot: a force written as
  code (`UserForce`), a time function given as code (a constraint's `s` or
  a distance's length that is not a constant), or an element, constraint or
  joint the format does not know (the vehicle layer's, or one written in
  C++). The file is not written, rather than written without it.
- **What to do:** write the model without it and add it in code after
  loading, or give the time function as a constant.
- **In a vehicle file:** a tyre model written in C++, a value outside its
  parameter's range (a file with it could not be read back), a name that is
  not UTF-8 text; in a parameter set, a path given twice. Correct the value, or set the
  tyre in code after loading.

### MBD-I009

`<place>: must be positive; it is <x>` (or: must not be negative, must be from
0 to 1, must be above 0 and at most 1, must be finite, a direction must not
be zero, `'<name>' is not one of <names>`) / `<place>: the left wheel's centre
must be on the left ...` / `<place>: must be above <key>` / `<place>: the curve
is zero everywhere; leave the key out for none` / `<place>: expected <n> rows,
one for each point of the grid, found <m>`, and the like

- **Means:** a value of a vehicle file is of the right kind, but outside its
  range, not one of its names, or does not fit with another value: a wheel
  centre on the wrong side (Y points left), a redline below the peak, a
  trailing arm that is steered, a spring curve that does not rise.
- **What to do:** correct the value at the place named; the schema
  (`docs/schema/vehicle.schema.json`) gives each key's range.

### MBD-I010

`<place>: has no effect beside '<key>', which takes its place: give one of
them` / `<place>: has no effect without '<key>'` / `<place>: has no effect on a
simple corner, whose spring and damper are straight (k_spring, c_damper)`

- **Means:** a vehicle file gives a value that the car would not use:
  `k_spring` beside `spring_curve`, `CdA` beside `aero_map`, a stop without its
  travel, a damper curve on a simple corner. It is refused, not ignored.
- **What to do:** leave out the one that is not meant.

### MBD-I011

`<file>: <SECTION>.<KEY>: not a key of a Magic Formula tyre; the nearest is
'<KEY>'`

- **Means:** a .tir file named in a vehicle file has a key that neither the
  tyre nor any .tir file this program knows has, probably a misspelling,
  whose coefficient would stay at its default.
- **What to do:** correct the key, or remove the line if it is a key of
  another program's. `read_tir` on its own lists such keys in
  `TirFile::ignored` instead.

### MBD-I020

`read_tir: cannot open "<path>"`

- **Means:** the tyre property file (.tir, `mbd/io/tir_file.hpp`) could not be
  opened.
- **What to do:** check the path and that the file is readable.

### MBD-I021

`<file>, line <n>: <quantity> is in '<unit>'; only SI units are read`

- **Means:** the file's [UNITS] gives a unit other than meter, newton,
  radians, kg, second or pascal. The reader does not convert units.
- **What to do:** convert the file to SI (most .tir files are already).

### MBD-I022

`<file>, line <n>: FITTYP <value> is not a Magic Formula this tyre evaluates`

- **Means:** FITTYP names a Magic Formula version other than MF 5.2 (6 or
  21) and MF 6.1 (61 or 62), such as an older MF 5.0 or a Fiala file.
- **What to do:** use a file of a version the tyre evaluates.

### MBD-I023

`<file>: FNOMIN is missing`, `UNLOADED_RADIUS is missing` or `FITTYP is missing`

- **Means:** a parameter without a default is not in the file: the nominal
  load, the unloaded radius, or the version (FITTYP, or Adams's
  PROPERTY_FILE_FORMAT 'PAC2002', 'MF_05', 'MF_61' or 'MF_62').
- **What to do:** add it.

### MBD-I024

`<file>, line <n>: <KEY> = '<value>' is not a number`, `a section header without ']'` or `TYRESIDE = '<value>' is not 'LEFT' or 'RIGHT'`

- **Means:** a line of the file could not be read.
- **What to do:** correct the line the message names.

### MBD-I030

`cannot read the file <path>`

- **Means:** a table file, or a file that a vehicle file names, could not be
  opened. Names are relative to the vehicle file's folder.
- **What to do:** check the name and the folder.

### MBD-I031

`<file>, line <n>: not a table this program reads: the first line must be "#
multibody table, version 1"` / `<file>: the file is empty: ...`

- **Means:** the file is not a table file (`docs/vehicle-files.md`), or of
  another version.
- **What to do:** put that line first.

### MBD-I032

`<file>, line <n>: unknown column '<name>'; the columns here are <names>` /
`the heading '<text>' must be a column's name and its unit in brackets` / `the
column '<name>' is in '<unit>'; its units here are <units>` / `the column
'<name>' is given twice` / `is missing` / `<file>: the line of column headings
is missing`

- **Means:** a table's headings are not those of the curve or map it is used
  for: another quantity's table, a misspelling, a unit the quantity does not
  have.
- **What to do:** correct the heading; the message lists the columns.

### MBD-I033

`<file>, line <n>: <m> values for <k> columns` / `<file>, line <n>: <column>:
'<text>' is not a number (decimals are written with a point)` / `<file>: the
table has no rows`

- **Means:** a row of a table could not be read. Decimal commas are the usual
  cause: with commas between the columns they give too many values.
- **What to do:** correct the line; write decimals with a point.

### MBD-I034

`<file>, line <n>: the point (<values>) is given before, on line <m>` /
`<file>: the rows must give every combination of the variables' values (<n>
points); <m> are missing, the first (<values>)`

- **Means:** an aerodynamic map's rows are not a grid of its variables'
  values, each combination once.
- **What to do:** add or remove the rows named. A value that should be the
  same in several rows must be written the same.

## P: the Python interface

In Python the engine's errors, whatever their area, raise `multibody.MbdError`
(a `RuntimeError`) with the message unchanged and its code in `.code`, and its
warnings are Python warnings of class `multibody.MbdWarning`, so that Python's
warning filters apply to them (`warnings.simplefilter("error",
multibody.MbdWarning)` turns them into errors). The codes below are the
interface's own: checks on values typed in Python that the C++ engine would
take without question.

### MBD-P001

`<what> has <n> entries; the value given has <m>` (for example `Simulator.q has 1 entries; the value given has 2`)

- **Means:** a state vector (`Simulator.q`, `v`, `x`, `tau`) or an argument
  (`Simulator.acceleration`) was given with a size other than the model's.
  Assigning it would have resized the simulator's state.
- **What to do:** `model.nq` and `model.nv` give the sizes; a joint with a
  quaternion has 4 coordinates for 3 velocities. To set one entry, write it
  in place: `sim.q[0] = 0.3`.

### MBD-P002

`a rotation matrix must be orthonormal with determinant +1; |R^T R - I| = <e>, det R = <d>`

- **Means:** a matrix given as a rotation (`Transform3(R, p)`,
  `Transform3.from_rotation`, `Transform3.rotation = R`) is not one, to 1e-9:
  a typing error, rounded entries, or a reflection (determinant -1).
- **What to do:** build rotations from an axis and an angle
  (`Transform3.from_axis_angle`) or from a quaternion, or orthonormalize the
  matrix first.

### MBD-P003

`a quaternion [w, x, y, z] must have unit length; its length is <n>`

- **Means:** a quaternion given to `Transform3.from_quaternion` or
  `Transform3.quaternion` is not of unit length to 1e-6. Within that it is
  normalized; farther off it is more likely a mistake (the order is
  [w, x, y, z], the scalar first) than rounding.

### MBD-P004

`a rotation axis must not be zero`

- **Means:** `Transform3.from_axis_angle` was given the axis [0, 0, 0].

### MBD-P005

`BodyForces used after its user force returned; add the forces during the call`

- **Means:** a `UserForce`'s function kept the `forces` object it was given
  and used it later. It is valid only during the call: the forces it wrote
  into belong to that evaluation.
- **What to do:** add every load inside the function.

### MBD-P006

`BodyForces: no body <b>; the model has <n> bodies, ground included`

- **Means:** a `UserForce`'s function added a load to a body index the model
  does not have.
- **What to do:** use the indices `add_body` returned; 0 is the ground.

### MBD-P007

`a StateElement written in Python must define <method>()`

- **Means:** a Python subclass of `StateElement` lacks one of the methods the
  integrator calls: `name()`, `size()`, `initial_states(x)` or
  `rates(sim, t, x, x_dot)`. (`begin_evaluation` and `end_step` are
  optional.)
- **What to do:** define it; and call `super().__init__()` in the subclass's
  `__init__`, or pybind11 refuses the object.

### MBD-P008

`no body is named '<name>'; the bodies are '<name>', ...`

- **Means:** `Model.body(name)`, or `add_body` with its parent given by
  name, was given a name no body has. The ground is named `ground`; a body
  added without a name has the name `''`.
- **What to do:** check the spelling against the list in the message, or
  give the body's index (`add_body` returns it).

### MBD-P009

`<n> bodies are named '<name>' (<indices>); give the index instead`

- **Means:** a body was asked for by a name that several bodies share. The
  model allows it (names are for messages), so a name cannot say which.
- **What to do:** give the index, or name the bodies apart.

### MBD-P010

`<class> has no setting '<name>'; its settings are <names>`

- **Means:** a settings class (`StaticOptions`, `StepControl`,
  `SpringDamperParams` and the others) was built with a keyword that is not
  one of its settings: usually a misspelling, which would otherwise leave the
  default in place without a word.
- **What to do:** use a name from the list in the message; `repr()` of the
  class's default object lists them with their defaults.

### MBD-P011

`multibody's compiled module (<file>) is older than its Python files (<what is missing>); install the package again`

- **Means:** `import multibody` found Python files that name a class or
  function its compiled module `multibody._mbd` does not have. An editable
  install (`pip install -e`) reads the Python files from the repository but
  keeps the compiled module of its last install, so after a change to the
  bindings the two disagree until the next install.
- **What to do:** install again (`docs/python.md`, "After a change"; on the
  author's laptop step 4 of the steps there).

### MBD-P012

`results as tables need pandas (...)` / `Parquet needs pyarrow (pip install pyarrow)`

- **Means:** `multibody.dataframe()`, `write_results()` or `read_results()`
  was called where pandas is not installed, or a Parquet file was asked for
  where pyarrow is not. The rest of the package needs neither.
- **What to do:** install them (`pip install pandas pyarrow`, or the
  package's extra `pip install -e ".[results]"`; with conda, `conda install
  pandas pyarrow`).

### MBD-P013

`the run has <n> values of <q or v> per sample; the model <m>: it is not this model's run` /
`the motion has <n> values of q per sample (...); the model <m>: it is not this model's motion` /
`the table has no column q[<k>]; a table of one level needs the columns q[0] to q[<n>]`

- **Means:** `dataframe(run, sim)` or `replay(system, motion)` was given a
  run, a table or arrays from another model than the one given with it, or
  a table of one level without the columns `q[0]`, `q[1]`, ... that name a
  model's coordinates.
- **What to do:** give the model (simulator, system) that made the run; a
  table written by a C++ program names its columns `q[0]` to `q[n-1]`.

### MBD-P014

`a results file ends in .parquet or .csv; '<path>' does not`

- **Means:** `write_results()` or `read_results()` chooses the format by the
  file's ending, and this one is neither.
- **What to do:** end the name in `.parquet` or `.csv`.

### MBD-P015

`viewing needs Rerun (...)`

- **Means:** `multibody.replay()` or `plot()` was called where Rerun's
  package, rerun-sdk, is not installed. The rest of the package does not
  need it.
- **What to do:** install it (`pip install rerun-sdk`, or the package's
  extra `pip install -e ".[view]"`; with conda, `conda install rerun-sdk`).

### MBD-P016

`the Rerun viewer opens in a window of its own: showing it in the notebook needs rerun-notebook at Rerun's version (...)` (warning)

- **Means:** `multibody.replay()` or `plot()` was called in a notebook
  where Rerun's notebook package, `rerun-notebook`, is not installed, so
  the viewer opened in a window instead of below the cell (D59).
- **What to do:** install it at the version the message gives, which is
  Rerun's own (`pip install rerun-notebook==0.43.0` for Rerun 0.43.0; it is
  on PyPI only, not on conda-forge), or the package's extra `pip install -e
  ".[notebooks]"`. Then restart the notebook's kernel. To keep the window,
  pass `spawn=True`, which gives no warning.

### MBD-P017

`ParameterVector: there is no parameter` / `'<path>' is given twice` / `an empty
tuple of paths` / `'<path>' is a point; give one of its components (.x, .y, .z)`
/ `'<path>' is not a number` / `'<path>' is infinite (none) in this car; give it
a value to start from` / `the bounds of <path>, <bounds>, are not a lower and an
upper one` / `the car's value of <path>, <x>, is outside its bounds <bounds>` /
`the scale of <path>, <x>, is not a positive number` / `a scale is given for
<path>, which is not one of the parameters` / `a vector of <n> numbers is needed;
its shape is <shape>` / `the vector holds a number that is not finite`

- **Means:** a `ParameterVector` (task 8.7, `docs/python.md`) was given
  something that cannot be a vector of a car's numbers, or a vector of another
  length or with a NaN or an infinity in it (an optimiser that has diverged).
- **What to do:** give each path once, a number's or a point's component, with
  bounds around the car's own value; a stop or a knee that the car has not
  (`inf`) needs a value first (`car["front_axle.bump_travel"] = 0.05`).

### MBD-P018

`the simulator is of another system than the one the vehicle was built in` / `the
powertrain is not connected to this simulator (Vehicle.connect)` / `'<name>' is
not a corner: FL, FR, RL or RR`

- **Means:** a `Vehicle`'s method, or a function of a simulator and a vehicle,
  was given a simulator made from another `System` than the one the car was
  built in: its bodies are not the car's. Or a powertrain was asked for its
  engine's speed in a simulator it was not connected to.
- **What to do:** make the simulator from the system given to
  `build_vehicle`, and connect the car to it.
