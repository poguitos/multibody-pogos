# Help

How to use the program, what its messages mean, and how to find out what went
wrong. This folder grows with the program (plan, documentation track H): each
task that adds or changes a message, an option or a behaviour updates it.

## Getting started

- **Build and test:** [README](../../README.md#building-and-testing). One
  compiler at a time, through `scripts\build.ps1`.
- **What the program is made of:** [README, layout](../../README.md#layout).

## Concepts

- [Conventions](../conventions.md): units, frames and transforms, bodies,
  joints and their coordinates, constraints, axes, signs, naming.
- [The multibody kernel](../kernel.md): spatial vectors, joint models, Model
  and Data, the recursive algorithms, constraints, the constrained solve, the
  simulator, initial-condition assembly, static equilibrium, linearisation,
  the checks and `validate()`.
- [The integrators, verified](../integrators.md): each integrator's order,
  energy over long runs and cost for a given accuracy, measured on six
  models from an oscillator to the sedan, and what each is cheapest for.
- [The Python interface](../python.md): building it, its conventions (the
  C++ names, the state as views, errors and warnings with their codes),
  what is bound, and Python code the engine calls back. Its notebooks
  (`python/notebooks/`: a pendulum, a four-bar linkage, a quarter car) are
  worked examples, each checked against closed forms.

## How-to guides

Written at each phase's gate (task H.6); every example in them is compiled
and run as a test (`tests/howto/`; the Python examples in
`python/tests/test_howto.py`), and a test checks that the guide quotes that
code exactly:

- [Forces and drives](howto/forces-and-drives.md) (Phase 3): springs,
  dampers and stops between two points, a spring, damper, friction or limit
  on a joint, other connectors, a joint driven along a prescribed motion.
- [Analyses](howto/analyses.md) (Phase 3): initial conditions made
  consistent with coordinates held, static equilibrium, kinematics along a
  driving parameter (motion ratios), natural frequencies and damping.
- [Outputs, contact, events and checks](howto/outputs-contact-events.md)
  (Phase 3): joint reactions and constraint forces, recorded channels,
  contact with a plane, actions when a function crosses zero, `validate()`,
  `describe()`, the step trace and the state dump.
- [Time integration](howto/time-integration.md) (Phase 4): run with a fixed
  step or to a tolerance, a stiff model, real time, states of your own
  (actuators, lags) and multirate, a closed mechanism and its drift channel.
- [Checking a model](howto/checking-a-model.md) (Phase 5): the constraints
  that contradict each other, named; where a mode's energy is; static
  equilibrium of parts that differ greatly in stiffness. What the program's
  results have been checked against: [the validation report](../validation.md).
- [The Python interface](howto/python.md) (Phase 6): a model built and run
  from Python, its rest and its modes, a force written in Python, a model
  and a run saved and read back, a run played back in Rerun, the engine's
  errors and warnings caught.
- [Vehicles](howto/vehicles.md) (Phase 7): a car built from its template,
  a driver put in it and its mass report read; a corner analysed alone;
  brakes, a powertrain and aerodynamics from a map, each checked against a
  hand calculation.
- [Cars](howto/cars.md) (Phase 8): a car from its file, looked over and driven;
  its parameters by path; its setup solved; a simpler model of it; saved; and
  from Python, with an optimiser.

By task, with the tests as further worked examples:

| To do this | See |
|---|---|
| Build a mechanism with loops | `tests/kernel/test_kernel_constrained.cpp` (four-bar), `tests/kernel/test_kernel_validate.cpp` |
| Simulate it | [Guide](howto/time-integration.md#run-with-a-fixed-step); `tests/kernel/test_kernel_simulator.cpp`, `tests/kernel/test_kernel_joints_physics.cpp` |
| Simulate a stiff model (very stiff springs, bushings, contact; tyres at low speed) at long steps, or to a tight tolerance; choose an integrator | [Guide](howto/time-integration.md#a-stiff-model); [the kernel, forces and simulation](../kernel.md#forces-and-simulation) (integrators, and the table for choosing one); [the integrators, verified](../integrators.md) (what each costs for a given accuracy, measured); `Integrator::GeneralizedAlpha`, `Integrator::RadauIIA`, `Integrator::SDIRK4`, `Integrator::LinearlyImplicitEuler` (real time), `implicit_control`; `tests/kernel/test_kernel_integrators.cpp` |
| Simulate to a tolerance instead of a fixed step, see the steps taken, read the state between steps | [Guide](howto/time-integration.md#run-to-a-tolerance); [the kernel, forces and simulation](../kernel.md#forces-and-simulation) (integrators); `Integrator::DormandPrince`, `step_control`, `integrator_stats()`, `interpolate()`; `tests/kernel/test_kernel_integrators.cpp` |
| Add states of your own (an actuator lag, a controller) integrated with the bodies | [Guide](howto/time-integration.md#states-of-your-own); [the kernel, forces and simulation](../kernel.md#forces-and-simulation); `StateElement`, `sim.attach()`; `tests/kernel/test_kernel_states.cpp` |
| Stop at the moment something happens (an impact, a threshold) and act on it | [Guide](howto/outputs-contact-events.md#act-when-something-happens); [The kernel, events](../kernel.md#events); `Simulator::events`; `tests/kernel/test_kernel_events.cpp` |
| Natural frequencies, damping and mode shapes about an equilibrium | [Guide](howto/analyses.md#natural-frequencies-damping-and-mode-shapes); [The kernel, linearisation](../kernel.md#linearisation); `linearize(sim)`; `tests/kernel/test_kernel_linearization.cpp`, `tests/test_quarter_car.cpp` |
| Find the static equilibrium (a vehicle settled on its tyres), with its loads | [Guide](howto/analyses.md#find-the-static-equilibrium); [The kernel, static equilibrium](../kernel.md#static-equilibrium); `static_equilibrium(sim)`; `tests/kernel/test_kernel_statics.cpp`, `tests/vehicle/test_vehicle_statics.cpp` |
| Find which constraints contradict each other when a mechanism will not close | [Guide](howto/checking-a-model.md#find-the-constraints-that-contradict-each-other); `AssemblyReport::conflicting_equations`, MBD-K062, MBD-K051; `tests/kernel/test_kernel_assembly.cpp` |
| See which parts carry a mode's energy | [Guide](howto/checking-a-model.md#see-where-a-modes-energy-is); `Mode::energy_fraction`; `tests/kernel/test_kernel_linearization.cpp` |
| Settle a model with very stiff and very soft parts (bushings and tyres) | [Guide](howto/checking-a-model.md#settle-a-model-whose-parts-differ-greatly-in-stiffness); `StaticOptions`, MBD-K072, MBD-K073; `tests/kernel/test_kernel_statics.cpp`, `tests/kernel/test_kernel_hmmwv.cpp` |
| Make initial positions and velocities satisfy the constraints, holding some coordinates | [Guide](howto/analyses.md#make-the-initial-conditions-consistent); [The kernel, initial conditions](../kernel.md#initial-conditions); `assemble(sim, options)`; `tests/kernel/test_kernel_assembly.cpp`, `tests/vehicle/test_vehicle_assembly.cpp` |
| Drive a joint along a prescribed motion | [Guide](howto/forces-and-drives.md#drive-a-joint-along-a-prescribed-motion); `tests/kernel/test_kernel_simulator.cpp` (driven pendulum) |
| Drive a point along a path | [Guide](howto/forces-and-drives.md#drive-a-joint-along-a-prescribed-motion); `tests/kernel/test_kernel_simulator.cpp` (point driven along a circle) |
| Velocities and accelerations of a mechanism along its motion (motion ratios) | [Guide](howto/analyses.md#solve-a-mechanism-along-a-driving-parameter); `Kinematics::velocities()`, `accelerations()`; `tests/test_suspension_kinematics.cpp` |
| Add a spring or damper with a tabulated curve, preload or stops | [Guide](howto/forces-and-drives.md#a-spring-damper-between-two-points); `tests/forces/test_force_library.cpp` |
| Add a torsion spring, friction or a limit stop on a joint | [Guide](howto/forces-and-drives.md#a-spring-damper-friction-or-limit-on-a-joint); `tests/forces/test_force_library.cpp` (`JointCoordinateForce`) |
| Add a bushing, a rotational spring between bodies, or a force of your own | [Guide](howto/forces-and-drives.md#a-spring-damper-friction-or-limit-on-a-joint); `tests/forces/test_force_connectors.cpp` |
| Give a bushing's curve by its shape (linear range, progressive end, stop); add a damper on a top mount (a Maxwell element) or a bushing with Bouc-Wen hysteresis; drive an element through a sine on a virtual dyno | [The kernel, hysteresis](../kernel.md#forces-and-simulation); `Curve::bushing`, `MaxwellDamper`, `BoucWenBushing`, `run_damper_dyno`; `tests/forces/test_hysteresis.cpp` |
| Choose a suspension (double wishbone, McPherson, five-link, trailing arm, solid axle), a coil-over or a pushrod, damper curves, stops, top mounts, an anti-roll bar on drop links; analyse a corner alone | [Suspensions](../suspensions.md); `AxleConfig`, `build_corner_rig`; `tests/vehicle/test_suspensions.cpp` |
| Give a car a powertrain: an engine with its own speed and map (or an electric motor), a torque converter or clutch, a gearbox with shift time, open, locked or limited-slip differentials, compliant half-shafts with a hysteretic isolator | [Powertrain](../powertrain.md); `Powertrain`, `PowertrainParams`, `EngineMap`; `tests/vehicle/test_powertrain.cpp` |
| Give a car brakes with line pressures that lag the pedal, a proportioning valve, wheel lock and an anti-lock controller | [Brakes](../brakes.md); `BrakeSystem`, `BrakeSystemParams`; `tests/vehicle/test_brakes.cpp` |
| Give a car aerodynamic forces and moments from a map over ride heights, pitch, roll and yaw, with wind | [Aerodynamics](../aerodynamics.md); `AeroMap`, `AeroParams`, `ChassisConfig::aero_map`; `tests/forces/test_aerodynamics.cpp` |
| Give a car's points in the vehicle frame, a right corner unlike the left; address any parameter by path; apply parameter sets; give shims | [The vehicle data model](../vehicle-data.md); `AxleConfig::move_to`, `VehicleTemplate::translate`, `set_parameter`, `with_parameter_sets`; `tests/vehicle/test_parameters.cpp` |
| Build a whole car in one call and drive it: choose how finely its suspension, tyres, drive and brakes are modelled, or leave parts out; place it at rest or rolling, more than once | [Guide](howto/vehicles.md); `build_vehicle`, `ModelOptions`, `Vehicle` (`mbd/vehicle/vehicle.hpp`); `tests/vehicle/test_vehicle_handle.cpp` |
| Keep a car in a file, its curves, aerodynamic map and tyres in files of their own (CSV, .tir); keep a setup as a parameter set's file; have an editor check a car's file while typing | [Vehicle files](../vehicle-files.md); `load_vehicle`, `save_vehicle`, `load_parameter_set`, `read_table`; `docs/schema/vehicle.schema.json`; `tests/vehicle/test_vehicle_files.cpp` |
| Start from a whole car as a file: a sedan, a sports car, a formula car, the HMMWV | `cars/` (`cars/README.md`); `mbd/io/vehicle_file.hpp` |
| Look a car over before running it: freedoms, masses, link lengths, toggle angles, wheel rates, frequencies, left against right, with warnings | `diagnose` (`mbd/vehicle/diagnostics.hpp`); `tests/vehicle/test_diagnostics.cpp` |
| Set a car up: ride heights, cross weight, toe and camber, by spring seats, shims, pushrods and bar links; look at the assembled corners; print what the car stands at | [Setup](../setup.md); `SetupTargets`, `solve_setup`, `measure_setup`, `Vehicle::assemble` (`mbd/vehicle/setup.hpp`); `tests/vehicle/test_setup.cpp` |
| Give the chassis its own centre of mass and inertia tensor, add a driver, fuel or payload; report a car's total mass, centre of mass and its height, inertia, sprung and unsprung mass per corner | [Mass properties](../mass-properties.md); `ChassisConfig::com`, `inertia`, `lumped_masses`, `mass_report`; `tests/vehicle/test_mass_properties.cpp` |
| Steer a car by its rack's travel, its steering wheel's angle or a torque on it, held or as a function of time; gear two joints together | [Suspensions, steering](../suspensions.md#steering); `SteeringConfig::input`, `Vehicle::set_steering`, `steer`, `set_steering_torque`; `JointCoupler`; `tests/vehicle/test_steering_system.cpp` |
| Give a body a wheel on a spin joint, or start a moving vehicle's wheels rolling | `mbd/vehicle/wheel.hpp` (`add_wheel`, `wheel_inertia`, `set_free_rolling`); `Vehicle::set_speed`, `Vehicle::roll_wheels`; [Conventions, the wheel](../conventions.md); `tests/vehicle/test_wheel.cpp` |
| Put a vehicle on a road: level, a ramp, a bump, a kerb, a sine wave, a height map, an ISO 8608 random road, a lap track's banked surface | `mbd/forces/road.hpp`, `mbd/analysis/track_surface.hpp`; `Vehicle::set_road`, a tyre's `road`; `tests/forces/test_road.cpp`, `tests/vehicle/test_vehicle_road.cpp` |
| Make points or spheres touch a plane, with friction | [Guide](howto/outputs-contact-events.md#contact-with-a-plane); [The kernel, contact](../kernel.md#forces-and-simulation); `PlaneContact`; `tests/forces/test_contact.cpp` |
| Read joint reactions, constraint forces and energies | [Guide](howto/outputs-contact-events.md#the-loads-a-joint-carries); `compute_loads(sim)`; `tests/kernel/test_kernel_outputs.cpp` |
| Record channels over a run and write them as CSV | [Guide](howto/outputs-contact-events.md#record-channels-over-a-run); `Recorder`; `tests/kernel/test_kernel_outputs.cpp` |
| Watch how far a closed mechanism drifts from its constraints, and keep it on them | [Guide](howto/time-integration.md#a-closed-mechanism); [the kernel, constraints per integrator](../kernel.md#forces-and-simulation); `constraint_drift()`, `add_drift_channels(recorder, sim)`, `enforce_constraints`, `constraint_tolerance`; `tests/kernel/test_kernel_drift.cpp` |
| Choose how the mass matrix is factorized (along the tree, or dense), or see which one a solve used | [The kernel, constrained dynamics](../kernel.md#constrained-dynamics); `sim.solver().mass_factorization`, `tree_factorization()`; `tests/kernel/test_kernel_sparse.cpp` |
| Check a model before simulating it | [Guide](howto/outputs-contact-events.md#check-a-model-and-find-what-went-wrong); [The kernel, checks](../kernel.md#checks); `validate()` |
| See a model as text: bodies, joints, constraints, forces, counts | [Guide](howto/outputs-contact-events.md#check-a-model-and-find-what-went-wrong); `describe(system)` or `describe(system, q)`; `tests/kernel/test_kernel_debugging.cpp` |
| Record how every step went (projection, residuals, rank, energy, events) and find what went wrong | [Guide](howto/outputs-contact-events.md#check-a-model-and-find-what-went-wrong); `Simulator::trace_steps`, `write_trace(path)`, `dump_state(sim)`; [the kernel, checks](../kernel.md#checks); `tests/kernel/test_kernel_debugging.cpp` |
| Use the engine from Python: build a model, run it, analyse it | [Guide](howto/python.md); [the Python interface](../python.md); the notebooks in `python/notebooks/` (a pendulum, a four-bar, a quarter car, a car from its file) |
| Read and change a car's parameters from Python, give them to an optimiser, build and drive the car | [The Python interface, cars](../python.md#cars-and-their-parameters); `python/notebooks/car.ipynb`; `python/tests/test_vehicle.py` |
| Write a force in Python | [Guide](howto/python.md#write-a-force-in-python); `UserForce`, `sim.force_callback`; `python/tests/test_analyses.py` |
| Save a model to a file, or a run as a table (pandas, Parquet, CSV) | [Guide](howto/python.md#save-a-model-and-a-run); [model files](../model-files.md); `python/tests/test_files.py` |
| Play a run back in three dimensions, or plot channels | [Guide](howto/python.md#play-a-run-back); `mbd.replay`, `mbd.plot`; `python/tests/test_viewer.py` |
| Build and run a vehicle | `tests/vehicle/test_vehicle_template_dynamic.cpp`, `bench/bench_dynamics.cpp` |
| Sweep a suspension through bump travel | `tests/test_suspension_kinematics.cpp` |
| Measure performance | [Performance, task 2.10](../performance.md#task-210-the-sedan-step-5-october-2026) |

## Troubleshooting

[The troubleshooting guide](troubleshooting.md): from symptom to cause to
fix, for builds, models, initial conditions and statics, simulations and slow
runs, with the debugging tools (`validate()`, `describe()`, the step trace,
the state dump) and how to check a new element. Every problem met so far in
the journal has its entry. For a message, start with the code at its front,
in the catalogue below.

## Messages

[The message catalogue](messages.md): every error and warning the program
reports, by its code (`MBD-K001` and so on), with what it means, the usual
causes and what to do.

## Reference

- [The kernel](../kernel.md) and [conventions](../conventions.md).
- [Performance](../performance.md): timings, and how to measure them.
- The API reference generated from the header comments: with Doxygen
  installed, `cmake --build build --target docs` writes it to
  `build/docs/html/index.html`. CI builds it on every push and fails on any
  Doxygen warning (task H.5). The header comments under `include/mbd/` are its
  source.

## How the program came to be

The development record: the [journal](../../documentation/journal/README.md),
the [design decisions](../../documentation/decisions.md) and the
[plan](../../documentation/Master_plan.md).
