# How to work with a car's specification

Load a car from its file, look it over, change it by the paths of its
parameters, set it up, model it more simply, save it, and do the same from
Python, with an optimiser (Phase 8, tasks 8.1 to 8.7). Every example is
compiled or run, its result checked against a hand calculation, in
`tests/howto/test_howto_cars.cpp` and `python/tests/test_howto_cars.py`, and
this page quotes that code exactly (task H.6). What lies behind it:
[the data model](../../vehicle-data.md), [vehicle files](../../vehicle-files.md),
[the setup](../../setup.md), [the Python interface](../../python.md). The
subsystems' own guide is [Vehicles](vehicles.md).

The C++ examples use `using namespace mbd; using namespace mbd::kernel;`.

## Load a car, look it over, drive it

A car is a file, its tables and tyres beside it. Four are in the repository's
`cars/`, whose README says what in them is invented (nearly all of it):

<!-- example: cars-load -->
```cpp
VehicleTemplate spec = io::load_vehicle(cars + "/sedan/sedan.json");   // cars: the repository's folder of cars
const VehicleDiagnostics report = diagnose(spec);   // what the specification makes, before it is run
std::cout << report;                                // its warnings come first
System sys;
Vehicle car = build_vehicle(sys, spec);             // everything the file has: powertrain, brakes, bars, drag
Simulator sim(sys);
car.connect(sim);
car.place(sim);
car.set_speed(sim, 20.0);
sim.run(2.0, 5e-4);
```

`diagnose` builds the car and reports its freedoms against what its
suspensions should give, its masses, every link's length, the angles at which
its parts could toggle, its wheel rates, ride and hop frequencies and damping,
and what differs between its sides. What is probably not meant comes first, as
a warning with its code (MBD-V014 to V017,
[the message catalogue](../messages.md)). A file with a key that is unknown, a
value out of its range, or something missing that the car uses, is refused
with the field's name.

RK4 at 0.5 ms suits these cars with their whole drives; as rolling chassis
(`ModelOptions::rolling_chassis()`) they take 2 ms.

## Change it, by path

Every parameter has a path, the same in C++, in a file, in a message and in
Python: the names that lead to it. A named set of values is an overlay:

<!-- example: cars-parameters -->
```cpp
VehicleTemplate base = io::load_vehicle(cars + "/formula/formula.json");
set_parameter(base, "front_axle.k_spring", 210e3);                  // [N/m], as ParameterInfo says
set_parameter(base, "front_axle.dwb.tierod_inner.z", 0.247);        // a point's component [m]
const Real mass = std::get<Real>(get_parameter(base, "chassis.mass"));

const ParameterSet wet{"wet", {{"front_axle.k_spring", 170e3}, {"rear_axle.k_spring", 160e3}}};
const ParameterSet driver{"a heavier driver", {{"chassis.lumped_masses[0].mass", 82.0}}};
const VehicleTemplate tonight = with_parameter_sets(base, {wet, driver});   // in order; base unchanged

for (const ParameterInfo& p : parameters(base)) {
    if (p.path.find("shims") != std::string::npos) std::cout << p.path << " [" << p.unit << "]\n";
}
```

A path that is not one is refused with the nearest (`'front_axle.k_sprin' is not
a parameter of the vehicle; the nearest is 'front_axle.k_spring'`), and so is a
value of another kind or outside its range (MBD-V009). Curves have paths too
(`get_curve`, `set_curve`). Sets can be files (`io::load_parameter_set`).

Hardpoints are the left corner's, in the vehicle frame (X forward, Y left, Z up,
the origin on the ground below the middle of the front axle); the right corner
is their mirror image unless it is given a table of its own
([left and right](../../vehicle-data.md#left-and-right)).

## Set it up

A car's targets are in its specification: ride heights, the cross weight, camber
and toe. `solve_setup` finds the lengths of the adjustments its hardware has
(shims, tie rods, pushrods, spring seats, the bars' links) that meet them, on a
setup pad: the steering clamped, the tyres on slip plates, the bars
disconnected:

<!-- example: cars-setup -->
```cpp
VehicleTemplate spec = io::load_vehicle(cars + "/sports_car/sports_car.json");
spec.setup.camber_front = -0.035;      // [rad], the top towards the car; its file has the other targets
SetupReport report;
const VehicleTemplate ready = solve_setup(spec, &report);   // the same car, its shims and seats found
std::cout << report;

System sys;
const Vehicle car = build_vehicle(sys, ready, ModelOptions::rolling_chassis());
Simulator sim(sys);
car.place(sim);                        // assembled with its lengths and settled: at its targets
const SetupState state = measure_setup(sim, car);
```

The report names each target and how it was met, and each adjustment. What
cannot be met (a target without its adjuster, or two that contradict each
other) is an error that says so (MBD-V013).

## Model it more simply

What is built is chosen beside the specification, not in it. A part can be left
out, or an axle's linkages and tyres replaced by simple ones derived from them:

<!-- example: cars-fidelity -->
```cpp
const VehicleTemplate spec = io::load_vehicle(cars + "/sports_car/sports_car.json");
ModelOptions options;
options.suspension = {SuspensionModel::Simple, SuspensionModel::Simple};   // derived from the linkages
options.tyres = {TyreFidelity::Linear, TyreFidelity::Linear};              // derived from the Magic Formula
options.drive = DriveModel::None;
System sys;
Vehicle car = build_vehicle(sys, spec, options);   // car.spec: what was built
```

The simple corner's spring is the linkage's wheel rate and the car's mass,
centre of mass and inertia are kept; what it cannot do is in
[simpler models of a car](../../vehicle-data.md#simpler-models-of-a-car).

## Save it

<!-- example: cars-save -->
```cpp
VehicleTemplate spec = VehicleTemplate::SportsCar();   // a preset, or a car built field by field
spec.name = "my car";
spec.front_axle.damper_curve = Curve::table({-1.0, 0.0, 1.0}, {-2000.0, 0.0, 3000.0});
io::save_vehicle(spec, path);
const VehicleTemplate again = io::load_vehicle(path);   // the same car, to the last digit
```

The file has everything of the car, its curves and its tyres' coefficients in
it. Written by hand it can name tables and `.tir` files beside it, and an
editor that knows `docs/schema/vehicle.schema.json` completes its keys.

## From Python

The same car, the same paths, like a dict:

<!-- example: cars-python -->
```python
car = mbd.load_vehicle(cars / "sports_car" / "sports_car.json")     # cars: the repository's folder of cars
car["chassis.lumped_masses[0].mass"] = 100.0                        # a heavier driver
car["front_axle.dwb.tierod_inner.z"] += 0.002
print(mbd.diagnose(car))

system = mbd.System()
vehicle = mbd.build_vehicle(system, car)
sim = mbd.Simulator(system)
vehicle.connect(sim)
vehicle.place(sim)
vehicle.set_speed(sim, 10.0)                                        # in first gear
vehicle.set_throttle(0.3)
sim.run(1.0, 5e-4)
print(vehicle.speed(sim), [c.tire.get_vertical_force() for c in vehicle.corners])
```

A point is read as an array that cannot be written by its elements, because it
is a copy: write the component's path. `car.with_values({...})` gives a changed
copy, and `mbd.parameter_table(a, b, differing=True)` two cars side by side.
`vehicle.powertrain`, `vehicle.brakes` and `vehicle.corners[i].tire` hold what
the car's parts last did.

## Give its parameters to an optimiser

`ParameterVector` makes a vector of some of a car's numbers, scaled by their
bounds, and a new car of any vector; any optimiser takes it. Here SciPy's least
squares finds the spring for a ride frequency:

<!-- example: cars-optimise -->
```python
from scipy.optimize import least_squares

vector = mbd.ParameterVector(car, {"front_axle.k_spring": (15e3, 90e3)})   # a path and its bounds; more as needed

def miss(x):
    corner = mbd.diagnose(vector.car(x)).corners[0]                        # a new car each time
    return [corner.ride_frequency - 1.5]                                   # [Hz]

found = least_squares(miss, vector.x0, bounds=np.array(vector.bounds).T, xtol=1e-14, ftol=1e-14, gtol=1e-14)
best = vector.car(found.x)
print(vector.values(found.x))
```

A tuple of paths in place of one is one number that all of them take (both
sides' shims). A trial that cannot be built raises `MbdError`: an objective that
should survive it catches it and returns a large cost. The notebook
`python/notebooks/car.ipynb` goes further: springs, a tie rod without bump
steer, a setup, a drive.
