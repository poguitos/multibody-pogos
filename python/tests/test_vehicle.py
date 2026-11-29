"""The vehicle layer from Python (plan task 8.7, D83): a car's parameters by
path, its files, the built car, its setup and diagnostics, and parameters as an
optimiser's vector. The engine's numbers are checked in C++; that Python gets
the same ones is in test_parity.py. Here: that what is written is read, that
nothing changes without being told to, and what an optimiser finds against
closed forms."""

import copy
import gc
import math
import pickle
from pathlib import Path

import numpy as np
import pytest

import multibody as mbd

ROOT = Path(__file__).resolve().parents[2]
CARS = ["sedan", "sports_car", "formula", "hmmwv"]
G = mbd.g_accel


def reference_car(name):
    path = ROOT / "cars" / name / f"{name}.json"
    if not path.is_file():
        pytest.skip("the reference cars are in the repository, not in the package")
    return mbd.load_vehicle(path)


def built(car, options=None):
    system = mbd.System()
    vehicle = mbd.build_vehicle(system, car, options or mbd.ModelOptions())
    sim = mbd.Simulator(system)
    vehicle.connect(sim)
    vehicle.place(sim)
    return vehicle, sim


# --- Parameters by path -----------------------------------------------------------

@pytest.mark.parametrize("name", CARS)
def test_every_parameter_reads_and_writes_itself(name):
    car = reference_car(name)
    text = mbd.vehicle_to_json(car)
    infos = car.parameters()
    assert len(car) == len(infos) == len(list(car)) and list(car) == car.keys() == [p.path for p in infos]
    kinds = {mbd.ParameterKind.Number: float, mbd.ParameterKind.Point: np.ndarray, mbd.ParameterKind.Flag: bool,
             mbd.ParameterKind.Choice: str, mbd.ParameterKind.Text: str}
    values = dict(car.items())
    assert list(values) == list(car)
    given = {}
    for p in infos:
        value = car[p.path]
        assert type(value) is kinds[p.kind], p.path
        assert np.array_equal(value, values[p.path]), p.path
        assert p.path in car and repr(p).startswith("ParameterInfo(path='" + p.path + "'")
        if p.kind is mbd.ParameterKind.Point:
            assert value.shape == (3,)
            for i, axis in enumerate("xyz"):
                assert car[f"{p.path}.{axis}"] == value[i] and f"{p.path}.{axis}" in car
        if p.kind is mbd.ParameterKind.Choice:
            assert value in p.choices
        given[p.path] = value
    # Written as read, what is in the file stays as it was: a value left out
    # would be given then (a right table, an optional point), so only those
    # the file has are written.
    import json
    written = json.loads(text)

    def in_file(path):
        node = written
        for key in path.replace("[", ".[").split("."):
            if key.startswith("["):
                node = node[int(key[1:-1])]
            elif key in node:
                node = node[key]
            else:
                return False
        return True
    for path, value in given.items():
        if in_file(path):
            car[path] = value
    assert mbd.vehicle_to_json(car) == text


def test_values_of_each_kind_are_set():
    car = mbd.VehicleTemplate.SportsCar()
    car["front_axle.k_spring"] = 30000            # an int
    assert car["front_axle.k_spring"] == 30000.0
    for number in (np.float64(31000.0), np.float32(32000.0), np.int64(33000)):
        car["front_axle.k_spring"] = number
        assert car["front_axle.k_spring"] == float(number)
    for point in ([0.01, 0.39, 0.26], (0.02, 0.38, 0.27), np.array([0, 1, 2])):
        car["front_axle.dwb.lca_pivot"] = point
        assert np.array_equal(car["front_axle.dwb.lca_pivot"], np.asarray(point, dtype=float))
    car["front_axle.dwb.lca_pivot.z"] += 0.5
    assert np.array_equal(car["front_axle.dwb.lca_pivot"], [0.0, 1.0, 2.5])
    car["front_axle.is_steered"] = np.bool_(False)
    assert car["front_axle.is_steered"] is False
    car["steering.input"] = "WheelAngle"
    assert car["steering.input"] == "WheelAngle"
    car["name"] = "another"
    assert car.name == "another"
    car.update({"front_axle.c_damper": 1234.0, "rear_axle.k_spring": 4321.0})
    assert (car["front_axle.c_damper"], car["rear_axle.k_spring"]) == (1234.0, 4321.0)
    car["front_axle.bump_travel"] = math.inf      # none
    assert math.isinf(car["front_axle.bump_travel"])


def test_a_point_read_is_a_copy_and_says_so():
    # An element of it written would change nothing in the car: refused.
    car = mbd.VehicleTemplate.SportsCar()
    point = car["front_axle.dwb.lca_pivot"]
    with pytest.raises(ValueError):
        point[0] = 1.0
    with pytest.raises(ValueError):
        car["front_axle.dwb.lca_pivot"][2] = 1.0
    changed = point.copy()
    changed[0] = 0.25
    assert car["front_axle.dwb.lca_pivot"][0] != 0.25
    car["front_axle.dwb.lca_pivot"] = changed
    assert car["front_axle.dwb.lca_pivot"][0] == 0.25


@pytest.mark.parametrize("path, value, said", [
    ("front_axle.k_sprin", 1.0, "'front_axle.k_spring'"),
    ("front_axle.k_spring", "stiff", "must be a number"),
    ("front_axle.k_spring", True, "must be a number"),
    ("front_axle.k_spring", [1.0, 2.0, 3.0], "must be a number"),
    ("front_axle.k_spring", [3.0], "a number, a point (three numbers), true or false, or a text"),
    ("front_axle.k_spring", None, "None"),
    ("front_axle.k_spring", {"a": 1}, "front_axle.k_spring"),
    ("front_axle.k_spring", -5.0, "must be positive"),
    ("front_axle.k_spring", math.nan, "must be finite"),
    ("front_axle.dwb.lca_pivot", [1.0, 2.0], "front_axle.dwb.lca_pivot"),
    ("front_axle.dwb.lca_pivot", 1.0, "point"),
    ("front_axle.dwb.lca_pivot.y", [1.0, 2.0, 3.0], "must be a number"),
    ("front_axle.dwb.lca_axis", [0.0, 0.0, 0.0], "direction"),
    ("front_axle.suspension_type", "Multilink", "is not one of"),
    ("front_axle.is_steered", 1.0, "true or false"),
])
def test_refusals_name_the_path_and_change_nothing(path, value, said):
    car = mbd.VehicleTemplate.SportsCar()
    text = mbd.vehicle_to_json(car)
    for attempt in (lambda: car.__setitem__(path, value), lambda: car.update({path: value}),
                    lambda: car.with_values({path: value})):
        with pytest.raises(mbd.MbdError) as e:
            attempt()
        assert e.value.code == "MBD-V009" and said in str(e.value) and path in str(e.value)
    assert mbd.vehicle_to_json(car) == text
    if path not in car:
        with pytest.raises(mbd.MbdError, match="MBD-V009"):
            car[path]


def test_contains():
    car = mbd.VehicleTemplate.SportsCar()
    assert "front_axle.k_spring" in car and "front_axle.dwb.lca_pivot.x" in car
    for path in ("front_axle", "front_axle.k_spring.x", "front_axle.dwb.lca_pivot.w", "front_axle.dwb.lca_pivot.", ""):
        assert path not in car


def test_copies_are_the_callers_own():
    car = reference_car("formula")
    text = mbd.vehicle_to_json(car)
    copies = [car.copy(), copy.copy(car), copy.deepcopy(car), pickle.loads(pickle.dumps(car)),
              car.with_values({}), mbd.vehicle_from_json(text)]
    for other in copies:
        assert mbd.vehicle_to_json(other) == text
        other["front_axle.k_spring"] = 1.0
        other.set_curve("front_axle.damper_curve", mbd.Curve.linear(1.0))
    assert mbd.vehicle_to_json(car) == text
    changed = car.with_values({"front_axle.k_spring": 2.0, "front_axle.dwb.uca_outer.z": 0.45})
    assert changed["front_axle.k_spring"] == 2.0 and changed["front_axle.dwb.uca_outer"][2] == 0.45
    assert mbd.vehicle_to_json(car) == text


def test_curves_have_paths():
    car = reference_car("sedan")
    paths = car.curves()
    assert paths == [f"{a}_axle.{c}" for a in ("front", "rear")
                     for c in ("spring_curve", "damper_curve", "bump_stop", "rebound_stop")] \
        + ["powertrain.engine.full_load", "powertrain.engine.drag"]
    damper = car.curve("front_axle.damper_curve")
    assert damper.table_x() == [-1.0, -0.3, -0.1, 0.0, 0.1, 0.3, 1.0]      # the table's, in m/s
    car.set_curve("front_axle.damper_curve", mbd.Curve.table(damper.table_x(), [1.1 * y for y in damper.table_y()]))
    assert car.curve("front_axle.damper_curve").value(0.3) == 1.1 * 700.0
    assert car.curve("rear_axle.damper_curve").value(0.3) == 700.0
    assert car.curve("front_axle.spring_curve").is_zero()
    with pytest.raises(mbd.MbdError, match="MBD-V009.*front_axle.damper_curve"):
        car.curve("front_axle.damper")
    with pytest.raises(mbd.MbdError, match="MBD-V009"):
        car.set_curve("front_axle.k_spring", damper)


def test_files(tmp_path):
    for name in CARS:
        car = reference_car(name)
        mbd.save_vehicle(car, tmp_path / "car.json")
        assert mbd.vehicle_to_json(mbd.load_vehicle(tmp_path / "car.json")) == mbd.vehicle_to_json(car)
    schema = (ROOT / "docs" / "schema" / "vehicle.schema.json").read_text(encoding="utf-8")
    assert mbd.vehicle_schema() == schema
    with pytest.raises(mbd.MbdError, match="MBD-I"):
        mbd.load_vehicle(tmp_path / "no such car.json")

    wet = mbd.ParameterSet("wet", {"front_axle.k_spring": 30000.0, "front_axle.dwb.lca_pivot": [0.0, 0.4, 0.26]})
    mbd.save_parameter_set(wet, tmp_path / "wet.json")
    again = mbd.load_parameter_set(tmp_path / "wet.json")
    assert again.name == "wet" and list(again.values) == list(wet.values)
    base = mbd.VehicleTemplate.SportsCar()
    softer = mbd.ParameterSet("softer", {"front_axle.k_spring": 28000.0})
    both = mbd.with_parameter_sets(base, [again, softer])
    assert both["front_axle.k_spring"] == 28000.0 and both["front_axle.dwb.lca_pivot"][2] == 0.26
    assert base["front_axle.k_spring"] == 35000.0
    with pytest.raises(mbd.MbdError, match="MBD-V009.*'wrong'"):
        mbd.with_parameter_sets(base, [mbd.ParameterSet("wrong", {"front_axle.k_sprin": 1.0})])


# --- The built car ----------------------------------------------------------------

def test_a_car_at_rest_carries_its_weight():
    # The tyres' loads add up to the weight: statics to 1e-8 of an acceleration
    # on 1511.5 kg is 1.5e-5 N.
    for name in CARS:
        car = reference_car(name)
        vehicle, sim = built(car, mbd.ModelOptions.rolling_chassis())
        sim.acceleration(sim.q, sim.v, sim.time)
        load = sum(c.tire.get_vertical_force() for c in vehicle.corners)
        # A pitched car's weight is turned into its axes by the pitch squared.
        assert load == pytest.approx(car.total_mass() * G, rel=3e-5)
        report = mbd.mass_report(sim, vehicle)
        assert report.total_mass == pytest.approx(car.total_mass(), rel=1e-12)
        assert "total mass" in str(report)


def test_a_car_turns_as_its_geometry_says():
    # V tan(delta) / L at walking pace, as tests/vehicle/test_reference_cars.cpp
    # derives it, within 2 %.
    car = reference_car("sedan")
    vehicle, sim = built(car, mbd.ModelOptions(drive=mbd.DriveModel.None_, brakes=mbd.BrakeModel.None_,
                                               aerodynamics=False))
    vehicle.set_speed(sim, 2.0)
    vehicle.set_steering(0.04)
    sim.run(3.0, 1e-3)
    state = sim.states()[vehicle.chassis_body]
    predicted = vehicle.speed(sim) * math.tan(0.04) / car.wheelbase()
    assert state.w_WB[2] == pytest.approx(predicted, rel=0.02)
    # Its left front tyre, on the inside, is turned more than the right one.
    toes = [mbd.extract_toe(sim.states()[c.upright_body]) for c in vehicle.corners[:2]]
    assert toes[0] > toes[1] > 0.0


def test_the_drive_and_the_brakes():
    car = reference_car("sports_car")
    vehicle, sim = built(car)
    assert vehicle.drivetrain is None and vehicle.powertrain is not None and vehicle.brakes is not None
    powertrain = vehicle.powertrain
    assert powertrain.engine_speed(sim) == car["powertrain.engine.idle_speed"]
    # Rolling, in first gear: the engine at the rear wheels' spin times the
    # ratio, 3.6 * 3.5, if that is above idle.
    vehicle.set_speed(sim, 12.0)
    states = sim.states()
    spins = []
    for corner in vehicle.corners[2:]:
        wheel, upright = states[corner.wheel_body], states[corner.upright_body]
        w, x, y, z = wheel.q_WB
        axis = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])   # its Y
        spins.append(np.dot(wheel.w_WB - upright.w_WB, axis))
    assert powertrain.total_ratio() == pytest.approx(3.6 * 3.5, rel=1e-15)
    assert powertrain.engine_speed(sim) == pytest.approx(3.6 * 3.5 * np.mean(spins), rel=1e-12)
    powertrain.gear = 3
    vehicle.set_throttle(0.5)
    assert powertrain.throttle == 0.5 and powertrain.total_ratio() == pytest.approx(1.6 * 3.5, rel=1e-15)
    vehicle.set_throttle(0.0)
    vehicle.set_brake(1.0)
    before = vehicle.speed(sim)
    sim.run(0.5, 5e-4)
    assert vehicle.brakes.pedal == 1.0 and max(vehicle.brakes.torque_applied, key=abs) < 0.0
    # Its tyres' friction is 1.15 to 1.18 times the Appendix 3 tyre's 1.04, and
    # the anti-lock controller keeps more than half of it.
    assert 0.5 * 1.2 * 9.81 * 0.5 < before - vehicle.speed(sim) < 1.23 * 9.81 * 0.5


def test_the_parts_outlive_their_names():
    car = mbd.VehicleTemplate.SportsCar()
    vehicle, sim = built(car)
    corner, tire = vehicle.corners[0], vehicle.corner("FR").tire
    drivetrain = vehicle.drivetrain
    del vehicle, car
    gc.collect()
    sim.run(0.01, 1e-3)
    assert corner.tire.get_vertical_force() > 0.0 and tire.get_vertical_force() > 0.0
    assert drivetrain.current_gear == 1 and corner.type is mbd.SuspensionType.DoubleWishbone
    del sim
    gc.collect()
    assert corner.upright_body > 0 and tire.R_free > 0.0


def test_a_car_belongs_to_its_system_and_its_simulator():
    car = mbd.VehicleTemplate.SportsCar()
    system, other_system = mbd.System(), mbd.System()
    vehicle = mbd.build_vehicle(system, car)
    mbd.build_vehicle(other_system, car)
    elsewhere = mbd.Simulator(other_system)
    for attempt in (vehicle.connect, vehicle.place, vehicle.speed, vehicle.settle, vehicle.assemble,
                    lambda s: vehicle.set_speed(s, 1.0), lambda s: mbd.mass_report(s, vehicle),
                    lambda s: mbd.measure_setup(s, vehicle)):
        with pytest.raises(mbd.MbdError, match="MBD-P018"):
            attempt(elsewhere)
    sim = mbd.Simulator(system)
    vehicle.connect(sim)
    with pytest.raises(mbd.MbdError, match="MBD-V012"):
        vehicle.connect(sim)
    second = mbd.Simulator(system)      # of the same system, without the car's drive
    for attempt in (vehicle.place, lambda s: vehicle.set_speed(s, 1.0), vehicle.start):
        with pytest.raises(mbd.MbdError, match="MBD-V012"):
            attempt(second)
    vehicle.place(sim)
    with pytest.raises(mbd.MbdError, match="MBD-P018"):
        vehicle.corner("front left")
    unconnected = mbd.build_vehicle(mbd.System(), reference_car("sedan"))
    with pytest.raises(mbd.MbdError, match="MBD-P018"):
        unconnected.powertrain.engine_speed(sim)


def test_options_and_simplified_cars():
    car = reference_car("sports_car")
    options = mbd.ModelOptions(suspension=[mbd.SuspensionModel.Simple] * 2, tyres=[mbd.TyreFidelity.Linear] * 2,
                               drive=mbd.DriveModel.None_)
    simple = mbd.simplified(car, options)
    assert simple["front_axle.suspension_type"] == "Simple"
    # Its spring is the linkage's wheel rate, its mass the car's.
    rate = mbd.diagnose(car).corners[0].wheel_rate[1]
    assert simple["front_axle.k_spring"] == pytest.approx(rate, rel=1e-6)
    assert simple.total_mass() == pytest.approx(car.total_mass(), rel=1e-12)
    vehicle = mbd.build_vehicle(mbd.System(), car, options)
    assert [c.type for c in vehicle.corners] == [mbd.SuspensionType.Simple] * 4
    assert vehicle.powertrain is None and vehicle.options.drive is mbd.DriveModel.None_
    with pytest.raises(mbd.MbdError, match="MBD-V012"):
        vehicle.set_throttle(1.0)


def test_setup_and_diagnostics():
    car = reference_car("sports_car")
    set_up, report = mbd.solve_setup(car)
    # Its rack held, as the setup holds it (a column gives a little).
    vehicle, sim = built(set_up.with_values({"steering.input": "RackTravel"}), mbd.ModelOptions.rolling_chassis())
    state = mbd.measure_setup(sim, vehicle)
    # Found to 1e-6; here with the bars connected, which carry nothing.
    assert state.ride_height_front == pytest.approx(0.0, abs=2e-6)
    assert state.cross_weight == pytest.approx(0.5, abs=1e-5)
    assert state.camber == pytest.approx([-0.0262] * 4, abs=2e-6)
    assert state.toe == pytest.approx([0.0005, 0.0005, 0.0025, 0.0025], abs=2e-6)
    assert len(report.targets) == 12 and {t.name for t in report.targets} > {"setup.toe_rear", "setup.cross_weight"}
    for path, change in report.adjustments:
        assert set_up[path] - car[path.replace(".setup", ".design")] == pytest.approx(change, abs=1e-15)
    assert "targets met" in str(report)

    diagnostics = mbd.diagnose(car)
    assert diagnostics.warnings == [] and diagnostics.expected_freedoms == diagnostics.model.degrees_of_freedom
    assert [c.name for c in diagnostics.corners] == ["FL", "FR", "RL", "RR"]
    link = diagnostics.corners[0].links[0]
    pivot, outer = car["front_axle.dwb.lca_pivot"], car["front_axle.dwb.lca_outer"]
    assert link.name == "lower arm" and link.length == pytest.approx(np.linalg.norm(outer - pivot), rel=1e-14)
    assert "Diagnostics of reference sports car" in str(diagnostics)
    bad = car.with_values({"chassis.com": [0.5, 0.0, 0.42]})      # ahead of the front axle
    assert any(w.startswith("MBD-V017") for w in mbd.diagnose(bad).warnings)


def test_cars_as_a_table():
    pytest.importorskip("pandas")
    a = mbd.VehicleTemplate.SportsCar()
    b = a.with_values({"front_axle.k_spring": 30000.0, "front_axle.dwb.uca_outer.z": 0.41, "name": "softer"})
    table = mbd.parameter_table(a, b)
    assert list(table.columns) == ["unit", "sports_car", "softer"]
    assert table.loc["front_axle.k_spring"].tolist() == ["N/m", 35000.0, 30000.0]
    points = sum(p.kind is mbd.ParameterKind.Point for p in a.parameters())
    assert len(table) == len(a) + 2 * points
    differing = mbd.parameter_table(a, b, differing=True)
    assert set(differing.index) == {"name", "front_axle.k_spring", "front_axle.dwb.uca_outer.z",
                                    # The right table, not given, reads as the left one's mirror image.
                                    "front_axle.dwb_right.uca_outer.z"}
    twice = mbd.parameter_table(a, a)
    assert list(twice.columns) == ["unit", "sports_car", "sports_car (2)"]
    geared = mbd.parameter_table(a, reference_car("sedan"))
    assert math.isnan(geared.loc["powertrain.final_drive", "sports_car"])


# --- Parameters as a vector ---------------------------------------------------------

def test_a_vector_of_parameters():
    car = reference_car("sports_car")
    toes = ("front_axle.shims.toe.left.setup", "front_axle.shims.toe.right.setup")
    vector = mbd.ParameterVector(car, {
        "chassis.mass": (1000.0, 1400.0),
        "front_axle.dwb.tierod_inner.z": (0.2, None),
        toes: (-0.01, 0.01),
        "rear_axle.k_arb": None,
        "chassis.aero_cop.y": None,
    }, scales={"rear_axle.k_arb": 4500.0})
    assert len(vector) == 5
    assert vector.paths == [("chassis.mass",), ("front_axle.dwb.tierod_inner.z",), toes, ("rear_axle.k_arb",),
                            ("chassis.aero_cop.y",)]
    assert vector.units == ["kg", "m", "m", "N/m", "m"]
    # The bounds' width; the start's size; the width; given; 1, at a start of 0.
    assert vector.scales == pytest.approx([400.0, 0.23, 0.02, 4500.0, 1.0], rel=1e-15)
    assert vector.x0 == pytest.approx([1180.0 / 400.0, 1.0, 0.0, 2.0, 0.0], rel=1e-15)
    assert np.allclose(vector.bounds, [(2.5, 3.5), (0.2 / 0.23, np.inf), (-0.5, 0.5), (-np.inf, np.inf),
                                       (-np.inf, np.inf)], rtol=1e-14)
    text = mbd.vehicle_to_json(car)
    assert mbd.vehicle_to_json(vector.car(vector.x0)) == text
    x = np.array([2.8, 1.1, 0.25, 1.5, 0.01])
    assert vector.values(x) == pytest.approx({"chassis.mass": 1120.0, "front_axle.dwb.tierod_inner.z": 0.253,
                                              toes[0]: 0.005, toes[1]: 0.005, "rear_axle.k_arb": 6750.0,
                                              "chassis.aero_cop.y": 0.01}, rel=1e-14)
    other = vector.car(x)
    assert other["chassis.mass"] == 1120.0 and other[toes[1]] == other[toes[0]] == 0.005
    assert vector.x(other) == pytest.approx(x, rel=1e-14)
    # Neither the car given nor the vector's own changes.
    assert mbd.vehicle_to_json(car) == text
    car["chassis.mass"] = 1.0
    assert mbd.vehicle_to_json(vector.car(vector.x0)) == text
    vector.x0[0] = 99.0
    with pytest.raises(ValueError):
        vector.scales[0] = 1.0
    assert mbd.vehicle_to_json(vector.car(vector.x0)) == text
    assert repr(vector).startswith("<ParameterVector of 'reference sports car': 5 numbers (chassis.mass, ")
    assert mbd.ParameterVector(car, ["front_axle.k_arb"]).scales[0] == 18000.0
    # An optimiser's worker processes get it by pickling.
    again = pickle.loads(pickle.dumps(vector))
    assert mbd.vehicle_to_json(again.car(x)) == mbd.vehicle_to_json(other)


@pytest.mark.parametrize("parameters, scales, said", [
    ([], None, "there is no parameter"),
    ({}, None, "there is no parameter"),
    (["front_axle.k_spring", "front_axle.k_spring"], None, None),   # a list becomes one entry: see below
    ([("front_axle.k_arb", "front_axle.k_arb")], None, "'front_axle.k_arb' is given twice"),
    (["front_axle.k_arb", ("front_axle.k_arb", "rear_axle.k_arb")], None, "'front_axle.k_arb' is given twice"),
    ([()], None, "an empty tuple"),
    (["front_axle.dwb.uca_outer"], None, "is a point; give one of its components"),
    (["front_axle.is_steered"], None, "is not a number"),
    (["steering.input"], None, "is not a number"),
    (["brake_system.knee_pressure"], None, "is infinite"),
    ({"chassis.mass": (1400.0, 1000.0)}, None, "are not a lower and an upper one"),
    ({"chassis.mass": (1300.0, 1400.0)}, None, "is outside its bounds"),
    (["chassis.mass"], {"chassis.mass": 0.0}, "is not a positive number"),
    (["chassis.mass"], {"chassis.mas": 1.0}, "a scale is given for 'chassis.mas'"),
])
def test_what_a_vector_refuses(parameters, scales, said):
    car = reference_car("sports_car")
    if said is None:
        with pytest.raises(mbd.MbdError, match="MBD-P017.*given twice"):
            mbd.ParameterVector(car, parameters, scales)
        return
    with pytest.raises(mbd.MbdError) as e:
        mbd.ParameterVector(car, parameters, scales)
    assert e.value.code == "MBD-P017" and said in str(e.value)


def test_a_vector_refuses_wrong_vectors_and_paths():
    car = reference_car("sports_car")
    with pytest.raises(mbd.MbdError, match="MBD-V009.*chassis.mass"):
        mbd.ParameterVector(car, ["chassis.mas"])
    vector = mbd.ParameterVector(car, ["chassis.mass", "front_axle.k_arb"])
    for x in ([1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]], 1.0, [1.0, np.nan], [np.inf, 1.0]):
        with pytest.raises(mbd.MbdError, match="MBD-P017"):
            vector.car(x)
    with pytest.raises(mbd.MbdError, match="MBD-V009.*chassis.mass: must be positive"):
        vector.car([-1.0, 1.0])


# --- What an optimiser finds ----------------------------------------------------------

def test_an_optimiser_finds_the_springs_of_two_ride_frequencies():
    # A corner's ride frequency is that of its sprung mass m on its wheel rate r
    # in series with its tyre's stiffness kt: r kt / (r + kt) = m w^2, so r =
    # kt m w^2 / (kt - m w^2). With a straight spring the wheel rate is
    # straight in the spring's stiffness (its force at the design position is
    # the load's, whatever the stiffness), so that two rates give the spring
    # of the one sought. The optimiser knows nothing of this. Its tolerance on
    # the frequency, 1e-10 Hz of 1.5, is 1.3e-10 of the rate: 1e-8 allowed.
    optimize = pytest.importorskip("scipy.optimize")
    car = mbd.VehicleTemplate.SportsCar()
    targets = np.array([1.45, 1.65])

    def frequencies(c):
        corners = mbd.diagnose(c).corners
        return np.array([corners[0].ride_frequency, corners[2].ride_frequency])

    vector = mbd.ParameterVector(car, {"front_axle.k_spring": (15e3, 90e3), "rear_axle.k_spring": (15e3, 90e3)})
    found = optimize.least_squares(lambda x: frequencies(vector.car(x)) - targets, vector.x0,
                                   bounds=np.array(vector.bounds).T, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    assert found.success
    best = vector.car(found.x)
    assert frequencies(best) == pytest.approx(targets, abs=1e-9)

    for axle, i, f in (("front_axle", 0, targets[0]), ("rear_axle", 2, targets[1])):
        ks = [20e3, 60e3]
        corners = [mbd.diagnose(car.with_values({f"{axle}.k_spring": k})).corners[i] for k in ks]
        r = [c.wheel_rate[1] for c in corners]
        m, kt = corners[0].sprung_mass, 209651.0           # the Appendix 3 tyre's
        mw2 = m * (2.0 * math.pi * f) ** 2
        wanted = kt * mw2 / (kt - mw2)
        k = ks[0] + (wanted - r[0]) / (r[1] - r[0]) * (ks[1] - ks[0])
        assert best[f"{axle}.k_spring"] == pytest.approx(k, rel=1e-8)


def test_an_optimiser_finds_the_tie_rod_without_bump_steer():
    # A double wishbone with its arms' axes along X and its ball joints in one
    # plane across the car turns its upright about the point where the two
    # arms' lines meet, the front-view instant centre. A tie rod's outer end
    # moves across the line from there; the rod does not steer the wheel where
    # it lies along that line. With its outer end and its inner end's y given,
    # that is one height of the inner end. The optimiser makes the toe's slope
    # over 0.1 mm of travel vanish: the slope differs from the derivative by
    # the third one, about 10 rad/m^3 times h^2, 1e-7 rad/m, where 1 mm of the
    # inner end's height is worth about 0.03 rad/m: 3e-9 m, allowed 1e-7.
    optimize = pytest.importorskip("scipy.optimize")
    car = mbd.VehicleTemplate.SportsCar()
    path = "front_axle.dwb.tierod_inner.z"
    vector = mbd.ParameterVector(car, {path: (0.15, 0.40)})

    def toe_slope(c):
        system = mbd.System()
        rig = mbd.build_corner_rig(system, c, 0)
        kinematics = mbd.Kinematics(system)
        toe = []
        for travel in (1e-4, -1e-4):
            kinematics.t = travel
            assert kinematics.solve(50, 1e-13)
            toe.append(mbd.extract_toe(kinematics.state(rig.corners[0].upright_body)))
        return (toe[0] - toe[1]) / 2e-4

    assert abs(toe_slope(car)) > 1e-3       # it has some to begin with
    found = optimize.least_squares(lambda x: [toe_slope(vector.car(x))], vector.x0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    best = vector.car(found.x)
    assert abs(toe_slope(best)) < 1e-7

    def line(a, b):                         # through two points in (y, z): n . p = c
        n = np.array([b[2] - a[2], a[1] - b[1]])
        return n, n @ a[1:]
    h = {name: car[f"front_axle.dwb.{name}"] for name in ("lca_pivot", "lca_outer", "uca_pivot", "uca_outer",
                                                          "tierod_inner", "tierod_outer")}
    (n1, c1), (n2, c2) = line(h["lca_pivot"], h["lca_outer"]), line(h["uca_pivot"], h["uca_outer"])
    centre = np.linalg.solve(np.array([n1, n2]), np.array([c1, c2]))
    outer = h["tierod_outer"][1:]
    slope = (centre[1] - outer[1]) / (centre[0] - outer[0])
    expected = outer[1] + slope * (h["tierod_inner"][1] - outer[0])
    assert best[path] == pytest.approx(expected, abs=1e-7)
