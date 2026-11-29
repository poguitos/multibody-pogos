"""The Python examples of the how-to guide docs/help/howto/cars.md (task H.6 for
Phase 8), each run and checked against a value derived by hand. The guide
quotes the code between the example markers exactly
(tests/howto/test_howto_pages.cpp checks it)."""

import math
from pathlib import Path

import numpy as np
import pytest

import multibody as mbd

cars = Path(__file__).resolve().parents[2] / "cars"


def test_a_car_is_changed_and_driven():
    # The car built is the car changed: its mass is the file's 1479 kg and 20
    # more. Under way in first gear it accelerates by its drive force over its
    # mass (a = (T / R_l - drag - rolling) / (m + J / (R_l R_e)), which
    # tests/vehicle/test_reference_cars.cpp derives, within 1 % there; here
    # over the last 0.1 s of a run, with the torque at its end: within 5 %).
    # [example: cars-python]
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
    # [end example]
    assert car.total_mass() == pytest.approx(1499.0, rel=1e-12)
    before = vehicle.speed(sim)
    sim.run(0.1, 5e-4)
    rear = vehicle.corners[2].tire
    R_l, R_e = rear.R_free - rear.last_deflection, rear.R_free - 0.5 * rear.last_deflection
    wheels = 2 * 0.5 * 21.0 * 0.335**2 + 2 * 0.5 * 22.0 * 0.335**2        # discs
    driveline = 0.06 + 2 * 0.02 + 0.05 * (3.6 * 3.5) ** 2                 # carrier, side gears, gearbox input
    drag = 0.5 * 1.225 * vehicle.speed(sim) ** 2 * 0.62
    rolling = 0.0072 * 1499.0 * 9.81                                      # about QSY1, and the speed's terms
    a = (vehicle.powertrain.gearbox_torque / R_l - drag - rolling) / (1499.0 + (wheels + driveline) / (R_l * R_e))
    assert a > 0.5
    assert (vehicle.speed(sim) - before) / 0.1 == pytest.approx(a, rel=0.05)
    # The tyres carry the weight, and the downforce, 0.37 m^2 at 10 to 12 m/s:
    # 25 N, 0.2 % of it.
    load = sum(c.tire.get_vertical_force() for c in vehicle.corners)
    assert load == pytest.approx(1499.0 * 9.81 + 25.0, rel=0.005)


def test_an_optimiser_is_given_a_cars_parameters():
    # The spring whose front ride frequency is 1.5 Hz, against the closed form:
    # the wheel rate r = kt m w^2 / (kt - m w^2) that gives it, the wheel rate
    # straight in the spring's stiffness (test_vehicle.py derives both). The
    # preset's springs are straight; the formula within 1e-8, the optimiser's
    # tolerance.
    pytest.importorskip("scipy")
    car = mbd.VehicleTemplate.SportsCar()
    # [example: cars-optimise]
    from scipy.optimize import least_squares

    vector = mbd.ParameterVector(car, {"front_axle.k_spring": (15e3, 90e3)})   # a path and its bounds; more as needed

    def miss(x):
        corner = mbd.diagnose(vector.car(x)).corners[0]                        # a new car each time
        return [corner.ride_frequency - 1.5]                                   # [Hz]

    found = least_squares(miss, vector.x0, bounds=np.array(vector.bounds).T, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    best = vector.car(found.x)
    print(vector.values(found.x))
    # [end example]
    one, two = (mbd.diagnose(car.with_values({"front_axle.k_spring": k})).corners[0] for k in (20e3, 60e3))
    mw2, kt = one.sprung_mass * (2.0 * math.pi * 1.5) ** 2, 209651.0
    r = kt * mw2 / (kt - mw2)
    k = 20e3 + (r - one.wheel_rate[1]) / (two.wheel_rate[1] - one.wheel_rate[1]) * 40e3
    assert best["front_axle.k_spring"] == pytest.approx(k, rel=1e-8)
    assert car["front_axle.k_spring"] == 35000.0
