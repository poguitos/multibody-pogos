"""The vehicle files' JSON schema (task 8.2, D76), docs/schema/vehicle.schema.json,
against an independent validator, the package jsonschema: it accepts the files
the program writes and the example car, and refuses what the program's reader
refuses as such (tests/vehicle/test_vehicle_files.cpp): every key misspelt,
every value of another kind, every number below its range.

The files are tests/vehicle/data/written/*.json, which that test keeps equal to
what the program writes, and, written by hand,
tests/vehicle/data/example_car/car.json and the reference cars (cars/)."""

import copy
import json
from pathlib import Path

import pytest

jsonschema = pytest.importorskip("jsonschema")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "vehicle" / "data"
SCHEMA = json.loads((ROOT / "docs" / "schema" / "vehicle.schema.json").read_text(encoding="utf-8"))
CARS = sorted((ROOT / "cars").glob("*/*.json"))
FILES = sorted(DATA.glob("written/*.json")) + [DATA / "example_car" / "car.json"] + CARS


def validator():
    return jsonschema.Draft202012Validator(SCHEMA)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def places(value, at=()):
    """Every (path, key or index) below `value`, and what is there."""
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for key, v in items:
        yield at + (key,), v
        yield from places(v, at + (key,))


def get(value, path):
    for key in path:
        value = value[key]
    return value


VALIDATORS = {}


def valid(car, path, change):
    """Whether the car is valid after `change` is made to the object or list
    that holds path's end. Only the innermost object on the way whose schema
    is a closed object of its own is validated: the rest of the car, which is
    valid and unchanged, has no part in it (validating the whole car each time
    takes minutes)."""
    schema, depth = SCHEMA, 0
    for key in path[:-1]:
        inner = schema["properties"].get(key)
        if inner is None or "properties" not in inner:
            break
        schema, depth = inner, depth + 1
    at = path[:depth]
    if at not in VALIDATORS:
        VALIDATORS[at] = jsonschema.Draft202012Validator({**schema, "$defs": SCHEMA["$defs"]})
    part = copy.deepcopy(get(car, at))
    change(get(part, path[depth:-1]))
    return VALIDATORS[at].is_valid(part)


def valid_with(car, path, new):
    """Whether the car is valid with `new` at path."""
    def change(parent):
        parent[path[-1]] = new
    return valid(car, path, change)


def test_the_schema_is_itself_valid():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_accepts(path):
    errors = [e.message for e in validator().iter_errors(read(path))]
    assert errors == []


def test_the_shortcut_judges_as_the_whole_car_does():
    car, check = read(DATA / "written" / "everything.json"), validator()
    for path in [("name",), ("chassis", "mass"), ("front_axle", "dwb", "lca_outer"), ("rear_axle", "tyre", "PKY1"),
                 ("chassis", "lumped_masses", 1, "mass"), ("powertrain", "gear_ratios", 2)]:
        for new in (get(car, path), None, "1.5", 1.5):
            whole = copy.deepcopy(car)
            get(whole, path[:-1])[path[-1]] = new
            assert valid_with(car, path, new) == check.is_valid(whole), (path, new)


def test_files_found():
    assert len(FILES) >= 5


def test_refuses_every_key_misspelt():
    car = read(DATA / "written" / "everything.json")
    count = 0
    for path, _ in places(car):
        if not isinstance(path[-1], str):
            continue

        def misspell(parent, key=path[-1]):
            parent[key + "x"] = parent.pop(key)
        assert not valid(car, path, misspell), path
        count += 1
    assert count > 400


def test_refuses_every_value_of_another_kind():
    car = read(DATA / "written" / "everything.json")
    for path, value in places(car):
        # A text for a number, a point or a flag; a number for a text.
        assert not valid_with(car, path, 1.5 if isinstance(value, str) else "1.5"), path
        assert not valid_with(car, path, None), path


def test_refuses_numbers_below_their_range():
    # -0.5 is outside every range but "any": the schema must refuse it where
    # it states a bound, and it states one for as many keys as the program's
    # list does (the C++ test counts them: Positive, NotNegative, Fraction).
    car = read(DATA / "written" / "everything.json")
    refused = {path for path, value in places(car)
               if isinstance(value, (int, float)) and not isinstance(value, bool)
               and isinstance(path[-1], str) and not valid_with(car, path, -0.5)}
    for path in [("chassis", "mass"), ("front_axle", "k_spring"), ("drivetrain", "brakes", "front_bias"),
                 ("powertrain", "efficiency"), ("brake_system", "response_time")]:
        assert path in refused
    for path in [("front_axle", "shims", "toe", "left", "setup"), ("chassis", "inertia", "xz")]:
        assert path not in refused
    assert len(refused) > 80


def test_requires_what_every_car_needs():
    car, check = read(DATA / "written" / "sports_car.json"), validator()
    for path in [("format",), ("version",), ("name",), ("chassis",), ("front_axle",), ("rear_axle",), ("steering",),
                 ("chassis", "mass"), ("chassis", "com"), ("front_axle", "wheel_centre"), ("rear_axle", "tyre"),
                 ("front_axle", "wheel_mass"), ("rear_axle", "suspension_type"), ("rear_axle", "is_steered")]:
        bad = copy.deepcopy(car)
        del get(bad, path[:-1])[path[-1]]
        assert not check.is_valid(bad), path
