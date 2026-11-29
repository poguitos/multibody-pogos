"""Parameters of a car for an optimiser, and cars side by side as a table (plan
task 8.7, D83)."""

import numbers

import numpy as np

from ._errors import MbdError


def _as_paths(key):
    return (key,) if isinstance(key, str) else tuple(key)


def _fault(text):
    raise MbdError("MBD-P017: ParameterVector: " + text)


class ParameterVector:
    """Some numbers of a car as a vector, for an optimiser.

    ``ParameterVector(car, parameters)``: the parameters are a list of paths,
    or a dict of paths and bounds, ``(lower, upper)`` or None for none. A path
    is a number's, a point's component included
    (``"front_axle.dwb.tierod_inner.z"``); a tuple of paths in its place is
    one number that all of them take (both sides' shims, say)::

        vector = mbd.ParameterVector(car, {
            "front_axle.k_spring": (20e3, 60e3),
            ("front_axle.shims.toe.left.setup", "front_axle.shims.toe.right.setup"): (-0.01, 0.01),
        })
        result = scipy.optimize.minimize(lambda x: cost(vector.car(x)), vector.x0, bounds=vector.bounds)
        best = vector.car(result.x)

    The vector's entries are the values over their scales: by default the
    width between the bounds, else the start's size, else 1; ``scales`` gives
    others, by the same keys. The car given is never changed: ``car(x)`` makes
    a new one each time.
    """

    def __init__(self, car, parameters, scales=None):
        """From a car, and a list of paths or a dict of paths and bounds (see the class)."""
        if hasattr(parameters, "keys"):
            bounds = dict(parameters)
        else:
            keys = [key if isinstance(key, str) else tuple(key) for key in parameters]
            for key in keys:
                if keys.count(key) > 1:
                    _fault(f"{key!r} is given twice")
            bounds = dict.fromkeys(keys)
        if not bounds:
            _fault("there is no parameter")
        scales = dict(scales or {})
        for key in scales:
            if key not in bounds:
                _fault(f"a scale is given for {key!r}, which is not one of the parameters")
        self._car = car.copy()
        info = {p.path: p for p in car.parameters()}
        self._paths, self.units = [], []
        start, lower, upper, scale = [], [], [], []
        seen = set()
        for key, limits in bounds.items():
            paths = _as_paths(key)
            if not paths:
                _fault("an empty tuple of paths")
            for path in paths:
                if path in seen:
                    _fault(f"'{path}' is given twice")
                seen.add(path)
                value = car[path]           # MBD-V009 for no such path
                if isinstance(value, (bool, str)) or not isinstance(value, numbers.Real):
                    what = "a point; give one of its components (.x, .y, .z)" if isinstance(value, np.ndarray) \
                        else "not a number"
                    _fault(f"'{path}' is {what}")
            first = float(car[paths[0]])
            if not np.isfinite(first):
                _fault(f"'{paths[0]}' is infinite (none) in this car; give it a value to start from")
            if limits is None:
                limits = (-np.inf, np.inf)
            low, high = (-np.inf if limits[0] is None else float(limits[0]),
                         np.inf if limits[1] is None else float(limits[1]))
            if not low < high:
                _fault(f"the bounds of {key!r}, {limits}, are not a lower and an upper one")
            if not low <= first <= high:
                _fault(f"the car's value of {key!r}, {first!r}, is outside its bounds {limits}")
            size = scales.get(key)
            if size is None:
                size = high - low if np.isfinite(high - low) else abs(first) if first != 0.0 else 1.0
            if not (np.isfinite(size) and size > 0.0):
                _fault(f"the scale of {key!r}, {size!r}, is not a positive number")
            whole = info.get(paths[0]) or info.get(paths[0].rsplit(".", 1)[0])
            self._paths.append(paths)
            self.units.append(whole.unit)
            start.append(first)
            lower.append(low)
            upper.append(high)
            scale.append(float(size))
        self.scales = np.array(scale)
        self._start, self._lower, self._upper = np.array(start), np.array(lower), np.array(upper)
        for a in (self.scales, self._start):
            a.setflags(write=False)

    @property
    def paths(self):
        """Each entry's paths, a tuple (one path, or those that take one number)."""
        return list(self._paths)

    @property
    def x0(self):
        """The car's own values, over their scales (a copy)."""
        return self._start / self.scales

    @property
    def bounds(self):
        """The bounds over their scales, one (lower, upper) for each entry, as
        scipy.optimize.minimize takes them."""
        return list(zip(self._lower / self.scales, self._upper / self.scales))

    def __len__(self):
        """The number of entries."""
        return len(self._paths)

    def _checked(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape != (len(self),):
            _fault(f"a vector of {len(self)} numbers is needed; its shape is {x.shape}")
        if not np.all(np.isfinite(x)):
            _fault("the vector holds a number that is not finite")
        return x

    def values(self, x):
        """The values at x, in the parameters' own units: a dict of every path."""
        y = self._checked(x) * self.scales
        return {path: float(v) for paths, v in zip(self._paths, y) for path in paths}

    def car(self, x):
        """The car with the values at x: a new one (MBD-V009 for a value
        outside a parameter's range)."""
        return self._car.with_values(self.values(x))

    def x(self, car):
        """The vector of another car's values (of each entry's first path)."""
        return np.array([float(car[paths[0]]) for paths in self._paths]) / self.scales

    def __repr__(self):
        entries = ", ".join(paths[0] if len(paths) == 1 else "(" + ", ".join(paths) + ")" for paths in self._paths[:4])
        more = f", ... ({len(self) - 4} more)" if len(self) > 4 else ""
        return f"<ParameterVector of '{self._car.name}': {len(self)} numbers ({entries}{more})>"


def parameter_table(*cars, differing=False):
    """Cars' parameters side by side, as a pandas table: a row for each path
    with its unit, a column for each car by its name (points as their
    components). With `differing`, only the rows in which the cars differ.

    A path that a car does not have (a gear, a powertrain) is empty there.
    """
    from ._results import _pandas
    pandas = _pandas()
    columns, units, order = {}, {}, {}
    for k, car in enumerate(cars):
        name = car.name if car.name not in columns else f"{car.name} ({k + 1})"
        values = {}
        for p in car.parameters():
            value = car[p.path]
            if isinstance(value, np.ndarray):
                for axis, v in zip("xyz", value):
                    values[f"{p.path}.{axis}"] = float(v)
                    units[f"{p.path}.{axis}"] = p.unit
            else:
                values[p.path] = value
                units[p.path] = p.unit
        columns[name] = values
        for path in values:
            order.setdefault(path, None)
    table = pandas.DataFrame({"unit": units} | columns, index=list(order), dtype=object)
    table.index.name = "path"
    if differing:
        rows = [path for path in table.index if len({repr(c.get(path)) for c in columns.values()}) > 1]
        table = table.loc[rows]
    return table
