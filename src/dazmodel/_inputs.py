"""Reading what `predict` is given (design §8.1): columns, scenarios and history.

NumPy only: a pandas DataFrame is recognised by its module and read through
its own methods, so pandas is never imported here.

- `columns` reads the series a model needs from a frame or a mapping of
  arrays, one row per observation;
- `scenarios` reads a time-series model's `data`, a mapping of scenario
  names to frames or mappings of arrays, each the drivers' paths in levels
  for the periods after the origin;
- `history` reads the levels up to the origin a caller passes instead of,
  or as well as, ``state.anchor``.
"""

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np

from dazmodel import _json, _periods
from dazmodel._errors import InputError

__all__ = [
    "Scenario",
    "columns",
    "flat_columns",
    "frame_periods",
    "history",
    "is_frame",
    "scenarios",
    "unmasked",
    "values",
]

#: History and ``state.anchor`` agree where both give a level: to this relative difference.
AGREEMENT = 1e-12


def is_frame(data: Any) -> bool:
    """A pandas DataFrame, recognised without importing pandas."""
    return type(data).__module__.split(".")[0] == "pandas" and hasattr(data, "columns")


def unmasked(x: Any) -> Any:
    """`x`, or a NumPy masked array's data with each masked entry NaN (design §8.1).

    ``np.asarray`` drops a mask and reads the data under it, a sentinel such as
    -999 (#43). Masked entries are missing values instead, which the finite
    checks then refuse, naming the series and the row or period. A masked array
    that does not hold numbers keeps its fill values and is refused as such.
    """
    if not np.ma.isMaskedArray(x):
        return x
    if x.dtype.kind in "biuf":
        return x.astype(np.float64).filled(np.nan)
    return x.filled()


def values(column: Any, name: str) -> np.ndarray:
    """One column as a 1-D float array (a scalar is one row; a masked entry NaN)."""
    column = unmasked(column)
    kind = getattr(getattr(column, "dtype", None), "kind", None)
    if kind is not None and kind in "biuf" and hasattr(column, "to_numpy"):
        a = column.to_numpy(dtype=np.float64, na_value=np.nan)  # pandas' nullable dtypes too
    else:
        try:
            a = np.asarray(column)
        except (ValueError, TypeError):  # ragged nesting
            raise InputError(f"column {name!r} is not a column of numbers", series=name) from None
    if a.dtype.kind not in "biuf":
        if a.dtype == object:
            for v in a.ravel().tolist():
                if isinstance(v, int) and not isinstance(v, bool) and not -(2**63) <= v < 2**64:
                    # NumPy holds no such integer, and makes the column objects (#75).
                    raise InputError(
                        f"column {name!r} holds the integer {v}, past 64 bits, which NumPy "
                        "holds only as an object: give the column as floats",
                        series=name,
                    )
        raise InputError(
            f"column {name!r} does not hold numbers (found dtype {a.dtype})", series=name
        )
    if a.ndim == 0:
        a = a.reshape(1)
    elif a.ndim > 1:
        raise InputError(f"column {name!r} is not one column: its shape is {a.shape}", series=name)
    return a.astype(np.float64)


def flat_columns(frame: Any) -> None:
    """Refuse a frame whose columns are a MultiIndex: a series is named by one string (#75)."""
    levels = getattr(frame.columns, "nlevels", 1)
    if levels > 1:
        raise InputError(
            f"the frame's columns have {levels} levels (a MultiIndex), and a series is named by "
            "one string: flatten them, such as frame.columns = ['_'.join(c) for c in "
            "frame.columns]"
        )


def _rows(value: Any) -> int:
    shape = np.shape(value) if not isinstance(value, str | bytes) else ()
    return shape[0] if shape else 1


def series_of(model: Any) -> list[str]:
    """The series `model` reads, each once: its own terms', then its member models' (design §8.8)."""
    names = [t["series"] for m in (model, *model.members) for t in m.spec["terms"]
             if t["type"] == "series"]  # fmt: skip
    return list(dict.fromkeys(names))


def columns(data: Any, names: Iterable[str]) -> tuple[dict[str, np.ndarray], int, Any]:
    """The series `names` from `data`, the number of rows, and the frame's index (or None).

    Raises
    ------
    TypeError
        When `data` is neither a pandas DataFrame nor a mapping.
    InputError
        A missing column, one that does not hold numbers, or columns of
        different lengths, naming the series.
    """
    frame = is_frame(data)
    if not frame and not isinstance(data, Mapping):
        raise TypeError(
            "data is a pandas DataFrame or a mapping of column names to arrays, "
            f"not a {type(data).__name__}"
        )
    if frame:
        flat_columns(data)
    out: dict[str, np.ndarray] = {}
    for name in dict.fromkeys(names):
        if name not in (data.columns if frame else data):
            raise InputError(f"the data has no column {name!r}", series=name)
        column = data[name]
        if frame and getattr(column, "ndim", 1) != 1:
            raise InputError(f"the frame has two columns named {name!r}", series=name)
        out[name] = values(column, name)
    if frame:
        return out, len(data), data.index
    lengths = {name: a.shape[0] for name, a in out.items()}
    if not lengths:  # a model that reads no series: the mapping's own columns give the rows
        lengths = {str(name): _rows(value) for name, value in data.items()}
    counts = set(lengths.values())
    if len(counts) > 1:
        listed = ", ".join(f"{name!r} has {k}" for name, k in lengths.items())
        raise InputError(f"the columns have different numbers of rows: {listed}")
    # A mapping with no column is one row, as a mapping of scalars is (design §8.1, #49): an
    # intercept-only model's check is written {"input": {}} with one mean.
    return out, counts.pop() if counts else 1, None


# --- time series ----------------------------------------------------------------------------


class Scenario(NamedTuple):
    """One scenario's driver paths: the periods after the origin, in levels."""

    name: str
    columns: dict[str, np.ndarray]
    periods: list[str]


def _text(label: Any) -> str:
    """A frame's label as period text, a year below 1000 in four digits (design §5.4).

    pandas from 3.1 prints the period of the year 998 as ``0998Q1``, earlier
    versions as ``998Q1``; a pandas ``Period`` is padded so both read alike.
    """
    text = _json.text(label)
    if type(label).__name__ == "Period":
        year = str(label.year)
        if len(year) < 4 and text.startswith(year):
            text = year.zfill(4) + text[len(year) :]
    return text


def frame_periods(index: Any, frequency: str, first: int, what: str) -> list[str]:
    """The labels of a frame's index, which must be consecutive periods from `first`."""
    labels = [_text(p) for p in index]
    for i, label in enumerate(labels):
        n = _periods.ordinal(label, frequency)
        if n is None:
            raise InputError(
                f"{what} is indexed by {label!r}, which is not a period of frequency "
                f"{frequency!r} (such as {_periods.EXAMPLES[frequency]}): index it by period, "
                "a pandas PeriodIndex or the periods as text",
                period=label,
            )
        expected = _periods.label(first + i, frequency)
        if n != first + i:
            if i == 0:
                problem = f"starts at {label}, not at {expected}"
            else:
                problem = f"has {label} after {labels[i - 1]}, where {expected} comes next"
            raise InputError(f"{what} {problem}: its periods are consecutive", period=label)
    return labels


def scenarios(data: Any, names: Iterable[str], frequency: str, origin: int) -> list[Scenario]:
    """The scenarios of a time-series model's `data` (design §8.1).

    Parameters
    ----------
    data
        A mapping of scenario names (strings) to scenarios. A scenario is a
        pandas DataFrame indexed by the periods after the origin, or a
        mapping of series names to arrays whose values are those periods
        in order, starting with the one after the origin.
    names
        The series the model's terms read.
    frequency, origin
        ``spec.time.frequency`` and ``state.origin`` as an ordinal.

    Raises
    ------
    TypeError
        `data` is not a mapping of names to frames or mappings.
    InputError
        No scenario, a scenario without periods, a missing driver, columns
        of different lengths, or a frame whose index is not the consecutive
        periods after the origin, naming the scenario, series and period.
    """
    if is_frame(data) or not isinstance(data, Mapping):
        raise TypeError(
            "with a time layer, data maps scenario names to scenarios, each a frame or a "
            f"mapping of arrays (such as {{'base': frame}}), not a {type(data).__name__}"
        )
    if not data:
        raise InputError("data has no scenario: give at least one, such as {'base': frame}")
    names = list(dict.fromkeys(names))
    out = []
    for name, scenario in data.items():
        if not isinstance(name, str):
            raise TypeError(f"a scenario's name is a string, not {name!r}")
        if not (is_frame(scenario) or isinstance(scenario, Mapping)):
            raise TypeError(
                f"scenario {name!r} is a {type(scenario).__name__}: with a time layer, data "
                "maps scenario names to frames or mappings of arrays, so one scenario's "
                "columns go in {'base': columns}"
            )
        try:
            found, n, index = columns(scenario, names)
        except InputError as err:
            raise InputError(
                f"scenario {name!r}: {err}", series=err.series, period=err.period
            ) from None
        if n == 0:
            raise InputError(f"scenario {name!r} has no period after the origin")
        if index is not None:
            labels = frame_periods(index, frequency, origin + 1, f"scenario {name!r}")
        else:
            last = _periods.ordinal(_periods.LAST[frequency], frequency)
            if origin + n > last:
                raise InputError(
                    f"scenario {name!r} has {n} periods after the origin "
                    f"{_periods.label(origin, frequency)}, so it runs past "
                    f"{_periods.LAST[frequency]}, the last period a label names (design §5.4)",
                    period=_periods.LAST[frequency],
                )
            labels = _periods.labels(origin + 1, n, frequency)
        out.append(Scenario(name, found, labels))
    return out


def history(data: Any, names: Iterable[str], frequency: str, origin: int) -> dict[str, np.ndarray]:
    """The levels up to the origin a caller gives, per series the model reads (design §8.1).

    `data` is None, a pandas DataFrame indexed by consecutive periods ending
    at the origin, or a mapping of series names to arrays of levels, oldest
    first, each ending at the origin. Series the model does not read, and
    series `data` does not have, are left out.

    Raises
    ------
    TypeError
        `data` is neither a frame nor a mapping.
    InputError
        A frame whose periods are not consecutive or do not end at the
        origin, or a column that does not hold numbers.
    """
    if data is None:
        return {}
    frame = is_frame(data)
    if not frame and not isinstance(data, Mapping):
        raise TypeError(
            "history is a pandas DataFrame indexed by period or a mapping of series names "
            f"to levels ending at the origin, not a {type(data).__name__}"
        )
    present = data.columns if frame else data
    wanted = [name for name in dict.fromkeys(names) if name in present]
    if not frame:  # each series ends at the origin, whatever its length
        return {name: values(data[name], name) for name in wanted}
    found, n, index = columns(data, wanted)
    if n:
        first = _periods.ordinal(_text(index[0]), frequency)
        labels = frame_periods(index, frequency, origin if first is None else first, "the history")
        if first + n - 1 != origin:
            raise InputError(
                f"the history ends at {labels[-1]}; it gives the levels up to the origin, "
                f"{_periods.label(origin, frequency)}",
                period=labels[-1],
            )
    return found


def agreeing(anchor: np.ndarray, given: np.ndarray, series: str, origin: int, frequency: str):
    """Raise unless `given` (history) equals `anchor` where both have a level, to `AGREEMENT`."""
    k = min(anchor.shape[0], given.shape[0])
    a, g = anchor[anchor.shape[0] - k :], given[given.shape[0] - k :]
    # A level that is not finite agrees with none (|a - inf| <= 1e-12 * inf would hold), and is
    # refused as a non-finite input is (design §8.1); the anchor's levels are finite (§5.3).
    bad = np.flatnonzero(~np.isfinite(g))
    if bad.size:
        i = int(bad[0])
        period = _periods.label(origin - k + 1 + i, frequency)
        raise InputError(
            f"history holds a value that is not finite ({float(g[i])!r}) in series {series!r} "
            f"at {period}",
            series=series,
            period=period,
        )
    same = np.abs(a - g) <= AGREEMENT * np.maximum(np.abs(a), np.abs(g))
    if not same.all():
        i = int(np.flatnonzero(~same)[0])
        period = _periods.label(origin - k + 1 + i, frequency)
        raise InputError(
            f"history and state.anchor disagree on series {series!r} at {period}: "
            f"{float(g[i])!r} and {float(a[i])!r} (they agree to a relative "
            f"{AGREEMENT:g} where both have a level)",
            series=series,
            period=period,
        )
