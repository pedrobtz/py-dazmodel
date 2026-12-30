"""Segmented sets: one model per population, and the rule that routes each row to one (D17).

A ``set`` of kind ``segmented`` names its key columns (``by``), the model id
each key routes to (``routes``) and an optional ``fallback`` model (design
§5.6). This module holds what such a set adds to a `ModelSet`:

- `problems`, the reader's checks of the block that its schema cannot
  state, and `refuse_time`, which refuses one of time-series models;
- `block`, the ``set`` block `segmented` writes for a mapping of keys;
- `predict`, which scores each route's rows with its model and puts them
  back in the data's order (design §8.7).

Keys match as JSON values do (`token`): a string only the same string, an
integer the same number (so 3.0 matches 3), nothing else; None, NaN and
pandas' NA and NaT are missing and match no route. NumPy only: a pandas
frame is read through its own methods and its missing values are known by
their type's name, so pandas is never imported here.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np

from dazmodel import _inputs, _predict
from dazmodel._errors import InputError, UnsupportedError, ValidationError
from dazmodel._ids import canonical
from dazmodel._json import text
from dazmodel._prediction import Prediction
from dazmodel._schema import Found

__all__ = ["KIND", "block", "is_segmented", "predict", "problems", "refuse_time"]

KIND = "segmented"

# A key integer's magnitude is below this, as every integer of a file's (design §5.6, §7.3).
_INTEGER_LIMIT = 2**53

# The unmatched keys a message lists; the rest are counted.
SHOWN = 5

Problem = tuple[str, str]
# A key value as JSON equality compares it: ("s", text), ("i", number), None for a missing
# value, or ("x", text) for a value that matches no key (a boolean, a fraction, an object).
Token = tuple[str, Any] | None


def is_segmented(the_set: Any) -> bool:
    """True for a ``set`` block of kind ``segmented``."""
    return isinstance(the_set, Mapping) and the_set.get("kind") == KIND


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


# --- keys -------------------------------------------------------------------------------------


def _pandas_missing(value: Any) -> bool:
    kind = type(value)
    return kind.__module__.split(".")[0] == "pandas" and kind.__name__ in ("NAType", "NaTType")


def token(value: Any) -> Token:
    """`value` as a key token: what JSON equality compares, or None when it is missing (§5.6)."""
    if value is None or _pandas_missing(value):
        return None
    if isinstance(value, str):
        return ("s", text(value))  # its value, as JSON compares it, whatever its __str__ (#54)
    if isinstance(value, bool | np.bool_):  # true is not 1
        return ("x", repr(bool(value)))
    # Python's and NumPy's numbers only: a Fraction or a Decimal is no JSON value (#55).
    if isinstance(value, int | np.integer):
        return ("i", int(value))
    if isinstance(value, float | np.floating):
        number = float(value)
        if math.isnan(number):
            return None
        if math.isfinite(number) and number.is_integer():
            return ("i", int(number))
        return ("x", repr(number))
    if isinstance(value, np.datetime64 | np.timedelta64) and np.isnat(value):
        return None
    return ("x", repr(value))


def _shown(item: Token) -> str:
    kind, value = item
    return repr(value) if kind == "s" else str(value)


def key_text(by: Sequence[str], tokens: Sequence[Token]) -> str:
    """A key as messages write it: ``segment = 'sme'``, ``region = 'north', band missing``."""
    return ", ".join(
        f"{column} missing" if t is None else f"{column} = {_shown(t)}"
        for column, t in zip(by, tokens, strict=True)
    )


def _sequence(column: Any) -> bool:
    return isinstance(column, Sequence) and not isinstance(column, str | bytes)


def _pandas(column: Any) -> bool:
    """A pandas Series, Index or array (an ExtensionArray, a Categorical), not a scalar."""
    return (
        not isinstance(column, np.ndarray)
        and hasattr(column, "to_numpy")
        and hasattr(column, "__len__")
    )


def _scalar(column: Any) -> bool:
    """One row: a string, a number, None or a 0-d array (design §9, a scalar is one row)."""
    if isinstance(column, str | bytes):
        return True
    try:
        return np.shape(column) == ()
    except ValueError:  # ragged nesting: a sequence of rows
        return False


def _values(column: Any, name: str) -> list:
    """A key column's values as Python objects, one per row (a scalar is one row).

    Read as an array, as `_inputs` reads a column (#51): a pandas object through
    its ``to_numpy`` (NA and NaT included), anything else through
    ``np.asarray(column, dtype=object)``, so a string, a number or None is a
    0-d array, one row, and any array-like gives its rows.
    """
    if _pandas(column):
        column = np.asarray(column.to_numpy())
    elif not isinstance(column, np.ndarray):
        try:
            column = np.asarray(column, dtype=object)
        except ValueError:  # pragma: no cover - NumPy builds ragged object arrays
            raise InputError(f"column {name!r} is not one column", series=name) from None
    if column.ndim == 0:
        return [column[()]]
    if column.ndim > 1:
        raise InputError(
            f"column {name!r} is not one column: its shape is {column.shape}", series=name
        )
    # tolist() gives Python values, but turns datetimes into integers: those stay NumPy's.
    return column.tolist() if column.dtype.kind in "biufUSO" else list(column)


def _length(column: Any) -> int:
    """The rows of an input column, as `_inputs.columns` counts them (a scalar is one row)."""
    if _scalar(column):
        return 1
    try:
        return np.shape(column)[0]
    except ValueError:  # ragged: its rows are its items
        return len(column)


def _take(column: Any, positions: np.ndarray) -> Any:
    """`column` at `positions`, as `predict` reads a column (a scalar is its only row).

    A pandas object keeps its type (`predict` reads a nullable array's NA as
    missing); a masked array its mask; any other array-like gives the rows
    of ``np.asarray(column)``, which is how `predict` would read it (#51).
    """
    if hasattr(column, "iloc"):
        return column.iloc[positions]
    if _pandas(column) and hasattr(column, "take"):
        return column.take(positions)
    if _scalar(column):
        return column
    if isinstance(column, np.ndarray):
        return column[positions]
    try:
        return np.asarray(column)[positions]
    except (ValueError, IndexError):  # ragged: its rows as they are, refused by `predict`
        return [column[i] for i in positions.tolist()]


def _keys(data: Any, by: Sequence[str], frame: bool) -> tuple[list[tuple[Token, ...]], int]:
    """Each row's key, as tokens in `by`'s order, and the number of rows."""
    columns: list[list[Token]] = []
    if frame:
        _inputs.flat_columns(data)
    for name in by:
        if name not in (data.columns if frame else data):
            raise InputError(
                f"the data has no column {name!r}, which routes the rows (set.by)", series=name
            )
        column = data[name]
        if frame and getattr(column, "ndim", 1) != 1:
            raise InputError(f"the frame has two columns named {name!r}", series=name)
        columns.append([token(v) for v in _values(column, name)])
    lengths = {name: len(c) for name, c in zip(by, columns, strict=True)}
    if len(set(lengths.values())) > 1:
        listed = ", ".join(f"{name!r} has {k}" for name, k in lengths.items())
        raise InputError(f"the key columns have different numbers of rows: {listed}")
    n = len(data) if frame else len(columns[0])
    return list(zip(*columns, strict=True)), n


# --- what loading refuses ---------------------------------------------------------------------


def _inexact(value: Any) -> bool:
    """An integral float of magnitude 2^53 or more, which no 64-bit integer key matches (#55)."""
    return isinstance(value, float) and value.is_integer() and abs(value) >= _INTEGER_LIMIT


def _kind_of(value: Any) -> str | None:
    if isinstance(value, str):
        return "a string"
    if isinstance(value, int | float) and not isinstance(value, bool):
        return "an integer"
    return None  # the schema refuses it


def problems(
    the_set: Any, ids: Sequence[Any], found: Sequence[Problem], read: Collection[str] = ()
) -> list[Problem]:
    """The checks of a segmented ``set`` that its schema cannot state (design §5.6, §7.3).

    Parameters
    ----------
    the_set
        The file's ``set`` block, as parsed.
    ids
        The file's model ids, in file order; None where an entry has none.
    found
        The schema's problems: a part it refused is not checked again, and
        a model no route reaches is reported only when the block passed every
        other check (a wrong id would otherwise be reported twice).
    """
    if not is_segmented(the_set):
        return []
    refused = Found(found)  # once: asked once per route (#67)
    out: list[Problem] = []
    known = {i for i in ids if isinstance(i, str)}
    by = the_set.get("by")
    if "/set/by" in refused or not isinstance(by, list):
        by = None  # the schema has refused the columns: the keys are not checked against them
    columns = frozenset(by or ())  # membership in linear time (#52)
    routes = the_set.get("routes")
    routes = routes if isinstance(routes, list) else []
    seen: dict[bytes, int] = {}
    kinds: dict[str, tuple[str, int]] = {}
    for k, route in enumerate(routes):
        here = f"/set/routes/{k}"
        if not isinstance(route, Mapping):
            continue
        model_id = route.get("id")
        if isinstance(model_id, str) and f"{here}/id" not in refused and model_id not in known:
            out.append((f"{here}/id", "no model of the file has this id"))
        key = route.get("key")
        if by is None or not isinstance(key, Mapping):
            continue
        for column in by:
            if column not in key:
                out.append(
                    (f"{here}/key/{_escape(column)}", f"{column!r} is required: set.by names it")
                )
        for column in key:
            if column not in columns:
                out.append(
                    (
                        f"{here}/key/{_escape(column)}",
                        f"{column!r} is not a column of set.by ({', '.join(map(repr, by))})",
                    )
                )
        for column in by:
            value = key.get(column)
            if _inexact(value) and f"{here}/key/{_escape(column)}" not in refused:
                out.append(
                    (
                        f"{here}/key/{_escape(column)}",
                        f"is {value!r}, an integer of magnitude 2^53 or more, which a double "
                        "does not hold exactly: a key is an integer below 2^53 (design §5.6)",
                    )
                )
                continue
            kind = _kind_of(value)
            if kind is None:
                continue
            first = kinds.setdefault(column, (kind, k))
            if first[0] != kind:
                out.append(
                    (
                        f"{here}/key/{_escape(column)}",
                        f"is {kind}, but /set/routes/{first[1]}/key/{_escape(column)} is "
                        f"{first[0]}: one key column's values are all strings or all integers",
                    )
                )
        if key.keys() == columns and f"{here}/key" not in refused:
            try:
                text = canonical(dict(key))
            except ValidationError:  # pragma: no cover - the schema has refused such a value
                continue
            if text in seen:
                out.append(
                    (
                        f"{here}/key",
                        f"the key {{{key_text(by, [token(key[c]) for c in by])}}} is already "
                        f"that of /set/routes/{seen[text]}: one route per key",
                    )
                )
            else:
                seen[text] = k
    fallback = the_set.get("fallback")
    if isinstance(fallback, str) and "/set/fallback" not in refused and fallback not in known:
        out.append(("/set/fallback", "no model of the file has this id"))
    if not out and "/set" not in refused:
        reached = {r.get("id") for r in routes if isinstance(r, Mapping)} | {fallback, *read}
        for i, model_id in enumerate(ids):
            if isinstance(model_id, str) and model_id not in reached:
                out.append(
                    (
                        f"/models/{i}",
                        "no route of the segmented set (set.routes) takes this model, it is not "
                        "set.fallback and no model term reads it: every model of a segmented set scores some rows",
                    )
                )
    return out


def refuse_time(the_set: Any, models: Sequence[Any]) -> None:
    """A segmented set of time-series models needs a newer dazmodel (design §5.6)."""
    if not is_segmented(the_set):
        return
    timed = [m.name for m in models if m.spec.get("time") is not None]
    if timed:
        which = (
            f"its model {timed[0]!r} has"
            if len(timed) == 1
            else f"its models {', '.join(map(repr, timed))} have"
        )
        raise UnsupportedError(
            f"a segmented set routes the rows of one frame, and {which} a time layer "
            "(spec.time): routing scenarios to time-series models needs a newer dazmodel"
        )


# --- the block segmented() writes -------------------------------------------------------------


def columns_of(by: Any) -> list[str]:
    """`segmented`'s `by` as the list of key columns."""
    if isinstance(by, str):
        return [by]
    if _sequence(by) and all(isinstance(c, str) for c in by):
        return list(by)
    raise TypeError(f"by is a column name or a sequence of column names, not {by!r}")


def block(keys: Sequence[Any], ids: Sequence[str], by: list[str], fallback: str | None) -> dict:
    """The ``set`` block of a segmented set: each key in `keys` routes to the id in `ids`.

    A key is a value, or a tuple of one value per column of `by`.

    Raises
    ------
    ValidationError
        A key whose number of values is not the number of columns, at
        ``/set/routes/<k>/key``.
    """
    routes, wrong = [], []
    # With no column, or a column named twice, the schema refuses set.by, and names the repeat
    # (#75): a key's length is then not what is wrong.
    distinct = bool(by) and len(set(by)) == len(by)
    for k, (key, model_id) in enumerate(zip(keys, ids, strict=True)):
        values = key if isinstance(key, tuple) else (key,)
        if distinct and len(values) != len(by):
            wrong.append(
                (
                    f"/set/routes/{k}/key",
                    f"the key {key!r} has {_count(len(values), 'value')}, and set.by names "
                    f"{_count(len(by), 'column')} ({', '.join(map(repr, by))})",
                )
            )
        routes.append({"key": dict(zip(by, values, strict=False)), "id": model_id})
    if wrong:
        raise ValidationError(wrong)
    return {"kind": KIND, "by": by, "routes": routes, "fallback": fallback}


# --- scoring ----------------------------------------------------------------------------------


def _levels(levels: Any, models: Sequence[Any]) -> tuple[float, ...]:
    """The set's levels: one set for every row, whichever model scores it (design §8.7)."""
    lacking = [m.name for m in models if not isinstance(m.spec.get("uncertainty"), Mapping)]
    if levels is None:
        return () if lacking else _predict.DEFAULT_LEVELS
    out = _predict._levels(levels, {})  # checked as for a model with uncertainty
    if out and lacking:
        raise InputError(
            f"model {lacking[0]!r} has no uncertainty (spec.uncertainty is null or absent), so "
            "the segmented set's predictions have no intervals; leave levels out"
        )
    return out


def _listed(by: Sequence[str], unmatched: Mapping[tuple, list[int]]) -> str:
    """The unmatched keys, with their row counts and first positions, the first `SHOWN` of them."""
    items = list(unmatched.items())
    parts = []
    for tokens, (count, first) in items[:SHOWN]:
        if count == 1:
            parts.append(f"{key_text(by, tokens)} (1 row, at position {first})")
        else:
            parts.append(f"{key_text(by, tokens)} ({count} rows, first at position {first})")
    text = ", ".join(parts)
    if len(items) > SHOWN:
        text += f" and {_count(len(items) - SHOWN, 'more key')}"
    return text


def _subset(data: Any, positions: np.ndarray, frame: bool, model: Any, by: Sequence[str], n: int):
    """The rows of `data` at `positions`, the columns `model` reads and the keys'."""
    if frame:
        return data.iloc[positions]
    out = {}
    for name in dict.fromkeys([*by, *_inputs.series_of(model)]):
        if name not in data:
            continue  # the model's predict names the missing column
        out[name] = _take(data[name], positions)  # its length checked by `_lengths`
    return out


def _lengths(data: Mapping, models: Sequence[Any], by: Sequence[str], n: int) -> None:
    """Every column some model of the set reads has the key columns' rows (#55, #77).

    Checked before routing, so that a call with no row, or with no row for some model,
    refuses what `Model.predict` on the same mapping would refuse.
    """
    for model in models:
        for term in model.spec["terms"]:
            name = term.get("series") if term["type"] == "series" else None
            if name is None or name not in data:
                continue
            k = _length(data[name])
            if k != n:
                raise InputError(
                    f"the columns have different numbers of rows: {by[0]!r} has {n}, {name!r} "
                    f"has {k}",
                    series=name,
                )


def predict(
    ms: Any, data: Any, *, levels: Any = None, history: Any = None, what: str = "mean"
) -> Prediction:
    """Score a segmented set: each route's rows with its model, in `data`'s order (design §8.7)."""
    if not isinstance(what, str) or what not in ("mean", "link"):
        raise ValueError(f"what is 'mean' or 'link', not {what!r}")
    models = list(ms)
    for m in models:
        if m.spec.get("errors") is not None:
            raise UnsupportedError(
                f"model {m.name!r} has AR errors (spec.errors), which dazmodel scores from "
                "version 0.2"
            )
    if history is not None:
        raise InputError(
            "history is the levels up to a time-series model's origin; the models of a "
            "segmented set have no time layer (spec.time), so their rows need none"
        )
    resolved = _levels(levels, models)
    frame = _inputs.is_frame(data)
    if not frame and not isinstance(data, Mapping):
        raise TypeError(
            "data is a pandas DataFrame or a mapping of column names to arrays, "
            f"not a {type(data).__name__}"
        )
    the_set = ms.set
    by = list(the_set["by"])
    keys, n = _keys(data, by, frame)
    if not frame:
        _lengths(data, models, by, n)
    table = {tuple(token(r["key"][c]) for c in by): k for k, r in enumerate(the_set["routes"])}
    route_of = np.empty(n, dtype=np.intp)
    unmatched: dict[tuple, list[int]] = {}
    for i, key in enumerate(keys):
        k = table.get(key, -1)
        route_of[i] = k
        if k < 0:
            unmatched.setdefault(key, [0, i])[0] += 1
    fallback = the_set.get("fallback")
    if unmatched and fallback is None:
        total = int((route_of < 0).sum())
        raise InputError(
            f"set.routes has no route for the key of {_count(total, 'row')}: "
            f"{_listed(by, unmatched)}; the set has no fallback model (set.fallback) to score "
            "them",
            series=by[0] if len(by) == 1 else None,
        )

    by_id = {m.id: m for m in models}
    mean = np.empty(n)
    lower = np.empty((len(resolved), n)) if resolved else None
    upper = np.empty((len(resolved), n)) if resolved else None
    names: list[str] = [""] * n  # each row's model, by name (#87)
    notes: list[str] = []
    order = np.argsort(route_of, kind="stable")  # each group's positions stay ascending
    groups = np.split(order, np.flatnonzero(np.diff(route_of[order])) + 1) if n else []
    groups.sort(key=lambda g: (route_of[g[0]] < 0, route_of[g[0]]))  # the routes, then the rest
    for positions in groups:
        k = int(route_of[positions[0]])
        if k >= 0:
            route = the_set["routes"][k]
            model = by_id[route["id"]]
            where = key_text(by, [token(route["key"][c]) for c in by])
        else:
            model, where = by_id[fallback], "fallback"
        prefix = f"model {model.name!r} ({where}): "
        rows = _subset(data, positions, frame, model, by, n)
        try:
            got = _predict.predict(model, rows, levels=resolved, what=what, rows=positions)
        except InputError as err:
            raise InputError(prefix + str(err), series=err.series, period=err.period) from None
        mean[positions] = got.mean
        for i in positions.tolist():
            names[i] = model.name
        if resolved:
            lower[:, positions] = got.lower
            upper[:, positions] = got.upper
        notes += [prefix + note for note in got.notes]
    if unmatched:
        total = int((route_of < 0).sum())
        verb = "has no route and is" if total == 1 else "have no route and are"
        notes.append(
            f"{_count(total, 'row')} {verb} scored by the fallback model "
            f"{by_id[fallback].name!r}: {_listed(by, unmatched)}"
        )
    return Prediction(
        mean,
        levels=resolved,
        lower=lower,
        upper=upper,
        notes=notes,
        index=data.index if frame else None,
        model=names,
    )
