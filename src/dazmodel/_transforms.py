"""Transformations: the seven operations of design §6, chains of them and term lags.

An operation is a read-only mapping equal to its object in the file
(``{"op": "diff", "lag": 1}``) whose ``str`` is its text form
(``diff(lag=1)``). A `Chain` is a tuple of operations, applied in order.

Series are NumPy arrays with time along the last axis, oldest first.
`forward` takes levels and returns the transformed series without the
values it consumes: ``n - consumed`` of them, aligned with the *end* of the
input. `inverse` takes model-scale values and the levels just before them
(the anchor, oldest first, ending at the period before the first value) and
returns the levels for those values; only the last `consumed` anchor values
are read. Leading axes of the values to invert are independent paths that
share the anchor.

Numbers follow `dazflow.transforms` (its `_builtin.py`), the oracle. A
value outside an operation's domain, a non-finite input and a non-finite
result are `InputError`s naming the series and the period (design §6
records how they are passed and where this differs from `dazflow`).
"""

import math
import re
from collections.abc import Callable, Iterator, Mapping
from typing import Any, ClassVar

import numpy as np

from dazmodel._errors import InputError, ValidationError
from dazmodel._inputs import unmasked
from dazmodel._json import plain, text
from dazmodel._schema import problems, shaped

__all__ = ["Chain", "Operation", "parse_chain"]

# Below this |lmbda|, the second-order series in lmbda is exact to double precision: the
# threshold and the series are dazflow's (its D27), where l * log x could underflow.
_SMALL_LAMBDA = 1e-12


# --- where a value is --------------------------------------------------------------------


class _Where:
    """The series name and period labels, to name the value an error is about."""

    __slots__ = ("labels", "series")

    def __init__(self, series: str | None, labels: list[str] | None) -> None:
        self.series = series
        self.labels = labels

    def error(self, problem: str, index: int, rule: str | None = None) -> InputError:
        """An `InputError` about the value at `index` on the whole timeline."""
        name = "the series" if self.series is None else f"series {self.series!r}"
        if self.labels is None or index >= len(self.labels):
            at, period = f"position {index}", None
        else:
            at = period = self.labels[index]
        tail = f": {rule}" if rule else ""
        return InputError(f"{problem} in {name} at {at}{tail}", series=self.series, period=period)


def _labels(periods: Any, n: int, what: str, series: str | None = None) -> list[str] | None:
    if periods is None:
        return None
    labels = [text(p) for p in periods]
    if len(labels) != n:
        raise InputError(
            f"{len(labels)} periods given for {n} values; periods label {what}", series=series
        )
    return labels


def _array(x: Any, what: str, series: str | None = None) -> np.ndarray:
    """`x` as floats, or an `InputError` naming `what` and carrying `series` (#80)."""
    try:
        a = np.asarray(unmasked(x))  # a masked entry is NaN, refused as not finite (#43)
    except ValueError:  # ragged nesting
        raise InputError(
            f"{what} is not an array of numbers: its rows differ in length", series=series
        ) from None
    if a.dtype.kind not in "biuf":
        raise InputError(
            f"{what} is not an array of numbers (found dtype {a.dtype})", series=series
        )
    if a.ndim == 0:
        raise InputError(f"{what} is a single number, not a series", series=series)
    return a.astype(np.float64)


def _first(bad: np.ndarray) -> tuple[int, int] | None:
    """The earliest time position (last axis) where `bad` holds, and the first path there."""
    if not bad.any():
        return None
    rows = bad.reshape(-1, bad.shape[-1])
    i = int(np.flatnonzero(rows.any(axis=0))[0])
    return i, int(np.flatnonzero(rows[:, i])[0])


def _refuse(
    x: np.ndarray, bad: np.ndarray, where: _Where, offset: int, problem: str, rule: str | None
) -> None:
    """Raise at the earliest value of `x` where `bad` holds, naming it and its period."""
    found = _first(bad)
    if found is not None:
        i, row = found
        value = float(x.reshape(-1, x.shape[-1])[row, i])
        raise where.error(problem.format(value=value), offset + i, rule)


def _finite(x: np.ndarray, where: _Where, offset: int, problem: str) -> None:
    _refuse(x, ~np.isfinite(x), where, offset, problem + " ({value!r})", None)


# --- the operations ----------------------------------------------------------------------


class Operation(Mapping):
    """One operation of a chain (design §6): a read-only mapping and its text form.

    An operation equals its object in the file, ``{"op": "diff", "lag": 1}``,
    and ``str(op)`` is its text form, ``diff(lag=1)``. Build one with
    `Operation.from_dict`, as part of a `Chain`, or with `parse_chain`.

    Attributes
    ----------
    op : str
        The operation's name: ``diff``, ``seasonal_diff``, ``log``,
        ``logdiff``, ``growth``, ``logit`` or ``boxcox``.
    consumed : int
        How many leading levels `forward` leaves without a value, and how
        many anchor levels `inverse` reads: the lag or period, else 0.
    linear : bool
        True when the inverse is affine in the values given the anchor
        (``diff`` and ``seasonal_diff``).
    """

    op: ClassVar[str]
    linear: ClassVar[bool] = False
    _params: ClassVar[tuple[str, ...]] = ()
    _kinds: ClassVar[dict[str, type["Operation"]]] = {}

    __slots__ = ("_values",)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "op" in cls.__dict__:  # a concrete operation, not a shared base
            Operation._kinds[cls.op] = cls

    def __init__(self, *_values: Any) -> None:
        if not hasattr(type(self), "op"):  # the base class, or a shared base
            raise TypeError("build an operation with Operation.from_dict or parse_chain")
        object.__setattr__(self, "_values", _values)

    @classmethod
    def from_dict(cls, obj: Any, pointer: str = "") -> "Operation":
        """The operation a file's object describes, such as ``{"op": "diff", "lag": 1}``.

        Parameters
        ----------
        obj
            A mapping with ``op`` and the operation's parameters (design
            §5.3): ``lag`` (an integer ≥ 1) for ``diff``, ``logdiff`` and
            ``growth``, ``period`` (≥ 1) for ``seasonal_diff``, ``lmbda``
            (a finite number) for ``boxcox``, none for ``log`` and
            ``logit``. An `Operation` is returned as it is.
        pointer
            Where `obj` is, prefixed to the pointers of any problem.

        Raises
        ------
        ValidationError
            Every problem, by JSON pointer, as the file's schema states it.
        """
        if isinstance(obj, Operation):
            return obj
        if not isinstance(obj, Mapping):
            raise ValidationError([(pointer, "an operation is an object with an 'op'")])
        value = plain(obj, pointer)
        found = problems(value, "#/$defs/operation", pointer)
        if found:
            raise ValidationError(found)
        value = shaped(value, "#/$defs/operation")
        kind = cls._kinds[value["op"]]
        return kind(*(value[p] for p in kind._params))

    # Mapping protocol: {"op": ..., params}
    def __getitem__(self, key: str) -> Any:
        if key == "op":
            return self.op
        try:
            return self._values[self._params.index(key)]
        except ValueError:
            raise KeyError(key) from None

    def __iter__(self) -> Iterator[str]:
        yield "op"
        yield from self._params

    def __len__(self) -> int:
        return 1 + len(self._params)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Operation):
            return self.op == other.op and self._values == other._values
        return super().__eq__(other)

    def __hash__(self) -> int:
        return hash((self.op, *self._values))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"an operation is immutable; {name!r} cannot be set")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"an operation is immutable; {name!r} cannot be deleted")

    def __reduce__(self) -> tuple:
        return (type(self), self._values)

    def __str__(self) -> str:
        if not self._params:
            return self.op
        args = ", ".join(f"{p}={_text(v)}" for p, v in zip(self._params, self._values, strict=True))
        return f"{self.op}({args})"

    def __repr__(self) -> str:
        return f"<Operation {self}>"

    @property
    def consumed(self) -> int:
        return 0

    # The computations, on float arrays with time on the last axis. `_forward` returns the
    # series without its first `consumed` values and raises at the first value outside the
    # domain; `_inverse` gets the last `consumed` anchor levels.
    def _domain(self, x: np.ndarray) -> tuple[np.ndarray, str] | None:
        return None

    def _forward(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - each operation has one
        raise NotImplementedError

    def _anchor_domain(self, base: np.ndarray, horizon: int) -> tuple[np.ndarray, str] | None:
        """Where the `consumed` levels the inverse continues from are outside the domain.

        `horizon` is the number of values to invert.
        """
        return self._domain(base)

    def _inverse_domain(self, y: np.ndarray) -> tuple[np.ndarray, str] | None:
        return None

    def _inverse(self, y: np.ndarray, base: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def forward(self, x: Any, *, series: str | None = None, periods: Any = None) -> np.ndarray:
        """This operation applied to the levels `x`, as a chain of one.

        Parameters
        ----------
        x, series, periods
            As `Chain.forward` takes them.

        Returns
        -------
        numpy.ndarray
            ``n - consumed`` values, for the last periods of `x`.

        Raises
        ------
        InputError
            As `Chain.forward` raises it.
        """
        return Chain([self]).forward(x, series=series, periods=periods)

    def inverse(
        self, y: Any, anchor: Any = (), *, series: str | None = None, periods: Any = None
    ) -> np.ndarray:
        """This operation undone on `y`, continuing the levels `anchor`, as a chain of one.

        Parameters
        ----------
        y, anchor, series, periods
            As `Chain.inverse` takes them.

        Returns
        -------
        numpy.ndarray
            The levels, in `y`'s shape.

        Raises
        ------
        InputError
            As `Chain.inverse` raises it.
        """
        return Chain([self]).inverse(y, anchor, series=series, periods=periods)


def _text(v: Any) -> str:
    return str(v) if isinstance(v, int) else repr(float(v))


def _shift(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``(x[t], x[t - k])`` for every t that has an earlier value, along the last axis."""
    n = x.shape[-1]
    if k >= n:
        empty = x[..., :0]
        return empty, empty
    return x[..., k:], x[..., : n - k]


def _undo_lag(
    y: np.ndarray, base: np.ndarray, k: int, combine: Callable[[np.ndarray, np.ndarray], Any]
) -> np.ndarray:
    """Levels period by period: ``x[t] = combine(y[t], x[t - k])``, `base` the k levels before."""
    out = np.empty(y.shape)
    h = y.shape[-1]
    for start in range(0, h, k):
        stop = min(start + k, h)
        before = base[: stop - start] if start == 0 else out[..., start - k : stop - k]
        out[..., start:stop] = combine(y[..., start:stop], before)
    return out


def _positive(x: np.ndarray) -> tuple[np.ndarray, str]:
    return x <= 0, "values must be greater than 0"


class _Lagged(Operation):
    __slots__ = ()
    _params = ("lag",)

    def __init__(self, lag: int) -> None:
        super().__init__(lag)

    @property
    def consumed(self) -> int:
        return self._values[0]


class _Diff(_Lagged):
    __slots__ = ()
    op = "diff"
    linear = True

    def _forward(self, x):
        now, before = _shift(x, self.consumed)
        return now - before

    def _inverse(self, y, base):
        return _undo_lag(y, base, self.consumed, lambda v, b: v + b)


class _SeasonalDiff(_Diff):
    __slots__ = ()
    op = "seasonal_diff"
    _params = ("period",)


class _Log(Operation):
    __slots__ = ()
    op = "log"

    def _domain(self, x):
        return _positive(x)

    def _forward(self, x):
        return np.log(x)

    def _inverse(self, y, base):
        return np.exp(y)


class _LogDiff(_Lagged):
    __slots__ = ()
    op = "logdiff"

    def _domain(self, x):
        return _positive(x)

    def _forward(self, x):
        now, before = _shift(x, self.consumed)
        return np.log(now) - np.log(before)

    def _inverse(self, y, base):
        return _undo_lag(y, base, self.consumed, lambda v, b: b * np.exp(v))


class _Growth(_Lagged):
    __slots__ = ()
    op = "growth"

    def _domain(self, x):
        # A value is a denominator when there is a value `lag` periods after it.
        bad = np.zeros(x.shape, dtype=bool)
        _, before = _shift(x, self.consumed)
        bad[..., : before.shape[-1]] = before == 0
        return bad, "the earlier value must not be 0"

    def _anchor_domain(self, base, horizon):
        # As in the forward: a denominator only when there is a value `lag` periods after it.
        bad = base == 0
        bad[horizon:] = False
        return bad, "the earlier value must not be 0"

    def _forward(self, x):
        now, before = _shift(x, self.consumed)
        return now / before - 1.0

    def _inverse(self, y, base):
        return _undo_lag(y, base, self.consumed, lambda v, b: b * (1.0 + v))


class _Logit(Operation):
    __slots__ = ()
    op = "logit"

    def _domain(self, x):
        return (x <= 0) | (x >= 1), "values must be between 0 and 1, both excluded"

    def _forward(self, x):
        return np.log(x / (1.0 - x))

    def _inverse(self, y, base):
        with np.errstate(over="ignore"):  # exp(-y) overflows to infinity, giving 0
            return 1.0 / (1.0 + np.exp(-y))


class _BoxCox(Operation):
    __slots__ = ()
    op = "boxcox"
    _params = ("lmbda",)

    def __init__(self, lmbda: float) -> None:
        super().__init__(float(lmbda))

    @property
    def lmbda(self) -> float:
        return self._values[0]

    def _domain(self, x):
        return _positive(x)

    def _forward(self, x):
        lmbda, log_x = self.lmbda, np.log(x)
        if abs(lmbda) < _SMALL_LAMBDA:
            # (x**l - 1) / l = log x (1 + l log x / 2 + O(l**2)), exact to double precision.
            return log_x * (1 + lmbda * log_x / 2)
        return np.expm1(lmbda * log_x) / lmbda

    def _inverse_domain(self, y):
        if self.lmbda == 0:
            return None
        return self.lmbda * y + 1 <= 0, f"{self.lmbda!r} * value + 1 must be greater than 0"

    def _inverse(self, y, base):
        lmbda = self.lmbda
        if abs(lmbda) < _SMALL_LAMBDA:
            return np.exp(y * (1 - lmbda * y / 2))
        return np.exp(np.log1p(lmbda * y) / lmbda)


# --- chains ------------------------------------------------------------------------------


class Chain(tuple):
    """A chain of operations, applied in order (design §6): a tuple of `Operation`.

    Parameters
    ----------
    operations
        Operations, or mappings as a file stores them
        (``[{"op": "log"}, {"op": "diff", "lag": 1}]``), such as a chain
        in a `Model`'s ``spec``.

    Raises
    ------
    ValidationError
        Every invalid operation, by JSON pointer (``/1/lag``).

    Notes
    -----
    ``str(chain)`` is the text form, the operations' text forms joined by
    ``", "`` (``"log, diff(lag=1)"``), which `parse_chain` reads back. A
    chain is plain JSON wherever a document takes one: it goes into a
    ``spec`` as it is.
    """

    def __new__(cls, operations: Any = ()) -> "Chain":
        if isinstance(operations, str | bytes | Mapping):
            raise ValidationError([("", "a chain is an array of operations")])
        found: list[tuple[str, str]] = []
        ops = []
        for i, obj in enumerate(operations):
            try:
                ops.append(Operation.from_dict(obj, f"/{i}"))
            except ValidationError as err:
                found.extend(err.problems)
        if found:
            raise ValidationError(found)
        return super().__new__(cls, ops)

    def __getnewargs__(self) -> tuple:
        return (tuple(self),)

    def __getitem__(self, index: Any) -> Any:
        item = super().__getitem__(index)
        return Chain(item) if isinstance(index, slice) else item

    def __str__(self) -> str:
        return ", ".join(str(o) for o in self)

    def __repr__(self) -> str:
        return f"parse_chain({str(self)!r})"

    @property
    def consumed(self) -> int:
        """How many leading levels `forward` uses up: the sum of the lags and periods."""
        return sum(o.consumed for o in self)

    def forward(
        self, x: Any, *, lag: int = 0, series: str | None = None, periods: Any = None
    ) -> np.ndarray:
        """The chain applied to the levels `x`, then shifted by a term's `lag`.

        Parameters
        ----------
        x
            Levels, oldest first, along the last axis (leading axes are
            independent series).
        lag
            A term's lag (design §6): the value at period t is the
            transformed series at t - lag.
        series
            The series' name, for errors.
        periods
            One label per value of `x`, for errors (``"2025Q4"``).

        Returns
        -------
        numpy.ndarray
            ``n - consumed - lag`` values, for the last periods of `x`.

        Raises
        ------
        InputError
            A non-finite value, a value outside an operation's domain or a
            non-finite result, naming the series and the period of the
            level at fault (its position without `periods`).
        """
        if isinstance(lag, bool) or not isinstance(lag, int | np.integer) or lag < 0:
            raise InputError(f"a term's lag is an integer of 0 or more, not {lag!r}", series=series)
        a = _array(x, "the series" if series is None else f"series {series!r}", series)
        where = _Where(series, _labels(periods, a.shape[-1], "the values of the series", series))
        a = self._forward(a, where, 0)
        n = a.shape[-1]
        return a[..., : max(n - int(lag), 0)]

    def _forward(self, a: np.ndarray, where: _Where, offset: int) -> np.ndarray:
        _finite(a, where, offset, "a value is not finite")
        for o in self:
            domain = o._domain(a)
            if domain is not None:
                _refuse(
                    a, domain[0], where, offset, o.op + " is not defined for {value!r}", domain[1]
                )
            with np.errstate(all="ignore"):
                a = o._forward(a)
            offset += o.consumed
            _finite(a, where, offset, f"{o.op} gives a value that is not finite")
        return a

    def inverse(
        self, y: Any, anchor: Any = (), *, series: str | None = None, periods: Any = None
    ) -> np.ndarray:
        """Levels from the model-scale values `y`, continuing the levels `anchor`.

        Parameters
        ----------
        y
            Values on the chain's scale for the periods after the anchor,
            along the last axis; leading axes are independent paths (draws,
            scenarios) that share the anchor.
        anchor
            The levels just before `y`, oldest first, one series. Only the
            last `consumed` are read; a chain without lags needs none.
        series
            The series' name, for errors.
        periods
            One label per anchor value, then one per value of `y`.

        Returns
        -------
        numpy.ndarray
            The levels, in `y`'s shape.

        Raises
        ------
        InputError
            An anchor shorter than `consumed`, a non-finite value, an anchor
            level outside an operation's domain (for ``growth``, a 0 that one
            of the values is divided by), a value with no level (the
            inverse of ``boxcox``) or a non-finite level, naming the series
            and the period.
        """
        v = _array(y, "the values to invert", series)
        base = _array(anchor, "the anchor", series)
        if base.ndim != 1:
            raise InputError("the anchor is one series of levels, oldest first", series=series)
        where = _Where(
            series,
            _labels(periods, len(base) + v.shape[-1], "the anchor, then the values", series),
        )
        need = self.consumed
        if len(base) < need:
            raise where.error(
                f"the chain {str(self)!r} needs {need} anchor values, "
                f"and {len(base)} were given, before the value",
                len(base),
            )
        start = len(base) - need
        base = base[start:]
        # Each operation's anchor is the levels through the operations before it.
        anchors = [base]
        offsets = [start]
        _finite(base, where, start, "an anchor value is not finite")
        for o in self[:-1]:
            anchors.append(Chain([o])._forward(anchors[-1], where, offsets[-1]))
            offsets.append(offsets[-1] + o.consumed)
        # The levels each inverse continues from are in its domain, the last operation's too:
        # `logdiff` refuses the anchors `log, diff` refuses (#69).
        for o, a, offset in zip(self, anchors, offsets, strict=False):
            read = a[len(a) - o.consumed :]
            domain = o._anchor_domain(read, v.shape[-1])
            if domain is not None:
                problem = o.op + " is not defined for {value!r}"
                _refuse(read, domain[0], where, offset + len(a) - o.consumed, problem, domain[1])
        first = start + len(base)
        _finite(v, where, first, "a value to invert is not finite")
        for o, a in reversed(list(zip(self, anchors, strict=False))):
            domain = o._inverse_domain(v)
            if domain is not None:
                problem = f"the inverse of {o.op} is not defined for " + "{value!r}"
                _refuse(v, domain[0], where, first, problem, domain[1])
            with np.errstate(all="ignore"):
                v = o._inverse(v, a[len(a) - o.consumed :])
            _finite(v, where, first, f"the inverse of {o.op} gives a level that is not finite")
        return v


# --- the text form -----------------------------------------------------------------------

# dazflow's grammar (its transforms/_base.py): ``name`` or ``name(param=value, ...)``.
_PIECE = re.compile(r"(?P<op>[A-Za-z_][\w.-]*)\s*(?:\((?P<args>[^()]*)\))?", re.ASCII)
_ARG = re.compile(r"\s*(?P<name>[A-Za-z_]\w*)\s*=\s*(?P<value>[^,=\s]+)\s*", re.ASCII)
# Decimal literals only: no ``nan``, ``inf`` or ``1_0``, which Python's float() would take.
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_INTEGER = re.compile(r"[+-]?\d+", re.ASCII)
_UNSET = ("None", "null")

# Each operation's parameters, and the lag dazflow defaults to.
_PARAMS = {
    "diff": ("lag",),
    "seasonal_diff": ("period",),
    "log": (),
    "logdiff": ("lag",),
    "growth": ("lag",),
    "logit": (),
    "boxcox": ("lmbda",),
}
_UNRESOLVED = {
    "period": "seasonal_diff needs its period, which dazmodel does not read from a frequency: "
    "write seasonal_diff(period=4) for quarterly data, 12 for monthly",
    "lmbda": "boxcox needs lmbda, which dazmodel does not estimate: write boxcox(lmbda=...) "
    "with the value the fit used",
}


def _split(text: str) -> list[str] | None:
    """The pieces of `text` between commas outside parentheses, or None if they do not nest."""
    pieces, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
            if depth > 1:
                return None
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return None
        elif ch == "," and depth == 0:
            pieces.append(text[start:i])
            start = i + 1
    if depth:
        return None
    pieces.append(text[start:])
    return pieces


def _number(text: str) -> int | float | None:
    if not _NUMBER.fullmatch(text):
        return None
    return int(text) if _INTEGER.fullmatch(text) else float(text)


def _piece(piece: str, i: int) -> tuple[dict | None, list[tuple[str, str]]]:
    """The object one operation's text describes, or the problems with it."""
    at = f"/{i}"
    if not piece:
        return None, [(at, "an empty operation: two commas in a row, or one at an end")]
    m = _PIECE.fullmatch(piece)
    if m is None:
        return None, [(at, "not of the form name or name(param=value, ...), e.g. diff(lag=4)")]
    op = m["op"]
    if op not in _PARAMS:
        known = ", ".join(_PARAMS)
        return None, [(f"{at}/op", f"{op!r} is not an operation; the operations are {known}")]
    obj: dict[str, Any] = {"op": op}
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    args = m["args"]
    for part in args.split(",") if args is not None and args.strip() else []:
        a = _ARG.fullmatch(part)
        if a is None:
            found.append((at, f"the parameter {part.strip()!r} is not name=value"))
            continue
        name, text = a["name"], a["value"]
        where = f"{at}/{name}"
        if name in seen:
            found.append((where, f"{name!r} is given twice"))
            continue
        seen.add(name)
        if op == "boxcox" and name == "bound":
            # dazflow's bound on an estimated lmbda: it changes nothing once lmbda is set.
            value = _number(text)
            if value is None or not math.isfinite(value) or value <= 0:
                found.append((where, f"bound is a positive number, not {text!r}"))
            continue
        if name not in _PARAMS[op]:
            takes = ", ".join(_PARAMS[op])
            found.append(
                (
                    where,
                    f"{op} takes {takes}, not {name!r}" if takes else f"{op} takes no parameter",
                )
            )
            continue
        if text in _UNSET and name in _UNRESOLVED:
            continue  # dazflow's unset parameter, refused below
        value = _number(text)
        if value is None:
            what = "a number" if name == "lmbda" else "an integer"
            found.append((where, f"{text!r} is not a number; {name} is {what}"))
            continue
        obj[name] = value
    for name in _PARAMS[op]:
        if name in _UNRESOLVED and name not in obj and f"{at}/{name}" not in {p for p, _ in found}:
            found.append((f"{at}/{name}", _UNRESOLVED[name]))
    if _PARAMS[op] == ("lag",) and "lag" not in seen:
        obj["lag"] = 1
    return obj, found


def parse_chain(text: str) -> Chain:
    """The chain a text form describes, such as ``"log, diff(lag=1)"`` (design §6).

    The text is `dazflow`'s grammar: operations separated by commas, each
    ``name`` or ``name(param=value, ...)``. ``diff``, ``logdiff`` and
    ``growth`` default to ``lag=1``; ``seasonal_diff`` needs its ``period``
    and ``boxcox`` its ``lmbda``, which `dazmodel` neither reads from a
    frequency nor estimates. ``boxcox``'s ``bound``, which `dazflow` prints
    and which only bounds an estimate, is accepted and dropped. ``str`` of
    the chain gives the text back, in this resolved form.

    Parameters
    ----------
    text
        The chain's text; the empty string is the empty chain.

    Returns
    -------
    Chain
        A tuple of operations, each equal to its object in a file, so the
        chain goes into a ``spec`` as it is.

    Raises
    ------
    ValidationError
        Every problem, by the pointer of the operation in the chain (``/1``,
        ``/1/lag``), or ``""`` when the parentheses do not nest.
    TypeError
        `text` is not a string.

    Examples
    --------
    >>> c = parse_chain("log, diff")
    >>> str(c)
    'log, diff(lag=1)'
    >>> c[1] == {"op": "diff", "lag": 1}
    True
    """
    if not isinstance(text, str):
        raise TypeError(f"parse_chain takes a string, not a {type(text).__name__}")
    if not text.strip():
        return Chain()
    pieces = _split(text)
    if pieces is None:
        raise ValidationError(
            [("", f"the parentheses in {text!r} do not open and close one level deep")]
        )
    found: list[tuple[str, str]] = []
    objs = []
    for i, raw in enumerate(pieces):
        piece = raw.strip()
        obj, problems_here = _piece(piece, i)
        if obj is not None and not problems_here:
            try:
                Operation.from_dict(obj, f"/{i}")
            except ValidationError as err:
                problems_here = list(err.problems)
        found.extend((p, f"in {piece!r}: {m}" if piece else m) for p, m in problems_here)
        objs.append(obj)
    if found:
        raise ValidationError(found)
    return Chain(objs)
