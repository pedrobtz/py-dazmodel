"""What every adapter shares (design §10.1): from a library's fitted design to a `Model`.

An adapter reads what its library knows into a `Fitted` (the coefficients
and their columns, the design matrix and target it was fitted on, the
library's fitted values, the link and the uncertainty) and calls `export`.
A library that keeps neither its design nor its target (scikit-learn) gives
instead a function that predicts from a design, and `export` rebuilds the
design from `data` and checks the coefficients against that function.
`export` does the rest, the same for every library:

- `terms` maps each column of the fitted design to a term (`columns`): a
  series with its chain and lag, the constant or a trend;
- `target` names the target and its chain (`target_of`);
- without `data` the model is the coefficients on those terms;
- with `data`, the raw frame, every column is rebuilt through its term and
  compared with the fitted design, the target with what was fitted and the
  fitted values with the library's, each to `_limits.PARITY`; a frame
  indexed by period gives the model a time layer, whose `state` comes from
  `data`; `inputs.range` and one check are filled.

NumPy only: a pandas frame is read through its own methods, as `predict`
reads one (`dazmodel._inputs`).
"""

import importlib.metadata
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dazmodel import _corrections, _inputs, _periods
from dazmodel._container import Model
from dazmodel._errors import InputError, ValidationError
from dazmodel._limits import PARITY
from dazmodel._predict import _inverse_link
from dazmodel._transforms import Chain, Operation, parse_chain

__all__ = [
    "ANCHORING",
    "CHECK_HORIZON",
    "CHECK_ROWS",
    "DRAWS",
    "SEED",
    "Column",
    "Fitted",
    "Target",
    "columns",
    "export",
    "target_of",
]

#: The anchoring an exported time-series model takes: `dazflow`'s default (design §8.3).
ANCHORING = {"rule": "decay", "decay": 0.5}

#: The draws and seed of a `growth` target's simulation: `dazflow`'s defaults (design §8.4).
DRAWS, SEED = 2000, 0

#: The rows of the fit a cross-sectional check holds (at most), and the periods of the one
#: scenario a time-series check holds (design §8.6).
CHECK_ROWS, CHECK_HORIZON = 5, 4

_TERM_KEYS = ("type", "series", "chain", "lag", "start")
_TYPES = ("const", "trend", "series")


@dataclass(frozen=True)
class Fitted:
    """What a library's fitted object gives an export, read by its adapter.

    Attributes
    ----------
    library
        The library's name, for messages and ``fit.library`` (``statsmodels``).
    version
        Its installed version, or None when unknown.
    estimator
        ``fit.estimator``, such as ``statsmodels.OLS``.
    columns
        The names of the fitted design's columns, in coefficient order.
    estimates
        The coefficients, one per column.
    exog
        The fitted design, one row per observation and one column per term,
        or None when the library does not keep it (then `predict` is given).
    endog
        The target as it was fitted, one value per row, or None.
    fitted
        The library's fitted values on the mean scale (g⁻¹ of the linear
        predictor), one per row, or None with `exog`.
    fitted_name
        What the library calls them, for messages (``fittedvalues``).
    link
        ``identity``, ``logit`` or ``log``.
    uncertainty
        ``spec.uncertainty``, or None.
    target
        The library's name for the target column, or None when it has no
        single one.
    rows
        The fit's row labels (a frame's index), or None.
    statistics
        Entries for the top of ``fit``: fit statistics (``r2``, ``aic``),
        a classifier's ``classes``, a pipeline's steps.
    params
        ``fit.params``: the options the library fitted with (every adapter has some).
    predict
        Without `exog`: the library's predictions on the mean scale from a
        design (one column per term, in `columns` order), compared with
        the coefficients' on the design `data` rebuilds.
    constant
        The column that is the library's intercept, which is the constant
        whatever its values (scikit-learn's ``intercept_``), or None.
    size
        The size of the sum the library computes at each row of a design
        (one column per term, in `columns` order), on the link scale, or
        None for Σⱼ|xⱼ||bⱼ|: the parity is measured on it (`_parity_scale`,
        #102). scikit-learn's pipeline sums its own coefficients times the
        scaled columns, not the folded ones times the caller's (#85).
    """

    library: str
    version: str | None
    estimator: str
    columns: tuple[str, ...]
    estimates: np.ndarray
    exog: np.ndarray | None
    endog: np.ndarray | None
    fitted: np.ndarray | None
    fitted_name: str
    link: str
    uncertainty: dict | None
    target: Any
    rows: Any = None
    statistics: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    predict: Callable[[np.ndarray], np.ndarray] | None = None
    constant: str | None = None
    size: Callable[[np.ndarray], np.ndarray] | None = None


# --- terms and target -------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """One column of the fitted design as a term: its name, type, series, chain, lag, start."""

    name: str
    type: str
    series: str | None = None
    chain: Chain = field(default_factory=Chain)
    lag: int = 0
    start: str | None = None

    @property
    def need(self) -> int:
        """The levels before a period that the column's value there reads."""
        return self.chain.consumed + self.lag

    def described(self) -> str:
        if self.type == "const":
            return "the constant"
        if self.type == "trend":
            return "a trend" + (f" from {self.start}" if self.start else "")
        return f"series {self.series!r}, chain {str(self.chain)!r}, lag {self.lag}"

    def entry(self, estimate: float) -> dict[str, Any]:
        """The term as ``spec.terms`` holds it, defaults left out (design §7.1)."""
        out: dict[str, Any] = {"name": self.name, "type": self.type}
        if self.type == "series":
            out["series"] = self.series
            if self.chain:
                out["chain"] = [dict(o) for o in self.chain]
            if self.lag:
                out["lag"] = self.lag
        elif self.type == "trend":
            out["start"] = self.start
        out["estimate"] = float(estimate)
        return out


@dataclass(frozen=True)
class Target:
    """The target's series and chain."""

    series: str
    chain: Chain = field(default_factory=Chain)

    def entry(self) -> dict[str, Any]:
        out: dict[str, Any] = {"series": self.series}
        if self.chain:
            out["chain"] = [dict(o) for o in self.chain]
        return out


def _prefixed(err: ValidationError, pointer: str) -> list[tuple[str, str]]:
    return [(pointer + p, m) for p, m in err.problems]


def _chain(value: Any, pointer: str) -> Chain:
    """A chain given as a `Chain`, text, objects, or a list of text forms and objects."""
    if isinstance(value, Chain):
        return value
    try:
        if isinstance(value, str):
            return parse_chain(value)
        if isinstance(value, Mapping | Operation) or not isinstance(value, Sequence):
            raise ValidationError(
                [("", "a chain is text (such as 'log, diff(lag=1)') or a list of operations")]
            )
        ops: list[Any] = []
        problems: list[tuple[str, str]] = []
        for i, item in enumerate(value):
            if isinstance(item, str):
                try:
                    ops.extend(parse_chain(item))
                except ValidationError as err:
                    problems += _prefixed(err, f"/{i}")
            else:
                ops.append(item)
        if problems:
            raise ValidationError(problems)
        return Chain(ops)
    except ValidationError as err:
        raise ValidationError(_prefixed(err, pointer)) from None


def _column(name: str, given: Any, pointer: str) -> Column:
    if isinstance(given, str):
        if not given:
            raise ValidationError([(pointer, f"column {name!r} is mapped to an empty series name")])
        return Column(name, "series", series=given)
    if not isinstance(given, Mapping):
        raise TypeError(
            f"terms maps column {name!r} to a series name or a mapping with 'series', "
            f"'chain' and 'lag' (or 'type'), not a {type(given).__name__}"
        )
    problems = [
        (f"{pointer}/{key}", f"is not a key of a term mapping, whose keys are {list(_TERM_KEYS)}")
        for key in given
        if key not in _TERM_KEYS
    ]
    kind = given.get("type", "series")
    if kind not in _TYPES:
        problems.append((f"{pointer}/type", f"is {kind!r}, not one of {list(_TYPES)}"))
    if problems:
        raise ValidationError(problems)
    others = sorted(set(given) - {"type"})
    if kind == "const":
        if others:
            raise ValidationError(
                [(f"{pointer}/{others[0]}", "the constant has no series, chain, lag or start")]
            )
        return Column(name, "const")
    if kind == "trend":
        extra = [k for k in others if k != "start"]
        if extra:
            raise ValidationError(
                [(f"{pointer}/{extra[0]}", "a trend has a start period only (or none)")]
            )
        start = given.get("start")
        if start is not None and not isinstance(start, str):
            raise ValidationError([(f"{pointer}/start", "is a period, such as '2012Q1'")])
        return Column(name, "trend", start=start)
    if "start" in given:
        raise ValidationError([(f"{pointer}/start", "a series term has no start")])
    series = given.get("series")
    if not isinstance(series, str) or not series:
        raise ValidationError(
            [(f"{pointer}/series", f"column {name!r} is a series term: name its series")]
        )
    chain = _chain(given.get("chain", ()), f"{pointer}/chain")
    lag = given.get("lag", 0)
    if isinstance(lag, bool) or not isinstance(lag, int | np.integer) or lag < 0:
        raise ValidationError([(f"{pointer}/lag", f"is an integer of 0 or more, not {lag!r}")])
    return Column(name, "series", series=series, chain=chain, lag=int(lag))


def columns(terms: Any, fitted: Fitted) -> list[Column]:
    """Each column of the fitted design as a term, `terms` mapping some of them.

    A column `terms` leaves out is the constant when it is the library's
    intercept or every fitted value of it is 1, and otherwise a series of its
    own name, with no chain and no lag. The intercept cannot be mapped.

    Raises
    ------
    TypeError
        `terms` is not a mapping, or maps a column to something other than
        a series name or a mapping.
    ValidationError
        A column the fitted design does not have, or a mapping that is not
        a term, at ``/spec/terms/<j>``.
    """
    if terms is None:
        terms = {}
    if not isinstance(terms, Mapping):
        raise TypeError(
            f"terms maps the fitted design's columns to terms, not a {type(terms).__name__}"
        )
    listed = ", ".join(repr(c) for c in fitted.columns)
    unknown = [c for c in terms if c not in fitted.columns]
    if unknown:
        raise ValidationError(
            [
                (
                    "/spec/terms",
                    f"terms names column {c!r}, which the fitted design does not have: {listed}",
                )
                for c in unknown
            ]
        )
    out: list[Column] = []
    problems: list[tuple[str, str]] = []
    for j, name in enumerate(fitted.columns):
        pointer = f"/spec/terms/{j}"
        if name == fitted.constant:
            if name in terms:
                problems.append(
                    (pointer, f"column {name!r} is {fitted.library}'s intercept, the constant")
                )
            out.append(Column(name, "const"))
            continue
        if name not in terms:
            ones = fitted.exog is not None and bool(np.all(fitted.exog[:, j] == 1.0))
            out.append(Column(name, "const") if ones else Column(name, "series", series=name))
            continue
        try:
            out.append(_column(name, terms[name], pointer))
        except ValidationError as err:
            problems += err.problems
    if problems:
        raise ValidationError(problems)
    return out


def target_of(target: Any, fitted: Fitted) -> Target:
    """The target `target` names (a series name or ``{"series", "chain"}``), else the library's.

    Raises
    ------
    TypeError
        `target` is neither a string nor a mapping.
    ValidationError
        At ``/spec/target``: no target given where the library names no
        single column, or a mapping that is not a target.
    """
    if target is None:
        if not isinstance(fitted.target, str) or not fitted.target:
            raise ValidationError(
                [
                    (
                        "/spec/target",
                        f"{fitted.library} names no single target column "
                        f"({fitted.target!r}): name it with target=",
                    )
                ]
            )
        return Target(fitted.target)
    if isinstance(target, str):
        if not target:
            raise ValidationError([("/spec/target/series", "the target's name is empty")])
        return Target(target)
    if not isinstance(target, Mapping):
        raise TypeError(
            "target is a series name or a mapping with 'series' and 'chain', "
            f"not a {type(target).__name__}"
        )
    problems = [
        (f"/spec/target/{k}", "is not a key of a target, whose keys are ['series', 'chain']")
        for k in target
        if k not in ("series", "chain")
    ]
    series = target.get("series")
    if not isinstance(series, str) or not series:
        problems.append(("/spec/target/series", "the target names its series"))
    if problems:
        raise ValidationError(problems)
    return Target(series, _chain(target.get("chain", ()), "/spec/target/chain"))


# --- data -------------------------------------------------------------------------------------


def _frequency(index: Any) -> str | None:
    """``M``, ``Q`` or ``Y`` when `index` holds periods (a PeriodIndex or their text), else None.

    Raises
    ------
    InputError
        A PeriodIndex of another frequency.
    """
    if index is None or len(index) == 0:
        return None
    periodic = type(index).__name__ == "PeriodIndex"
    if not periodic and not all(isinstance(label, str) for label in index):
        return None
    texts = [_inputs._text(label) for label in index]
    for frequency in ("Q", "M", "Y"):
        if all(_periods.ordinal(t, frequency) is not None for t in texts):
            return frequency
    if periodic:
        raise InputError(
            f"data is indexed by periods of frequency {getattr(index, 'freqstr', '?')!r}; a "
            "time-series model's are monthly, quarterly or yearly (M, Q or Y)",
            period=texts[0],
        )
    return None


@dataclass
class _Data:
    """The raw data an export reads: its columns, rows and, indexed by period, its periods."""

    columns: dict[str, np.ndarray]
    n: int
    index: Any
    frequency: str | None
    labels: list[str] | None
    first: int | None

    def where(self, i: int) -> str:
        return self.labels[i] if self.labels is not None else f"row {i}"


def _read(data: Any, names: Sequence[str], target: str, *, always: bool = True) -> _Data:
    """The columns `names` of `data`, and the target's when data has it.

    With `always` false the target is read only with a time layer, whose gap
    and smearing need it: a library that keeps no target compares none.
    """
    frame = _inputs.is_frame(data)
    if not frame and not isinstance(data, Mapping):
        raise TypeError(
            "data is the raw frame the design was built from (a pandas DataFrame, indexed by "
            f"period for a time-series model) or a mapping of columns, not a {type(data).__name__}"
        )
    present = data.columns if frame else data
    frequency = _frequency(data.index) if frame else None
    read_target = target in present and (always or frequency is not None)
    wanted = [*names, target] if read_target else list(names)
    found, n, index = _inputs.columns(data, wanted)
    labels = first = None
    if frequency is not None:
        start = _periods.ordinal(_inputs._text(index[0]), frequency)
        labels = _inputs.frame_periods(index, frequency, start, "data")
        first = start
    return _Data(found, n, index, frequency, labels, first)


def _positions(fitted: Fitted, data: _Data, need: int) -> np.ndarray:
    """The row of `data` each row of the fitted design came from, in the design's order.

    By the fit's row labels when it has them: periods with a time layer, a
    frame's index labels without one. Otherwise by position: with a time
    layer the fit is data's last periods, without one data has its rows.
    A library that keeps no design was fitted on all of data's rows, from
    the first period where every chain and lag (`need` levels) can be read.
    """
    if fitted.exog is None:
        if data.frequency is None:
            if data.n == 0:
                raise InputError("data has no rows: give the rows the model was fitted on")
            return np.arange(data.n)
        if data.n <= need:
            raise InputError(
                f"data has {data.n} periods and the chains and lags read {need} levels before "
                "the first period fitted: give the periods the model was fitted on and the "
                "levels before them"
            )
        return np.arange(need, data.n)
    nobs = fitted.exog.shape[0]
    rows = None if fitted.rows is None else list(fitted.rows)
    if data.frequency is not None:
        if rows is not None:
            texts = [_inputs._text(r) for r in rows]
            ordinals = [_periods.ordinal(t, data.frequency) for t in texts]
            if all(o is not None for o in ordinals):
                pos = np.array(ordinals, dtype=np.int64) - data.first
                outside = np.flatnonzero((pos < 0) | (pos >= data.n))
                if outside.size:
                    t = texts[int(outside[0])]
                    raise InputError(
                        f"data has no period {t}, which the fit used: data runs from "
                        f"{data.labels[0]} to {data.labels[-1]}",
                        period=t,
                    )
                return pos
        if data.n < nobs:
            raise InputError(
                f"data has {data.n} periods and the fit {nobs} rows: give the periods it was "
                "fitted on and the levels before them that its chains and lags read"
            )
        return np.arange(data.n - nobs, data.n)
    if rows is not None and data.index is not None:
        where: dict[Any, int] = {}
        repeated: set[Any] = set()
        for i, label in enumerate(data.index):
            if where.setdefault(label, i) != i:
                repeated.add(label)
        twice = next((r for r in rows if r in repeated), None)
        if twice is not None:
            raise InputError(
                f"data's index has the label {twice!r} more than once, and the fit's rows are "
                "found by their labels: give data a unique index, such as the frame the model "
                "was fitted on"
            )
        missing = [r for r in rows if r not in where]
        if missing:
            raise InputError(
                f"the fit used the row labelled {missing[0]!r}, which data's index does not "
                "have: give the frame the model was fitted on"
            )
        return np.array([where[r] for r in rows], dtype=np.int64)
    if data.n != nobs:
        raise InputError(
            f"data has {data.n} rows and the fit {nobs}: give the rows it was fitted on, in "
            "order, or the frame it was fitted on"
        )
    return np.arange(nobs)


def _first_differing(
    ours: np.ndarray, theirs: np.ndarray, scale: np.ndarray | None = None
) -> int | None:
    """The first position where `ours` and `theirs` differ by more than `PARITY`, or None.

    `PARITY` times max(1, |theirs|), or times `scale` where that is larger:
    the size of the sum a fitted value is (`_parity_scale`, #102). A `theirs`
    that is not finite differs from everything: its bound would be inf (#85).
    """
    with np.errstate(invalid="ignore"):
        bound = np.maximum(1.0, np.abs(theirs))
        if scale is not None:
            bound = np.maximum(bound, scale)
        close = (np.abs(ours - theirs) <= PARITY * bound) & np.isfinite(theirs)
    bad = np.flatnonzero(~close)
    return int(bad[0]) if bad.size else None


def _parity_scale(link: str, size: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """The size of the sum each fitted value g⁻¹(xβ) is, on the mean's scale (#102).

    The linear predictor is a sum whose rounding reaches about ε·`size`, the
    size of its terms (Σⱼ|xⱼ||bⱼ|, or what `Fitted.size` gives), whatever its
    value: two libraries that add the same terms in another order differ by
    that much when large terms cancel. g⁻¹ takes it to the mean's scale
    times its slope there: 1, μ for a log link, μ(1 - μ) for a logit. A
    wrong column, lag, row or order moves a fitted value by far more than
    1e-10 of it.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        if link == "log":
            return size * np.abs(mean)
        if link == "logit":
            return size * mean * (1.0 - mean)
    return size


def _through(chain: Chain, levels: np.ndarray, data: _Data, pos: np.ndarray, *, lag: int,
             series: str) -> np.ndarray | None:  # fmt: skip
    """`levels` through `chain` and `lag` at each row of `pos`, or None when data starts too late.

    With a time layer the chain reads the levels before each row; without one
    it is stateless and reads each row alone.
    """
    if data.frequency is None:
        return chain.forward(levels[pos], lag=lag, series=series)
    first = int(pos.min())
    if first - chain.consumed - lag < 0:
        return None
    # The levels some row reads: [p - lag - consumed, p - lag] for each row p. A period the
    # fit dropped (a missing value) that no row reads is not read here either (#49).
    read = np.zeros(levels.shape[0] + 1, dtype=np.int64)
    np.add.at(read, pos - lag - chain.consumed, 1)
    np.add.at(read, pos - lag + 1, -1)
    mask = np.cumsum(read[:-1]) > 0
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8)))
    transformed = np.full(levels.shape[0], np.nan)
    for a, b in zip(edges[::2].tolist(), (edges[1::2] - 1).tolist(), strict=True):
        transformed[a + chain.consumed : b + 1] = chain.forward(
            levels[a : b + 1], series=series, periods=data.labels[a : b + 1]
        )
    return transformed[pos - lag]


def _rebuilt(cols: list[Column], fitted: Fitted, data: _Data, pos: np.ndarray) -> np.ndarray:
    """The fitted design rebuilt from `data`, each column compared with the library's (if kept)."""
    x = np.empty((pos.size, len(cols)))
    first = int(pos.min())
    for j, c in enumerate(cols):
        pointer = f"/spec/terms/{j}"
        if c.type == "const":
            x[:, j] = 1.0
        elif c.type == "trend":
            start = _periods.ordinal(c.start, data.frequency)
            x[:, j] = (data.first + pos - start + 1).astype(np.float64)
        else:
            values = _through(
                c.chain, data.columns[c.series], data, pos, lag=c.lag, series=c.series
            )
            if values is None:
                raise ValidationError(
                    [
                        (
                            pointer,
                            f"column {c.name!r} ({c.described()}) reads {c.need} levels of "
                            f"{c.series!r} before {data.labels[first]}, and data starts at "
                            f"{data.labels[0]}: give data from {c.need} periods before the "
                            "sample, or map the column to the chain and lag it was made from",
                        )
                    ]
                )
            x[:, j] = values
        if fitted.exog is None:
            continue
        k = _first_differing(x[:, j], fitted.exog[:, j])
        if k is not None:
            raise ValidationError(
                [
                    (
                        pointer,
                        f"column {c.name!r}, rebuilt from data as {c.described()}, is "
                        f"{float(x[k, j])!r} at {data.where(int(pos[k]))}, where the fitted "
                        f"design has {float(fitted.exog[k, j])!r}: terms maps each column to "
                        "the series, chain and lag it was made from",
                    )
                ]
            )
    return x


def _check_target(goal: Target, fitted: Fitted, data: _Data, pos: np.ndarray) -> np.ndarray | None:
    """The target's column through its chain (when data has it), checked with what was fitted.

    Returns the observed target at each row of `pos`, or None when data has
    no target column. A library that keeps no target has nothing to compare.
    """
    levels = data.columns.get(goal.series)
    if levels is None:
        return None
    y = _through(goal.chain, levels, data, pos, lag=0, series=goal.series)
    through = f" through {str(goal.chain)!r}" if goal.chain else ""
    if y is None:
        raise ValidationError(
            [
                (
                    "/spec/target",
                    f"the target {goal.series!r}{through} reads {goal.chain.consumed} levels "
                    f"before {data.labels[int(pos.min())]}, and data starts at {data.labels[0]}",
                )
            ]
        )
    if fitted.endog is None:
        return y
    k = _first_differing(y, fitted.endog)
    if k is not None:
        raise ValidationError(
            [
                (
                    "/spec/target",
                    f"the target {goal.series!r}{through} is {float(y[k])!r} at "
                    f"{data.where(int(pos[k]))}, where {fitted.library} fitted "
                    f"{float(fitted.endog[k])!r}: the target is the column the model was "
                    "fitted on, named by target= (with its chain, for a time-series model)",
                )
            ]
        )
    return y


def _link_scale(link: str, y: float) -> float:
    with np.errstate(all="ignore"):
        if link == "logit":
            return float(np.log(y / (1.0 - y)))
        if link == "log":
            return float(np.log(y))
    return float(y)


def _refuse_history(cols: list[Column], goal: Target, data: Any) -> None:
    """Without a time layer nothing reads an earlier row (design §5.3): refuse what would."""
    how = (
        "pass data, the raw frame indexed by period"
        if data is None
        else "index data by period (a PeriodIndex)"
    )
    problems = []
    for j, c in enumerate(cols):
        if c.type == "trend":
            problems.append(
                (
                    f"/spec/terms/{j}",
                    f"column {c.name!r} is a trend, which counts periods: {how}, which gives "
                    "the model a time layer",
                )
            )
        elif c.type == "series" and c.need:
            problems.append(
                (
                    f"/spec/terms/{j}",
                    f"column {c.name!r} ({c.described()}) reads earlier values of "
                    f"{c.series!r}: {how}, which gives the model a time layer",
                )
            )
    if goal.chain:
        problems.append(
            (
                "/spec/target",
                f"the target chain {str(goal.chain)!r} belongs to a time layer: {how}; "
                "without one the target is the column the model was fitted on, such as "
                "target='log_y' for a fit on log(y)",
            )
        )
    if problems:
        raise ValidationError(problems)


def _version() -> str:
    try:
        return importlib.metadata.version("dazmodel")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - a source tree
        return "0+unknown"


# --- export -----------------------------------------------------------------------------------


def export(
    fitted: Fitted, *, name: Any = None, target: Any = None, terms: Any = None, data: Any = None
) -> Model:
    """The model of design §10.1 from what an adapter read; see `from_statsmodels`.

    Without `fitted.exog` (a library that keeps no design), the design is
    rebuilt from `data` alone, its rows all of data's (from the first period
    every chain and lag can read, with a time layer), and `fitted.predict`
    on it gives the fitted values the coefficients must reproduce.
    """
    goal = target_of(target, fitted)
    cols = columns(terms, fitted)
    if name is None:
        name = goal.series
    drivers = list(dict.fromkeys(c.series for c in cols if c.type == "series"))
    raw = (
        None if data is None else _read(data, drivers, goal.series, always=fitted.endog is not None)
    )
    time = raw is not None and raw.frequency is not None
    if not time:
        _refuse_history(cols, goal, data)

    fit: dict[str, Any] = {
        "estimator": fitted.estimator,
        "library": fitted.library + (f" {fitted.version}" if fitted.version else ""),
    }
    if fitted.exog is not None:
        fit["sample"] = {"n": fitted.exog.shape[0]}
    fit.update(fitted.statistics)
    fit["params"] = fitted.params
    provenance = {"producer": f"dazmodel {_version()}"}

    def spec_of(cols: list[Column], time_layer: dict | None = None) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "kind": "linear",
            "target": goal.entry(),
            "terms": [c.entry(b) for c, b in zip(cols, fitted.estimates, strict=True)],
        }
        if fitted.link != "identity":
            spec["link"] = fitted.link
        spec["uncertainty"] = fitted.uncertainty
        if time_layer is not None:
            spec["time"] = time_layer
        return spec

    if raw is None:
        return Model(name, spec_of(cols), fit=fit, provenance=provenance)

    reads = max([c.need for c in cols] + [goal.chain.consumed]) if time else 0
    pos = _positions(fitted, raw, reads)
    first, last = int(pos.min()), int(pos.max())
    nobs = int(pos.size)
    if time:
        cols = [_with_start(c, j, fitted, raw, pos) for j, c in enumerate(cols)]
    x = _rebuilt(cols, fitted, raw, pos)
    observed = _check_target(goal, fitted, raw, pos)
    if fitted.endog is not None:
        observed = fitted.endog
    mean = _inverse_link(fitted.link, x @ fitted.estimates)
    theirs = fitted.fitted
    if theirs is None:
        theirs = np.asarray(fitted.predict(x), dtype=np.float64)
    size = np.abs(x) @ np.abs(fitted.estimates) if fitted.size is None else fitted.size(x)
    k = _first_differing(mean, theirs, _parity_scale(fitted.link, size, mean))
    if k is not None:
        raise ValidationError(
            [
                (
                    "/spec/terms",
                    f"the fitted values rebuilt from data are {float(mean[k])!r} at "
                    f"{raw.where(int(pos[k]))}, where {fitted.library}'s {fitted.fitted_name} "
                    f"are {float(theirs[k])!r}",
                )
            ]
        )
    fit["sample"] = {"n": nobs}

    need = {s: max(c.need for c in cols if c.series == s) for s in drivers}
    inputs: dict[str, Any] = {}
    for s in drivers:
        seen = raw.columns[s][first - need[s] : last + 1] if time else raw.columns[s][pos]
        # A period the fit dropped and no row reads may be missing (#49): the range is the rest's.
        inputs[s] = {"range": [float(np.nanmin(seen)), float(np.nanmax(seen))]}

    if not time:
        model = Model(name, spec_of(cols), inputs=inputs, fit=fit, provenance=provenance)
        rows = pos[:CHECK_ROWS]
        check_input = {s: raw.columns[s][rows].tolist() for s in drivers}
        means = model.predict(check_input, levels=()).mean
        check = {"input": check_input, "mean": means.tolist()}
        return Model(
            name, spec_of(cols), inputs=inputs, fit=fit, provenance=provenance, checks=[check]
        )

    frequency = raw.frequency
    origin = raw.labels[last]
    if observed is None:
        raise InputError(
            f"the data has no column {goal.series!r}, the target, whose value at the origin "
            f"{origin} the gap is taken from",
            series=goal.series,
        )
    at = int(np.argmax(pos))
    eta = (fitted.exog if fitted.exog is not None else x) @ fitted.estimates
    gap = _link_scale(fitted.link, float(observed[at])) - float(eta[at])
    if not math.isfinite(gap):
        raise ValidationError(
            [
                (
                    "/state/gap",
                    f"the gap at the origin {origin} is the observed target minus the fitted "
                    f"value on the {fitted.link} link's scale, and the observed "
                    f"{goal.series!r} there is {float(observed[at])!r}, which has none",
                )
            ]
        )
    correction = _corrections.assigned(goal.chain) or "none"
    time_layer: dict[str, Any] = {
        "frequency": frequency,
        "anchoring": dict(ANCHORING),
        "correction": correction,
    }
    kind = _corrections.smearing_kind(goal.chain)
    if kind is not None:
        residuals = observed - eta  # the fit's model-scale residuals
        time_layer["smearing"] = (
            {"factor": float(np.mean(np.exp(residuals)))}
            if kind == "factor"
            else {"residuals": residuals.tolist()}
        )
    if correction == "simulation":
        time_layer["draws"], time_layer["seed"] = DRAWS, SEED
    anchor = {s: raw.columns[s][last - n + 1 : last + 1].tolist() for s, n in need.items() if n}
    if goal.chain.consumed:
        if goal.series not in raw.columns:
            raise InputError(
                f"the data has no column {goal.series!r}, the target, whose last "
                f"{goal.chain.consumed} levels up to the origin {origin} its chain "
                f"{str(goal.chain)!r} reads",
                series=goal.series,
            )
        anchor[goal.series] = raw.columns[goal.series][
            last - goal.chain.consumed + 1 : last + 1
        ].tolist()
    state = {"origin": origin, "gap": gap, "anchor": anchor}
    fit["sample"] = {"start": raw.labels[first], "end": origin, "n": nobs}
    spec = spec_of(cols, time_layer)
    model = Model(name, spec, state, inputs=inputs, fit=fit, provenance=provenance)
    scenario = {s: [float(raw.columns[s][last])] * CHECK_HORIZON for s in drivers}
    try:
        means = model.predict({"check": scenario}, levels=()).mean
    except InputError as err:
        # The check holds each driver at its level at the origin; a model that cannot score
        # that path cannot score one from the origin (a growth driver whose level there is 0).
        reason = str(err).removeprefix("scenario 'check': ")
        raise InputError(
            f"this model cannot score a path from the origin {origin}: with each driver held "
            f"at its level there, {reason}",
            series=err.series,
            period=err.period,
        ) from None
    check = {"input": scenario, "mean": means.tolist(), "origin": origin}
    return Model(name, spec, state, inputs=inputs, fit=fit, provenance=provenance, checks=[check])


def _with_start(c: Column, j: int, fitted: Fitted, data: _Data, pos: np.ndarray) -> Column:
    """A trend with its start: given, or the period where the fitted column counts 1."""
    if c.type != "trend":
        return c
    pointer = f"/spec/terms/{j}"
    if c.start is None and fitted.exog is None:
        raise ValidationError(
            [
                (
                    f"{pointer}/start",
                    f"column {c.name!r} is a trend, and {fitted.library} keeps no design to "
                    "find the period where it counts 1: give it as the trend's start",
                )
            ]
        )
    if c.start is not None:
        if _periods.ordinal(c.start, data.frequency) is None:
            raise ValidationError(
                [
                    (
                        f"{pointer}/start",
                        f"is {c.start!r}, not a period of frequency {data.frequency!r} "
                        f"(such as {_periods.EXAMPLES[data.frequency]})",
                    )
                ]
            )
        return c
    k = int(np.argmin(pos))
    value = float(fitted.exog[k, j])
    if not value.is_integer():
        raise ValidationError(
            [
                (
                    pointer,
                    f"column {c.name!r} is mapped to a trend, which counts periods, but its "
                    f"fitted value at {data.labels[int(pos[k])]} is {value!r}",
                )
            ]
        )
    start = data.first + int(pos[k]) - int(value) + 1
    last = _periods.ordinal(_periods.LAST[data.frequency], data.frequency)
    if not 0 <= start <= last:
        raise ValidationError(
            [
                (
                    pointer,
                    f"column {c.name!r} is mapped to a trend, and its fitted value at "
                    f"{data.labels[int(pos[k])]} is {value!r}, so it counts 1 at a period "
                    f"{'before the year 0000' if start < 0 else 'after ' + _periods.LAST[data.frequency]}"
                    ", which no period label names: give the trend's start",
                )
            ]
        )
    return Column(c.name, "trend", start=_periods.label(start, data.frequency))
