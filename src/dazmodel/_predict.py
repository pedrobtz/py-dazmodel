"""Scoring a model: the linear predictor, the link and intervals (design §8.2, §8.5).

`predict` is what `Model.predict` calls. It checks the arguments every
model shares and dispatches on the layers: a model without `time` scores
each row on its own (`_predict_rows`); a model with `time` goes to
`_predict_time`, which the time-series stage fills. The pieces both use
are here:

- `_columns` reads the series a model needs from a frame or a mapping;
- `_design` builds the matrix of term values, one column per term, in
  `terms` order, each series through its chain;
- `_variance` is x'Σx for each row of that matrix, plus the residual
  variance for an identity link that stores ``residual_sd``;
- `_quantile` is the two-sided interval's quantile of ``uncertainty.dist``;
- `_inverse_link` maps the linear predictor, and its bounds, to the mean.
"""

import numbers
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from dazmodel._errors import InputError, UnsupportedError
from dazmodel._prediction import Prediction
from dazmodel._quantile import normal_quantile, t_quantile
from dazmodel._transforms import Chain

__all__ = ["DEFAULT_LEVELS", "predict"]

#: The interval levels of a model with uncertainty when `levels` is None (as `dazflow`'s).
DEFAULT_LEVELS = (0.8, 0.95)

_WHAT = ("mean", "link")


def predict(model: Any, data: Any, *, levels: Any = None, what: str = "mean") -> Prediction:
    """Score `model` on `data`; see `Model.predict`."""
    if not isinstance(what, str) or what not in _WHAT:
        raise ValueError(f"what is 'mean' or 'link', not {what!r}")
    spec = model.spec
    if spec.get("errors") is not None:
        raise UnsupportedError(
            "this model has AR errors (spec.errors), which dazmodel scores from version 0.2"
        )
    if spec.get("time") is not None:
        return _predict_time(model, data, levels=levels, what=what)
    return _predict_rows(model, data, levels=levels, what=what)


def _predict_time(model: Any, data: Any, *, levels: Any, what: str) -> Prediction:
    # Filled by the time-series stage (roadmap Stage 5): scenarios, anchoring, §8.4.
    raise UnsupportedError("time-series scoring (spec.time) arrives in Stage 5")


def _predict_rows(model: Any, data: Any, *, levels: Any, what: str) -> Prediction:
    """A model without a time layer: each row of `data` scored on its own (design §8.1)."""
    spec = model.spec
    terms = spec["terms"]
    uncertainty = spec.get("uncertainty")
    levels = _levels(levels, uncertainty)
    link = spec.get("link", "identity")
    needed = [t["series"] for t in terms if t["type"] == "series"]
    columns, n, index = _columns(data, needed)
    x = _design(terms, columns, n)
    eta = x @ np.array([t["estimate"] for t in terms], dtype=np.float64)
    _refuse_non_finite(eta, "the linear predictor")
    out = eta if what == "link" else _inverse_link(link, eta)
    _refuse_non_finite(out, "the mean")
    lower = upper = None
    if levels:
        se = np.sqrt(_variance(x, uncertainty, link))
        lower = np.empty((len(levels), n))
        upper = np.empty((len(levels), n))
        for i, level in enumerate(levels):
            half = _quantile(level, uncertainty) * se
            lower[i], upper[i] = eta - half, eta + half
            if what == "mean":
                lower[i], upper[i] = _inverse_link(link, lower[i]), _inverse_link(link, upper[i])
            _refuse_non_finite(lower[i], f"the lower bound at level {level!r}")
            _refuse_non_finite(upper[i], f"the upper bound at level {level!r}")
    return Prediction(out, levels=levels, lower=lower, upper=upper, index=index)


# --- arguments ------------------------------------------------------------------------------


def _levels(levels: Any, uncertainty: Any) -> tuple[float, ...]:
    """The interval levels asked for, checked: each in (0, 1), none repeated (design §8.5)."""
    has_intervals = isinstance(uncertainty, Mapping)
    if levels is None:
        return DEFAULT_LEVELS if has_intervals else ()
    if isinstance(levels, numbers.Real) and not isinstance(levels, bool | np.bool_):
        items: tuple = (levels,)
    elif isinstance(levels, str | bytes) or not isinstance(levels, Iterable):
        raise InputError(f"levels is a level or a sequence of levels, not {levels!r}")
    else:
        try:
            items = tuple(levels)
        except TypeError:  # a 0-d array
            raise InputError(f"levels is a level or a sequence of levels, not {levels!r}") from None
    out = []
    for level in items:
        if isinstance(level, bool | np.bool_) or not isinstance(level, numbers.Real):
            raise InputError(f"a level is a number between 0 and 1, not {level!r}")
        value = float(level)
        if not 0.0 < value < 1.0:
            raise InputError(f"a level is strictly between 0 and 1, not {value!r}")
        if value in out:
            raise InputError(f"the level {value!r} is asked for twice")
        out.append(value)
    if out and not has_intervals:
        raise InputError(
            "this model has no uncertainty (spec.uncertainty is null or absent), so it has "
            "no intervals; leave levels out"
        )
    return tuple(out)


# --- inputs ---------------------------------------------------------------------------------


def _is_frame(data: Any) -> bool:
    """A pandas DataFrame, recognised without importing pandas."""
    return type(data).__module__.split(".")[0] == "pandas" and hasattr(data, "columns")


def _values(column: Any, name: str) -> np.ndarray:
    """One column as a 1-D float array (a scalar is one row)."""
    kind = getattr(getattr(column, "dtype", None), "kind", None)
    if kind is not None and kind in "biuf" and hasattr(column, "to_numpy"):
        a = column.to_numpy(dtype=np.float64, na_value=np.nan)  # pandas' nullable dtypes too
    else:
        try:
            a = np.asarray(column)
        except (ValueError, TypeError):  # ragged nesting
            raise InputError(f"column {name!r} is not a column of numbers", series=name) from None
    if a.dtype.kind not in "biuf":
        raise InputError(
            f"column {name!r} does not hold numbers (found dtype {a.dtype})", series=name
        )
    if a.ndim == 0:
        a = a.reshape(1)
    elif a.ndim > 1:
        raise InputError(f"column {name!r} is not one column: its shape is {a.shape}", series=name)
    return a.astype(np.float64)


def _rows(value: Any) -> int:
    shape = np.shape(value) if not isinstance(value, str | bytes) else ()
    return shape[0] if shape else 1


def _columns(data: Any, names: Iterable[str]) -> tuple[dict[str, np.ndarray], int, Any]:
    """The series `names` from `data`, the number of rows, and the frame's index (or None).

    Raises
    ------
    TypeError
        When `data` is neither a pandas DataFrame nor a mapping.
    InputError
        A missing column, one that does not hold numbers, or columns of
        different lengths, naming the series.
    """
    frame = _is_frame(data)
    if not frame and not isinstance(data, Mapping):
        raise TypeError(
            "data is a pandas DataFrame or a mapping of column names to arrays, "
            f"not a {type(data).__name__}"
        )
    columns: dict[str, np.ndarray] = {}
    for name in dict.fromkeys(names):
        if name not in (data.columns if frame else data):
            raise InputError(f"the data has no column {name!r}", series=name)
        column = data[name]
        if frame and getattr(column, "ndim", 1) != 1:
            raise InputError(f"the frame has two columns named {name!r}", series=name)
        columns[name] = _values(column, name)
    if frame:
        return columns, len(data), data.index
    lengths = {name: a.shape[0] for name, a in columns.items()}
    if not lengths:  # a model that reads no series: the mapping's own columns give the rows
        lengths = {str(name): _rows(value) for name, value in data.items()}
    counts = set(lengths.values())
    if len(counts) > 1:
        listed = ", ".join(f"{name!r} has {k}" for name, k in lengths.items())
        raise InputError(f"the columns have different numbers of rows: {listed}")
    return columns, counts.pop() if counts else 1, None


def _design(terms: Any, columns: Mapping[str, np.ndarray], n: int) -> np.ndarray:
    """The term values, one row per observation and one column per term, in `terms` order.

    A ``const`` term is 1; a ``series`` term is its column through its chain
    (``Chain.forward``, which refuses non-finite values and values outside an
    operation's domain, naming the series and the row's position).
    """
    x = np.empty((n, len(terms)))
    for j, term in enumerate(terms):
        if term["type"] == "const":
            x[:, j] = 1.0
        else:  # "series": a trend term needs spec.time (the schema)
            name = term["series"]
            x[:, j] = Chain(term.get("chain", ())).forward(columns[name], series=name)
    return x


# --- the link and intervals -----------------------------------------------------------------


def _inverse_link(link: str, eta: np.ndarray) -> np.ndarray:
    """g⁻¹(η): the mean response, as statsmodels' links compute it."""
    if link == "logit":
        with np.errstate(over="ignore"):
            return 1.0 / (1.0 + np.exp(-eta))
    if link == "log":
        with np.errstate(over="ignore"):
            return np.exp(eta)
    return eta.copy()


def _variance(x: np.ndarray, uncertainty: Mapping[str, Any], link: str) -> np.ndarray:
    """Each row's x'Σx, plus ``residual_sd``² under an identity link (design §8.5).

    Raises
    ------
    InputError
        When a row's variance is negative: the stored covariance is not
        positive semi-definite in that direction.
    """
    covariance = np.array(uncertainty["covariance"]["matrix"], dtype=np.float64)
    var = (x * np.dot(covariance, x.T).T).sum(axis=1)  # as statsmodels' get_prediction
    if link == "identity" and "residual_sd" in uncertainty:
        var = var + float(uncertainty["residual_sd"]) ** 2
    negative = np.flatnonzero(var < 0)
    if negative.size:
        i = int(negative[0])
        raise InputError(
            f"the prediction variance is negative ({float(var[i])!r}) at position {i}: "
            "the stored covariance matrix is not positive semi-definite"
        )
    return var


def _quantile(level: float, uncertainty: Mapping[str, Any]) -> float:
    """The upper quantile of a two-sided interval at `level`: t with ``df``, or the normal."""
    p = 1.0 - (1.0 - level) / 2.0  # as statsmodels: ppf(1 - alpha / 2), alpha = 1 - level
    if uncertainty["dist"] == "t":
        return t_quantile(p, float(uncertainty["df"]))
    return normal_quantile(p)


def _refuse_non_finite(values: np.ndarray, what: str) -> None:
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        i = int(bad[0])
        raise InputError(f"{what} is not finite ({float(values[i])!r}) at position {i}")
