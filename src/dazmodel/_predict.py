"""Scoring a model: the linear predictor, the link, intervals and the time layer (design §8).

`predict` is what `Model.predict` calls. It checks the arguments every
model shares and dispatches on the layers: a model without `time` scores
each row on its own (`_predict_rows`); a model with `time` scores each
scenario's path from the origin (`_predict_time`). The pieces both use are
here:

- `_inputs.columns` reads the series a model needs from a frame or a
  mapping, `_inputs.scenarios` and `_inputs.history` a time-series
  model's scenarios and history;
- `_design` builds the matrix of term values, one column per term, in
  `terms` order, each series through its chain; `_time_design` does the
  same for the periods after the origin, with the levels before them, the
  term lags and the trend;
- `_variance` is x'Σx for each row of that matrix, plus the residual
  variance for an identity link that stores ``residual_sd``;
- `_quantile` is the two-sided interval's quantile of ``uncertainty.dist``;
- `_inverse_link` maps the linear predictor, and its bounds, to the mean;
- `_corrections.back_transform` takes a time-series path back to the
  target's levels (§8.4).
"""

import numbers
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from dazmodel import _corrections, _inputs, _periods
from dazmodel._errors import InputError, UnsupportedError
from dazmodel._limits import VARIANCE
from dazmodel._prediction import Prediction, checked_levels
from dazmodel._quantile import normal_quantile, t_quantile
from dazmodel._transforms import Chain

__all__ = ["DEFAULT_LEVELS", "predict"]

#: The interval levels of a model with uncertainty when `levels` is None (as `dazflow`'s).
DEFAULT_LEVELS = (0.8, 0.95)

_WHAT = ("mean", "link")

# The corrections that integrate over the model-scale standard error (design §8.4).
_INTEGRATES = ("closed_form", "quadrature", "simulation")


def predict(
    model: Any,
    data: Any,
    *,
    levels: Any = None,
    history: Any = None,
    what: str = "mean",
    rows: Sequence[int] | None = None,
) -> Prediction:
    """Score `model` on `data`; see `Model.predict`.

    `rows`, for a model without a time layer, gives each row's position in
    the data a segmented set was called with (design §8.7), which messages
    and notes name instead of the row's position in `data`.
    """
    if not isinstance(what, str) or what not in _WHAT:
        raise ValueError(f"what is 'mean' or 'link', not {what!r}")
    spec = model.spec
    if spec.get("errors") is not None:
        raise UnsupportedError(
            "this model has AR errors (spec.errors), which dazmodel scores from version 0.2"
        )
    # A value that overflows, or an infinity it then meets, is refused by the finite
    # checks that follow each step, as an InputError naming its row or period; NumPy's
    # RuntimeWarning for it would only come first, and is an error under -W error.
    with np.errstate(over="ignore", invalid="ignore"):
        if spec.get("time") is not None:
            return _predict_time(model, data, levels=levels, history=history, what=what)
        if history is not None:
            raise InputError(
                "history is the levels up to a time-series model's origin; this model has no "
                "time layer (spec.time), so its rows need none"
            )
        return _predict_rows(model, data, levels=levels, what=what, rows=rows)


def _predict_time(model: Any, data: Any, *, levels: Any, history: Any, what: str) -> Prediction:
    """A model with a time layer: each scenario's path after the origin (design §8.1-§8.4)."""
    spec, state = model.spec, model.state
    time = spec["time"]
    frequency = time["frequency"]
    origin = _periods.ordinal(state["origin"], frequency)
    terms = spec["terms"]
    uncertainty = spec.get("uncertainty")
    levels = _levels(levels, uncertainty)
    quantiles = [_quantile(level, uncertainty) for level in levels]
    link = spec.get("link", "identity")
    target = spec["target"]["series"]
    chain = Chain(spec["target"].get("chain", ()))
    estimates = np.array([t["estimate"] for t in terms], dtype=np.float64)
    own = [t["series"] for t in terms if t["type"] == "series"]
    past = _past(state["anchor"], history, [*own, target], frequency, origin)

    means, lowers, uppers, notes = [], [], [], []
    scenario_labels: list[str] = []
    period_labels: list[str] = []
    for scenario in _inputs.scenarios(data, _inputs.series_of(model), frequency, origin):
        name, h = scenario.name, len(scenario.periods)
        members, remarks = _members(
            model, {name: _some(scenario.columns, h)}, history=history, rows=None
        )
        notes += remarks
        try:
            x = _time_design(terms, past, scenario, frequency, origin, members)
            z = x @ estimates + _anchoring(state["gap"], h, time["anchoring"])
            _refuse_non_finite(z, "the model-scale mean", scenario.periods)
            integrates = what == "mean" and link == "identity" and time["correction"] in _INTEGRATES
            sigma = (
                np.sqrt(_variance(x, uncertainty, link, periods=scenario.periods))
                if levels or integrates
                else None
            )
            if what == "link" or link != "identity":
                # The model's scale, or a link's mean (the target has no chain under a link).
                scale = "identity" if what == "link" else link
                mean = _inverse_link(scale, z)
                lower = np.array([_inverse_link(scale, z - q * sigma) for q in quantiles])
                upper = np.array([_inverse_link(scale, z + q * sigma) for q in quantiles])
            else:
                why = f"the target chain {str(chain)!r} reads {chain.consumed}"
                before, labels = _before(past, target, chain.consumed, frequency, origin, why)
                mean, lower, upper, remarks = _corrections.back_transform(
                    z,
                    sigma,
                    chain,
                    before,
                    time,
                    levels,
                    quantiles,
                    series=target,
                    periods=labels + scenario.periods,
                )
                notes += [f"scenario {name!r}: {r}" for r in remarks]
            _refuse_non_finite(mean, "the mean", scenario.periods)
            for i, level in enumerate(levels):
                _refuse_non_finite(
                    lower[i], f"the lower bound at level {level!r}", scenario.periods
                )
                _refuse_non_finite(
                    upper[i], f"the upper bound at level {level!r}", scenario.periods
                )
        except InputError as err:
            raise InputError(
                f"scenario {name!r}: {err}", series=err.series, period=err.period
            ) from None
        notes += _range_notes(
            model.inputs, scenario.columns, scenario.periods, f"scenario {name!r}: "
        )
        means.append(mean)
        lowers.append(lower)
        uppers.append(upper)
        scenario_labels += [name] * h
        period_labels += scenario.periods
    return Prediction(
        np.concatenate(means),
        levels=levels,
        lower=np.concatenate(lowers, axis=1) if levels else None,
        upper=np.concatenate(uppers, axis=1) if levels else None,
        origin=state["origin"],
        notes=notes,
        scenario=scenario_labels,
        period=period_labels,
    )


def _predict_rows(
    model: Any, data: Any, *, levels: Any, what: str, rows: Sequence[int] | None
) -> Prediction:
    """A model without a time layer: each row of `data` scored on its own (design §8.1)."""
    spec = model.spec
    terms = spec["terms"]
    uncertainty = spec.get("uncertainty")
    levels = _levels(levels, uncertainty)
    link = spec.get("link", "identity")
    columns, n, index = _inputs.columns(data, _inputs.series_of(model))
    members, remarks = _members(model, _some(columns, n), history=None, rows=rows)
    x = _design(terms, columns, n, rows, members)
    eta = x @ np.array([t["estimate"] for t in terms], dtype=np.float64)
    _refuse_non_finite(eta, "the linear predictor", rows=rows)
    out = eta if what == "link" else _inverse_link(link, eta)
    _refuse_non_finite(out, "the mean", rows=rows)
    lower = upper = None
    if levels:
        se = np.sqrt(_variance(x, uncertainty, link, rows))
        lower = np.empty((len(levels), n))
        upper = np.empty((len(levels), n))
        for i, level in enumerate(levels):
            half = _quantile(level, uncertainty) * se
            lower[i], upper[i] = eta - half, eta + half
            if what == "mean":
                lower[i], upper[i] = _inverse_link(link, lower[i]), _inverse_link(link, upper[i])
            _refuse_non_finite(lower[i], f"the lower bound at level {level!r}", rows=rows)
            _refuse_non_finite(upper[i], f"the upper bound at level {level!r}", rows=rows)
    notes = remarks + _range_notes(model.inputs, columns, None, "", rows)
    return Prediction(out, levels=levels, lower=lower, upper=upper, notes=notes, index=index)


# --- member models --------------------------------------------------------------------------


def _some(columns: Mapping[str, np.ndarray], n: int) -> Mapping[str, np.ndarray]:
    """`columns`, or one unread column of `n` rows: what gives the rows when no term reads one."""
    return columns or {"": np.zeros(n)}


def _members(
    model: Any, data: Any, *, history: Any, rows: Sequence[int] | None
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Each member model's mean on `data`, by id, and the notes, which name it (design §8.8)."""
    values: dict[str, np.ndarray] = {}
    notes: list[str] = []
    for member in model.members:
        prefix = f"model {member.name!r}: "
        try:
            got = predict(member, data, levels=(), history=history, rows=rows)
        except InputError as err:
            raise InputError(prefix + str(err), series=err.series, period=err.period) from None
        values[member.id] = got.mean
        notes += [prefix + note for note in got.notes]
    return values, notes


# --- arguments ------------------------------------------------------------------------------


def _levels(levels: Any, uncertainty: Any) -> tuple[float, ...]:
    """The interval levels asked for, checked by `checked_levels` (design §8.5).

    A number, or a 0-d array, is one level; otherwise a sequence of them.
    """
    has_intervals = isinstance(uncertainty, Mapping)
    if levels is None:
        return DEFAULT_LEVELS if has_intervals else ()
    if isinstance(levels, np.ndarray) and levels.ndim == 0:
        items: tuple = (levels[()],)  # a 0-d array is one level, as a scalar is one row
    elif isinstance(levels, numbers.Real) and not isinstance(levels, bool | np.bool_):
        items = (levels,)
    elif isinstance(levels, str | bytes) or not isinstance(levels, Iterable):
        raise InputError(f"levels is a level or a sequence of levels, not {levels!r}")
    else:
        items = tuple(levels)
    out = checked_levels(items)
    if out and not has_intervals:
        raise InputError(
            "this model has no uncertainty (spec.uncertainty is null or absent), so it has "
            "no intervals; leave levels out"
        )
    return tuple(out)


# --- the term matrix ------------------------------------------------------------------------


def _design(
    terms: Any,
    columns: Mapping[str, np.ndarray],
    n: int,
    rows: Sequence[int] | None,
    members: Mapping[str, np.ndarray],
) -> np.ndarray:
    """The term values, one row per observation and one column per term, in `terms` order.

    A ``const`` term is 1; a ``series`` term is its column through its chain
    (``Chain.forward``, which refuses non-finite values and values outside an
    operation's domain, naming the series and the row's position, or its
    position in `rows`); a ``model`` term is that model's mean, in `members`.
    """
    x = np.empty((n, len(terms)))
    for j, term in enumerate(terms):
        if term["type"] == "const":
            x[:, j] = 1.0
        elif term["type"] == "model":
            x[:, j] = members[term["model"]]
        else:  # "series": a trend term needs spec.time (the schema)
            name = term["series"]
            chain = Chain(term.get("chain", ()))
            try:
                x[:, j] = chain.forward(columns[name], series=name)
            except InputError:
                if rows is None:
                    raise
                # The same values labelled by their positions in the caller's data: the
                # error names the same value there. A label is not a period, so none is kept.
                labels = [f"position {r}" for r in rows]
                try:
                    chain.forward(columns[name], series=name, periods=labels)
                except InputError as err:
                    raise InputError(str(err), series=err.series) from None
                raise  # pragma: no cover - the labels change no value, so it raised above
    return x


def _past(
    anchor: Mapping[str, Any], history: Any, names: Sequence[str], frequency: str, origin: int
) -> dict[str, np.ndarray]:
    """Each series' levels up to the origin: ``state.anchor``, then `history` before it.

    History and the anchor must agree where both give a level (design §8.1, D4).
    """
    out = {name: np.asarray(levels, dtype=np.float64) for name, levels in anchor.items()}
    for name, levels in _inputs.history(history, names, frequency, origin).items():
        if name in out:
            _inputs.agreeing(out[name], levels, name, origin, frequency)
            # Where both give a level they agree, and the anchor's is kept, so that a history
            # changes no number: it gives only the levels before the anchor's first (#49).
            earlier = levels.shape[0] - out[name].shape[0]
            if earlier > 0:
                out[name] = np.concatenate([levels[:earlier], out[name]])
            continue
        out[name] = levels
    return out


def _before(
    past: Mapping[str, np.ndarray], series: str, need: int, frequency: str, origin: int, why: str
) -> tuple[np.ndarray, list[str]]:
    """The last `need` levels of `series` up to the origin, and their periods."""
    if need == 0:
        return np.empty(0), []
    levels = past.get(series)
    have = 0 if levels is None else levels.shape[0]
    if have < need:
        at = _periods.label(origin, frequency)
        raise InputError(
            f"series {series!r} needs {need} levels up to the origin {at} ({why}), and "
            f"state.anchor and history give {have}",
            series=series,
            period=at,
        )
    return levels[have - need :], _periods.labels(origin - need + 1, need, frequency)


def _time_design(
    terms: Any,
    past: Mapping[str, np.ndarray],
    scenario: _inputs.Scenario,
    frequency: str,
    origin: int,
    members: Mapping[str, np.ndarray],
) -> np.ndarray:
    """The term values at the periods after the origin, one row per period (design §8.1).

    ``const`` is 1; ``trend`` counts periods from its start, 1 there (as
    `dazflow`'s design); a ``series`` term is its levels before the origin and
    on the scenario's path, through its chain, shifted by its lag; a ``model``
    term is that model's mean on the path, in `members`.
    """
    h = len(scenario.periods)
    x = np.empty((h, len(terms)))
    for j, term in enumerate(terms):
        if term["type"] == "const":
            x[:, j] = 1.0
        elif term["type"] == "trend":
            start = _periods.ordinal(term["start"], frequency)
            x[:, j] = np.arange(origin + 1, origin + 1 + h, dtype=np.float64) - start + 1
        elif term["type"] == "model":
            x[:, j] = members[term["model"]]
        else:
            name = term["series"]
            chain = Chain(term.get("chain", ()))
            lag = int(term.get("lag", 0))
            why = f"the chain {str(chain)!r} reads {chain.consumed} and the lag is {lag}"
            before, labels = _before(past, name, chain.consumed + lag, frequency, origin, why)
            levels = np.concatenate([before, scenario.columns[name]])
            x[:, j] = chain.forward(levels, lag=lag, series=name, periods=labels + scenario.periods)
    return x


def _anchoring(gap: float, h: int, anchoring: Mapping[str, Any]) -> np.ndarray:
    """What horizons 1..h add on the model's scale (design §8.3), as `dazflow`'s `adjustment`."""
    rule = anchoring["rule"]
    if rule == "carry":
        return np.full(h, float(gap))
    if rule == "decay":
        return float(gap) * (1.0 - float(anchoring["decay"])) ** np.arange(1, h + 1)
    return np.zeros(h)


def _range_notes(
    inputs: Mapping[str, Any] | None,
    columns: Mapping[str, np.ndarray],
    periods: Sequence[str] | None,
    prefix: str,
    rows: Sequence[int] | None = None,
) -> list[str]:
    """One note per series with values outside ``inputs.<series>.range`` (design §8.1).

    Without periods the first such row is named by its position, or its
    position in `rows` when given (design §8.7).
    """
    out: list[str] = []
    for name, a in columns.items():
        about = inputs.get(name) if inputs is not None else None
        fitted = about.get("range") if isinstance(about, Mapping) else None
        if fitted is None:
            continue
        lo, hi = sorted(float(v) for v in fitted)
        outside = np.flatnonzero((a < lo) | (a > hi))
        if outside.size:
            i, k = int(outside[0]), int(outside.size)
            unit = "period" if periods is not None else "row"
            where = periods[i] if periods is not None else f"position {_at(i, rows)}"
            out.append(
                f"{prefix}{name} is outside its fitted range [{lo!r}, {hi!r}] at "
                f"{k} {unit}{'s' if k > 1 else ''}, first at {where} ({float(a[i])!r})"
            )
    return out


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


def _variance(
    x: np.ndarray,
    uncertainty: Mapping[str, Any],
    link: str,
    rows: Sequence[int] | None = None,
    periods: Sequence[str] | None = None,
) -> np.ndarray:
    """Each row's x'Σx, plus ``residual_sd``² under an identity link (design §8.5).

    A row whose variance is negative while its x'Σx is within rounding of 0,
    at most `VARIANCE` times |x|'|Σ||x| below it, has x'Σx = 0: a fitted
    covariance is semi-definite only up to rounding (§5.3, #49). Rows that
    are not negative keep their value, bit for bit.

    Raises
    ------
    InputError
        When a row's variance is negative past rounding: the stored
        covariance is not positive semi-definite in that direction. The
        row is named by its period, or its position (in `rows` if given).
    """
    covariance = np.array(uncertainty["covariance"]["matrix"], dtype=np.float64)
    quadratic = (x * np.dot(covariance, x.T).T).sum(axis=1)  # as statsmodels' get_prediction
    residual = 0.0
    if link == "identity" and "residual_sd" in uncertainty:
        residual = float(uncertainty["residual_sd"]) ** 2
    var = quadratic + residual
    negative = np.flatnonzero(var < 0)
    if negative.size:
        ax = np.abs(x[negative])
        scale = (ax * np.dot(np.abs(covariance), ax.T).T).sum(axis=1)
        rounding = quadratic[negative] >= -VARIANCE * scale
        var[negative[rounding]] = residual
        negative = negative[~rounding]
    if negative.size:
        i = int(negative[0])
        at = periods[i] if periods is not None else f"position {_at(i, rows)}"
        raise InputError(
            f"the prediction variance is negative ({float(var[i])!r}) at {at}: the stored "
            "covariance matrix is not positive semi-definite, past rounding, in that direction",
            period=periods[i] if periods is not None else None,
        )
    return var


def _quantile(level: float, uncertainty: Mapping[str, Any]) -> float:
    """The upper quantile of a two-sided interval at `level`: t with ``df``, or the normal."""
    p = 1.0 - (1.0 - level) / 2.0  # as statsmodels: ppf(1 - alpha / 2), alpha = 1 - level
    if uncertainty["dist"] == "t":
        return t_quantile(p, float(uncertainty["df"]))
    return normal_quantile(p)


def _at(i: int, rows: Sequence[int] | None) -> int:
    """Row `i`'s position: in the caller's data when `rows` maps it there (design §8.7)."""
    return i if rows is None else int(rows[i])


def _refuse_non_finite(
    values: np.ndarray,
    what: str,
    periods: Sequence[str] | None = None,
    *,
    rows: Sequence[int] | None = None,
) -> None:
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        i = int(bad[0])
        at = periods[i] if periods is not None else f"position {_at(i, rows)}"
        period = periods[i] if periods is not None else None
        raise InputError(f"{what} is not finite ({float(values[i])!r}) at {at}", period=period)
