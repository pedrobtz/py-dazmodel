"""`Prediction`: what `Model.predict` returns (design §9).

NumPy arrays only; pandas is imported inside `Prediction.frame` and nowhere
else, so `import dazmodel` and every prediction work without it.
"""

import numbers
from collections.abc import Iterable
from typing import Any

import numpy as np

from dazmodel._errors import InputError
from dazmodel._json import text

__all__ = ["Prediction", "checked_levels"]


def _frozen(x: Any, ndim: int) -> np.ndarray:
    a = np.array(x, dtype=np.float64)
    if a.ndim != ndim:
        raise InputError(f"expected a {ndim}-dimensional array, found {a.ndim} dimensions")
    a.flags.writeable = False
    return a


def checked_levels(items: Iterable[Any]) -> tuple[float, ...]:
    """Interval levels, checked as `Model.predict` and `Prediction` take them (design §8.5).

    Each is a binary64 number strictly between 0 and 1 (a ``np.float32`` is refused: 0.95
    as one is 0.949999988079071, which would name its columns, #75), whose two-sided
    quantile 1 - (1 - level) / 2 is below 1 in binary64, and none is repeated (#73).
    """
    out: list[float] = []
    for level in items:
        if isinstance(level, np.ndarray) and level.ndim == 0:
            level = level[()]  # a 0-d array is the number it holds
        if isinstance(level, bool | np.bool_) or not isinstance(level, numbers.Real):
            raise InputError(f"a level is a number between 0 and 1, not {level!r}")
        if isinstance(level, np.floating) and level.dtype != np.float64:
            raise InputError(
                f"a level is a binary64 number, not a {level.dtype}: {level!r} is "
                f"{float(level)!r} as one, so pass the level as a float"
            )
        value = float(level)
        if not 0.0 < value < 1.0:
            raise InputError(f"a level is strictly between 0 and 1, not {value!r}")
        if 1.0 - (1.0 - value) / 2.0 == 1.0:
            raise InputError(
                f"the level {value!r} is too close to 1: its interval's quantile, at "
                "1 - (1 - level) / 2, rounds to 1 in binary64"
            )
        if value in out:
            raise InputError(f"the level {value!r} is asked for twice")
        out.append(value)
    return tuple(out)


def _names(model: Any, rows: int) -> tuple[str, ...] | None:
    """`model` as one model name per row, each a plain `str` (#87); None stays None."""
    if model is None:
        return None
    if isinstance(model, str | bytes) or not isinstance(model, Iterable):
        raise InputError(f"model is a sequence of model names, one per row, not {model!r}")
    names = tuple(model)
    for name in names:
        if not isinstance(name, str):
            raise InputError(f"model holds model names, which are strings, not {name!r}")
    if len(names) != rows:
        raise InputError(f"model needs one name per row ({rows}), and it has {len(names)}")
    return tuple(text(name) for name in names)


class Prediction:
    """A model's predictions, with intervals where the model has uncertainty.

    `Model.predict` builds one; the constructor is for other scorers that
    return the same object.

    Parameters
    ----------
    mean
        One value per row: the mean response, or the linear predictor
        when the prediction was asked for ``what="link"``.
    levels
        The interval levels, in the order asked for; empty without
        intervals.
    lower, upper
        Arrays of shape ``(len(levels), len(mean))``: row ``i`` holds the
        bounds at ``levels[i]``. None when there are no levels.
    origin
        The last observed period a time-series model projected from; None
        for a model without a time layer.
    notes
        Remarks on the inputs that did not stop the prediction, such as
        values outside a series' fitted range.
    index
        Row labels for `frame`, such as the input frame's index; None gives
        ``0, 1, ...``.
    scenario, period
        For a time-series prediction, one scenario name and one period per
        row: the rows are each scenario's periods after the origin, in
        order, scenario after scenario. Both or neither.
    model
        For a segmented set's prediction, the name of the model that
        scored each row, one per row (the fallback's for the rows no
        route takes); None for any other prediction.

    Attributes
    ----------
    mean : numpy.ndarray
    lower, upper : numpy.ndarray or None
    levels : tuple of float
    origin : str or None
    notes : tuple of str
    scenario, period : tuple of str or None
    model : tuple of str or None

    Every array is read-only, and the attributes cannot be set or deleted.

    Raises
    ------
    InputError
        Levels that `Model.predict` would refuse (each a binary64 number
        strictly between 0 and 1, none repeated), bounds that are not of
        shape ``(len(levels), len(mean))``, `index`, `scenario` or
        `period` without one label per row, or a `model` that is not one
        name (a string) per row.
    """

    __slots__ = (
        "_index",
        "_levels",
        "_lower",
        "_mean",
        "_model",
        "_notes",
        "_origin",
        "_period",
        "_scenario",
        "_upper",
    )

    def __init__(
        self,
        mean: Any,
        *,
        levels: Iterable[float] = (),
        lower: Any = None,
        upper: Any = None,
        origin: str | None = None,
        notes: Iterable[str] = (),
        index: Any = None,
        scenario: Iterable[str] | None = None,
        period: Iterable[str] | None = None,
        model: Iterable[str] | None = None,
    ) -> None:
        put = object.__setattr__
        mean = _frozen(mean, 1)
        if isinstance(levels, str | bytes) or not isinstance(levels, Iterable):
            raise InputError(f"levels is a sequence of levels, not {levels!r}")
        levels = checked_levels(levels)
        if (lower is None) != (upper is None) or (lower is None) != (not levels):
            raise InputError("lower and upper are given exactly when there are levels")
        if levels:
            lower, upper = _frozen(lower, 2), _frozen(upper, 2)
            shape = (len(levels), mean.shape[0])
            if lower.shape != shape or upper.shape != shape:
                raise InputError(f"lower and upper must have shape {shape}")
        put(self, "_mean", mean)
        put(self, "_levels", levels)
        put(self, "_lower", lower)
        put(self, "_upper", upper)
        put(self, "_origin", origin)
        put(self, "_notes", tuple(text(n) for n in notes))
        if index is not None:
            try:
                labels = len(index)
            except TypeError:
                raise InputError(
                    f"index is a sequence of row labels, not a {type(index).__name__}"
                ) from None
            if labels != mean.shape[0]:
                raise InputError(
                    f"index needs one label per row ({mean.shape[0]}), and it has {labels}"
                )
        put(self, "_index", index)
        if (scenario is None) != (period is None):
            raise InputError("scenario and period are given together, or neither")
        if scenario is not None:
            scenario, period = tuple(text(s) for s in scenario), tuple(text(p) for p in period)
            if len(scenario) != mean.shape[0] or len(period) != mean.shape[0]:
                raise InputError(f"scenario and period need one label per row ({mean.shape[0]})")
        put(self, "_scenario", scenario)
        put(self, "_period", period)
        put(self, "_model", _names(model, mean.shape[0]))

    @property
    def mean(self) -> np.ndarray:
        """One value per row: the mean response, or the linear predictor for ``what="link"``."""
        return self._mean

    @property
    def lower(self) -> np.ndarray | None:
        """Lower bounds, shape ``(len(levels), rows)``, row ``i`` at ``levels[i]``; None without levels."""
        return self._lower

    @property
    def upper(self) -> np.ndarray | None:
        """Upper bounds, shape ``(len(levels), rows)``, row ``i`` at ``levels[i]``; None without levels."""
        return self._upper

    @property
    def levels(self) -> tuple[float, ...]:
        """The interval levels, in the order asked for; empty without intervals."""
        return self._levels

    @property
    def origin(self) -> str | None:
        """The period a time-series model projected from (``state.origin``); None without a time layer."""
        return self._origin

    @property
    def notes(self) -> tuple[str, ...]:
        """Remarks that did not stop the prediction, such as values outside a series' fitted range."""
        return self._notes

    @property
    def scenario(self) -> tuple[str, ...] | None:
        """One scenario name per row, for a time-series prediction; None otherwise."""
        return self._scenario

    @property
    def period(self) -> tuple[str, ...] | None:
        """One period label per row, for a time-series prediction; None otherwise."""
        return self._period

    @property
    def model(self) -> tuple[str, ...] | None:
        """The name of the model that scored each row, for a segmented set; None otherwise."""
        return self._model

    def frame(self) -> Any:
        """The prediction as a pandas DataFrame: ``mean``, then ``lower_<level>`` and ``upper_<level>``.

        One row per prediction, indexed like the input frame (``0, 1, ...``
        for a mapping); one pair of bound columns per level, in order,
        named by the level as Python prints it (``lower_0.95``). A
        time-series prediction starts with the columns ``scenario`` and
        ``period`` (the period as text, ``2026Q1``), indexed ``0, 1, ...``.
        A segmented set's prediction has a ``model`` column before
        ``mean``, the name of the model that scored each row.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ImportError
            When pandas is not installed (``pip install dazmodel[pandas]``).
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "Prediction.frame() needs pandas, which is not installed; "
                "install it with `pip install dazmodel[pandas]`"
            ) from None
        columns: dict[str, Any] = {}
        if self._scenario is not None:
            columns["scenario"] = list(self._scenario)
            columns["period"] = list(self._period)
        if self._model is not None:
            columns["model"] = list(self._model)
        columns["mean"] = self._mean
        for i, level in enumerate(self._levels):
            columns[f"lower_{level!r}"] = self._lower[i]
            columns[f"upper_{level!r}"] = self._upper[i]
        index = self._index if self._index is not None else pd.RangeIndex(self._mean.shape[0])
        return pd.DataFrame(columns, index=index)

    def to_dict(self) -> dict[str, Any]:
        """The prediction as plain JSON values: lists of numbers, None for absent bounds.

        Keys ``mean``, ``levels``, ``lower``, ``upper``, ``origin``, ``notes``,
        ``scenario`` and ``period`` (None without a time layer), and ``model``
        (None outside a segmented set).
        """
        return {
            "mean": self._mean.tolist(),
            "levels": list(self._levels),
            "lower": None if self._lower is None else self._lower.tolist(),
            "upper": None if self._upper is None else self._upper.tolist(),
            "origin": self._origin,
            "notes": list(self._notes),
            "scenario": None if self._scenario is None else list(self._scenario),
            "period": None if self._period is None else list(self._period),
            "model": None if self._model is None else list(self._model),
        }

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"a Prediction is immutable; {name!r} cannot be set")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"a Prediction is immutable; {name!r} cannot be deleted")

    def __reduce__(self) -> tuple:
        state = (self._mean, self._levels, self._lower, self._upper)
        labels = (self._scenario, self._period, self._model)
        return (_rebuilt, (*state, self._origin, self._notes, self._index, *labels))

    def __repr__(self) -> str:
        return f"Prediction(rows={self._mean.shape[0]}, levels={self._levels!r})"


def _rebuilt(
    mean, levels, lower, upper, origin, notes, index, scenario=None, period=None, model=None
) -> Prediction:
    return Prediction(
        mean,
        levels=levels,
        lower=lower,
        upper=upper,
        origin=origin,
        notes=notes,
        index=index,
        scenario=scenario,
        period=period,
        model=model,
    )
