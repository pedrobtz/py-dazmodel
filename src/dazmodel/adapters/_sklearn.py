"""`from_sklearn`: a fitted scikit-learn estimator or pipeline as a `Model` (design §10.1).

scikit-learn is never imported. An estimator is recognised by its class's
public package and name (`SUPPORTED`, `SCALERS`), whatever private module
defines it, and read through its own attributes. The affine scalers before
it in a `Pipeline` are folded into its coefficients (D14), and the folded
coefficients are checked against the estimator's own predictions before
`_export.export` does the rest. scikit-learn keeps neither the design nor
the target it was fitted on, so the design is rebuilt from `data` alone.
"""

import math
import sys
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from dazmodel._container import Model
from dazmodel._errors import UnsupportedError, ValidationError
from dazmodel.adapters._export import Fitted, _first_differing, export

__all__ = ["SCALERS", "SUPPORTED", "from_sklearn"]

_LINEAR = "sklearn.linear_model"
_PREPROCESSING = "sklearn.preprocessing"
_PIPELINE = "sklearn.pipeline"

#: The estimators `from_sklearn` exports, by class name in `sklearn.linear_model`: their link.
SUPPORTED = {
    "LinearRegression": "identity",
    "Ridge": "identity",
    "RidgeCV": "identity",
    "Lasso": "identity",
    "LassoCV": "identity",
    "ElasticNet": "identity",
    "ElasticNetCV": "identity",
    "LogisticRegression": "logit",
    "PoissonRegressor": "log",
}

#: The pipeline steps folded into the coefficients, by class name in `sklearn.preprocessing`.
SCALERS = ("StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler")

#: The name of the term scikit-learn's ``intercept_`` becomes.
CONSTANT = "const"

# The fitted values of a CV estimator, kept with its hyper-parameters in `fit.params`.
_CHOSEN = ("alpha_", "l1_ratio_")

# scikit-learn's defaults that stand for no value: a parameter being removed ("deprecated",
# 1.10's LogisticRegression C, dual and intercept_scaling) or whose default is changing
# ("warn"). They are not what the estimator used, so `fit.params` leaves them out.
_SENTINELS = ("deprecated", "warn")

# scikit-learn's warning when a model fitted on a frame predicts from an array: the adapter
# passes arrays in the fitted column order, so it says nothing here.
_NO_NAMES = "X does not have valid feature names"


def _supported() -> str:
    return (
        "scikit-learn's " + ", ".join(SUPPORTED) + " (LogisticRegression binary), alone or "
        "last in a Pipeline after " + ", ".join(SCALERS)
    )


def _is(obj: Any, package: str, names: Any) -> bool:
    module = type(obj).__module__
    return (module == package or module.startswith(package + ".")) and type(obj).__name__ in names


def _described(obj: Any) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def _parts(est: Any) -> tuple[Any, list[tuple[str, Any]], list[str] | None]:
    """The final estimator, the scalers before it (name, step), and the steps' class names."""
    if not _is(est, _PIPELINE, ("Pipeline",)):
        if not _is(est, _LINEAR, SUPPORTED):
            raise UnsupportedError(f"from_sklearn exports {_supported()}, not a {_described(est)}")
        return est, [], None
    steps = list(est.steps)
    final = steps[-1][1]
    if not _is(final, _LINEAR, SUPPORTED):
        raise UnsupportedError(
            f"from_sklearn exports {_supported()}; this Pipeline ends with step "
            f"{steps[-1][0]!r}, a {_described(final)}"
        )
    scalers = []
    for name, step in steps[:-1]:
        if _skipped(step):
            continue
        if not _is(step, _PREPROCESSING, SCALERS) or getattr(step, "clip", False):
            what = "a MinMaxScaler with clip=True" if getattr(step, "clip", False) else None
            raise UnsupportedError(
                f"from_sklearn folds only the affine scalers {', '.join(SCALERS)} into the "
                f"coefficients; the Pipeline's step {name!r} is {what or _described(step)}, "
                "which is not affine"
            )
        scalers.append((name, step))
    kinds = [s if isinstance(s, str) or s is None else type(s).__name__ for _, s in steps]
    return final, scalers, [str(k) for k in kinds]


def _array(obj: Any, attribute: str, what: str) -> np.ndarray:
    """``obj.<attribute>`` as a float64 array, refusing an unfitted object or a float32 fit."""
    value = getattr(obj, attribute, None)
    if value is None:
        raise UnsupportedError(f"{what} is not fitted (it has no {attribute}): pass it after fit()")
    a = np.asarray(value)
    if a.dtype != np.float64:
        raise UnsupportedError(
            f"{what} was fitted in {a.dtype} ({attribute} is {a.dtype}): its predictions do "
            "not reach float64's precision, so the export could not reproduce them to 1e-10; "
            "fit it on float64 data"
        )
    return a


def _affine(name: str, scaler: Any, p: int) -> tuple[np.ndarray, np.ndarray]:
    """The scaler as x ↦ a·x + m, per feature."""
    what = f"the Pipeline's step {name!r} ({type(scaler).__name__})"
    kind = type(scaler).__name__
    one, zero = np.ones(p), np.zeros(p)
    if kind in ("StandardScaler", "RobustScaler"):
        centre, scale = ("mean_", "scale_") if kind == "StandardScaler" else ("center_", "scale_")
        with_centre = scaler.with_mean if kind == "StandardScaler" else scaler.with_centering
        with_scale = scaler.with_std if kind == "StandardScaler" else scaler.with_scaling
        a = 1.0 / _array(scaler, scale, what) if with_scale else one
        m = -_array(scaler, centre, what) * a if with_centre else zero
    elif kind == "MaxAbsScaler":
        a, m = 1.0 / _array(scaler, "scale_", what), zero
    else:  # MinMaxScaler, without clip
        a, m = _array(scaler, "scale_", what), _array(scaler, "min_", what)
    if a.shape != (p,) or m.shape != (p,):
        raise UnsupportedError(f"{what} was fitted on {a.size} features, the estimator on {p}")
    return a, m


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int | float) and math.isfinite(value):
        return value
    return _OMIT


_OMIT = object()


def _params(final: Any) -> dict[str, Any]:
    """The estimator's hyper-parameters that are JSON scalars, and a CV estimator's choices.

    A parameter left at one of scikit-learn's sentinels (`_SENTINELS`) is left out.
    """
    out = {}
    for key, value in sorted(final.get_params(deep=False).items()):
        v = _scalar(value)
        if v is not _OMIT and not (isinstance(v, str) and v in _SENTINELS):
            out[str(key)] = v
    for key in _CHOSEN:
        v = _scalar(getattr(final, key, None))
        if v is not _OMIT and v is not None:
            out[key] = v
    return out


def _skipped(step: Any) -> bool:
    return step is None or (isinstance(step, str) and step == "passthrough")


def _fitted_names(est: Any) -> Any:
    """`feature_names_in_` of the step that saw the caller's columns, or None.

    A Pipeline delegates the attribute to its first step, which has none when
    it is ``"passthrough"`` or None; the first step that is neither (a scaler,
    else the final estimator) was fitted on the caller's columns. A later step
    is not asked: it saw what the earlier ones gave it, not the caller's input.
    """
    if _is(est, _PIPELINE, ("Pipeline",)):
        est = next((step for _, step in est.steps if not _skipped(step)), None)
    return getattr(est, "feature_names_in_", None)


def _names(est: Any, features: Any, p: int) -> tuple[list[str], Any]:
    """The fitted design's feature columns, and the mapping of them to terms (or None)."""
    fitted_names = _fitted_names(est)
    known = None if fitted_names is None else [str(c) for c in fitted_names]
    if features is None:
        if known is None:
            raise ValidationError(
                [
                    (
                        "/spec/terms",
                        f"the estimator was fitted on an array, which names none of its {p} "
                        "columns: name them with features= (a list of names, or a mapping of "
                        "names to terms)",
                    )
                ]
            )
        return known, None
    if isinstance(features, Mapping):
        if known is not None:
            return known, features
        keys = list(features)
        if len(keys) != p or not all(isinstance(k, str) for k in keys):
            raise ValidationError(
                [
                    (
                        "/spec/terms",
                        f"the estimator was fitted on an array of {p} columns, so features "
                        f"names each of them, in order: it has {len(keys)} keys",
                    )
                ]
            )
        return keys, features
    # A list, or a 1-D array of names: a NumPy array of strings, or a frame's columns (#49).
    names_array = (isinstance(features, np.ndarray) and features.ndim == 1) or (
        type(features).__module__.split(".")[0] == "pandas" and type(features).__name__ == "Index"
    )
    if isinstance(features, str) or not (isinstance(features, Sequence) or names_array):
        raise TypeError(
            "features is a list of the fitted columns' names or a mapping of them to terms, "
            f"not a {type(features).__name__}"
        )
    given = [str(c) if isinstance(c, str) else c for c in features]
    if not all(isinstance(c, str) and c for c in given):
        raise TypeError("features, as a list, holds the fitted columns' names (non-empty strings)")
    if len(given) != p:
        raise ValidationError(
            [("/spec/terms", f"features names {len(given)} columns, and the estimator has {p}")]
        )
    if known is not None and given != known:
        j = next(j for j, (a, b) in enumerate(zip(given, known, strict=True)) if a != b)
        raise ValidationError(
            [
                (
                    "/spec/terms",
                    f"features names column {j} {given[j]!r}, which scikit-learn's "
                    f"feature_names_in_ calls {known[j]!r}",
                )
            ]
        )
    return given, None


def _library(est: Any, link: str, *, linear: bool = False):
    """scikit-learn's predictions from a design of the estimator's columns.

    On the mean scale, or with `linear` on the link scale (#85): a
    LogisticRegression's ``decision_function``, the log of a
    PoissonRegressor's ``predict`` (scikit-learn gives its linear predictor
    no public name), an identity link's ``predict``.
    """

    def predict(X: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings(), np.errstate(over="ignore", divide="ignore"):
            warnings.filterwarnings("ignore", message=_NO_NAMES, category=UserWarning)
            if link == "logit":
                if linear:
                    return np.asarray(est.decision_function(X), dtype=np.float64).reshape(-1)
                return np.asarray(est.predict_proba(X), dtype=np.float64)[:, 1]
            out = np.asarray(est.predict(X), dtype=np.float64).reshape(-1)  # (n, 1) for a 2-D y
            return np.log(out) if linear and link == "log" else out

    return predict


#: What a ``theirs`` of `_library(linear=True)` is called in a message, by link.
_LINEAR_NAMES = {
    "identity": "scikit-learn's predict",
    "logit": "scikit-learn's decision_function",
    "log": "the log of scikit-learn's predict",
}

# The largest |linear predictor| the probe of a log link reads through predict: e^700 is
# finite and e^-700 normal in binary64, and log takes them back to 1e-16 (#85).
_EXP_RANGE = 700.0


def _sum_size(steps: list[tuple[np.ndarray, np.ndarray, bool]], coef: np.ndarray,
              intercept: float):  # fmt: skip
    """The size of the sum scikit-learn computes at each row of the caller's columns (#85).

    On the link scale, ``intercept_`` plus ``coef_`` times the scaled
    columns: |``intercept_``| + Σⱼ|``coef_``ⱼ|·(|tⱼ| + eⱼ), with tⱼ the column
    after the scalers and eⱼ what their arithmetic can round it by, in
    units of ε, each operation rounding on its result: 0 for the caller's
    column; a step t = (x - c)·a (StandardScaler, RobustScaler, MaxAbsScaler,
    which subtract first) gives |a|·e + |t|, and a step t = x·a + m
    (MinMaxScaler) |a|·e + |a·x| + |t|. Without scalers it is #102's
    Σⱼ|xⱼ||bⱼ|. The folded coefficients sum terms that may be far larger
    (a StandardScaler's centre far from 0 for its spread): their rounding
    is not the pipeline's, and must stay within 1e-10 of this.
    """

    def size(X: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", over="ignore"):
            t = np.asarray(X, dtype=np.float64)
            e = np.zeros_like(t)
            for a, m, scales_first in steps:
                out = t * a + m
                e = np.abs(a) * e + np.abs(out) + (np.abs(t * a) if scales_first else 0.0)
                t = out
            return abs(intercept) + (np.abs(t) + e) @ np.abs(coef)

    return size


def from_sklearn(
    est: Any, *, name: Any = None, target: Any = None, features: Any = None, data: Any = None
) -> Model:
    """A fitted scikit-learn estimator or pipeline as a `Model` (design §10.1).

    LinearRegression, Ridge, RidgeCV, Lasso, LassoCV, ElasticNet,
    ElasticNetCV, binary LogisticRegression (the probability of
    ``classes_[1]``, a logit link) and PoissonRegressor (a log link) are
    recognised by class, without importing scikit-learn, alone or last in a
    `Pipeline` whose other steps are StandardScaler, MinMaxScaler,
    MaxAbsScaler or RobustScaler (or ``"passthrough"``). The scalers are
    folded into the coefficients, which are on the scale of the columns
    the pipeline is given (D14); ``intercept_`` becomes the term
    ``const``, first, unless ``fit_intercept`` is false and nothing shifts
    the columns. scikit-learn has no covariance, so the model has
    ``uncertainty: null`` and no intervals. The folded coefficients must
    reproduce the estimator's linear predictor (``predict``;
    ``decision_function`` for LogisticRegression, the log of ``predict``
    for PoissonRegressor) to 1e-10 · max(1, |value|, the size of the sum
    the pipeline computes) at p + 1 rows, else the export is refused:
    where the estimator sees its columns at 0 (the scalers' centre, the
    origin without scalers) and at 1 each in turn (#85). A prediction sums
    terms (the intercept, each coefficient times its scaled column), and
    two sums of large terms that cancel differ by rounding on the scale of
    those terms, not of their total (#102). So a fold whose coefficients,
    on the columns' own scale, cannot hold the pipeline's predictions to
    1e-10 (a column far from 0 for its spread, standardised) is refused,
    with or without `data`: centre the column before the pipeline.

    Parameters
    ----------
    est
        The fitted estimator or pipeline.
    name
        The model's name; None gives the target's.
    target
        The target: a series name, or ``{"series": ..., "chain": ...}``
        for a time-series model fitted on a transformed target.
        scikit-learn keeps no name for it, so None gives `name`; one of the
        two is needed.
    features
        The fitted columns' names, when the estimator was fitted on an
        array (else ``feature_names_in_``): a sequence of names (a list, a
        1-D NumPy array or a pandas Index), each then a series of its own
        name, or a mapping of every column's name, in
        order, to its term. With ``feature_names_in_``, a mapping maps
        some of them to terms, as `from_statsmodels`'s ``terms`` does: a
        series name, or a mapping with ``series``, ``chain`` and ``lag``;
        ``{"type": "const"}``; ``{"type": "trend", "start": ...}`` (the
        start is required: scikit-learn keeps no design to find it).
    data
        The raw frame the estimator was fitted on, in levels: all its rows
        (with a time layer, its periods from the first one every chain and
        lag can read). With it, the design is rebuilt through `features`,
        the export is refused unless the coefficients reproduce
        ``predict`` (``predict_proba[:, 1]``) there to 1e-10 · max(1,
        |value|, the size of the pipeline's sum on the mean's scale), and
        ``inputs.range``, ``fit.sample`` and one check are filled. A frame
        indexed by period makes a time-series model, as in
        `from_statsmodels`, its gap and smearing taken from the target's
        column in `data`.

    Returns
    -------
    Model

    Raises
    ------
    UnsupportedError
        Any other class (SGDRegressor, HuberRegressor, a statsmodels
        results object, ...), naming the supported ones; a pipeline step
        that is not one of the scalers (or a MinMaxScaler with
        ``clip=True``), naming it; a LogisticRegression of more than two
        classes; an estimator of several targets; an unfitted estimator; a
        fit in float32 (or any dtype but float64).
    ValidationError
        Coefficients that do not reproduce the estimator's predictions, or
        that cannot hold them on the columns' scale;
        no target; features that do not name the columns; a feature named
        ``const`` next to the intercept; a term or target that is not one;
        a chain or trend that needs a time layer without one; a model the
        format refuses (a target chain whose correction needs a
        covariance, ``closed_form``, ``quadrature`` or ``simulation``).
    InputError
        `data` lacks a series, holds a value that is not finite where it is
        read, has a gap in its periods, or is too short for its chains.
    TypeError
        An argument of the wrong type.

    Examples
    --------
    >>> from sklearn.pipeline import make_pipeline  # doctest: +SKIP
    >>> from sklearn.preprocessing import StandardScaler  # doctest: +SKIP
    >>> from sklearn.linear_model import Ridge  # doctest: +SKIP
    >>> pipe = make_pipeline(StandardScaler(), Ridge()).fit(df[["x1", "x2"]], df["y"])  # doctest: +SKIP
    >>> m = dm.from_sklearn(pipe, target="y", data=df)  # doctest: +SKIP
    """
    final, scalers, kinds = _parts(est)
    kind = type(final).__name__
    what = f"this {kind}"
    coef = _array(final, "coef_", what)
    intercept = _array(final, "intercept_", what)
    logistic = kind == "LogisticRegression"
    if logistic:
        classes = list(getattr(final, "classes_", ()))
        if len(classes) != 2:
            raise UnsupportedError(
                f"this LogisticRegression has {len(classes)} classes; from_sklearn exports a "
                "binary one (two classes): a multinomial logit is for a later version (design §4)"
            )
    if coef.ndim == 2 and coef.shape[0] == 1:  # a binary fit's one row, or a y of one column
        coef = coef[0]
    if coef.ndim != 1 or intercept.size != 1:
        raise UnsupportedError(
            f"{what} has coef_ of shape {coef.shape}, from a target of several columns; "
            "from_sklearn exports a model fitted on one target"
        )
    p = coef.size
    a, m = np.ones(p), np.zeros(p)
    steps = []  # each scaler as x ↦ a·x + m, and whether it multiplies first (MinMaxScaler)
    for step_name, scaler in scalers:
        sa, sm = _affine(step_name, scaler, p)
        a, m = sa * a, sa * m + sm
        steps.append((sa, sm, type(scaler).__name__ == "MinMaxScaler"))
    slopes = coef * a
    fitted_intercept = float(intercept.reshape(-1)[0])
    b0 = fitted_intercept + float(coef @ m)
    constant = bool(getattr(final, "fit_intercept", True)) or b0 != 0.0

    names, terms = _names(est, features, p)
    if constant and CONSTANT in names:
        raise ValidationError(
            [
                (
                    "/spec/terms",
                    f"a feature is named {CONSTANT!r}, the name of the term the intercept "
                    "becomes: rename the column",
                )
            ]
        )
    link = SUPPORTED[kind]
    library = _library(est, link)
    estimates = np.concatenate([[b0], slopes]) if constant else slopes
    size = _sum_size(steps, coef, fitted_intercept)
    X = _probe_rows(link, coef, fitted_intercept, a, m)
    _probe(_library(est, link, linear=True), link, X, estimates, constant, names, size)

    if target is None:
        if name is None:
            raise ValidationError(
                [
                    (
                        "/spec/target",
                        "scikit-learn keeps no name for the target: name it with target= "
                        "(or name=, which target then defaults to)",
                    )
                ]
            )
        target = name

    statistics: dict[str, Any] = {}
    if logistic:
        statistics["classes"] = [
            v if (v := _scalar(c)) is not _OMIT and v is not None else str(c) for c in classes
        ]
    if kinds is not None:
        statistics["pipeline"] = kinds
    version = getattr(sys.modules.get("sklearn"), "__version__", None)
    fitted = Fitted(
        library="scikit-learn",
        version=version if isinstance(version, str) else None,
        estimator=f"sklearn.{kind}",
        columns=(CONSTANT, *names) if constant else tuple(names),
        estimates=estimates,
        exog=None,
        endog=None,
        fitted=None,
        fitted_name="predict_proba()[:, 1]" if logistic else "predict()",
        link=link,
        uncertainty=None,
        target=None,
        statistics=statistics,
        params=_params(final),
        predict=(lambda x: library(x[:, 1:])) if constant else library,
        constant=CONSTANT if constant else None,
        size=(lambda x: size(x[:, 1:])) if constant else size,
    )
    return export(fitted, name=name, target=target, terms=terms, data=data)


def _probe_rows(link: str, coef: np.ndarray, intercept: float, a: np.ndarray,
                m: np.ndarray) -> np.ndarray:  # fmt: skip
    """The p + 1 rows of the caller's columns the probe reads (#85).

    Where the estimator sees its columns at 0, and at 1 each in turn: the
    scalers' centre and a unit of each scaled column from it, so the probe
    is at the data's scale (the raw origin without scalers). For a log link
    whose linear predictor there is past ±`_EXP_RANGE`, where ``predict``
    overflows to inf or underflows to 0, the centre moves along ``coef_`` to
    where it is 0, and each step to 1 / max(1, |``coef_``ⱼ|).
    """
    p = coef.size
    t0, steps = np.zeros(p), np.ones(p)
    with np.errstate(over="ignore"):  # past the largest double: inf, past the range too
        reach = np.abs(intercept + np.concatenate([[0.0], coef]))
    if link == "log" and reach.max() > _EXP_RANGE and coef.any():
        t0 = -intercept * coef / float(coef @ coef)
        steps = 1.0 / np.maximum(1.0, np.abs(coef))
    T = t0 + np.vstack([np.zeros(p), np.diag(steps)])
    return (T - m) / a


def _probe(library: Any, link: str, X: np.ndarray, estimates: np.ndarray, constant: bool,
           names: list[str], size: Any):  # fmt: skip
    """Refuse coefficients that do not give scikit-learn's linear predictor at the rows `X`.

    On the link scale (#85), to `PARITY` of the size of the sum scikit-learn
    computes there (`size`, #102); g⁻¹ is not taken, so neither a
    saturating logit nor an overflowing exp hides a difference.
    """
    p = len(names)
    design = np.column_stack([np.ones(p + 1), X]) if constant else X
    with np.errstate(invalid="ignore", over="ignore"):
        ours = design @ estimates
        own = np.abs(design) @ np.abs(estimates)
    theirs = library(X)
    scale = size(X)
    i = _first_differing(ours, theirs, scale)
    if i is not None:
        if np.array_equal(X, np.vstack([np.zeros(p), np.eye(p)])):
            at = "every column 0" if i == 0 else f"column {names[i - 1]!r} 1 and the rest 0"
        else:
            at = ", ".join(f"{n}={float(v)!r}" for n, v in zip(names, X[i], strict=True))
        what = "" if link == "identity" else "the linear predictor "
        why = "the estimator does not predict as its coef_ and intercept_ (and its scalers) say"
        if link == "log" and not estimates[int(constant) :].any() and abs(ours[i]) > _EXP_RANGE:
            why = (
                f"coef_ is all 0, so the linear predictor is {float(ours[i])!r} at every row, "
                f"past ±{_EXP_RANGE:g}, where exp overflows or underflows and its log does not "
                "give it back: no coefficient moves the probe to where predict can be checked"
            )
        elif _first_differing(ours[i : i + 1], theirs[i : i + 1], own[i : i + 1]) is None:
            why = (
                f"on the scale of the columns given, the folded coefficients sum terms of "
                f"{float(own[i]):.3g} there, where the pipeline sums {float(scale[i]):.3g}, "
                "and their rounding alone reaches past 1e-10 of it: centre the columns before "
                "the pipeline (subtract from each a value near its mean)"
            )
        raise ValidationError(
            [
                (
                    "/spec/terms",
                    f"the exported coefficients give {what}{float(ours[i])!r} with {at}, where "
                    f"{_LINEAR_NAMES[link]} gives {float(theirs[i])!r}: {why}",
                )
            ]
        )
