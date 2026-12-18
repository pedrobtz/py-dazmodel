"""`from_statsmodels`: a statsmodels results object as a `Model` (design §10.1).

statsmodels is never imported. A results object is recognised by the class
of its model, by module and name (`SUPPORTED`), and read through its own
attributes; `_export.export` does the rest.
"""

import math
import sys
from typing import Any

import numpy as np

from dazmodel._container import Model
from dazmodel._errors import UnsupportedError
from dazmodel.adapters._export import Fitted, export

__all__ = ["SUPPORTED", "from_statsmodels"]

#: The model classes whose results `from_statsmodels` exports: (module, class) to its name.
SUPPORTED = {
    ("statsmodels.regression.linear_model", "OLS"): "OLS",
    ("statsmodels.regression.linear_model", "WLS"): "WLS",
    ("statsmodels.regression.linear_model", "GLS"): "GLS",
    ("statsmodels.genmod.generalized_linear_model", "GLM"): "GLM",
    ("statsmodels.discrete.discrete_model", "Logit"): "Logit",
    ("statsmodels.discrete.discrete_model", "Poisson"): "Poisson",
}

# A GLM's family (by class name) and the link it must have, and the `uncertainty.family`.
_FAMILIES = {
    "Gaussian": ("identity", "gaussian"),
    "Binomial": ("logit", "binomial"),
    "Poisson": ("log", "poisson"),
}
_DISCRETE = {"Logit": ("logit", "binomial"), "Poisson": ("log", "poisson")}

# The covariance types `spec.uncertainty.covariance.type` holds (design §5.3).
_COVARIANCES = ("nonrobust", "HC0", "HC1", "HC2", "HC3", "HAC")

# The fit statistics written at the top of `fit`, per kind of model: (fit key, attribute).
_STATISTICS = {
    "regression": (("r2", "rsquared"), ("r2_adj", "rsquared_adj"), ("aic", "aic"),
                   ("bic", "bic"), ("llf", "llf")),
    "glm": (("deviance", "deviance"), ("aic", "aic"), ("llf", "llf")),
    "discrete": (("pseudo_r2", "prsquared"), ("aic", "aic"), ("bic", "bic"), ("llf", "llf")),
}  # fmt: skip

_PACKAGE = "statsmodels."


def _supported() -> str:
    return "the results of statsmodels' " + ", ".join(SUPPORTED.values())


def _key(obj: Any) -> tuple[str, str]:
    return type(obj).__module__, type(obj).__name__


def _from_statsmodels(obj: Any) -> bool:
    return type(obj).__module__.startswith(_PACKAGE)


def _model_of(res: Any) -> tuple[Any, str]:
    """The fitted model of `res` and its name in `SUPPORTED`, or `UnsupportedError`."""
    if _key(res) in SUPPORTED:
        raise UnsupportedError(
            f"from_statsmodels takes a fitted results object, not the {type(res).__name__} "
            f"model itself: pass {type(res).__name__}(...).fit(); it exports {_supported()}"
        )
    model = getattr(res, "model", None) if _from_statsmodels(res) else None
    if model is None or _key(model) not in SUPPORTED or not hasattr(res, "params"):
        what = (
            f"the results of {type(model).__module__}.{type(model).__name__}"
            if model is not None and _from_statsmodels(model)
            else f"a {type(res).__module__}.{type(res).__qualname__}"
        )
        raise UnsupportedError(f"from_statsmodels exports {_supported()}, not {what}")
    return model, SUPPORTED[_key(model)]


def _link_and_family(model: Any, kind: str) -> tuple[str, str | None]:
    if kind in _DISCRETE:
        return _DISCRETE[kind]
    if kind != "GLM":
        return "identity", None
    family = getattr(model, "family", None)
    link = getattr(family, "link", None)
    family_name = type(family).__name__
    link_name = type(link).__name__
    known = type(family).__module__ == "statsmodels.genmod.families.family"
    want = _FAMILIES.get(family_name) if known else None
    if (
        want is None
        or type(link).__module__ != "statsmodels.genmod.families.links"
        or link_name.lower() != want[0]
    ):
        raise UnsupportedError(
            f"from_statsmodels exports a GLM of the Gaussian family with the identity link, "
            f"Binomial with logit or Poisson with log; this one is {family_name} with "
            f"{link_name}"
        )
    return want


def _scalars(kwds: Any) -> dict[str, Any]:
    """The JSON scalars of `cov_kwds`, for ``fit.params``: functions, arrays and prose left out."""
    out: dict[str, Any] = {}
    for key, value in dict(kwds or {}).items():
        if key == "description":
            continue
        if isinstance(value, bool | str) or (
            isinstance(value, int | float | np.integer | np.floating) and math.isfinite(value)
        ):
            out[str(key)] = value.item() if isinstance(value, np.generic) else value
    return out


def _uncertainty(res: Any, kind: str, family: str | None) -> dict[str, Any]:
    cov_type = getattr(res, "cov_type", None)
    if cov_type is None:  # fit_regularized()'s results: no covariance, so no intervals
        raise UnsupportedError(
            f"from_statsmodels exports a fit with a covariance matrix; this "
            f"{type(res).__name__} has none (cov_type), as a regularized fit "
            "(fit_regularized()) does not: export the fit()'s results"
        )
    if cov_type not in _COVARIANCES:
        raise UnsupportedError(
            f"from_statsmodels exports covariance types {', '.join(_COVARIANCES)}; this fit's "
            f"is {cov_type!r}, whose intervals statsmodels computes otherwise"
        )
    covariance: dict[str, Any] = {"type": cov_type}
    if cov_type == "HAC":
        maxlags = dict(res.cov_kwds or {}).get("maxlags")
        if isinstance(maxlags, bool) or not isinstance(maxlags, int | np.integer):
            raise UnsupportedError(
                f"this HAC fit's maxlags is {maxlags!r}, and the file states the number of "
                "lags its covariance used: fit with cov_kwds={'maxlags': <an integer>}"
            )
        covariance["maxlags"] = int(maxlags)
    covariance["matrix"] = np.asarray(res.cov_params(), dtype=np.float64).tolist()
    out: dict[str, Any] = {"covariance": covariance}
    if kind in ("OLS", "WLS", "GLS"):
        out["residual_sd"] = math.sqrt(float(res.mse_resid))
    df = float(res.df_resid)
    if df > 0:
        out["df"] = df
    out["dist"] = "t" if res.use_t else "normal"
    if family is not None:
        out["family"] = family
    return out


def _statistics(res: Any, kind: str) -> dict[str, float]:
    group = "regression" if kind in ("OLS", "WLS", "GLS") else kind.lower()
    group = "discrete" if kind in _DISCRETE else group
    out = {}
    for key, attribute in _STATISTICS[group]:
        value = float(getattr(res, attribute))
        if math.isfinite(value):
            out[key] = value
    out["scale"] = float(res.scale)
    return out


def from_statsmodels(
    res: Any, *, name: Any = None, target: Any = None, terms: Any = None, data: Any = None
) -> Model:
    """A fitted statsmodels model as a `Model` (design §10.1).

    The results of OLS, WLS, GLS, GLM (Gaussian with the identity link,
    Binomial with logit, Poisson with log), Logit and Poisson are
    recognised by their model's class, without importing statsmodels. The
    model holds ``params`` on the fitted design's columns, ``cov_params()``
    with its ``cov_type`` (and HAC's ``maxlags``), ``use_t`` as ``dist``,
    ``df_resid`` as ``df`` and, for OLS, WLS and GLS, sqrt of ``mse_resid``
    as ``residual_sd``, so it predicts and gives the intervals statsmodels'
    ``predict`` and ``get_prediction`` give on new data (design §8.5).

    Parameters
    ----------
    res
        The fitted results, ``OLS(y, X).fit()`` or ``smf.ols(...).fit()``.
    name
        The model's name; None gives the target's.
    target
        The target: a series name, or ``{"series": ..., "chain": ...}``
        for a time-series model fitted on a transformed target. None gives
        statsmodels' ``endog_names``. The target is the column the model
        was fitted on: a fit on ``np.log(y)`` without a time layer predicts
        that column, as statsmodels' ``predict`` does.
    terms
        Maps columns of the fitted design to the terms they were made
        from: a series name, or a mapping with ``series``, ``chain`` (a
        chain's text, ``"log, diff(lag=1)"``, a list of text forms or
        operations, or a `Chain`) and ``lag``; ``{"type": "const"}``; or
        ``{"type": "trend"}``, with an optional ``start`` period (else the
        period where the fitted column counts 1). A column left out is
        the constant when all its fitted values are 1, even when `data`
        holds a column of that name that varies (name it here to make it
        a series), else a series of its own name.
    data
        The raw frame the design was built from, in levels. With it, every
        column is rebuilt through `terms` and the export is refused unless
        the rebuilt design, the target and the fitted values reproduce
        statsmodels' to 1e-10 · max(1, |value|), the fitted values to
        1e-10 of the size of their sum where that is larger (Σ|x||b|
        times the slope of the inverse link: rounding alone reaches it
        when large terms cancel, #102); ``inputs.range`` and one check
        are filled. A frame indexed by period (a ``PeriodIndex``, or
        periods as text) makes a time-series model: its frequency, the
        anchoring `decay` 0.5, the correction its target chain takes, and
        ``state`` (the origin, the fit's last period; the gap there; the
        levels its chains and lags read) from `data`.

    Returns
    -------
    Model

    Raises
    ------
    UnsupportedError
        Any other class (SARIMAX, GLSAR, RLM, ...), naming the supported
        ones; an unfitted model; a GLM of another family or link; a fit
        with an offset or exposure (0.2); a covariance type other than
        ``nonrobust``, ``HC0``-``HC3`` and ``HAC``.
    ValidationError
        A column `terms` names that the fit does not have, a term or target
        that is not one, or, with `data`, a column, the target or the fitted
        values that `data` does not reproduce, naming the column, at
        ``/spec/terms/<j>``, ``/spec/target`` or ``/spec/terms``; a chain
        or trend that needs a time layer without one; a model the format
        refuses.
    InputError
        `data` lacks a series, holds a value that is not finite where it is
        read, has a gap in its periods, or does not hold the fit's rows.
    TypeError
        An argument of the wrong type.

    Examples
    --------
    >>> import numpy as np, statsmodels.api as sm  # doctest: +SKIP
    >>> x = np.arange(10.0); y = 1 + 2 * x + np.sin(x)  # doctest: +SKIP
    >>> res = sm.OLS(y, sm.add_constant(x)).fit()  # doctest: +SKIP
    >>> m = dm.from_statsmodels(res, name="m", target="y",
    ...                         terms={"x1": "x"}, data={"x": x, "y": y})  # doctest: +SKIP
    """
    model, kind = _model_of(res)
    if getattr(model, "offset", None) is not None or getattr(model, "exposure", None) is not None:
        raise UnsupportedError(
            f"this {kind} was fitted with an offset or exposure, which dazmodel scores from "
            "version 0.2 (design §4)"
        )
    link, family = _link_and_family(model, kind)
    endog = np.asarray(model.endog, dtype=np.float64)
    if endog.ndim != 1:
        raise UnsupportedError(f"this {kind} has a target of shape {endog.shape}, not one column")
    estimates = np.asarray(res.params, dtype=np.float64)
    exog = np.asarray(model.exog, dtype=np.float64)
    version = getattr(sys.modules.get("statsmodels"), "__version__", None)
    fitted = Fitted(
        library="statsmodels",
        version=version if isinstance(version, str) else None,
        estimator=f"statsmodels.{kind}",
        columns=tuple(str(c) for c in model.exog_names),
        estimates=estimates,
        exog=exog,
        endog=endog,
        fitted=np.asarray(res.predict(), dtype=np.float64),
        fitted_name="fitted values (predict())",
        link=link,
        uncertainty=_uncertainty(res, kind, family),
        target=model.endog_names,
        rows=getattr(getattr(model, "data", None), "row_labels", None),
        statistics=_statistics(res, kind),
        params={"cov_type": res.cov_type, "cov_kwds": _scalars(res.cov_kwds)},
    )
    return export(fitted, name=name, target=target, terms=terms, data=data)
