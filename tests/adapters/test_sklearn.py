"""`from_sklearn` (design §10.1): every 0.1 estimator and pipeline exported, and what it refuses.

The oracle is scikit-learn itself: the exported model's means equal the
estimator's `predict` (`predict_proba[:, 1]` for LogisticRegression) on new
data to 1e-10, and a pipeline's folded scalers equal the pipeline's
`predict` to 1e-12 (D14). The spec holds the estimator's own `coef_`,
`intercept_`, `classes_` and hyper-parameters; folded coefficients equal
those of the same estimator fitted on the unscaled columns.

A time-series export is compared with `dazflow`'s projection of the same
fit: its `Design` builds the fitted and the future design, the estimator's
`predict` scores that, `dazflow`'s `adjustment` anchors it with the fit's
last residual and its `back_transform` takes it to the target's levels.

The `core` tests run without scikit-learn: the adapters import and refuse
an object they do not know, estimators made of classes named like
scikit-learn's are recognised and folded, and the parity tolerance is
straddled at 1e-10 on both of its paths.
"""

import subprocess
import sys

import numpy as np
import pytest

import dazmodel as dm
from dazmodel import InputError, UnsupportedError, ValidationError

# scikit-learn 1.4 to 1.7 (not 1.10) passes `iprint` to scipy's L-BFGS-B, which scipy 1.17 (the oracles'
# lowest) deprecates: a warning inside the oracle's own fit, not dazmodel's (design §12.1).
pytestmark = pytest.mark.filterwarnings(
    "ignore:.*`disp` and `iprint` options of the L-BFGS-B:DeprecationWarning"
)

ESTIMATORS = [
    "LinearRegression",
    "Ridge",
    "RidgeCV",
    "Lasso",
    "LassoCV",
    "ElasticNet",
    "ElasticNetCV",
    "LogisticRegression",
    "PoissonRegressor",
]
SUPPORTED_TEXT = (
    "LinearRegression, Ridge, RidgeCV, Lasso, LassoCV, ElasticNet, ElasticNetCV, "
    "LogisticRegression, PoissonRegressor"
)
# The whole of it, with the scalers (mutation testing, v0.2.0, #86).
SUPPORTED_WHOLE = (
    f"scikit-learn's {SUPPORTED_TEXT} (LogisticRegression binary), alone or last in a Pipeline "
    "after StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler"
)


def _close(ours, theirs, tol=1e-10):
    """|ours - theirs| <= tol · max(1, |theirs|), elementwise: the parity rule of design §10.1."""
    ours, theirs = np.asarray(ours, dtype=float), np.asarray(theirs, dtype=float)
    assert ours.shape == theirs.shape
    bad = np.abs(ours - theirs) > tol * np.maximum(1.0, np.abs(theirs))
    assert not bad.any(), (ours[bad], theirs[bad])


def _raw(rng, n):
    import pandas as pd

    return pd.DataFrame(
        {
            "x1": rng.normal(2.0, 1.5, size=n),
            "x2": rng.lognormal(0.5, 0.6, size=n),
            "x3": rng.uniform(-3, 9, size=n),
        }
    )


def _expit(x):
    return 1 / (1 + np.exp(-x))


def _target(kind, X, rng):
    eta = 0.3 + X.to_numpy() @ np.array([0.4, -0.5, 0.1])
    if kind == "LogisticRegression":
        return rng.binomial(1, _expit(eta))
    if kind == "PoissonRegressor":
        return rng.poisson(np.exp(eta)).astype(float)
    return 1.5 + 2 * eta + rng.normal(scale=0.5, size=len(X))


def _estimator(kind):
    import sklearn.linear_model as lm

    options = {
        "Lasso": {"alpha": 0.01},
        "ElasticNet": {"alpha": 0.01, "l1_ratio": 0.3},
        "LassoCV": {"cv": 3},
        "ElasticNetCV": {"cv": 3, "l1_ratio": [0.2, 0.8]},
        "PoissonRegressor": {"alpha": 0.01},
    }
    return getattr(lm, kind)(**options.get(kind, {}))


def _fit(kind, *, steps=(), seed=20261217):
    """A fitted estimator (or pipeline of `steps` then it), its training frame and new rows."""
    from sklearn.pipeline import make_pipeline

    rng = np.random.default_rng(seed)
    train, new = _raw(rng, 200), _raw(rng, 25)
    y = _target(kind, train, rng)
    est = _estimator(kind)
    if steps:
        est = make_pipeline(*steps, est)
    return est.fit(train, y), train, new


def _theirs(est, X):
    if type(est).__name__ == "LogisticRegression" or (
        hasattr(est, "steps") and type(est.steps[-1][1]).__name__ == "LogisticRegression"
    ):
        return est.predict_proba(X)[:, 1]
    return est.predict(X)


# --- every estimator and pipeline against scikit-learn ----------------------------------------


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("with_data", [False, True], ids=["alone", "with-data"])
@pytest.mark.parametrize("kind", ESTIMATORS)
def test_each_estimator_predicts_as_scikit_learn_on_new_data(kind, with_data):
    est, train, new = _fit(kind)

    model = dm.from_sklearn(est, target="y", data=train if with_data else None)
    fc = model.predict(new)

    _close(fc.mean, _theirs(est, new))
    assert fc.lower is None and fc.upper is None
    with pytest.raises(InputError, match="no intervals"):
        model.predict(new, levels=(0.9,))


def _scalers():
    from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

    return {
        "standard": [StandardScaler()],
        "standard-no-mean": [StandardScaler(with_mean=False)],
        "standard-no-std": [StandardScaler(with_std=False)],
        "minmax": [MinMaxScaler(feature_range=(-1, 2))],
        "maxabs": [MaxAbsScaler()],
        "robust": [RobustScaler(quantile_range=(10, 90), unit_variance=True)],
        "robust-no-centre": [RobustScaler(with_centering=False)],
        "robust-no-scale": [RobustScaler(with_scaling=False)],
        "chained": [StandardScaler(), "passthrough", MinMaxScaler(), MaxAbsScaler()],
    }


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("kind", ["LinearRegression", "Ridge", "ElasticNetCV", "LogisticRegression", "PoissonRegressor"])  # fmt: skip
@pytest.mark.parametrize(
    "scalers",
    ["standard", "standard-no-mean", "standard-no-std", "minmax", "maxabs", "robust",
     "robust-no-centre", "robust-no-scale", "chained"],
)  # fmt: skip
def test_scalers_folded_into_the_coefficients_predict_as_the_pipeline_to_1e_12(kind, scalers):
    est, train, new = _fit(kind, steps=_scalers()[scalers])

    model = dm.from_sklearn(est, target="y", data=train)

    _close(model.predict(new).mean, _theirs(est, new), tol=1e-12)
    _close(model.predict(train).mean, _theirs(est, train), tol=1e-12)


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("kind", ["LinearRegression", "LogisticRegression"])
def test_folded_coefficients_are_those_of_a_fit_on_the_raw_columns(kind):
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(4)
    train = _raw(rng, 300)
    y = _target(kind, train, rng)
    from sklearn.pipeline import make_pipeline

    cls = {"LinearRegression": LinearRegression, "LogisticRegression": LogisticRegression}[kind]
    options = {}
    if kind == "LogisticRegression":  # unpenalised: alpha=0 from 1.10, penalty=None before
        unpenalised = {"alpha": 0.0} if "alpha" in cls().get_params() else {"penalty": None}
        options = {**unpenalised, "tol": 1e-12, "max_iter": 10_000}

    scaled = make_pipeline(StandardScaler(), cls(**options)).fit(train, y)
    raw = cls(**options).fit(train, y)

    model = dm.from_sklearn(scaled, target="y")

    estimates = [t["estimate"] for t in model.spec["terms"]]
    expected = [float(np.ravel(raw.intercept_)[0]), *np.ravel(raw.coef_)]
    np.testing.assert_allclose(
        estimates, expected, rtol=1e-6 if kind == "LogisticRegression" else 1e-10
    )


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("kind", ESTIMATORS)
def test_the_model_holds_what_scikit_learn_fitted(kind):
    import sklearn

    est, _train, _new = _fit(kind)

    entry = dm.from_sklearn(est, name="m", target="y").to_dict()

    spec = entry["spec"]
    coef = np.ravel(est.coef_)
    assert spec["target"] == {"series": "y"}
    assert spec["terms"] == [
        {"name": "const", "type": "const", "estimate": float(np.ravel(est.intercept_)[0])},
        {"name": "x1", "type": "series", "series": "x1", "estimate": float(coef[0])},
        {"name": "x2", "type": "series", "series": "x2", "estimate": float(coef[1])},
        {"name": "x3", "type": "series", "series": "x3", "estimate": float(coef[2])},
    ]
    link = {"LogisticRegression": "logit", "PoissonRegressor": "log"}.get(kind)
    assert spec.get("link") == link
    assert spec["uncertainty"] is None
    fit = entry["fit"]
    assert fit["estimator"] == f"sklearn.{kind}"
    assert fit["library"] == f"scikit-learn {sklearn.__version__}"
    params = est.get_params(deep=False)
    for key, value in fit["params"].items():
        if key in ("alpha_", "l1_ratio_"):
            assert value == getattr(est, key)
        else:
            assert value == params[key]
    scalars = {k for k, v in params.items() if v is None or isinstance(v, bool | str | int | float)}
    sentinels = {k for k, v in params.items() if v in ("deprecated", "warn")}  # 1.10's C, dual
    assert set(fit["params"]) == scalars - sentinels | (
        {"alpha_", "l1_ratio_"} & set(fit["params"])
    )
    assert "deprecated" not in fit["params"].values()
    if kind.endswith("CV"):
        assert fit["params"]["alpha_"] == est.alpha_
    if kind == "LogisticRegression":
        assert fit["classes"] == [0, 1]
    assert "sample" not in fit and "pipeline" not in fit
    assert entry["provenance"] == {"producer": f"dazmodel {dm.__version__}"}
    assert "state" not in entry and "checks" not in entry and "inputs" not in entry


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("kind", ["Ridge", "LogisticRegression", "PoissonRegressor"])
def test_with_data_the_ranges_a_check_and_the_sample_are_written(kind):
    from sklearn.preprocessing import StandardScaler

    est, train, _new = _fit(kind, steps=[StandardScaler()])

    entry = dm.from_sklearn(est, target="y", data=train).to_dict()

    assert entry["inputs"] == {
        c: {"range": [float(train[c].min()), float(train[c].max())]} for c in ("x1", "x2", "x3")
    }
    (check,) = entry["checks"]
    assert check["input"] == {c: train[c][:5].tolist() for c in ("x1", "x2", "x3")}
    _close(check["mean"], _theirs(est, train[:5]))
    assert entry["fit"]["sample"] == {"n": 200}
    assert entry["fit"]["pipeline"] == ["StandardScaler", kind]


@pytest.mark.oracle("scikit-learn", "pandas")
def test_a_logistic_regression_predicts_the_probability_of_its_second_class():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(5)
    train, new = _raw(rng, 150), _raw(rng, 10)
    labels = np.where(_target("LogisticRegression", train, rng) == 1, "stayed", "churned")
    est = LogisticRegression().fit(train, labels)

    model = dm.from_sklearn(est, name="churn", data=train)

    assert model.fit["classes"] == ("churned", "stayed")
    assert model.spec["target"] == {"series": "churn"}
    _close(model.predict(new).mean, est.predict_proba(new)[:, 1])


@pytest.mark.oracle("scikit-learn", "pandas")
def test_a_fit_without_an_intercept_has_no_constant_unless_a_scaler_shifts_the_columns():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MaxAbsScaler, StandardScaler

    rng = np.random.default_rng(6)
    train, new = _raw(rng, 100), _raw(rng, 10)
    y = _target("Ridge", train, rng)

    for est, constant in (
        (Ridge(fit_intercept=False), False),
        (make_pipeline(MaxAbsScaler(), Ridge(fit_intercept=False)), False),
        (make_pipeline(StandardScaler(), Ridge(fit_intercept=False)), True),
    ):
        est.fit(train, y)

        model = dm.from_sklearn(est, target="y", data=train)

        names = [t["name"] for t in model.spec["terms"]]
        assert names == (["const"] if constant else []) + ["x1", "x2", "x3"]
        _close(model.predict(new).mean, est.predict(new))


# --- features ---------------------------------------------------------------------------------


@pytest.mark.oracle("scikit-learn", "pandas")
def test_a_fit_on_arrays_takes_its_columns_names_from_features():
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(7)
    train, new = _raw(rng, 80), _raw(rng, 10)
    y = _target("Ridge", train, rng)
    est = Ridge().fit(train.to_numpy(), y)

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(est, target="y")
    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms" and "names none of its 3 columns" in message

    named = dm.from_sklearn(est, target="y", features=["x1", "x2", "x3"], data=train)
    mapped = dm.from_sklearn(
        est, target="y", features={"a": "x1", "b": "x2", "c": {"series": "x3"}}, data=train
    )

    assert [t["series"] for t in named.spec["terms"][1:]] == ["x1", "x2", "x3"]
    assert [t["name"] for t in mapped.spec["terms"]] == ["const", "a", "b", "c"]
    _close(named.predict(new).mean, est.predict(new.to_numpy()))
    _close(mapped.predict(new).mean, est.predict(new.to_numpy()))


@pytest.mark.oracle("scikit-learn", "pandas")
def test_features_may_be_a_numpy_array_or_a_frames_columns_issue_49_item_6():
    # A list of names, or the same names as a 1-D NumPy array or a pandas Index (X.columns).
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(7)
    train, new = _raw(rng, 80), _raw(rng, 10)
    est = Ridge().fit(train.to_numpy(), _target("Ridge", train, rng))
    listed = dm.from_sklearn(est, target="y", features=["x1", "x2", "x3"], data=train)

    for features in (np.array(["x1", "x2", "x3"]), train.columns):
        model = dm.from_sklearn(est, target="y", features=features, data=train)
        assert model == listed
        _close(model.predict(new).mean, est.predict(new.to_numpy()))
    with pytest.raises(TypeError, match="non-empty strings"):
        dm.from_sklearn(est, target="y", features=np.array([1, 2, 3]))
    with pytest.raises(TypeError, match="features is a list"):
        dm.from_sklearn(est, target="y", features=np.array([["x1", "x2", "x3"]]))


@pytest.mark.oracle("scikit-learn", "pandas")
def test_features_maps_a_transformed_column_to_its_series_and_chain():
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(8)
    raw, new = _raw(rng, 80), _raw(rng, 10)
    X = raw.assign(x2=np.log(raw["x2"])).rename(columns={"x2": "log_x2"})
    est = LinearRegression().fit(X, _target("LinearRegression", raw, rng))
    features = {"log_x2": {"series": "x2", "chain": "log"}}

    model = dm.from_sklearn(est, target="y", features=features, data=raw)

    assert model.to_dict()["spec"]["terms"][2]["chain"] == [{"op": "log"}]
    expected = est.predict(new.assign(x2=np.log(new["x2"])).rename(columns={"x2": "log_x2"}))
    _close(model.predict(new).mean, expected)


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize(
    ("features", "error", "match"),
    [
        (["x1", "x2"], ValidationError, "features names 2 columns, and the estimator has 3"),
        (
            ["x1", "x3", "x2"],
            ValidationError,
            "column 1 'x3', which scikit-learn's feature_names_in_ calls 'x2'",
        ),
        ({"x9": "x9"}, ValidationError, "column 'x9', which the fitted design does not have"),
        ({"const": "x1"}, ValidationError, "column 'const' is scikit-learn's intercept"),
        ({"x1": {"series": "x1", "lag": -1}}, ValidationError, "an integer of 0 or more"),
        ("x1", TypeError, "features is a list of the fitted columns' names"),
        (3, TypeError, "features is a list"),
        (["x1", 2, "x3"], TypeError, "non-empty strings"),
        ({"x1": 3}, TypeError, "terms maps column 'x1'"),
    ],
)
def test_features_that_do_not_name_the_columns_are_refused(features, error, match):
    est, _train, _new = _fit("Ridge")

    with pytest.raises(error) as caught:
        dm.from_sklearn(est, target="y", features=features)

    text = (
        str(caught.value) if error is TypeError else " ".join(m for _, m in caught.value.problems)
    )
    assert match in text


def _pipeline_on_a_frame(steps: str):
    """A pipeline fitted on a frame of columns a and b, whose first step does not hold the names."""
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(44)
    X = pd.DataFrame({"a": rng.normal(0, 1, 60), "b": rng.normal(5, 2, 60)})
    y = 1.0 + 2.0 * X["a"] - 3.0 * X["b"] + rng.normal(0, 0.1, 60)
    chosen = {
        "passthrough-first": [("p", "passthrough"), ("m", LinearRegression())],
        "none-first": [("p", None), ("s", StandardScaler()), ("m", LinearRegression())],
        "scaler-first": [("s", StandardScaler()), ("p", "passthrough"), ("m", LinearRegression())],
    }[steps]
    return Pipeline(chosen).fit(X, y), X


PIPELINES = ["passthrough-first", "none-first", "scaler-first"]


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("steps", PIPELINES)
def test_a_pipelines_names_are_read_from_its_first_step_that_is_not_passthrough_issue_44(steps):
    pipe, X = _pipeline_on_a_frame(steps)
    new = X.iloc[:5] * 1.5

    model = dm.from_sklearn(pipe, target="y")

    assert [t["name"] for t in model.spec["terms"]] == ["const", "a", "b"]
    _close(model.predict(new).mean, pipe.predict(new))


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("with_data", [False, True], ids=["alone", "with-data"])
@pytest.mark.parametrize("steps", PIPELINES)
def test_a_swapped_features_list_is_refused_whatever_the_first_step_issue_44(steps, with_data):
    pipe, X = _pipeline_on_a_frame(steps)

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(pipe, target="y", features=["b", "a"], data=X if with_data else None)

    assert caught.value.problems == (
        ("/spec/terms", "features names column 0 'b', which scikit-learn's feature_names_in_ "
                        "calls 'a'"),
    )  # fmt: skip


@pytest.mark.oracle("scikit-learn", "pandas")
def test_a_pipeline_fitted_on_an_array_still_needs_features_issue_44():
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline

    pipe, X = _pipeline_on_a_frame("passthrough-first")
    on_array = Pipeline([("p", "passthrough"), ("m", LinearRegression())])
    on_array.fit(X.to_numpy(), pipe.predict(X))

    with pytest.raises(ValidationError, match="fitted on an array, which names none of its 2"):
        dm.from_sklearn(on_array, target="y")
    model = dm.from_sklearn(on_array, target="y", features=["a", "b"])
    _close(model.predict(X).mean, on_array.predict(X.to_numpy()))


@pytest.mark.oracle("scikit-learn", "pandas")
def test_an_array_fit_with_a_mapping_of_the_wrong_length_is_refused():
    est, train, _new = _fit("Ridge")
    est.fit(train.to_numpy(), est.predict(train))

    with pytest.raises(ValidationError, match="an array of 3 columns") as caught:
        dm.from_sklearn(est, target="y", features={"a": "x1"})
    assert caught.value.problems[0][0] == "/spec/terms"


@pytest.mark.oracle("scikit-learn", "pandas")
def test_a_feature_named_like_the_intercepts_term_is_refused():
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(9)
    train = _raw(rng, 40).rename(columns={"x1": "const"})
    est = Ridge().fit(train, rng.normal(size=40))

    with pytest.raises(ValidationError, match="a feature is named 'const'"):
        dm.from_sklearn(est, target="y")
    assert [t["name"] for t in dm.from_sklearn(Ridge(fit_intercept=False).fit(train, rng.normal(size=40)), target="y").spec["terms"]] == ["const", "x2", "x3"]  # fmt: skip


@pytest.mark.oracle("scikit-learn", "pandas")
def test_the_target_defaults_to_the_name_and_one_of_them_is_needed():
    est, _train, _new = _fit("Ridge")

    assert dm.from_sklearn(est, name="sales").spec["target"] == {"series": "sales"}
    assert dm.from_sklearn(est, target="y").name == "y"
    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(est)
    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/target" and "keeps no name for the target" in message


# --- refusals ---------------------------------------------------------------------------------


@pytest.mark.oracle("scikit-learn", "pandas")
def test_a_multiclass_logistic_regression_is_refused():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(10)
    train = _raw(rng, 90)
    est = LogisticRegression().fit(train, np.repeat([0, 1, 2], 30))

    with pytest.raises(UnsupportedError, match="this LogisticRegression has 3 classes"):
        dm.from_sklearn(est, name="m")


def _unsupported_steps():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import (
        FunctionTransformer,
        MinMaxScaler,
        Normalizer,
        PolynomialFeatures,
        StandardScaler,
    )

    return {
        "polynomialfeatures": (PolynomialFeatures(), "PolynomialFeatures"),
        "normalizer": (Normalizer(), "Normalizer"),
        "functiontransformer": (FunctionTransformer(np.exp), "FunctionTransformer"),
        "minmaxscaler": (MinMaxScaler(clip=True), "a MinMaxScaler with clip=True"),
        "pipeline": (make_pipeline(StandardScaler()), "sklearn.pipeline.Pipeline"),
    }


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("step", ["polynomialfeatures", "normalizer", "functiontransformer", "minmaxscaler", "pipeline"])  # fmt: skip
def test_an_unsupported_pipeline_step_is_refused_naming_it(step):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline

    rng = np.random.default_rng(11)
    train = _raw(rng, 50)
    transformer, described = _unsupported_steps()[step]
    est = make_pipeline(transformer, Ridge()).fit(train, rng.normal(size=50))

    with pytest.raises(UnsupportedError) as caught:
        dm.from_sklearn(est, target="y")

    message = str(caught.value)
    assert f"step {step!r} is {described}" in message or (
        f"step {step!r} is " in message and described in message
    )
    assert "StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler" in message


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("kind", ["Ridge", "LogisticRegression"])
@pytest.mark.parametrize("in_pipeline", [False, True], ids=["alone", "in-a-pipeline"])
def test_a_float32_fit_is_refused_naming_its_dtype(kind, in_pipeline):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(12)
    train = _raw(rng, 60)
    y = _target(kind, train, rng)
    est = _estimator(kind)
    if in_pipeline:
        est = make_pipeline(StandardScaler(), est)
    est.fit(train.astype(np.float32), y.astype(np.float32) if kind == "Ridge" else y)
    final = est.steps[-1][1] if in_pipeline else est

    if final.coef_.dtype == np.float64:  # a solver that upcasts (lbfgs in 1.4): a float64 fit
        model = dm.from_sklearn(est, target="y", data=train)
        _close(model.predict(train).mean, _theirs(est, train))
        return
    with pytest.raises(UnsupportedError, match=f"this {kind} was fitted in float32") as caught:
        dm.from_sklearn(est, target="y")
    assert "fit it on float64 data" in str(caught.value)


@pytest.mark.oracle("scikit-learn", "statsmodels")
def test_an_unsupported_class_is_refused_naming_the_supported_ones():
    import sklearn.linear_model as lm
    import statsmodels.api as sm
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(13)
    X, y = rng.normal(size=(40, 2)), rng.normal(size=40)
    cases = {
        "SGDRegressor": lm.SGDRegressor().fit(X, y),
        "HuberRegressor": lm.HuberRegressor().fit(X, y),
        "LogisticRegressionCV": lm.LogisticRegressionCV(cv=2, scoring="neg_log_loss").fit(X, y > 0),
        "OLS results": sm.OLS(y, X).fit(),
        "object()": object(),
        "a scaler": StandardScaler().fit(X),
    }
    for what, obj in cases.items():
        with pytest.raises(UnsupportedError) as caught:
            dm.from_sklearn(obj, name="m")
        assert SUPPORTED_WHOLE in str(caught.value), what
        assert type(obj).__name__ in str(caught.value), what
    last = make_pipeline(StandardScaler(), lm.SGDRegressor()).fit(X, y)
    with pytest.raises(UnsupportedError, match="ends with step 'sgdregressor'"):
        dm.from_sklearn(last, name="m")


@pytest.mark.oracle("scikit-learn")
def test_an_unfitted_estimator_is_refused():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    with pytest.raises(UnsupportedError, match=r"this Ridge is not fitted \(it has no coef_\)"):
        dm.from_sklearn(Ridge(), name="m")
    with pytest.raises(UnsupportedError, match="not fitted"):
        dm.from_sklearn(make_pipeline(StandardScaler(), Ridge()), name="m")


@pytest.mark.oracle("scikit-learn")
def test_an_estimator_of_several_targets_is_refused_and_one_of_one_column_exported():
    from sklearn.linear_model import LinearRegression, Ridge

    rng = np.random.default_rng(14)
    X = rng.normal(size=(30, 2))
    data = {"a": X[:, 0], "b": X[:, 1]}
    for cls in (LinearRegression, Ridge):
        several = cls().fit(X, rng.normal(size=(30, 2)))
        with pytest.raises(UnsupportedError, match="a model fitted on one target"):
            dm.from_sklearn(several, name="m", features=["a", "b"])
        one = cls().fit(X, rng.normal(size=(30, 1)))  # coef_ (1, 2) or (2,), as versions differ

        model = dm.from_sklearn(one, name="m", features=["a", "b"], data=data)

        _close(model.predict(data).mean, np.ravel(one.predict(X)))


@pytest.mark.oracle("scikit-learn", "pandas")
def test_data_problems_are_input_errors_naming_the_series():
    est, train, _new = _fit("Ridge")

    with pytest.raises(InputError) as caught:
        dm.from_sklearn(est, target="y", data=train.drop(columns="x2"))
    assert caught.value.series == "x2"
    holed = train.copy()
    holed.loc[3, "x3"] = np.nan
    with pytest.raises(InputError) as caught:
        dm.from_sklearn(est, target="y", data=holed)
    assert caught.value.series == "x3"
    with pytest.raises(InputError, match="data has no rows"):
        dm.from_sklearn(est, target="y", data=train.iloc[:0])
    with pytest.raises(TypeError, match="data is the raw frame"):
        dm.from_sklearn(est, target="y", data=[1, 2, 3])


@pytest.mark.oracle("scikit-learn", "pandas")
def test_a_masked_entry_in_data_is_refused_naming_the_series_issue_43():
    est, train, _new = _fit("Ridge")
    hole = np.arange(len(train)) == 3
    data = {c: np.ma.masked_array(train[c].to_numpy(), mask=hole & (c == "x3")) for c in train}

    with pytest.raises(InputError, match="not finite") as caught:
        dm.from_sklearn(est, target="y", data=data)
    assert caught.value.series == "x3"


@pytest.mark.oracle("scikit-learn", "pandas")
def test_exported_models_of_both_adapters_save_and_load_as_one_file(tmp_path):
    import statsmodels.api as sm
    from sklearn.preprocessing import StandardScaler

    ridge, train, _ = _fit("Ridge", steps=[StandardScaler()])
    churn, _, _ = _fit("LogisticRegression")
    y = _target("LinearRegression", train, np.random.default_rng(0))
    ols = sm.OLS(y, sm.add_constant(train)).fit()
    models = [
        dm.from_sklearn(ridge, name="ridge", target="y", data=train),
        dm.from_sklearn(churn, name="churn", data=train),
        dm.from_statsmodels(ols, name="ols", target="y", data={**train, "y": y}),
    ]
    path = tmp_path / "models.json"

    dm.ModelSet(models).save(path)
    loaded = dm.load(path)

    assert loaded.names == ("ridge", "churn", "ols")
    assert [m.id for m in loaded] == [m.id for m in models]
    assert list(loaded) == models


# --- time series against dazflow --------------------------------------------------------------

DRIVER_FEATURES = {
    "unemployment": {"series": "unemployment", "chain": "diff(lag=1)"},
    "hpi": {"series": "hpi", "chain": "growth(lag=4)", "lag": 2},
    "trend": {"type": "trend", "start": "2012Q1"},
}
SCENARIOS = {
    "base": {"unemployment": [5.1, 5.2, 5.2, 5.3, 5.3], "hpi": [231.0, 233.5, 236.0, 238.1, 240.4]},
    "adverse": {
        "unemployment": [5.6, 6.4, 7.1, 7.6, 7.9],
        "hpi": [226.0, 220.1, 214.9, 211.0, 209.8],
    },
}
START = 8  # the sample's first period, 2014Q1; hpi's growth(lag=4) and lag 2 read the 6 before
READS = 6


def _quarterly(n=40, seed=11):
    import pandas as pd

    rng = np.random.default_rng(seed)
    index = pd.period_range("2012Q1", periods=n, freq="Q")
    unemployment = 5 + np.cumsum(rng.normal(0, 0.15, n))
    hpi = 150 * np.exp(np.cumsum(rng.normal(0.01, 0.01, n)))
    rate = 0.03 + 0.004 * (unemployment - 5) + rng.normal(0, 0.002, n)
    return pd.DataFrame({"rate": rate, "unemployment": unemployment, "hpi": hpi}, index=index)


def _design(chain_text, levels):
    from dazflow.models import Design

    chains = {"unemployment": ("diff(lag=1)",), "hpi": ("growth(lag=4)",)}
    chain = tuple(str(o) for o in dm.parse_chain(chain_text))
    if chain:
        chains["rate"] = chain
    return Design(
        target="rate",
        drivers=("unemployment", "hpi"),
        lags={"hpi": 2},
        chains=chains,
        trend=True,
        trend_start="2012Q1",
        start=str(levels.index[START]),
        end=str(levels.index[-1]),
    )


def _ts_fit(chain_text="", steps=()):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline

    levels = _quarterly()
    design = _design(chain_text, levels)
    y, X = design.frames(levels)
    est = make_pipeline(*steps, Ridge(alpha=0.1)) if steps else Ridge(alpha=0.1)
    return est.fit(X, y), levels, design, X, y


def _dazflows(est, levels, design, X, y, chain_text):
    """`dazflow`'s projection of `est` under SCENARIOS, scored by `est.predict`."""
    import pandas as pd
    from dazflow.models import Forecast
    from dazflow.steps.forecast import adjustment, back_transform

    residuals = np.asarray(y) - est.predict(X)
    chain = [str(o) for o in dm.parse_chain(chain_text)]
    out = {}
    for name, paths in SCENARIOS.items():
        h = len(paths["hpi"])
        first = levels.index[-1] + 1
        ahead = pd.DataFrame(paths, index=pd.period_range(first, periods=h, freq="Q"))
        future = design.future(levels, ahead, h)[list(X.columns)]
        z = est.predict(future) + adjustment(float(residuals[-1]), h, "decay", 0.5)
        fc = Forecast(form="ols", frequency="Q", periods=tuple(str(p) for p in ahead.index),
                      mean=tuple(z), levels=(), lower=(), upper=())  # fmt: skip
        out[name] = back_transform(fc, chain, levels["rate"], residuals=residuals).forecast
    return out


@pytest.mark.oracle("scikit-learn", "dazflow", "pandas")
@pytest.mark.parametrize("chain", ["", "diff(lag=1)", "log", "boxcox(lmbda=0.5)"])
@pytest.mark.parametrize("scaled", [False, True], ids=["alone", "standardised"])
def test_a_time_series_export_projects_as_dazflow_projects_the_same_fit(chain, scaled):
    from sklearn.preprocessing import StandardScaler

    est, levels, design, X, y = _ts_fit(chain, steps=[StandardScaler()] if scaled else ())

    model = dm.from_sklearn(
        est, target={"series": "rate", "chain": chain}, features=DRIVER_FEATURES,
        data=levels.iloc[START - READS :],
    )  # fmt: skip
    ours = model.predict(SCENARIOS)

    for name, fc in _dazflows(est, levels, design, X, y, chain).items():
        rows = [i for i, s in enumerate(ours.scenario) if s == name]
        _close(ours.mean[rows], fc.mean)
        assert [ours.period[i] for i in rows] == list(fc.periods)


@pytest.mark.oracle("scikit-learn", "dazflow", "pandas")
@pytest.mark.parametrize("chain", ["", "diff(lag=1)", "log", "boxcox(lmbda=0.5)"])
def test_a_time_series_export_takes_its_state_and_layer_from_data(chain):
    est, levels, _design, X, y = _ts_fit(chain)
    residuals = np.asarray(y) - est.predict(X)

    entry = dm.from_sklearn(
        est, target={"series": "rate", "chain": chain}, features=DRIVER_FEATURES,
        data=levels.iloc[START - READS :],
    ).to_dict()  # fmt: skip

    state, time = entry["state"], entry["spec"]["time"]
    consumed = dm.parse_chain(chain).consumed
    assert state["origin"] == "2021Q4"
    assert state["gap"] == pytest.approx(float(residuals[-1]), rel=1e-12, abs=1e-15)
    anchor = {"unemployment": levels["unemployment"][-1:].tolist(), "hpi": levels["hpi"][-6:].tolist()}  # fmt: skip
    if consumed:
        anchor["rate"] = levels["rate"][-consumed:].tolist()
    assert state["anchor"] == anchor
    assert time["anchoring"] == {"rule": "decay", "decay": 0.5}
    if chain == "log":
        assert time["smearing"] == {"factor": pytest.approx(float(np.mean(np.exp(residuals))), rel=1e-12)}  # fmt: skip
    elif chain.startswith("boxcox"):
        np.testing.assert_allclose(time["smearing"]["residuals"], residuals, rtol=1e-10, atol=1e-14)
    else:
        assert "smearing" not in time
    assert entry["spec"]["terms"][3]["start"] == "2012Q1"
    assert entry["fit"]["sample"] == {"start": "2014Q1", "end": "2021Q4", "n": len(y)}
    (check,) = entry["checks"]
    assert check["origin"] == "2021Q4"


@pytest.mark.oracle("scikit-learn", "dazflow", "pandas")
def test_a_time_series_fit_is_taken_as_all_of_datas_periods_its_chains_can_read():
    est, levels, _design, _X, _y = _ts_fit("diff(lag=1)")
    target = {"series": "rate", "chain": "diff(lag=1)"}

    whole = dm.from_sklearn(est, target=target, features=DRIVER_FEATURES, data=levels)

    assert whole.fit["sample"] == {"start": "2013Q3", "end": "2021Q4", "n": 34}
    assert whole.state["origin"] == "2021Q4"
    with pytest.raises(InputError, match="data has 6 periods and the chains and lags read 6"):
        dm.from_sklearn(est, target=target, features=DRIVER_FEATURES, data=levels.iloc[-6:])
    with pytest.raises(InputError, match="the target") as caught:
        dm.from_sklearn(est, target=target, features=DRIVER_FEATURES, data=levels.drop(columns="rate"))  # fmt: skip
    assert caught.value.series == "rate"


@pytest.mark.oracle("scikit-learn", "dazflow", "pandas")
def test_a_trend_needs_its_start_because_scikit_learn_keeps_no_design():
    est, levels, _design, _X, _y = _ts_fit()

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(
            est,
            target="rate",
            features={**DRIVER_FEATURES, "trend": {"type": "trend"}},
            data=levels,
        )

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms/3/start" and "scikit-learn keeps no design" in message


@pytest.mark.oracle("scikit-learn", "dazflow", "pandas")
@pytest.mark.parametrize("chain", ["growth(lag=1)", "logit, diff(lag=1)"])
def test_a_target_chain_whose_correction_needs_a_covariance_is_refused(chain):
    est, levels, _design, _X, _y = _ts_fit(chain)

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(
            est, target={"series": "rate", "chain": chain}, features=DRIVER_FEATURES, data=levels
        )

    assert any(p.startswith("/spec/uncertainty") or p.startswith("/spec/time") for p, _ in caught.value.problems)  # fmt: skip


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize(("lag", "chain"), [(2, "diff(lag=1)"), (1, "diff(lag=1)"), (1, "")])
def test_a_feature_on_the_targets_series_is_refused_at_the_readers_pointer_issue_45(lag, chain):
    from sklearn.linear_model import LinearRegression

    levels = _quarterly()
    rate = levels["rate"]
    y = rate.diff() if chain else rate
    X = levels.assign(rate_lag=rate.shift(lag))[["rate_lag", "unemployment"]]
    keep = y.notna() & X.notna().all(axis=1)
    est = LinearRegression().fit(X[keep], y[keep])
    features = {"rate_lag": {"series": "rate", "lag": lag}, "unemployment": "unemployment"}

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(
            est, target={"series": "rate", "chain": chain}, features=features, data=levels[keep]
        )

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms/1/series"
    assert "'rate' is the target's series" in message


@pytest.mark.oracle("scikit-learn", "dazflow", "pandas")
def test_a_chain_lag_or_trend_without_data_indexed_by_period_is_refused():
    est, levels, _design, _X, _y = _ts_fit()

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(est, target="rate", features=DRIVER_FEATURES, data=levels.reset_index(drop=True))  # fmt: skip

    assert [p for p, _ in caught.value.problems] == ["/spec/terms/1", "/spec/terms/2", "/spec/terms/3"]  # fmt: skip


# --- without scikit-learn (core) --------------------------------------------------------------


@pytest.mark.core
def test_the_adapters_import_and_refuse_without_scikit_learn():
    code = (
        "import sys\n"
        "for m in ('statsmodels', 'pandas', 'sklearn', 'scipy'): sys.modules[m] = None\n"
        "import dazmodel as dm, dazmodel.adapters\n"
        "assert dm.from_sklearn is dazmodel.adapters.from_sklearn\n"
        "try:\n"
        "    dm.from_sklearn(object())\n"
        "except dm.UnsupportedError as err:\n"
        "    print(err)\n"
        "else:\n"
        "    sys.exit(1)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"from_sklearn exports scikit-learn's {SUPPORTED_TEXT}" in result.stdout
    assert "not a builtins.object" in result.stdout


def _fake(module, name, **attributes):
    """An instance of a class named `name` in `module`, as scikit-learn would make it."""
    cls = type(name, (), {"__module__": module})
    obj = cls()
    for key, value in attributes.items():
        setattr(obj, key, value)
    return obj


def _fake_ridge(coef, intercept, *, shift=None, **attributes):
    """A fitted 'Ridge' whose predict is X @ coef + intercept, plus `shift(X)` when given."""
    coef, intercept = np.asarray(coef, dtype=float), float(intercept)

    def predict(X):
        out = np.asarray(X, dtype=float) @ coef + intercept
        return out + shift(np.asarray(X)) if shift is not None else out

    return _fake(
        "sklearn.linear_model._ridge", "Ridge", coef_=coef, intercept_=np.float64(intercept),
        fit_intercept=True, get_params=lambda deep=False: {"alpha": 1.0}, predict=predict,
        **attributes,
    )  # fmt: skip


@pytest.mark.core
def test_fit_params_leave_out_scikit_learns_sentinel_values_14():
    """A parameter left at "deprecated" or "warn" (scikit-learn 1.10's C, dual) has no value (#14)."""
    params = {"alpha": 1.0, "C": "deprecated", "dual": "deprecated", "scoring": "warn"}
    ridge = _fake_ridge([2.0], 0.5)
    ridge.get_params = lambda deep=False: params

    model = dm.from_sklearn(ridge, target="y", features=["a"], data={"a": [1.0, 2.0]})

    assert model.fit["params"] == {"alpha": 1.0}


@pytest.mark.core
def test_an_estimator_is_recognised_by_its_class_package_and_name():
    ridge = _fake_ridge([2.0, -1.0], 0.5, feature_names_in_=np.array(["a", "b"], dtype=object))

    model = dm.from_sklearn(ridge, target="y", data={"a": [1.0, 2.0], "b": [0.0, 4.0]})

    assert [(t["name"], t["estimate"]) for t in model.spec["terms"]] == [
        ("const", 0.5),
        ("a", 2.0),
        ("b", -1.0),
    ]
    assert model.fit["estimator"] == "sklearn.Ridge" and model.fit["params"] == {"alpha": 1.0}
    np.testing.assert_array_equal(
        model.predict({"a": [1.0, 3.0], "b": [1.0, 0.0]}).mean, [1.5, 6.5]
    )
    elsewhere = _fake("mypackage.linear_model", "Ridge", coef_=np.ones(2))
    with pytest.raises(UnsupportedError, match=r"not a mypackage\.linear_model\.Ridge"):
        dm.from_sklearn(elsewhere, name="m")


@pytest.mark.core
def test_a_scaler_in_a_pipeline_is_folded_by_its_class_package_and_name():
    ridge = _fake_ridge([2.0, -1.0], 0.5)
    scaler = _fake(
        "sklearn.preprocessing._data", "StandardScaler", with_mean=True, with_std=True,
        mean_=np.array([1.0, 2.0]), scale_=np.array([4.0, 0.5]),
    )  # fmt: skip

    def predict(X):
        return ridge.predict((np.asarray(X) - scaler.mean_) / scaler.scale_)

    pipe = _fake("sklearn.pipeline", "Pipeline", steps=[("s", scaler), ("r", ridge)], predict=predict)  # fmt: skip

    model = dm.from_sklearn(pipe, target="y", features=["a", "b"])

    # (x - m) / s through 2, -1 and 0.5: slopes 2/4 and -1/0.5, intercept 0.5 - 2·1/4 + 2/0.5
    assert [t["estimate"] for t in model.spec["terms"]] == [4.0, 0.5, -2.0]
    assert model.to_dict()["fit"]["pipeline"] == ["StandardScaler", "Ridge"]
    np.testing.assert_array_equal(model.predict({"a": [5.0], "b": [3.0]}).mean, predict([[5.0, 3.0]]))  # fmt: skip


@pytest.mark.core
@pytest.mark.parametrize("first", ["passthrough", None])
def test_a_pipelines_names_come_from_its_first_step_that_is_not_passthrough_issue_44(first):
    names = np.array(["a", "b"], dtype=object)
    ridge = _fake_ridge([2.0, -1.0], 0.5, feature_names_in_=names)
    # A Pipeline delegates feature_names_in_ to its first step, here one that has none.
    pipe = _fake("sklearn.pipeline", "Pipeline", steps=[("p", first), ("r", ridge)],
                 predict=ridge.predict)  # fmt: skip

    model = dm.from_sklearn(pipe, target="y")

    assert [t["name"] for t in model.spec["terms"]] == ["const", "a", "b"]
    with pytest.raises(ValidationError, match="column 0 'b', which scikit-learn's feature_names"):
        dm.from_sklearn(pipe, target="y", features=["b", "a"])


@pytest.mark.core
@pytest.mark.parametrize(
    ("path", "delta", "loads"),
    [
        ("probe", 0.99e-10, True),
        ("probe", 1e-10, True),
        ("probe", 1.01e-10, False),
        ("data", 0.99e-10, True),
        ("data", 1e-10, True),
        ("data", 1.01e-10, False),
    ],
)
def test_parity_with_predict_holds_to_1e_10(path, delta, loads):
    # coef (1, -1) and no intercept: 0 at the probe's first row (0, 0) and at data's row
    # (0.5, 0.5), where the sum of the terms' sizes is at most 1 too (#102)
    value = 0.0 if path == "probe" else 0.5
    marked = lambda rows: np.all(rows == value, axis=1)  # noqa: E731
    ridge = _fake_ridge([1.0, -1.0], 0.0, shift=lambda X: np.where(marked(X), delta, 0.0))
    data = {"a": [0.5, 2.0, 3.0], "b": [0.5, 0.5, 0.25]}

    call = lambda: dm.from_sklearn(ridge, target="y", features=["a", "b"], data=data)  # noqa: E731

    if loads:
        assert call().spec["terms"][1]["estimate"] == 1.0
    else:
        with pytest.raises(ValidationError) as caught:
            call()
        ((pointer, message),) = caught.value.problems
        assert pointer == "/spec/terms"
        if path == "probe":
            assert "with every column 0" in message
        else:
            assert "the fitted values rebuilt from data" in message and "row 0" in message


def _fake_glm(name, coef, intercept, shift):
    """A fitted PoissonRegressor or binary LogisticRegression, its mean moved by `shift(X)`."""
    coef = np.asarray(coef, dtype=float)

    def mean(X):
        eta = np.asarray(X, dtype=float) @ coef + intercept
        out = np.exp(eta) if name == "PoissonRegressor" else 1.0 / (1.0 + np.exp(-eta))
        return out + shift(np.asarray(X))

    module = "sklearn.linear_model._glm.glm" if name == "PoissonRegressor" else "sklearn.linear_model._logistic"  # fmt: skip
    attributes = {"predict": mean, "coef_": coef}
    if name == "LogisticRegression":
        attributes = {"classes_": np.array([0, 1]), "coef_": coef.reshape(1, -1),
                      "decision_function": lambda X: np.asarray(X, dtype=float) @ coef + intercept,
                      "predict_proba": lambda X: np.column_stack([1.0 - mean(X), mean(X)])}  # fmt: skip
    return _fake(module, name, intercept_=np.array([float(intercept)]),
                 fit_intercept=True, get_params=lambda deep=False: {"alpha": 1.0}, **attributes)  # fmt: skip


# The cases of the test below: each predicts 0 (or the mean below) at a row where the terms it
# sums are about 2000 in size, and `size` is 1e-10 of what the rounding of that sum may reach.
_SUMS = {
    # intercept 1000 and coef (-1000, 1): 1000 - 1000 = 0 at the probe's row (1, 0)
    "probe": (1.0, 0.0, 2000.0),
    # coef (1, -1) and no intercept: 0 at data's row (1000, 1000)
    "data": (1000.0, 1000.0, 2000.0),
    # a log link, intercept 2: e² at (1000, 1000), its rounding e² times that of 2 + 2000
    "data, log link": (1000.0, 1000.0, float(np.exp(2.0)) * 2002.0),
    # a logit link: 1/2 at (1000, 1000), its rounding 1/4 of that of 2000
    "data, logit link": (1000.0, 1000.0, 0.25 * 2000.0),
}


@pytest.mark.core
@pytest.mark.parametrize(("factor", "loads"), [(0.99, True), (1.01, False)])
@pytest.mark.parametrize("path", list(_SUMS))
def test_parity_with_predict_is_measured_on_the_scale_of_the_sum_issue_102(path, factor, loads):
    a, b, size = _SUMS[path]
    delta = factor * 1e-10 * size
    shift = lambda rows: np.where(np.all(rows == (a, b), axis=1), delta, 0.0)  # noqa: E731
    data = {"a": [1000.0, 2.0, 3.0], "b": [1000.0, 0.5, 0.25]}
    if path == "probe":
        est = _fake_ridge([-1000.0, 1.0], 1000.0, shift=shift)
    elif path == "data":
        est = _fake_ridge([1.0, -1.0], 0.0, shift=shift)
    else:
        est = _fake_glm("PoissonRegressor" if "log link" in path else "LogisticRegression",
                        [1.0, -1.0], 2.0 if "log link" in path else 0.0, shift)  # fmt: skip

    call = lambda: dm.from_sklearn(est, target="y", features=["a", "b"], data=data)  # noqa: E731

    if loads:
        assert [t["name"] for t in call().spec["terms"]] == ["const", "a", "b"]
    else:
        with pytest.raises(ValidationError) as caught:
            call()
        ((pointer, message),) = caught.value.problems
        assert pointer == "/spec/terms"
        if path == "probe":
            assert "with column 'a' 1 and the rest 0" in message
        else:
            assert "the fitted values rebuilt from data" in message and "row 0" in message
            # Mutation testing (v0.2.0, #86): what scikit-learn's fitted values are.
            fitted = "predict_proba()[:, 1]" if "logit" in path else "predict()"
            assert f", where scikit-learn's {fitted} are " in message


@pytest.mark.core
def test_parity_scale_past_the_largest_double_warns_of_nothing():
    # Mutation testing (v0.2.0, #86): the fitted mean e^700 times the size of its sum, 2e5,
    # is past the largest double: the scale is inf, with no RuntimeWarning (an error here).
    est = _fake_glm("PoissonRegressor", [1.0, -1.0], 0.0, lambda X: 0.0)
    data = {"a": [1e5 + 700.0, 2.0, 3.0], "b": [1e5, 0.5, 0.25]}

    model = dm.from_sklearn(est, target="y", features=["a", "b"], data=data)

    assert [t["estimate"] for t in model.spec["terms"]] == [0.0, 1.0, -1.0]


@pytest.mark.core
def test_probe_of_a_sum_past_the_largest_double_warns_of_nothing():
    # Mutation testing (v0.2.0, #86): intercept_ + coef_ is past the largest double at the
    # probe's unit row; the probe refuses it, with no RuntimeWarning (an error here).
    coef, intercept = np.array([1e308]), 1e308

    def predict(X):
        with np.errstate(over="ignore"):
            return np.asarray(X, dtype=float) @ coef + intercept

    est = _fake_ridge(coef, intercept)
    est.predict = predict

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(est, name="m", features=["x"])

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms" and "with column 'x' 1 and the rest 0" in message


# --- the probe on the link scale, where the estimator sees its columns at 0 and 1 (#85) --------


def _quiet(f):
    """`f` without scikit-learn's warning for an array given to a model fitted on a frame."""

    def call(X):
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            return f(X)

    return call


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("with_data", [False, True], ids=["alone", "with-data"])
def test_a_poisson_fit_whose_intercept_overflows_exp_at_the_origin_is_exported_issue_85(with_data):
    import pandas as pd
    from sklearn.linear_model import PoissonRegressor

    rng = np.random.default_rng(85)
    train, new = (pd.DataFrame({"x": rng.uniform(990, 1010, n)}) for n in (300, 25))
    y = rng.poisson(np.exp(800 - 0.8 * train["x"])).astype(float)
    est = PoissonRegressor(alpha=0, solver="newton-cholesky").fit(train, y)
    assert est.intercept_ > 709  # exp overflows at x = 0: predict there is inf

    model = dm.from_sklearn(est, target="y", data=train if with_data else None)

    _close(model.predict(new).mean, est.predict(new))
    _close(model.predict(train).mean, est.predict(train))


# The probe of a log link moves its rows along coef_ only when the linear predictor at one of
# them is past ±700 (`_sklearn._EXP_RANGE`, #109): an intercept of ±699 and coef (±d, ∓1), so
# the predictor reaches 699 + d at the unit row of the first column, and 698 at the second's.
_REACHES = {
    "699.9": (699.0, 0.9, False),
    "700": (699.0, 1.0, False),
    "700.1": (699.0, 1.1, True),
    "-699.9": (-699.0, 0.9, False),
    "-700": (-699.0, 1.0, False),
    "-700.1": (-699.0, 1.1, True),
    # Mutation testing (v0.2.0, #86): within 1 of the edge at the origin itself, 699.5.
    "699.6": (699.5, 0.1, False),
}


def _reach(path):
    """The coef_ and intercept_ of `_REACHES[path]`, and whether the probe moves its rows."""
    intercept, d, moved = _REACHES[path]
    sign = np.sign(intercept)
    return np.array([sign * d, -sign * 1.0]), intercept, moved


def _spied(est):
    """The rows `est.predict` is given from now on, each call's appended as it is made."""
    calls, predict = [], est.predict
    est.predict = lambda X: (calls.append(np.array(X, dtype=float)), predict(X))[1]
    return calls


def _assert_probed(calls, coef, intercept, moved, eta):
    """The probe read `eta` (the log of predict) at the rows it was meant to."""
    (rows,) = calls  # without data, the probe is the one call to predict
    reached = eta(rows)
    if moved:
        # the centre moved to where the linear predictor is 0, each step 1 / max(1, |coef_j|)
        assert np.abs(reached[0]) < 1e-9
        steps = rows[1:] - rows[0]
        np.testing.assert_allclose(steps, np.diag(1.0 / np.maximum(1.0, np.abs(coef))), rtol=1e-12)
        assert np.abs(reached).max() < 2.0
    else:
        np.testing.assert_array_equal(rows, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        assert reached[1] == pytest.approx(intercept + coef[0], rel=1e-15)
        assert reached[2] == pytest.approx(intercept + coef[1], rel=1e-15)


@pytest.mark.oracle("scikit-learn")
@pytest.mark.parametrize("path", list(_REACHES))
def test_the_probe_moves_along_coef_only_past_the_exp_range_issue_109(path):
    from sklearn.linear_model import PoissonRegressor

    rng = np.random.default_rng(109)
    X = rng.uniform(0.0, 1.0, (60, 2))
    est = PoissonRegressor(alpha=0.0).fit(X, rng.poisson(np.exp(1.0 + X[:, 0])))
    coef, intercept, moved = _reach(path)
    est.coef_, est.intercept_ = coef, intercept
    calls = _spied(est)

    model = dm.from_sklearn(est, target="y", features=["a", "b"])

    theirs = lambda rows: np.log(est.predict(rows))  # noqa: E731
    _assert_probed(calls, coef, intercept, moved, theirs)
    calls.clear()
    new = np.vstack([np.zeros(2), np.eye(2), rng.uniform(-1.0, 1.0, (20, 2))])
    _close(model.predict({"a": new[:, 0], "b": new[:, 1]}, what="link").mean, theirs(new))


@pytest.mark.oracle("scikit-learn")
@pytest.mark.parametrize("intercept", [800.0, -800.0, -730.0])
def test_a_poisson_whose_coef_is_all_zero_past_the_exp_range_is_refused_saying_so_issue_109(
    intercept,
):
    # Its linear predictor is intercept_ at every row, so no row moves the probe to where the
    # log of predict gives it back: e^800 is inf, e^-800 is 0 and e^-730 a subnormal of 9
    # digits. 0.2.0's first cut refused it as an estimator whose predict disagrees with coef_.
    from sklearn.linear_model import PoissonRegressor

    rng = np.random.default_rng(109)
    X = rng.uniform(0.0, 1.0, (60, 2))
    est = PoissonRegressor(alpha=0.0).fit(X, rng.poisson(np.exp(1.0 + X[:, 0])))
    est.coef_, est.intercept_ = np.zeros(2), intercept

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(est, target="y", features=["a", "b"])

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms"
    assert f"coef_ is all 0, so the linear predictor is {intercept!r} at every row" in message
    assert "does not predict as its coef_" not in message


@pytest.mark.oracle("scikit-learn")
@pytest.mark.parametrize(
    ("intercept", "coef"),
    [(705.0, [0.0, 0.0]), (-705.0, [0.0, 0.0]), (800.0, [1e-3, 0.0]), (-800.0, [0.0, -1e-3])],
)
def test_a_poisson_past_the_exp_range_that_predict_gives_back_is_exported_issue_109(
    intercept, coef
):
    # Within e^±709 the log of predict gives a constant linear predictor back; with a coefficient
    # however small, the probe moves along it to where the linear predictor is 0.
    from sklearn.linear_model import PoissonRegressor

    rng = np.random.default_rng(109)
    X = rng.uniform(0.0, 1.0, (60, 2))
    est = PoissonRegressor(alpha=0.0).fit(X, rng.poisson(np.exp(1.0 + X[:, 0])))
    est.coef_, est.intercept_ = np.array(coef), intercept

    model = dm.from_sklearn(est, target="y", features=["a", "b"])

    assert [t["estimate"] for t in model.spec["terms"]] == [intercept, *coef]
    new = rng.uniform(-1.0, 1.0, (20, 2))
    if any(coef):  # where the linear predictor is near 0, so predict is finite
        new = new - intercept * np.array(coef) / float(np.dot(coef, coef))
    _close(model.predict({"a": new[:, 0], "b": new[:, 1]}, what="link").mean,
           np.log(est.predict(new)))  # fmt: skip


def _year_logit():
    """A StandardScaler and a LogisticRegression on years: predict_proba is 0 at year 0."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(1985)
    train, new = (pd.DataFrame({"year": rng.uniform(1975, 1995, n)}) for n in (400, 25))
    y = rng.binomial(1, _expit((train["year"] - 1985) / 2))
    pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(train, y)
    zero = pd.DataFrame({"year": [0.0, 1.0]})
    assert (pipe.predict_proba(zero)[:, 1] == 0.0).all()  # saturated where 0.1's probe looked
    return pipe, new


@pytest.mark.oracle("scikit-learn", "pandas")
def test_a_saturated_logistic_pipeline_is_probed_on_the_link_scale_issue_85():
    pipe, new = _year_logit()

    model = dm.from_sklearn(pipe, target="y")

    _close(model.predict(new).mean, pipe.predict_proba(new)[:, 1])
    _close(model.predict(new, what="link").mean, pipe.decision_function(new))
    # A pipeline whose decision differs from its coefficients by 1e-6 at every row: 0.1's
    # probe compared probabilities of 0 and exported it; on the link scale it is refused.
    decision = pipe.decision_function
    moved = _quiet(lambda X: decision(X) + 1e-6)
    pipe.decision_function = moved
    pipe.predict_proba = lambda X: np.column_stack([1 - _expit(moved(X)), _expit(moved(X))])
    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(pipe, target="y")
    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms" and "decision_function" in message


def _offset_fit(offset):
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(int(np.log10(offset)))
    train = pd.DataFrame({"x": offset + rng.normal(0.0, 1.0, 200)})
    y = 3 + 2 * (train["x"] - offset) + rng.normal(0.0, 0.1, 200)
    return make_pipeline(StandardScaler(), LinearRegression()).fit(train, y), train


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("with_data", [False, True], ids=["alone", "with-data"])
@pytest.mark.parametrize("offset", [1.7e9, 1e15])
def test_a_fold_that_cannot_hold_the_pipelines_predictions_is_refused_issue_85(offset, with_data):
    # On the column's scale the coefficients sum terms of about 4 · offset to give about 3:
    # 0.1 exported this fold, 5e-5 off pipe.predict at 1.7e9 and 1.0 off at 1e15.
    pipe, train = _offset_fit(offset)

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(pipe, target="y", data=train if with_data else None)

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms"
    assert "centre the columns before the pipeline" in message


@pytest.mark.oracle("scikit-learn", "pandas")
@pytest.mark.parametrize("with_data", [False, True], ids=["alone", "with-data"])
def test_a_fold_on_a_column_near_its_centre_is_exported_as_the_pipeline_predicts_issue_85(
    with_data,
):
    pipe, train = _offset_fit(1e3)

    model = dm.from_sklearn(pipe, target="y", data=train if with_data else None)

    _close(model.predict(train).mean, pipe.predict(train))


def _fake_scaled(kind, centre, scale, coef, intercept, shift=None):
    """A fake Pipeline of one scaler (`kind`) and a Ridge, its predict moved by `shift(X)`.

    StandardScaler subtracts `centre` and divides by `scale`, as scikit-learn does; a
    MinMaxScaler multiplies by `scale` and adds `centre`.
    """
    centre, scale = np.asarray(centre, dtype=float), np.asarray(scale, dtype=float)
    ridge = _fake_ridge(coef, intercept)
    if kind == "StandardScaler":
        scaler = _fake("sklearn.preprocessing._data", kind, mean_=centre, scale_=scale,
                       with_mean=True, with_std=True)  # fmt: skip
        transform = lambda X: (np.asarray(X, dtype=float) - centre) / scale  # noqa: E731
    else:
        scaler = _fake("sklearn.preprocessing._data", kind, min_=centre, scale_=scale, clip=False)
        transform = lambda X: np.asarray(X, dtype=float) * scale + centre  # noqa: E731

    def predict(X):
        out = ridge.predict(transform(X))
        return out if shift is None else out + shift(np.asarray(X))

    return _fake("sklearn.pipeline", "Pipeline", steps=[("s", scaler), ("r", ridge)],
                 predict=predict)  # fmt: skip


def _at(row):
    return lambda X: np.equal(X, row).all(axis=1)


# The cases of the test below: the row where predict is moved, and 1e-10 of the size of the sum
# the pipeline computes there (its scalers' arithmetic included), on the link scale.
_PROBES = {
    # StandardScaler (mean 1000, scale 1) and coef (1, -1): the probe's first row is the mean,
    # where the scaled columns are 0 and the pipeline sums nothing; 0.1 probed (0, 0)
    "centre, standard": ((1000.0, 1000.0), 1.0),
    # its row (1001, 1000), where the first scaled column is 1: 0 + 1 · (1 + 1) + 0
    "unit, standard": ((1001.0, 1000.0), 2.0),
    # MinMaxScaler (scale 1, min -1000): x · 1 - 1000 at the centre rounds on 1000 per column
    "centre, min-max": ((1000.0, 1000.0), 2000.0),
    # a row of data, (1001, 999), through the StandardScaler: (1, -1), each rounding on 1,
    # and coef (1, -1): 1 · (1 + 1) + 1 · (1 + 1); 0.1 sized it on the shifts too (4000)
    "data, standard": ((1001.0, 999.0), 4.0),
}


@pytest.mark.core
@pytest.mark.parametrize(("factor", "loads"), [(0.99, True), (1.01, False)])
@pytest.mark.parametrize("path", list(_PROBES))
def test_the_probe_is_at_the_scalers_centre_on_the_scale_of_the_pipelines_sum_issue_85(
    path, factor, loads
):
    row, size = _PROBES[path]
    delta = factor * 1e-10 * size
    shift = lambda X: np.where(_at(row)(X), delta, 0.0)  # noqa: E731
    kind = "MinMaxScaler" if "min-max" in path else "StandardScaler"
    centre = np.full(2, -1000.0 if kind == "MinMaxScaler" else 1000.0)
    pipe = _fake_scaled(kind, centre, np.ones(2), [1.0, -1.0], 0.0, shift)
    data = {"a": [1001.0, 1002.0, 999.5], "b": [999.0, 1000.5, 1000.25]}

    call = lambda: dm.from_sklearn(pipe, target="y", features=["a", "b"], data=data)  # noqa: E731

    if loads:
        assert [t["estimate"] for t in call().spec["terms"]] == [0.0, 1.0, -1.0]
    else:
        with pytest.raises(ValidationError) as caught:
            call()
        ((pointer, message),) = caught.value.problems
        assert pointer == "/spec/terms"
        if path.startswith("data"):
            assert "the fitted values rebuilt from data" in message and "row 0" in message
        elif path.startswith("centre"):
            assert "with a=1000.0, b=1000.0" in message
        else:
            assert "with a=1001.0, b=1000.0" in message


def _fake_glm_link(name, coef, intercept, shift):
    """A fitted PoissonRegressor or binary LogisticRegression, its linear predictor moved."""
    coef = np.asarray(coef, dtype=float)

    def eta(X):
        X = np.asarray(X, dtype=float)
        return X @ coef + intercept + shift(X)

    if name == "PoissonRegressor":
        attributes = {"predict": lambda X: np.exp(eta(X)), "coef_": coef}
        module = "sklearn.linear_model._glm.glm"
    else:
        p = lambda X: 1.0 / (1.0 + np.exp(-eta(X)))  # noqa: E731
        attributes = {"decision_function": eta, "coef_": coef.reshape(1, -1),
                      "classes_": np.array([0, 1]),
                      "predict_proba": lambda X: np.column_stack([1.0 - p(X), p(X)])}  # fmt: skip
        module = "sklearn.linear_model._logistic"
    return _fake(module, name, intercept_=np.array([float(intercept)]), fit_intercept=True,
                 get_params=lambda deep=False: {"alpha": 1.0}, **attributes)  # fmt: skip


# The cases of the test below: the estimator, its coefficients and intercept, the probe row
# where its linear predictor is moved and 1e-10 of the size of the sum there (link scale).
_LINKS = {
    # decision_function at the origin, where predict_proba is 0: e^-1000 underflows
    "logit, origin": ("LogisticRegression", [1.0, -1.0], -1000.0, (0.0, 0.0), 1000.0),
    "logit, unit": ("LogisticRegression", [1.0, -1.0], -1000.0, (0.0, 1.0), 1001.0),
    # log(predict) at the origin, an intercept of 2 and coef (1, -1)
    "log, origin": ("PoissonRegressor", [1.0, -1.0], 2.0, (0.0, 0.0), 2.0),
    # an intercept of 800 (e^800 overflows at the origin) and coef (-0.5, -0.5): the probe moves
    # along the coefficients to where the linear predictor is 0, (800, 800), and steps 1 / 1
    "log, moved": ("PoissonRegressor", [-0.5, -0.5], 800.0, (800.0, 800.0), 1600.0),
    "log, moved unit": ("PoissonRegressor", [-0.5, -0.5], 800.0, (801.0, 800.0), 1600.5),
}


@pytest.mark.core
@pytest.mark.parametrize(("factor", "loads"), [(0.99, True), (1.01, False)])
@pytest.mark.parametrize("path", list(_LINKS))
def test_the_probe_compares_the_linear_predictor_issue_85(path, factor, loads):
    name, coef, intercept, row, size = _LINKS[path]
    delta = factor * 1e-10 * size
    est = _fake_glm_link(name, coef, intercept, lambda X: np.where(_at(row)(X), delta, 0.0))

    call = lambda: dm.from_sklearn(est, target="y", features=["a", "b"])  # noqa: E731

    if loads:
        assert [t["estimate"] for t in call().spec["terms"]] == [intercept, *coef]
    else:
        with pytest.raises(ValidationError) as caught:
            call()
        ((pointer, message),) = caught.value.problems
        what = "decision_function" if name == "LogisticRegression" else "the log of scikit"
        assert pointer == "/spec/terms" and what in message


@pytest.mark.core
def test_a_constant_poisson_fit_whose_mean_overflows_is_refused_issue_85():
    est = _fake_glm_link("PoissonRegressor", [0.0, 0.0], 800.0, lambda X: 0.0)

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(est, target="y", features=["a", "b"])

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms" and "the log of scikit-learn's predict gives inf" in message
    # not a disagreement: no coefficient moves the probe to where predict is finite (#109)
    assert "coef_ is all 0, so the linear predictor is 800.0 at every row" in message
    assert "does not predict as its coef_" not in message


_WHY = "the estimator does not predict as its coef_ and intercept_ (and its scalers) say"


@pytest.mark.core
@pytest.mark.parametrize(
    ("name", "coef", "intercept", "shift", "message"),
    [
        ("Ridge", [1.0, 2.0], 0.5, 1.0,
         "the exported coefficients give 2.5 with column 'b' 1 and the rest 0, where "
         f"scikit-learn's predict gives 3.5: {_WHY}"),
        ("PoissonRegressor", [1.0, 2.0], 0.5, 1.0,
         "the exported coefficients give the linear predictor 2.5 with column 'b' 1 and the rest "
         f"0, where the log of scikit-learn's predict gives 3.5: {_WHY}"),
        # at 700 exactly, the exp range's edge, a difference is the usual one (#109)
        ("PoissonRegressor", [0.0, 0.0], 700.0, 1e-6,
         "the exported coefficients give the linear predictor 700.0 with every column 0, where "
         f"the log of scikit-learn's predict gives 700.000001: {_WHY}"),
        ("PoissonRegressor", [0.0, 0.0], 800.0, 0.0,
         "the exported coefficients give the linear predictor 800.0 with every column 0, where "
         "the log of scikit-learn's predict gives inf: coef_ is all 0, so the linear predictor "
         "is 800.0 at every row, past ±700, where exp overflows or underflows and its log does "
         "not give it back: no coefficient moves the probe to where predict can be checked"),
    ],
)  # fmt: skip
def test_probe_says_what_it_compared_and_why_they_differ(name, coef, intercept, shift, message):
    # Mutation testing (v0.2.0, #86): the whole message, at the last row of the probe
    # ('b' at 1) or its first, under the identity and the log link.
    moved = lambda X: np.where(_at((0.0, 1.0))(X), shift, 0.0) if coef[0] else shift  # noqa: E731
    if name == "Ridge":
        est = _fake_ridge(coef, intercept, shift=moved)
    else:
        est = _fake_glm_link(name, coef, intercept, moved)

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(est, target="y", features=["a", "b"])

    assert caught.value.problems == (("/spec/terms", message),)


@pytest.mark.core
def test_a_constant_poisson_fit_that_disagrees_with_predict_within_the_exp_range_is_refused():
    # coef_ all 0 but within ±700 nothing hides a difference: the usual reason (#109)
    est = _fake_glm_link("PoissonRegressor", [0.0, 0.0], 650.0, lambda X: 1e-6)

    with pytest.raises(ValidationError, match="does not predict as its coef_ and intercept_"):
        dm.from_sklearn(est, target="y", features=["a", "b"])


@pytest.mark.core
@pytest.mark.parametrize("path", list(_REACHES))
def test_the_probe_of_a_fake_poisson_moves_along_coef_only_past_the_exp_range_issue_109(path):
    coef, intercept, moved = _reach(path)
    est = _fake_glm_link("PoissonRegressor", coef, intercept, lambda X: 0.0)
    calls = _spied(est)

    model = dm.from_sklearn(est, target="y", features=["a", "b"])

    _assert_probed(calls, coef, intercept, moved, lambda rows: rows @ coef + intercept)
    assert [t["estimate"] for t in model.spec["terms"]] == [intercept, *coef]


@pytest.mark.core
@pytest.mark.parametrize("with_data", [False, True], ids=["alone", "with-data"])
@pytest.mark.parametrize(("factor", "loads"), [(0.99, True), (1.01, False)])
def test_a_wrongly_folded_coefficient_is_refused_with_and_without_data_issue_85(
    factor, loads, with_data
):
    # StandardScaler (mean (1, 2), scale (4, 0.5)) before coef (2, -1) and intercept 0.5, as
    # above: the pipeline's slope of a moves by `d`, 1e-10 of the sum at the probe's row
    # (5, 2), where the scaled columns are (1, 0): 0.5 + 2 · (1 + 1)
    d = factor * 1e-10 * 4.5
    pipe = _fake_scaled("StandardScaler", [1.0, 2.0], [4.0, 0.5], [2.0 + d, -1.0], 0.5)
    pipe.steps[1][1].coef_ = np.array([2.0, -1.0])  # what the fold reads
    data = {"a": [1.0, 2.0, 3.0], "b": [2.0, 2.5, 1.5]} if with_data else None

    call = lambda: dm.from_sklearn(pipe, target="y", features=["a", "b"], data=data)  # noqa: E731

    if loads:
        assert [t["estimate"] for t in call().spec["terms"]] == [4.0, 0.5, -2.0]
    else:
        with pytest.raises(ValidationError) as caught:
            call()
        ((pointer, message),) = caught.value.problems
        assert pointer == "/spec/terms" and "with a=5.0, b=2.0" in message


@pytest.mark.core
def test_an_estimator_whose_predict_disagrees_with_its_coefficients_is_refused():
    ridge = _fake_ridge([1.0, -1.0], 0.0, shift=lambda X: X[:, 1] * 1e-6)

    with pytest.raises(ValidationError) as caught:
        dm.from_sklearn(ridge, name="m", features=["a", "b"])

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms" and "with column 'b' 1 and the rest 0" in message


@pytest.mark.core
def test_a_fit_in_another_dtype_is_refused_without_scikit_learn():
    ridge = _fake_ridge([1.0, -1.0], 0.0)
    ridge.coef_ = ridge.coef_.astype(np.float16)

    with pytest.raises(UnsupportedError, match="fitted in float16"):
        dm.from_sklearn(ridge, name="m", features=["a", "b"])
    scaler = _fake("sklearn.preprocessing._data", "MaxAbsScaler", scale_=np.ones(2, np.float32))
    pipe = _fake("sklearn.pipeline", "Pipeline", steps=[("s", scaler), ("r", _fake_ridge([1.0, 2.0], 0.0))])  # fmt: skip
    with pytest.raises(UnsupportedError, match=r"step 's' \(MaxAbsScaler\) was fitted in float32"):
        dm.from_sklearn(pipe, name="m", features=["a", "b"])


@pytest.mark.core
def test_a_scaler_fitted_on_another_number_of_columns_is_refused():
    scaler = _fake("sklearn.preprocessing._data", "MaxAbsScaler", scale_=np.ones(3))
    pipe = _fake("sklearn.pipeline", "Pipeline", steps=[("s", scaler), ("r", _fake_ridge([1.0, 2.0], 0.0))])  # fmt: skip

    with pytest.raises(UnsupportedError, match=r"step 's' \(MaxAbsScaler\) was fitted on 3 features, the estimator on 2"):  # fmt: skip
        dm.from_sklearn(pipe, name="m", features=["a", "b"])
