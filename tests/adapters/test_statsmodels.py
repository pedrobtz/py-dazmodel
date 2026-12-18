"""`from_statsmodels` (design §10.1): every 0.1 form exported, and what it refuses.

The oracle is statsmodels itself: the exported model's means and intervals
equal the results object's `predict` and `get_prediction` on new data, to
1e-10 (`obs_ci_*` for OLS, WLS and GLS, `mean_ci_*` for a GLM, `ci_*` for
Logit and Poisson, design §8.5), and the spec holds the results' own
`params`, `cov_params()`, `df_resid`, `use_t` and `mse_resid`. A check the
adapter writes equals statsmodels' `predict` on the rows it holds.

A time-series export is compared with `dazflow`'s projection of the same
fit: its `Design` builds the fitted design and the future one, statsmodels'
`get_prediction` scores that, `dazflow`'s `adjustment` anchors it with the
fit's last residual and its `back_transform` takes it to the target's
levels, as design §12.1 does for scoring.
A re-anchored export (`Model.reanchor`, #94) is compared with the export at
its new origin, and with `dazflow`'s projection from that origin.

The `core` tests run without statsmodels: the adapters import, refuse an
object they do not know, and export a results object recognised by its
classes' module and name alone.
"""

import math
import subprocess
import sys
import types

import numpy as np
import pytest

import dazmodel as dm
from dazmodel import InputError, UnsupportedError, ValidationError

LEVELS = (0.5, 0.8, 0.95, 0.99)
SUPPORTED_TEXT = "OLS, WLS, GLS, GLM, Logit, Poisson"

# The raw data has x1 and x2 in levels; the fitted design's columns are const, x1, log_x2.
TERMS = {"log_x2": {"series": "x2", "chain": "log"}}

FORMS = [
    "OLS",
    "OLS-HC3",
    "OLS-HAC",
    "WLS",
    "GLS",
    "GLM-gaussian",
    "GLM-binomial",
    "GLM-poisson",
    "GLM-binomial-t",
    "Logit",
    "Poisson",
]
REGRESSION = ("OLS", "WLS", "GLS")


def _close(ours, theirs):
    np.testing.assert_allclose(ours, np.asarray(theirs, dtype=float), rtol=1e-10, atol=1e-12)


def _raw(rng, n):
    return {"x1": rng.normal(size=n), "x2": rng.lognormal(mean=0.5, sigma=0.6, size=n)}


def _exog(raw):
    import pandas as pd

    return pd.DataFrame({"const": 1.0, "x1": raw["x1"], "log_x2": np.log(raw["x2"])})


def _expit(x):
    return 1 / (1 + np.exp(-x))


def _fit(form):
    """A fitted results object of `form`, its training frame (with y) and new raw data."""
    import pandas as pd
    import statsmodels.api as sm

    rng = np.random.default_rng(20261217)
    train, new = _raw(rng, 300), _raw(rng, 25)
    X = _exog(train)
    eta = X.to_numpy() @ np.array([0.4, 0.8, -0.6])
    kind = form.split("-")[0]
    if kind in REGRESSION or form == "GLM-gaussian":
        y = 1.5 + 2 * eta + rng.normal(scale=0.8, size=300) * (1 + 0.3 * np.abs(train["x1"]))
    elif form.startswith("GLM-binomial") or kind == "Logit":
        y = rng.binomial(1, _expit(eta)).astype(float)
    else:
        y = rng.poisson(np.exp(eta)).astype(float)
    y = pd.Series(y, name="y")
    if form == "OLS":
        res = sm.OLS(y, X).fit()
    elif form == "OLS-HC3":
        res = sm.OLS(y, X).fit(cov_type="HC3")
    elif form == "OLS-HAC":
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    elif form == "WLS":
        res = sm.WLS(y, X, weights=1 + train["x2"]).fit()
    elif form == "GLS":
        res = sm.GLS(y, X, sigma=np.diag(1 + 0.5 * train["x2"])).fit()
    elif form == "GLM-gaussian":
        res = sm.GLM(y, X, family=sm.families.Gaussian()).fit()
    elif form == "GLM-binomial":
        res = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    elif form == "GLM-binomial-t":
        res = sm.GLM(y, X, family=sm.families.Binomial()).fit(use_t=True)
    elif form == "GLM-poisson":
        res = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    elif form == "Logit":
        res = sm.Logit(y, X).fit(disp=0)
    else:
        res = sm.Poisson(y, X).fit(disp=0)
    frame = pd.DataFrame({**train, "y": y})
    return res, frame, new


def _intervals(res, form, exog, level):
    frame = res.get_prediction(exog).summary_frame(alpha=1 - level)
    if form.split("-")[0] in REGRESSION:
        return frame["obs_ci_lower"], frame["obs_ci_upper"]
    if form.startswith("GLM"):
        return frame["mean_ci_lower"], frame["mean_ci_upper"]
    return frame["ci_lower"], frame["ci_upper"]


# --- every form against statsmodels ---------------------------------------------------------


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize("with_data", [False, True], ids=["alone", "with-data"])
@pytest.mark.parametrize("form", FORMS)
def test_each_form_predicts_and_bounds_as_statsmodels_on_new_data(form, with_data):
    res, train, new = _fit(form)

    model = dm.from_statsmodels(res, terms=TERMS, data=train if with_data else None)
    fc = model.predict(new, levels=LEVELS)

    exog = _exog(new)
    _close(fc.mean, res.predict(exog))
    for i, level in enumerate(LEVELS):
        lower, upper = _intervals(res, form, exog, level)
        _close(fc.lower[i], lower)
        _close(fc.upper[i], upper)


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize("form", FORMS)
def test_the_model_holds_what_statsmodels_fitted(form):
    import statsmodels

    res, _train, _new = _fit(form)
    kind = form.split("-")[0]

    entry = dm.from_statsmodels(res, terms=TERMS).to_dict()

    spec = entry["spec"]
    params = list(res.params)
    assert spec["target"] == {"series": "y"}
    assert entry["name"] == "y"
    assert spec["terms"] == [
        {"name": "const", "type": "const", "estimate": params[0]},
        {"name": "x1", "type": "series", "series": "x1", "estimate": params[1]},
        {"name": "log_x2", "type": "series", "series": "x2", "chain": [{"op": "log"}],
         "estimate": params[2]},
    ]  # fmt: skip
    u = spec["uncertainty"]
    assert u["covariance"]["matrix"] == np.asarray(res.cov_params()).tolist()
    assert u["covariance"]["type"] == res.cov_type
    assert u["covariance"].get("maxlags") == (4 if form == "OLS-HAC" else None)
    assert u["df"] == res.df_resid
    assert u["dist"] == ("t" if res.use_t else "normal")
    if kind in REGRESSION:
        assert u["residual_sd"] == math.sqrt(res.mse_resid)
        assert "link" not in spec and "family" not in u
    else:
        assert "residual_sd" not in u
        family = {"gaussian": "gaussian", "binomial": "binomial", "poisson": "poisson"}
        expected = (
            form.split("-")[1] if kind == "GLM" else {"Logit": "binomial"}.get(kind, "poisson")
        )
        assert u["family"] == family[expected]
        link = {"gaussian": None, "binomial": "logit", "poisson": "log"}[expected]
        assert spec.get("link") == link
    assert entry["fit"]["estimator"] == f"statsmodels.{kind}"
    assert entry["fit"]["library"] == f"statsmodels {statsmodels.__version__}"
    assert entry["fit"]["sample"] == {"n": int(res.nobs)}
    assert entry["fit"]["params"]["cov_type"] == res.cov_type
    assert entry["fit"]["scale"] == float(res.scale)
    assert entry["provenance"] == {"producer": f"dazmodel {dm.__version__}"}
    assert "state" not in entry and "checks" not in entry and "inputs" not in entry


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize("form", ["OLS", "GLM-binomial", "Poisson"])
def test_with_data_the_ranges_and_a_check_are_written_from_the_fit(form):
    res, train, _new = _fit(form)

    entry = dm.from_statsmodels(res, terms=TERMS, data=train).to_dict()

    assert entry["inputs"] == {
        "x1": {"range": [float(train["x1"].min()), float(train["x1"].max())]},
        "x2": {"range": [float(train["x2"].min()), float(train["x2"].max())]},
    }
    (check,) = entry["checks"]
    assert check["input"] == {"x1": train["x1"][:5].tolist(), "x2": train["x2"][:5].tolist()}
    _close(check["mean"], res.predict(_exog({k: train[k][:5] for k in ("x1", "x2")})))


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_formula_fit_with_declared_terms_predicts_as_its_formula():
    import pandas as pd
    import statsmodels.formula.api as smf

    _res0, train, new = _fit("OLS")
    df, new_df = pd.DataFrame(train), pd.DataFrame(new)
    terms = {"np.log(x2)": {"series": "x2", "chain": "log"}}
    df["hit"] = (df["y"] > 2).astype(float)
    for res in (smf.ols("y ~ x1 + np.log(x2)", df).fit(), smf.logit("hit ~ x1 + np.log(x2)", df).fit(disp=0)):  # fmt: skip
        model = dm.from_statsmodels(res, terms=terms, data=df)

        fc = model.predict(new_df, levels=(0.9,))

        _close(fc.mean, res.predict(new_df))
        frame = res.get_prediction(new_df).summary_frame(alpha=0.1)
        lower = frame["obs_ci_lower"] if "obs_ci_lower" in frame else frame["ci_lower"]
        _close(fc.lower[0], lower)
        assert model.spec["terms"][0]["name"] == "Intercept"


@pytest.mark.oracle("statsmodels", "pandas")
def test_rows_the_fit_dropped_are_aligned_by_label():
    import pandas as pd
    import statsmodels.formula.api as smf

    _res0, train, _new = _fit("OLS")
    df = pd.DataFrame(train)
    df.loc[2, "x1"] = np.nan  # the formula drops the row; the check and ranges skip it
    res = smf.ols("y ~ x1 + np.log(x2)", df).fit()

    entry = dm.from_statsmodels(
        res, terms={"np.log(x2)": {"series": "x2", "chain": "log"}}, data=df
    ).to_dict()

    kept = df.drop(index=2)
    assert entry["checks"][0]["input"]["x1"] == kept["x1"][:5].tolist()
    _close(entry["checks"][0]["mean"], res.predict(kept[:5]))
    assert entry["inputs"]["x1"]["range"] == [float(kept["x1"].min()), float(kept["x1"].max())]


@pytest.mark.oracle("statsmodels")
def test_a_fit_on_arrays_reads_mapping_data_by_position():
    import statsmodels.api as sm

    rng = np.random.default_rng(3)
    raw = _raw(rng, 50)
    X = np.column_stack([np.ones(50), raw["x1"], np.log(raw["x2"])])
    y = X @ [1.0, 0.5, -0.3] + rng.normal(scale=0.1, size=50)
    res = sm.OLS(y, X).fit()
    terms = {"x2": {"series": "x2", "chain": "log"}, "x1": "x1"}

    model = dm.from_statsmodels(res, name="m", terms=terms, data={**raw, "y": y})

    assert [t["name"] for t in model.spec["terms"]] == ["const", "x1", "x2"]
    _close(model.predict(raw).mean, res.fittedvalues)
    with pytest.raises(InputError, match="data has 49 rows and the fit 50"):
        dm.from_statsmodels(res, terms=terms, data={k: v[1:] for k, v in raw.items()})


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_frame_indexed_by_labels_that_are_not_periods_has_no_time_layer():
    res, train, new = _fit("OLS")
    labels = [f"c{i}" for i in range(len(train))]
    res = type(res.model)(res.model.endog, _exog(train).set_axis(labels)).fit()

    model = dm.from_statsmodels(res, target="y", terms=TERMS, data=train.set_axis(labels))

    assert model.state is None and "time" not in model.spec
    _close(model.predict(new).mean, res.predict(_exog(new)))


@pytest.mark.oracle("statsmodels", "pandas")
def test_data_that_does_not_hold_the_fits_rows_is_refused():
    res, train, _new = _fit("OLS")

    with pytest.raises(InputError, match="the row labelled 0, which data's index does not have"):
        dm.from_statsmodels(res, terms=TERMS, data=train.set_axis(range(1000, 1300)))
    with pytest.raises(InputError, match="the row labelled 0"):  # an empty frame has no period
        dm.from_statsmodels(res, terms=TERMS, data=train.iloc[:0])


@pytest.mark.oracle("statsmodels", "pandas")
def test_exported_models_save_and_load_as_one_file(tmp_path):
    models = []
    for name, form in (("ols", "OLS-HAC"), ("glm", "GLM-poisson"), ("logit", "Logit")):
        res, train, _new = _fit(form)
        models.append(dm.from_statsmodels(res, name=name, terms=TERMS, data=train))
    path = tmp_path / "models.json"

    dm.ModelSet(models).save(path)
    loaded = dm.load(path)

    assert loaded.names == ("ols", "glm", "logit")
    assert [m.id for m in loaded] == [m.id for m in models]
    assert list(loaded) == models


# --- the transformed target -----------------------------------------------------------------


def _log_target_frame():
    import pandas as pd

    _res0, train, new = _fit("OLS")
    df = pd.DataFrame(train)
    df["y"] = np.exp(0.2 * df["y"])
    return df, pd.DataFrame(new)


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize("with_data", [False, True], ids=["alone", "with-data"])
def test_a_fit_on_a_transformed_target_predicts_that_column_as_statsmodels_does(with_data):
    import statsmodels.formula.api as smf

    df, new_df = _log_target_frame()
    res = smf.ols("np.log(y) ~ x1 + np.log(x2)", df).fit()
    terms = {"np.log(x2)": {"series": "x2", "chain": "log"}}

    model = dm.from_statsmodels(res, terms=terms, data=df if with_data else None)
    fc = model.predict(new_df, levels=(0.95,))

    assert model.name == "np.log(y)"
    assert model.to_dict()["spec"]["target"] == {"series": "np.log(y)"}
    _close(fc.mean, res.predict(new_df))  # log scale, as statsmodels predicts
    frame = res.get_prediction(new_df).summary_frame(alpha=0.05)
    _close(fc.upper[0], frame["obs_ci_upper"])
    assert (model.checks is not None) is with_data


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_target_named_for_a_column_it_is_not_is_refused_naming_it():
    import statsmodels.formula.api as smf

    df, _new_df = _log_target_frame()
    res = smf.ols("np.log(y) ~ x1 + np.log(x2)", df).fit()
    terms = {"np.log(x2)": {"series": "x2", "chain": "log"}}

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, target="y", terms=terms, data=df)

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/target"
    assert "the target 'y' is" in message and "where statsmodels fitted" in message


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_transformed_target_column_in_data_must_be_what_was_fitted():
    import statsmodels.formula.api as smf

    df, _new_df = _log_target_frame()
    res = smf.ols("np.log(y) ~ x1 + np.log(x2)", df).fit()
    terms = {"np.log(x2)": {"series": "x2", "chain": "log"}}

    df["log_y"] = np.log(df["y"])
    model = dm.from_statsmodels(res, target="log_y", terms=terms, data=df)
    assert model.spec["target"] == {"series": "log_y"}
    df["log_y"] = np.log1p(df["y"])
    with pytest.raises(ValidationError, match="the target 'log_y' is"):
        dm.from_statsmodels(res, target="log_y", terms=terms, data=df)


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize("with_data", [False, True], ids=["alone", "with-data"])
def test_a_target_chain_without_a_time_layer_is_refused(with_data):
    res, train, _new = _fit("OLS")

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(
            res, target={"series": "y", "chain": "log"}, terms=TERMS,
            data=train if with_data else None,
        )  # fmt: skip

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/target"
    assert "belongs to a time layer" in message and "target='log_y'" in message


# --- refusals -------------------------------------------------------------------------------


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize(
    ("terms", "pointer", "column"),
    [
        ({"log_x2": {"series": "x2"}}, "/spec/terms/2", "log_x2"),
        ({"x1": "x2", **TERMS}, "/spec/terms/1", "x1"),
        ({"log_x2": {"series": "x2", "chain": "boxcox(lmbda=0.5)"}}, "/spec/terms/2", "log_x2"),
        ({"log_x2": {"series": "x1", "chain": "logit"}}, None, "x1"),
        ({"log_x2": {"type": "const"}}, "/spec/terms/2", "log_x2"),
        ({"const": "x1", **TERMS}, "/spec/terms/0", "const"),
    ],
)
def test_a_wrong_terms_mapping_is_refused_naming_the_column(terms, pointer, column):
    res, train, _new = _fit("OLS")

    with pytest.raises((ValidationError, InputError)) as caught:
        dm.from_statsmodels(res, terms=terms, data=train)

    err = caught.value
    if pointer is None:  # x1 has values outside logit's domain: the data cannot be read so
        assert isinstance(err, InputError) and err.series == column
    else:
        assert isinstance(err, ValidationError)
        ((at, message),) = err.problems
        assert at == pointer
        assert f"column {column!r}" in message and "terms maps each column" in message


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize(
    ("terms", "described"),
    [
        ({"log_x2": {"series": "x2"}}, "series 'x2', chain '', lag 0"),
        ({"log_x2": {"series": "x2", "chain": "boxcox(lmbda=0.5)"}},
         "series 'x2', chain 'boxcox(lmbda=0.5)', lag 0"),
        ({"log_x2": {"type": "const"}}, "the constant"),
    ],
)  # fmt: skip
def test_described_names_what_a_wrongly_mapped_column_was_rebuilt_as(terms, described):
    # Mutation testing (v0.2.0, #86): the message's description of the column, whole.
    res, train, _new = _fit("OLS")

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms=terms, data=train)

    ((_, message),) = caught.value.problems
    assert message.startswith(f"column 'log_x2', rebuilt from data as {described}, is ")
    assert " at row 0, where the fitted design has " in message


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_described_names_a_trend_by_its_start_and_where_names_the_period():
    # Mutation testing (v0.2.0, #86): a frame indexed by period names the row by its label.
    res, levels, _ = _ts_fit()
    terms = {**DRIVER_TERMS, "trend": {"type": "trend", "start": "2013Q1"}}

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms=terms, data=levels)

    ((_, message),) = caught.value.problems
    assert message.startswith(
        "column 'trend', rebuilt from data as a trend from 2013Q1, is 5.0 at 2014Q1, where the "
        "fitted design has 9.0: "
    )


@pytest.mark.oracle("statsmodels", "pandas")
def test_an_unmapped_transformed_column_is_looked_for_in_data_by_its_name():
    res, train, _new = _fit("OLS")

    with pytest.raises(InputError, match="no column 'log_x2'") as caught:
        dm.from_statsmodels(res, data=train)

    assert caught.value.series == "log_x2"


@pytest.mark.oracle("statsmodels", "pandas")
def test_the_fitted_values_must_be_reproduced_too():
    import statsmodels.api as sm

    rng = np.random.default_rng(5)
    x = rng.normal(size=30)
    x[0] = 0.0
    y = 0.3 + 1e4 * x + rng.normal(size=30)
    res = sm.OLS(y, sm.add_constant(x)).fit()
    data = {"x": x.copy(), "y": y}
    data["x"][0] = 0.9e-10  # within the column's tolerance; times 1e4 beyond the fit's

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, target="y", terms={"x1": "x"}, data=data)

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms"
    assert "the fitted values rebuilt from data" in message and "row 0" in message


@pytest.mark.oracle("statsmodels")
@pytest.mark.parametrize(
    ("intercept", "slope", "factor", "loads"),
    [
        (0.3, 1e4, 0.99, True),
        (0.3, 1e4, 1.01, False),
        (1e4, 1e5, 0.99, True),
        (1e4, 1e5, 1.01, False),
    ],
    ids=["absolute, within", "absolute, past", "relative, within", "relative, past"],
)
def test_the_fitted_values_parity_holds_to_1e_10_absolute_below_1_and_relative_above(
    intercept, slope, factor, loads
):
    # The column at row 0 is 0.0 in the fitted design; moved by delta, well within the
    # column's own tolerance, it moves the fitted value there by slope * delta, which is
    # `factor` times 1e-10 · max(1, |fitted value|) (the gap #13 of Stage 7).
    import statsmodels.api as sm

    rng = np.random.default_rng(5)
    x = rng.normal(size=30)
    x[0] = 0.0
    y = intercept + slope * x + rng.normal(size=30)
    res = sm.OLS(y, sm.add_constant(x)).fit()
    theirs = float(res.fittedvalues[0])
    delta = factor * 1e-10 * max(1.0, abs(theirs)) / abs(float(res.params[1]))
    assert delta < 0.5e-10  # the column alone is within its tolerance
    data = {"x": x.copy(), "y": y}
    data["x"][0] = delta

    call = lambda: dm.from_statsmodels(res, target="y", terms={"x1": "x"}, data=data)  # noqa: E731

    if loads:
        assert call().spec["terms"][1]["estimate"] == res.params[1]
    else:
        with pytest.raises(ValidationError) as caught:
            call()
        assert [p for p, _ in caught.value.problems] == ["/spec/terms"]


@pytest.mark.oracle("statsmodels")
@pytest.mark.parametrize(
    ("path", "delta", "loads"),
    [
        ("column", 0.99e-10, True),
        ("column", 1e-10, True),
        ("column", 1.01e-10, False),
        ("target", 0.99e-10, True),
        ("target", 1.01e-10, False),
    ],
)
def test_parity_holds_to_1e_10_absolute_below_1_and_relative_above(path, delta, loads):
    import statsmodels.api as sm

    rng = np.random.default_rng(6)
    x = rng.normal(size=30)
    x[0] = 0.0
    y = 0.3 + 0.5 * x + rng.normal(scale=0.1, size=30)
    y[0] = 1000.0
    res = sm.OLS(y, sm.add_constant(x)).fit()
    data = {"x": x.copy(), "y": y.copy()}
    if path == "column":
        data["x"][0] = delta  # 0.0 in the fitted design: an absolute difference
    else:
        data["y"][0] = 1000.0 * (1 + delta)  # a relative difference above 1

    call = lambda: dm.from_statsmodels(res, target="y", terms={"x1": "x"}, data=data)  # noqa: E731

    if loads:
        assert call().spec["terms"][1]["estimate"] == res.params[1]
    else:
        with pytest.raises(ValidationError) as caught:
            call()
        assert caught.value.problems[0][0] == (
            "/spec/terms/1" if path == "column" else "/spec/target"
        )


def _offsetting(level, eps, seed):
    """Issue #102's fit: two columns at `level`, nearly collinear, with offsetting coefficients.

    Each fitted value is a sum of terms about 1e6 times its size, so rounding alone moves
    it by more than 1e-10 · max(1, |fitted value|).
    """
    import pandas as pd
    import statsmodels.api as sm

    n = 60
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    x1 = level + z
    x2 = level + z + eps * rng.standard_normal(n)
    y = (x1 - x2) / eps + 0.1 * rng.standard_normal(n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y}, index=pd.period_range("2000Q1", periods=n, freq="Q"))  # fmt: skip
    return sm.OLS(df["y"], sm.add_constant(df[["x1", "x2"]])).fit(), df


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize(("level", "eps"), [(100, 1e-3), (1000, 1e-3), (1000, 1e-2), (10000, 1e-2)])
def test_a_fit_whose_terms_are_much_larger_than_its_fitted_values_exports_issue_102(level, eps):
    # The reproduction of #102: refused 0, 20, 0 and 19 times of 20 when the parity was
    # measured on max(1, |fitted value|) alone; the sum's scale, Σ|x||β|, passes them all.
    for seed in range(20):
        res, df = _offsetting(level, eps, seed)

        model = dm.from_statsmodels(res, data=df)

        assert [t["estimate"] for t in model.spec["terms"]] == res.params.tolist()


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize(
    "wrong",
    ["a column shifted by one period", "a wrong lag", "a wrong column order"],
)
def test_a_wrong_rebuild_of_such_a_fit_is_still_refused_issue_102(wrong):
    import statsmodels.api as sm

    res, df = _offsetting(1000, 1e-3, 0)
    terms, data = None, df.copy()
    if wrong == "a column shifted by one period":
        data["x1"] = np.roll(df["x1"].to_numpy(), 1)
    elif wrong == "a wrong lag":
        # Fitted on all periods but the first, which data keeps for the lag to read.
        res = sm.OLS(df["y"].iloc[1:], sm.add_constant(df[["x1", "x2"]].iloc[1:])).fit()
        terms = {"x1": {"series": "x1", "lag": 1}}
    else:
        terms = {"x1": "x2", "x2": "x1"}

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms=terms, data=data)

    assert caught.value.problems[0][0] == "/spec/terms/1"


@pytest.mark.core
@pytest.mark.parametrize(("factor", "loads"), [(0.99, True), (1.01, False)])
def test_the_fitted_values_parity_is_measured_on_the_scale_of_the_sum_issue_102(factor, loads):
    # Columns at 1e6 with offsetting coefficients: the fitted values are 1.5 to 3.5 and the
    # sums of their terms' sizes about 2e6, every number exact in binary64. statsmodels'
    # fitted values are off at row 0 by `factor` times 1e-10 of that sum: 1.3e5 times
    # 1e-10 · max(1, |fitted value|), yet within the rounding of a sum of that size.
    exog = np.column_stack([np.ones(4), 1e6 + np.array([1.0, 2.0, 4.0, 3.0]), 1e6 + np.array([0.0, 0.0, 1.0, 1.0])])  # fmt: skip
    params = np.array([0.5, 1.0, -1.0])
    sizes = np.abs(exog) @ np.abs(params)
    assert sizes[0] == 2000001.5
    shift = np.array([factor * 1e-10 * sizes[0], 0.0, 0.0, 0.0])
    endog = exog @ params + [0.1, -0.1, 0.1, -0.1]
    model = _fake("statsmodels.regression.linear_model", "OLS", endog=endog, exog=exog,
                  exog_names=["const", "x1", "x2"], endog_names="y",
                  data=types.SimpleNamespace(row_labels=None))  # fmt: skip
    res = _fake(
        "statsmodels.regression.linear_model", "RegressionResultsWrapper", model=model,
        params=params, cov_type="nonrobust", cov_kwds={}, mse_resid=0.04, df_resid=1.0,
        use_t=True, rsquared=0.9, rsquared_adj=0.8, aic=1.0, bic=2.0, llf=3.0, scale=0.04,
        cov_params=lambda: np.eye(3) * 0.01, predict=lambda: exog @ params + shift,
    )  # fmt: skip
    data = {"x1": exog[:, 1], "x2": exog[:, 2], "y": endog}

    if loads:
        assert dm.from_statsmodels(res, data=data).spec["terms"][1]["estimate"] == 1.0
    else:
        with pytest.raises(ValidationError) as caught:
            dm.from_statsmodels(res, data=data)
        ((pointer, message),) = caught.value.problems
        assert pointer == "/spec/terms" and "row 0" in message


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_column_terms_names_that_the_fit_lacks_is_refused_with_the_columns():
    res, _train, _new = _fit("OLS")

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms={"x9": "x9", "x8": "x8"})

    # At /spec/terms, as documented: the fitted design has no such column (#49 item 6).
    assert [p for p, _ in caught.value.problems] == ["/spec/terms", "/spec/terms"]
    message = caught.value.problems[0][1]
    assert "column 'x9'" in message and "'const', 'x1', 'log_x2'" in message


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize(
    ("given", "pointer"),
    [
        ({"series": "x2", "lag": -1}, "/spec/terms/2/lag"),
        ({"series": "x2", "lag": True}, "/spec/terms/2/lag"),
        ({"series": "x2", "colour": 1}, "/spec/terms/2/colour"),
        ({"type": "spline"}, "/spec/terms/2/type"),
        ({"chain": "log"}, "/spec/terms/2/series"),
        ({"series": ""}, "/spec/terms/2/series"),
        ("", "/spec/terms/2"),
        ({"series": "x2", "chain": "cube"}, "/spec/terms/2/chain"),
        ({"series": "x2", "chain": ["log", "diff(lag=0)"]}, "/spec/terms/2/chain/1"),
        ({"series": "x2", "chain": {"op": "log"}}, "/spec/terms/2/chain"),
        ({"type": "const", "series": "x2"}, "/spec/terms/2/series"),
        ({"type": "trend", "lag": 1}, "/spec/terms/2/lag"),
        ({"type": "trend", "start": 2012}, "/spec/terms/2/start"),
        ({"series": "x2", "start": "2012Q1"}, "/spec/terms/2/start"),
    ],
)
def test_a_mapping_that_is_not_a_term_is_refused_at_its_pointer(given, pointer):
    res, _train, _new = _fit("OLS")

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms={"log_x2": given})

    assert caught.value.problems[0][0].startswith(pointer)


@pytest.mark.oracle("statsmodels", "pandas")
def test_terms_given_as_objects_a_chain_or_a_list_of_text_forms_agree():
    res, _train, _new = _fit("OLS")
    ids = set()
    for chain in ("log", ["log"], [{"op": "log"}], dm.parse_chain("log")):
        ids.add(dm.from_statsmodels(res, terms={"log_x2": {"series": "x2", "chain": chain}}).id)

    assert len(ids) == 1


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"terms": [("x1", "x1")]}, "terms maps the fitted design's columns"),
        ({"terms": {"log_x2": 3}}, "terms maps column 'log_x2'"),
        ({"data": [1, 2, 3]}, "data is the raw frame"),
        ({"target": 3}, "target is a series name"),
    ],
)
def test_arguments_of_the_wrong_type_are_type_errors(kwargs, message):
    res, _train, _new = _fit("OLS")

    with pytest.raises(TypeError, match=message):
        dm.from_statsmodels(res, **{"terms": TERMS, **kwargs})


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize(
    ("target", "pointer"),
    [
        ("", "/spec/target/series"),
        ({"chain": "log"}, "/spec/target/series"),
        ({"series": "y", "unit": "%"}, "/spec/target/unit"),
        ({"series": "y", "chain": "cube"}, "/spec/target/chain"),
    ],
)
def test_a_target_that_is_not_one_is_refused_at_its_pointer(target, pointer):
    res, _train, _new = _fit("OLS")

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, target=target, terms=TERMS)

    assert caught.value.problems[0][0].startswith(pointer)


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_target_of_two_columns_needs_a_name():
    import pandas as pd
    import statsmodels.api as sm

    rng = np.random.default_rng(8)
    raw = _raw(rng, 60)
    successes = rng.binomial(10, 0.3, size=60)
    counts = pd.DataFrame({"s": successes, "f": 10 - successes})
    res = sm.GLM(counts, _exog(raw), family=sm.families.Binomial()).fit()

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms=TERMS)
    assert caught.value.problems[0][0] == "/spec/target"
    assert "names no single target column" in caught.value.problems[0][1]

    data = {**raw, "rate": successes / 10}
    model = dm.from_statsmodels(res, target="rate", terms=TERMS, data=data)
    _close(model.predict(raw).mean, res.fittedvalues)


def _unsupported_results():
    import statsmodels.api as sm
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    rng = np.random.default_rng(9)
    X = sm.add_constant(rng.normal(size=(40, 2)))
    y = X @ [1.0, 0.5, -0.5] + rng.normal(size=40)
    return {
        "SARIMAX": SARIMAX(y, exog=X[:, 1:], order=(1, 0, 0)).fit(disp=0),
        "GLSAR": sm.GLSAR(y, X, 1).iterative_fit(1),
        "RLM": sm.RLM(y, X).fit(),
        "QuantReg": sm.QuantReg(y, X).fit(),
        "a dict": {"params": [1.0]},
        "object()": object(),
    }


@pytest.mark.oracle("statsmodels", "scikit-learn")
def test_an_unsupported_class_is_refused_naming_the_supported_ones():
    from sklearn.linear_model import LinearRegression

    cases = {**_unsupported_results(), "LinearRegression": LinearRegression()}
    for what, obj in cases.items():
        with pytest.raises(UnsupportedError) as caught:
            dm.from_statsmodels(obj)
        assert SUPPORTED_TEXT in str(caught.value), what
    with pytest.raises(UnsupportedError, match=r"not the results of .*SARIMAX"):
        dm.from_statsmodels(cases["SARIMAX"])


@pytest.mark.oracle("statsmodels")
def test_an_unfitted_model_is_refused_asking_for_its_results():
    import statsmodels.api as sm

    with pytest.raises(UnsupportedError, match=r"pass OLS\(\.\.\.\)\.fit\(\)"):
        dm.from_statsmodels(sm.OLS(np.arange(5.0), np.ones(5)))


@pytest.mark.oracle("statsmodels")
@pytest.mark.parametrize(
    ("family", "names"),
    [
        ("Gamma", "Gamma with InversePower"),
        ("Binomial-probit", "Binomial with Probit"),
        ("Gaussian-log", "Gaussian with Log"),
        ("Poisson-identity", "Poisson with Identity"),
    ],
)
def test_a_glm_of_another_family_or_link_is_refused_naming_both(family, names):
    import warnings

    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import DomainWarning

    links = sm.families.links
    warnings.simplefilter("ignore", DomainWarning)  # statsmodels' own warning on these pairs
    families = {
        "Gamma": sm.families.Gamma(),
        "Binomial-probit": sm.families.Binomial(link=links.Probit()),
        "Gaussian-log": sm.families.Gaussian(link=links.Log()),
        "Poisson-identity": sm.families.Poisson(link=links.Identity()),
    }
    rng = np.random.default_rng(10)
    X = sm.add_constant(rng.uniform(1, 2, size=(50, 1)))
    y = rng.binomial(1, 0.5, size=50) if family.startswith("Binomial") else rng.uniform(1, 3, 50)
    res = sm.GLM(y, X, family=families[family]).fit()

    with pytest.raises(UnsupportedError) as caught:
        dm.from_statsmodels(res)

    assert names in str(caught.value) and "Binomial with logit" in str(caught.value)


@pytest.mark.oracle("statsmodels")
@pytest.mark.parametrize(
    "which", ["glm-offset", "glm-exposure", "poisson-exposure", "logit-offset"]
)
def test_an_offset_or_exposure_is_refused_until_0_2(which):
    import statsmodels.api as sm

    rng = np.random.default_rng(12)
    X = sm.add_constant(rng.normal(size=(60, 1)))
    counts = rng.poisson(2, size=60).astype(float)
    ones = np.ones(60)
    res = {
        "glm-offset": lambda: sm.GLM(counts, X, family=sm.families.Poisson(), offset=ones).fit(),
        "glm-exposure": lambda: sm.GLM(
            counts, X, family=sm.families.Poisson(), exposure=2 * ones
        ).fit(),
        "poisson-exposure": lambda: sm.Poisson(counts, X, exposure=2 * ones).fit(disp=0),
        "logit-offset": lambda: sm.Logit((counts > 2).astype(float), X, offset=ones).fit(disp=0),
    }[which]()

    with pytest.raises(UnsupportedError, match="offset or exposure"):
        dm.from_statsmodels(res)


@pytest.mark.oracle("statsmodels")
def test_a_covariance_type_the_format_does_not_hold_is_refused_naming_it():
    import statsmodels.api as sm

    rng = np.random.default_rng(13)
    X = sm.add_constant(rng.normal(size=(40, 1)))
    y = X @ [1.0, 2.0] + rng.normal(size=40)
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": np.arange(40) % 5})

    with pytest.raises(UnsupportedError, match="'cluster'"):
        dm.from_statsmodels(res)


# --- time series against dazflow --------------------------------------------------------------

DRIVER_TERMS = {
    "unemployment": {"series": "unemployment", "chain": "diff(lag=1)"},
    "hpi": {"series": "hpi", "chain": "growth(lag=4)", "lag": 2},
    "trend": {"type": "trend"},
}
SCENARIOS = {
    "base": {"unemployment": [5.1, 5.2, 5.2, 5.3, 5.3], "hpi": [231.0, 233.5, 236.0, 238.1, 240.4]},
    "adverse": {
        "unemployment": [5.6, 6.4, 7.1, 7.6, 7.9],
        "hpi": [226.0, 220.1, 214.9, 211.0, 209.8],
    },
}
START = 8  # the sample's first period, index 8 (2014Q1): hpi's growth(lag=4) and lag 2 read 6


def _quarterly(n=40, seed=11, last_rate=None):
    import pandas as pd

    rng = np.random.default_rng(seed)
    index = pd.period_range("2012Q1", periods=n, freq="Q")
    unemployment = 5 + np.cumsum(rng.normal(0, 0.15, n))
    hpi = 150 * np.exp(np.cumsum(rng.normal(0.01, 0.01, n)))
    rate = 0.03 + 0.004 * (unemployment - 5) + rng.normal(0, 0.002, n)
    if last_rate is not None:
        rate[-1] = last_rate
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


def _ts_fit(chain_text="", *, glm=False, levels=None):
    import statsmodels.api as sm

    levels = _quarterly() if levels is None else levels
    design = _design(chain_text, levels)
    y, X = design.frames(levels)
    exog = sm.add_constant(X)
    family = sm.families.Binomial()
    res = sm.GLM(y, exog, family=family).fit() if glm else sm.OLS(y, exog).fit()
    return res, levels, design


def _future(res, levels, design, paths):
    import pandas as pd
    import statsmodels.api as sm

    h = len(paths["hpi"])
    first = levels.index[-1] + 1
    ahead = pd.DataFrame(paths, index=pd.period_range(first, periods=h, freq="Q"))
    future = design.future(levels, ahead, h)
    exog = sm.add_constant(future[["unemployment", "hpi", "trend"]], has_constant="add")
    return ahead, exog


def _dazflows(res, levels, design, chain_text, levels_asked, *, simulated=False, gap=None):
    """`dazflow`'s projection of the fit `res` under SCENARIOS: one Forecast per scenario.

    From the end of `design` and `levels`, with the fit's last residual as the
    gap unless `gap` is given (a later origin's).
    """
    from dazflow.models import Forecast
    from dazflow.steps.forecast import adjustment, back_transform
    from scipy import stats

    gap = float(res.resid.iloc[-1]) if gap is None else gap
    chain = [str(o) for o in dm.parse_chain(chain_text)]
    out = {}
    for name, paths in SCENARIOS.items():
        ahead, exog = _future(res, levels, design, paths)
        pred = res.get_prediction(exog)
        adj = adjustment(gap, len(ahead), "decay", 0.5)
        z = np.asarray(pred.predicted) + adj
        lower, upper = [], []
        for level in levels_asked:
            if simulated:  # normal bounds that encode the model's sigma, which dazflow reads
                half = stats.norm.ppf((1 + level) / 2) * np.asarray(pred.se_obs)
                lower.append(tuple(z - half))
                upper.append(tuple(z + half))
            else:
                frame = pred.summary_frame(alpha=1 - level)
                lower.append(tuple(np.asarray(frame["obs_ci_lower"]) + adj))
                upper.append(tuple(np.asarray(frame["obs_ci_upper"]) + adj))
        fc = Forecast(
            form="ols",
            frequency="Q",
            periods=tuple(str(p) for p in ahead.index),
            mean=tuple(z),
            levels=tuple(levels_asked),
            lower=tuple(lower),
            upper=tuple(upper),
        )
        kwargs = {"residuals": res.resid, "correction": "auto"}
        if simulated:
            kwargs.update(correction="simulation", draws=2000, seed=0)
        out[name] = back_transform(fc, chain, levels["rate"], **kwargs).forecast
    return out


def _assert_equal_to_dazflow(ours, theirs, levels_asked):
    for name, fc in theirs.items():
        rows = [i for i, s in enumerate(ours.scenario) if s == name]
        np.testing.assert_allclose(ours.mean[rows], fc.mean, rtol=1e-10, atol=1e-13)
        assert [ours.period[i] for i in rows] == list(fc.periods)
        for i in range(len(levels_asked)):
            np.testing.assert_allclose(ours.lower[i, rows], fc.lower[i], rtol=1e-10, atol=1e-13)
            np.testing.assert_allclose(ours.upper[i, rows], fc.upper[i], rtol=1e-10, atol=1e-13)


@pytest.mark.oracle("statsmodels", "dazflow", "pandas", "scipy")
@pytest.mark.parametrize("chain", ["", "diff(lag=1)", "log", "boxcox(lmbda=0.5)", "growth(lag=1)"])
def test_a_time_series_export_projects_as_dazflow_projects_the_same_fit(chain):
    levels_asked = (0.5, 0.8, 0.95)
    res, levels, design = _ts_fit(chain)

    model = dm.from_statsmodels(
        res, target={"series": "rate", "chain": chain}, terms=DRIVER_TERMS, data=levels
    )
    ours = model.predict(SCENARIOS, levels=levels_asked)

    simulated = chain.startswith("growth")
    theirs = _dazflows(res, levels, design, chain, levels_asked, simulated=simulated)
    _assert_equal_to_dazflow(ours, theirs, levels_asked)


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
@pytest.mark.parametrize("chain", ["", "diff(lag=1)", "log", "boxcox(lmbda=0.5)", "logit, diff(lag=1)", "growth(lag=4)"])  # fmt: skip
def test_a_time_series_export_takes_its_state_and_layer_from_data(chain):
    from dazmodel._corrections import assigned

    res, levels, _ = _ts_fit(chain)

    entry = dm.from_statsmodels(
        res, target={"series": "rate", "chain": chain}, terms=DRIVER_TERMS, data=levels
    ).to_dict()

    state, spec = entry["state"], entry["spec"]
    consumed = dm.parse_chain(chain).consumed
    assert state["origin"] == "2021Q4" == str(levels.index[-1])
    assert state["gap"] == pytest.approx(float(res.resid.iloc[-1]), rel=1e-12, abs=1e-15)
    expected_anchor = {
        "unemployment": levels["unemployment"][-1:].tolist(),
        "hpi": levels["hpi"][-6:].tolist(),
    }
    if consumed:
        expected_anchor["rate"] = levels["rate"][-consumed:].tolist()
    assert state["anchor"] == expected_anchor
    time = spec["time"]
    assert time["frequency"] == "Q"
    assert time["anchoring"] == {"rule": "decay", "decay": 0.5}
    assert time["correction"] == assigned(dm.parse_chain(chain))
    if chain == "log":
        factor = float(np.mean(np.exp(res.resid)))
        assert time["smearing"] == {"factor": pytest.approx(factor, rel=1e-14)}
    elif chain.startswith("boxcox"):
        np.testing.assert_allclose(time["smearing"]["residuals"], res.resid, atol=1e-15)
    else:
        assert "smearing" not in time
    assert (time.get("draws"), time.get("seed")) == (
        (2000, 0) if chain.startswith("growth") else (None, None)
    )
    assert spec["terms"][3] == {"name": "trend", "type": "trend", "start": "2012Q1",
                                "estimate": res.params["trend"]}  # fmt: skip
    assert entry["inputs"] == {
        "unemployment": {"range": [levels["unemployment"][START - 1 :].min(),
                                   levels["unemployment"][START - 1 :].max()]},
        "hpi": {"range": [levels["hpi"][START - 6 :].min(), levels["hpi"][START - 6 :].max()]},
    }  # fmt: skip
    assert entry["fit"]["sample"] == {"start": "2014Q1", "end": "2021Q4", "n": int(res.nobs)}
    (check,) = entry["checks"]
    assert check["origin"] == "2021Q4"
    assert check["input"] == {
        "unemployment": [levels["unemployment"].iloc[-1]] * 4,
        "hpi": [levels["hpi"].iloc[-1]] * 4,
    }


@pytest.mark.oracle("statsmodels", "dazflow", "pandas", "scipy")
def test_a_time_series_glm_anchors_on_the_link_scale_as_statsmodels_predicts():
    from dazflow.steps.forecast import adjustment

    res, levels, design = _ts_fit(glm=True)

    model = dm.from_statsmodels(res, terms=DRIVER_TERMS, data=levels)
    mean = model.predict(SCENARIOS, levels=LEVELS)
    link = model.predict(SCENARIOS, levels=LEVELS, what="link")

    y = levels["rate"].iloc[-1]
    eta = np.asarray(res.predict(which="linear"))[-1]
    gap = math.log(y / (1 - y)) - eta
    assert model.state["gap"] == pytest.approx(gap, rel=1e-12)
    assert model.spec["link"] == "logit" and model.spec["time"]["correction"] == "none"
    for name, paths in SCENARIOS.items():
        rows = [i for i, s in enumerate(mean.scenario) if s == name]
        ahead, exog = _future(res, levels, design, paths)
        pred = res.get_prediction(exog, which="linear")
        adj = adjustment(gap, len(ahead), "decay", 0.5)
        _close(link.mean[rows], np.asarray(pred.predicted) + adj)
        _close(mean.mean[rows], _expit(np.asarray(pred.predicted) + adj))
        for i, level in enumerate(LEVELS):
            frame = pred.summary_frame(alpha=1 - level)
            _close(link.lower[i, rows], np.asarray(frame["ci_lower"]) + adj)
            _close(mean.upper[i, rows], _expit(np.asarray(frame["ci_upper"]) + adj))


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_a_fit_on_arrays_is_the_last_periods_of_data():
    import statsmodels.api as sm

    res, levels, _ = _ts_fit("diff(lag=1)")
    bare = sm.OLS(np.asarray(res.model.endog), np.asarray(res.model.exog)).fit()
    terms = {"x1": DRIVER_TERMS["unemployment"], "x2": DRIVER_TERMS["hpi"], "x3": DRIVER_TERMS["trend"]}  # fmt: skip
    target = {"series": "rate", "chain": "diff(lag=1)"}

    labelled = dm.from_statsmodels(res, target=target, terms=DRIVER_TERMS, data=levels)
    positional = dm.from_statsmodels(bare, target=target, terms=terms, data=levels)

    assert positional.to_dict()["state"] == labelled.to_dict()["state"]
    np.testing.assert_array_equal(
        positional.predict(SCENARIOS).mean, labelled.predict(SCENARIOS).mean
    )


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
@pytest.mark.parametrize("with_data", [False, True], ids=["alone", "with-a-range-index"])
def test_a_chain_lag_or_trend_without_data_indexed_by_period_is_refused(with_data):
    res, levels, _ = _ts_fit()
    data = levels.reset_index(drop=True) if with_data else None

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms=DRIVER_TERMS, data=data)

    pointers = [p for p, _ in caught.value.problems]
    assert pointers == ["/spec/terms/1", "/spec/terms/2", "/spec/terms/3"]
    messages = [m for _, m in caught.value.problems]
    assert all("time layer" in m for m in messages)
    assert "column 'hpi'" in messages[1] and "column 'trend' is a trend" in messages[2]
    # Mutation testing (v0.2.0, #86): what to do, which depends on whether data was given.
    how = "index data by period (a PeriodIndex)" if with_data else "pass data, the raw frame indexed by period"  # fmt: skip
    assert messages[2] == (
        f"column 'trend' is a trend, which counts periods: {how}, which gives the model a time "
        "layer"
    )


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_time_series_data_problems_are_input_errors_naming_series_and_period():
    import pandas as pd

    res, levels, _ = _ts_fit("diff(lag=1)")
    target = {"series": "rate", "chain": "diff(lag=1)"}

    def refused(data):
        with pytest.raises(InputError) as caught:
            dm.from_statsmodels(res, target=target, terms=DRIVER_TERMS, data=data)
        return caught.value

    gap = refused(levels.drop(index=levels.index[20]))
    assert gap.period == "2017Q2" and "consecutive" in str(gap)
    holed = levels.copy()
    holed.loc[holed.index[12], "unemployment"] = np.nan
    missing = refused(holed)
    assert (missing.series, missing.period) == ("unemployment", "2015Q1")
    short = refused(levels.iloc[:-3])
    assert short.period == "2021Q2" and "which the fit used" in str(short)
    no_target = refused(levels.drop(columns="rate"))
    assert no_target.series == "rate" and "the target" in str(no_target)
    weekly = levels.set_axis(pd.period_range("2012-01-02", periods=len(levels), freq="W"))
    assert "frequency 'W-SUN'" in str(refused(weekly))


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_data_that_starts_too_late_for_a_columns_lag_is_refused_naming_it():
    res, levels, _ = _ts_fit()

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms=DRIVER_TERMS, data=levels.iloc[5:])

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms/2"
    assert "column 'hpi'" in message and "reads 6 levels" in message


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_data_that_starts_too_late_for_the_target_chain_is_refused():
    chain = "seasonal_diff(period=4), seasonal_diff(period=4)"  # reads 8 levels, the drivers 6
    res, levels, _ = _ts_fit(chain)
    target = {"series": "rate", "chain": chain}

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, target=target, terms=DRIVER_TERMS, data=levels.iloc[1:])

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/target" and "reads 8 levels" in message


def _lagged_target_fit(lag: int, chain: str):
    """An OLS of chain(rate) on rate lagged `lag` periods and unemployment (design §5.3)."""
    import statsmodels.api as sm

    levels = _quarterly()
    y = levels["rate"].diff() if chain else levels["rate"]
    X = sm.add_constant(
        levels.assign(rate_lag=levels["rate"].shift(lag))[["rate_lag", "unemployment"]]
    )
    keep = y.notna() & X.notna().all(axis=1)
    return sm.OLS(y[keep], X[keep]).fit(), levels


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize(("lag", "chain"), [(2, "diff"), (1, "diff"), (1, ""), (0, "diff")])
def test_a_term_on_the_targets_series_is_refused_at_the_readers_pointer_issue_45(lag, chain):
    # The issue's fit is lag 2 on diff(rate); the reverse case, where the chain reads more.
    res, levels = _lagged_target_fit(lag, chain)
    terms = {"rate_lag": {"series": "rate", "lag": lag}, "unemployment": "unemployment"}
    target = {"series": "rate", "chain": chain}

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, target=target, terms=terms, data=levels)

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms/1/series"
    assert "'rate' is the target's series" in message


@pytest.mark.oracle("statsmodels", "pandas")
def test_without_a_time_layer_a_term_on_the_targets_column_exports_issue_45():
    res, _ = _lagged_target_fit(1, "")
    terms = {"rate_lag": {"series": "rate", "lag": 0}, "unemployment": "unemployment"}

    model = dm.from_statsmodels(res, target="rate", terms=terms)

    assert [t.get("series") for t in model.spec["terms"]] == [None, "rate", "unemployment"]


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
@pytest.mark.parametrize(
    ("trend", "pointer", "message"),
    [
        ({"type": "trend", "start": "2013Q1"}, "/spec/terms/3", "column 'trend', rebuilt"),
        ({"type": "trend", "start": "2012-01"}, "/spec/terms/3/start", "not a period of"),
        ({"series": "trend"}, "", "no column 'trend'"),
    ],
)
def test_a_wrong_trend_is_refused(trend, pointer, message):
    res, levels, _ = _ts_fit()

    with pytest.raises((ValidationError, InputError), match=message) as caught:
        dm.from_statsmodels(res, terms={**DRIVER_TERMS, "trend": trend}, data=levels)

    if isinstance(caught.value, ValidationError):
        assert caught.value.problems[0][0] == pointer


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_trend_column_that_does_not_count_periods_is_refused():
    import statsmodels.api as sm

    levels = _quarterly()
    y = levels["rate"]
    X = sm.add_constant(levels[["unemployment"]].assign(trend=np.arange(len(levels)) * 0.5 + 0.25))
    res = sm.OLS(y, X).fit()

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms={"trend": {"type": "trend"}}, data=levels)

    assert caught.value.problems[0][0] == "/spec/terms/2"
    assert "its fitted value at 2012Q1 is 0.25" in caught.value.problems[0][1]


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_a_time_series_poisson_glm_takes_its_gap_on_the_log_scale():
    import statsmodels.api as sm

    levels = _quarterly()
    levels["claims"] = np.random.default_rng(14).poisson(20 * levels["rate"] / 0.03).astype(float)
    design = _design("", levels).model_copy(update={"target": "claims"})
    y, X = design.frames(levels)
    res = sm.GLM(y, sm.add_constant(X), family=sm.families.Poisson()).fit()

    model = dm.from_statsmodels(res, terms=DRIVER_TERMS, data=levels)

    eta = np.asarray(res.predict(which="linear"))[-1]
    assert model.state["gap"] == pytest.approx(math.log(y.iloc[-1]) - eta, rel=1e-12)
    assert model.spec["link"] == "log"


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_a_fit_on_arrays_needs_data_as_long_as_its_sample():
    import statsmodels.api as sm

    res, levels, _ = _ts_fit()
    bare = sm.OLS(np.asarray(res.model.endog), np.asarray(res.model.exog)).fit()
    terms = {"x1": DRIVER_TERMS["unemployment"], "x2": DRIVER_TERMS["hpi"], "x3": DRIVER_TERMS["trend"]}  # fmt: skip

    with pytest.raises(InputError, match="data has 10 periods and the fit 32 rows"):
        dm.from_statsmodels(bare, target="rate", terms=terms, data=levels.iloc[-10:])


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
@pytest.mark.parametrize("last", [0.0, 1.0])  # 1.0 raised ZeroDivisionError before #94
def test_a_gap_with_no_value_on_the_links_scale_is_refused(last):
    res, levels, _ = _ts_fit(glm=True, levels=_quarterly(last_rate=last))

    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms=DRIVER_TERMS, data=levels)

    ((pointer, message),) = caught.value.problems
    assert pointer == "/state/gap" and "logit" in message and repr(last) in message


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_a_time_series_export_saves_loads_and_rescores_its_check(tmp_path):
    res, levels, _ = _ts_fit("logit, diff(lag=1)")
    model = dm.from_statsmodels(
        res, name="default_rate", target={"series": "rate", "chain": "logit, diff(lag=1)"},
        terms=DRIVER_TERMS, data=levels,
    )  # fmt: skip
    path = tmp_path / "m.json"

    model.save(path)

    assert dm.load(path)["default_rate"] == model
    check = model.checks[0]
    scenario = {k: list(v) for k, v in check["input"].items()}
    assert list(model.predict({"s": scenario}, levels=()).mean) == list(check["mean"])


# --- re-anchoring an export (#94, D25) --------------------------------------------------------

CHAINS = ["", "diff(lag=1)", "log", "boxcox(lmbda=0.5)", "logit, diff(lag=1)", "growth(lag=4)"]


def _gap_at(res, chain_text, levels, *, glm=False):
    """The gap at `levels`' last period, from `dazflow`'s design there and statsmodels' η."""
    import statsmodels.api as sm

    y, X = _design(chain_text, levels).frames(levels)
    exog = sm.add_constant(X, has_constant="add")
    if glm:
        eta = float(np.asarray(res.predict(exog, which="linear"))[-1])
        return math.log(y.iloc[-1] / (1 - y.iloc[-1])) - eta
    return float(y.iloc[-1]) - float(np.asarray(res.predict(exog))[-1])


def _expected_anchor(levels, chain_text):
    out = {
        "unemployment": levels["unemployment"][-1:].tolist(),
        "hpi": levels["hpi"][-6:].tolist(),
    }
    consumed = dm.parse_chain(chain_text).consumed
    if consumed:
        out["rate"] = levels["rate"][-consumed:].tolist()
    return out


@pytest.mark.oracle("statsmodels", "dazflow", "pandas", "scipy")
@pytest.mark.parametrize("chain", ["", "diff(lag=1)", "log", "boxcox(lmbda=0.5)", "growth(lag=1)", "growth(lag=4)"])  # fmt: skip
def test_a_reanchored_export_projects_as_dazflow_projects_from_the_new_origin(chain):
    # The chains `dazflow` projects as dazmodel does at the export's own origin (above).
    # The fit ends at 2021Q4; four more quarters are observed, and the model moves to 2022Q4.
    levels_asked = (0.5, 0.8, 0.95)
    longer = _quarterly(n=44)
    res, levels, _ = _ts_fit(chain, levels=longer.iloc[:40])
    target = {"series": "rate", "chain": chain}
    model = dm.from_statsmodels(res, target=target, terms=DRIVER_TERMS, data=levels)

    moved = model.reanchor(longer)

    gap = _gap_at(res, chain, longer)
    assert moved.state["origin"] == "2022Q4" == str(longer.index[-1])
    assert moved.state["gap"] == pytest.approx(gap, rel=1e-12, abs=1e-15)
    assert moved.to_dict()["state"]["anchor"] == _expected_anchor(longer, chain)
    assert moved.spec == model.spec and moved.id == model.id
    simulated = chain.startswith("growth")
    theirs = _dazflows(
        res, longer, _design(chain, longer), chain, levels_asked, simulated=simulated, gap=gap
    )
    _assert_equal_to_dazflow(moved.predict(SCENARIOS, levels=levels_asked), theirs, levels_asked)


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
@pytest.mark.parametrize("chain", CHAINS)
def test_reanchoring_takes_the_state_an_export_at_that_origin_takes(chain):
    # The export at 2022Q4 is the oracle: re-anchored back to 2021Q4 and forward again, the
    # model has its state, and projects as it does. The anchor is the data's levels, bit for
    # bit; the gap's η is rebuilt from the spec, not the library's design, so it equals the
    # export's to the parity of design §10.1 (bit for bit here but for growth's last bit).
    longer = _quarterly(n=44)
    res, _, _ = _ts_fit(chain, levels=longer)
    target = {"series": "rate", "chain": chain}
    at_end = dm.from_statsmodels(res, target=target, terms=DRIVER_TERMS, data=longer)

    earlier = at_end.reanchor(longer.iloc[:40])
    again = earlier.reanchor(longer)

    assert earlier.state["origin"] == "2021Q4"
    assert earlier.to_dict()["state"]["anchor"] == _expected_anchor(longer.iloc[:40], chain)
    assert earlier.state["gap"] == pytest.approx(
        _gap_at(res, chain, longer.iloc[:40]), rel=1e-12, abs=1e-15
    )
    assert again.state["origin"] == at_end.state["origin"]
    assert again.state["anchor"] == at_end.state["anchor"]
    assert again.state["gap"] == pytest.approx(at_end.state["gap"], rel=1e-12, abs=1e-15)
    np.testing.assert_allclose(
        again.predict(SCENARIOS).mean, at_end.predict(SCENARIOS).mean, rtol=1e-12, atol=1e-15
    )
    assert again.id == earlier.id == at_end.id
    assert at_end.checks and again.checks is None


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_a_reanchored_glm_takes_its_gap_on_the_link_scale():
    longer = _quarterly(n=44)
    res, levels, _ = _ts_fit(glm=True, levels=longer.iloc[:40])
    model = dm.from_statsmodels(res, terms=DRIVER_TERMS, data=levels)

    moved = model.reanchor(longer)

    gap = _gap_at(res, "", longer, glm=True)
    assert moved.state["gap"] == pytest.approx(gap, rel=1e-12)
    assert moved.state["gap"] != pytest.approx(model.state["gap"])


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_a_reanchored_export_saves_loads_and_keeps_its_id(tmp_path):
    longer = _quarterly(n=44)
    res, levels, _ = _ts_fit("diff(lag=1)", levels=longer.iloc[:40])
    model = dm.from_statsmodels(
        res, target={"series": "rate", "chain": "diff(lag=1)"}, terms=DRIVER_TERMS, data=levels
    )
    before = model.to_dict()

    moved = model.reanchor(longer)
    moved.save(tmp_path / "moved.json")
    (back,) = dm.load(tmp_path / "moved.json")

    assert back == moved and back.id == model.id
    assert back.state["origin"] == "2022Q4"
    assert model.to_dict() == before
    assert {k: v for k, v in moved.to_dict().items() if k not in ("state", "checks")} == {
        k: v for k, v in before.items() if k not in ("state", "checks")
    }


# --- without statsmodels (core) ---------------------------------------------------------------


@pytest.mark.core
def test_the_adapters_import_and_refuse_without_statsmodels():
    code = (
        "import sys\n"
        "for m in ('statsmodels', 'pandas', 'sklearn', 'scipy'): sys.modules[m] = None\n"
        "import dazmodel as dm, dazmodel.adapters\n"
        "assert dm.from_statsmodels is dazmodel.adapters.from_statsmodels\n"
        "try:\n"
        "    dm.from_statsmodels(object())\n"
        "except dm.UnsupportedError as err:\n"
        "    print(err)\n"
        "else:\n"
        "    sys.exit(1)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"exports the results of statsmodels' {SUPPORTED_TEXT}" in result.stdout
    assert "not a builtins.object" in result.stdout


def _fake(module, name, **attributes):
    """An instance of a class named `name` in `module`, as statsmodels would make it."""
    cls = type(name, (), {"__module__": module})
    obj = cls()
    for key, value in attributes.items():
        setattr(obj, key, value)
    return obj


@pytest.mark.core
def test_a_results_object_is_recognised_by_its_classes_module_and_name():
    exog = np.column_stack([np.ones(4), [1.0, 2.0, 4.0, 3.0]])
    params = np.array([0.5, 2.0])
    cov = np.array([[0.04, -0.01], [-0.01, 0.02]])
    model = _fake("statsmodels.regression.linear_model", "OLS", endog=exog @ params + [0.1, -0.1, 0.1, -0.1],
                  exog=exog, exog_names=["const", "x"], endog_names="y",
                  data=types.SimpleNamespace(row_labels=None))  # fmt: skip
    res = _fake(
        "statsmodels.regression.linear_model", "RegressionResultsWrapper", model=model,
        params=params, cov_type="nonrobust", cov_kwds={}, mse_resid=0.0133, df_resid=2.0,
        use_t=True, rsquared=0.9, rsquared_adj=0.85, aic=1.0, bic=2.0, llf=3.0, scale=0.0133,
        cov_params=lambda: cov, predict=lambda: exog @ params,
    )  # fmt: skip

    exported = dm.from_statsmodels(res, data={"x": exog[:, 1], "y": model.endog})

    assert [(t["name"], t["estimate"]) for t in exported.spec["terms"]] == [
        ("const", 0.5),
        ("x", 2.0),
    ]
    assert exported.fit["estimator"] == "statsmodels.OLS"
    np.testing.assert_array_equal(exported.predict({"x": [1.0, 5.0]}).mean, [2.5, 10.5])
    model.endog = np.ones((4, 2))
    with pytest.raises(UnsupportedError, match=r"a target of shape \(4, 2\), not one column"):
        dm.from_statsmodels(res)
    model.__class__.__name__ = "GLSAR"
    with pytest.raises(
        UnsupportedError, match=r"not the results of statsmodels\.regression\.linear_model\.GLSAR"
    ):
        dm.from_statsmodels(res)


# --- branches the suite had not reached (#79) -------------------------------------------------


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_hac_fit_without_an_integer_maxlags_is_unsupported_issue_49_item_5():
    import statsmodels.api as sm

    res, _train, _new = _fit("OLS")
    model = res.model
    for maxlags in (None,):  # statsmodels takes None, and chooses the lags itself
        hac = sm.OLS(model.endog, model.exog).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
        with pytest.raises(UnsupportedError) as caught:
            dm.from_statsmodels(hac)
        assert str(caught.value) == (
            f"this HAC fit's maxlags is {maxlags!r}, and the file states the number of lags its "
            "covariance used: fit with cov_kwds={'maxlags': <an integer>}"
        )
    hac = sm.OLS(model.endog, model.exog).fit(cov_type="HAC", cov_kwds={"maxlags": np.int64(2)})
    assert dm.from_statsmodels(hac).spec["uncertainty"]["covariance"]["maxlags"] == 2


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_regularized_fit_is_unsupported_issue_49_item_5():
    res, _train, _new = _fit("OLS")
    regularized = res.model.fit_regularized(alpha=0.1, L1_wt=0.0)

    with pytest.raises(UnsupportedError) as caught:
        dm.from_statsmodels(regularized)

    assert str(caught.value) == (
        f"from_statsmodels exports a fit with a covariance matrix; this "
        f"{type(regularized).__name__} has none (cov_type), as a regularized fit "
        "(fit_regularized()) does not: export the fit()'s results"
    )


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize(
    ("offset", "where"),
    [(4 * 2012 + 8, "before the year 0000"), (-31960, "after 9999Q4"), (0, "2012Q1"),
     # Mutation testing (v0.2.0, #86): each end straddled, 0000Q1 and 9999Q4 counted.
     (4 * 2012, "0000Q1"), (4 * 2012 + 1, "before the year 0000"),
     (4 * 2012 - 39999, "9999Q4"), (4 * 2012 - 40000, "after 9999Q4")],
)  # fmt: skip
def test_a_trend_that_counts_1_outside_the_years_0_to_9999_is_refused_issue_49_item_5(
    offset, where
):
    # 2012Q1 is the period 8048 (4 · 2012); a count of 8057 there counts 1 in the year -1,
    # one of -31959 in 10000Q1, neither of which a four-digit label names (design §5.4);
    # 0000Q1 is the period 0, 9999Q4 the period 39999.
    import statsmodels.api as sm

    levels = _quarterly()
    count = (np.arange(1, len(levels) + 1) + offset).astype(float)
    X = sm.add_constant(levels[["unemployment"]].assign(trend=count))
    res = sm.OLS(levels["rate"], X).fit()

    if not where.startswith(("before", "after")):  # counts 1 at a period a label names
        model = dm.from_statsmodels(res, terms={"trend": {"type": "trend"}}, data=levels)
        assert model.spec["terms"][2]["start"] == where
        return
    with pytest.raises(ValidationError) as caught:
        dm.from_statsmodels(res, terms={"trend": {"type": "trend"}}, data=levels)

    ((pointer, message),) = caught.value.problems
    assert pointer == "/spec/terms/2"
    assert message == (
        f"column 'trend' is mapped to a trend, and its fitted value at 2012Q1 is "
        f"{float(count[0])!r}, so it counts 1 at a period {where}, which no period label "
        "names: give the trend's start"
    )


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_frame_whose_index_repeats_a_fitted_label_is_refused_naming_it_issue_49_item_6():
    import pandas as pd
    import statsmodels.api as sm

    d = pd.DataFrame({"y": [1.0, 2.5, 2.9, 4.2], "x": [0.0, 1.0, 2.0, 3.0]},
                     index=["a", "b", "b", "c"])  # fmt: skip
    res = sm.OLS(d["y"], sm.add_constant(d[["x"]])).fit()

    with pytest.raises(InputError) as caught:
        dm.from_statsmodels(res, data=d)

    assert str(caught.value) == (
        "data's index has the label 'b' more than once, and the fit's rows are found by their "
        "labels: give data a unique index, such as the frame the model was fitted on"
    )
    unique = d.set_axis(["a", "b", "c", "d"])
    fit = sm.OLS(unique["y"], sm.add_constant(unique[["x"]])).fit()
    assert dm.from_statsmodels(fit, data=unique).fit["sample"]["n"] == 4


@pytest.mark.oracle("statsmodels", "dazflow", "pandas")
def test_a_missing_level_no_fitted_row_reads_does_not_refuse_the_export_issue_49_item_6():
    # A missing unemployment at 2017Q1 makes its diff missing there and at 2017Q2, so the fit
    # drops both rows (as missing="drop" does): no fitted row reads that level, and the export
    # does not read it either. A missing level a fitted row reads is still refused.
    import statsmodels.api as sm

    _, levels, design = _ts_fit()
    y, X = design.frames(levels)
    hole = levels.index[20]
    kept = ~X.index.isin([hole, hole + 1])
    dropped = sm.OLS(y[kept], sm.add_constant(X)[kept]).fit()
    clean = dm.from_statsmodels(dropped, terms=DRIVER_TERMS, data=levels)
    holed = levels.copy()
    holed.loc[hole, "unemployment"] = np.nan

    model = dm.from_statsmodels(dropped, terms=DRIVER_TERMS, data=holed)

    assert model.id == clean.id and model.state == clean.state and model.checks == clean.checks
    seen = holed["unemployment"].iloc[START - 1 :].drop(hole)
    assert list(model.inputs["unemployment"]["range"]) == [float(seen.min()), float(seen.max())]
    holed.loc[hole + 2, "unemployment"] = np.nan  # read by the fitted row at hole + 2
    with pytest.raises(InputError) as caught:
        dm.from_statsmodels(dropped, terms=DRIVER_TERMS, data=holed)
    assert (caught.value.series, caught.value.period) == ("unemployment", str(hole + 2))


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_growth_driver_at_0_at_the_origin_is_refused_without_a_check_scenario_issue_49_item_6():
    # A growth driver whose level at the origin is 0 makes every path from the origin
    # undefined; the refusal says so, and names no scenario the caller never passed.
    import statsmodels.api as sm

    levels = _quarterly()
    levels.iloc[-1, levels.columns.get_loc("hpi")] = 0.0
    frame = levels.assign(g=levels["hpi"] / levels["hpi"].shift(1) - 1).iloc[1:]
    res = sm.OLS(frame["rate"], sm.add_constant(frame[["g"]])).fit()

    with pytest.raises(InputError) as caught:
        dm.from_statsmodels(res, terms={"g": {"series": "hpi", "chain": "growth(lag=1)"}},
                            data=levels)  # fmt: skip

    assert str(caught.value) == (
        f"this model cannot score a path from the origin {levels.index[-1]}: with each driver "
        f"held at its level there, growth is not defined for 0.0 in series 'hpi' at "
        f"{levels.index[-1]}: the earlier value must not be 0"
    )
    assert caught.value.series == "hpi"


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # statsmodels' own 0/0 statistics
@pytest.mark.filterwarnings("ignore:Perfect separation")  # two points, two parameters
def test_a_fit_with_no_residual_degrees_of_freedom_exports_a_normal_quantile_issue_79():
    import pandas as pd
    import statsmodels.api as sm

    d = pd.DataFrame({"y": [1.0, 3.0], "x": [0.0, 1.0]})
    res = sm.Poisson(d["y"], sm.add_constant(d[["x"]])).fit(disp=0)
    assert res.df_resid == 0

    model = dm.from_statsmodels(res, data=d)

    assert "df" not in model.spec["uncertainty"] and model.spec["uncertainty"]["dist"] == "normal"
    _close(model.predict({"x": [0.0, 1.0, 2.0]}, levels=()).mean, res.predict(
        sm.add_constant(pd.DataFrame({"x": [0.0, 1.0, 2.0]}))))  # fmt: skip


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # statsmodels' own 0/0 statistics
def test_a_statistic_that_is_not_finite_is_left_out_of_fit_issue_79():
    import pandas as pd
    import statsmodels.api as sm

    d = pd.DataFrame({"y": [2.0, 2.0, 2.0, 2.0], "x": [0.0, 1.0, 2.0, 4.0]})
    res = sm.OLS(d["y"], sm.add_constant(d[["x"]])).fit()
    assert not math.isfinite(res.rsquared)

    model = dm.from_statsmodels(res, data=d)

    assert "r2" not in model.fit and "r2_adj" not in model.fit
    assert model.fit["llf"] == float(res.llf) and model.fit["aic"] == float(res.aic)


@pytest.mark.oracle("statsmodels", "pandas", "dazflow")
def test_a_fit_whose_rows_are_not_periods_matches_the_datas_last_periods_issue_79():
    import statsmodels.api as sm

    res, levels, design = _ts_fit()
    y, X = design.frames(levels)
    positional = sm.OLS(y.reset_index(drop=True), sm.add_constant(X).reset_index(drop=True)).fit()

    by_position = dm.from_statsmodels(positional, terms=DRIVER_TERMS, data=levels)
    by_period = dm.from_statsmodels(res, terms=DRIVER_TERMS, data=levels)

    assert by_position.id == by_period.id and by_position.state == by_period.state
    with pytest.raises(InputError, match="data has 10 periods and the fit 32 rows"):
        dm.from_statsmodels(positional, terms=DRIVER_TERMS, data=levels.iloc[-10:])
