"""Predictions of models without a time layer: the linear predictor, the links and intervals.

The oracle is statsmodels' `get_prediction` (design §12.1): OLS with
`nonrobust` (t), `HC3` and `HAC` (normal) covariance, whose observation
interval (`obs_ci_*`) `predict` returns, and GLM Gaussian, Binomial (logit)
and Poisson (log), whose confidence interval of the mean (`mean_ci_*`, the
link-scale interval mapped through the inverse link) it returns (design
§8.5). The spec is written from the fitted results by hand here (the
adapter is Stage 7), and the means and bounds agree to 1e-10.

The `core` tests need neither pandas nor an oracle: means computed with
NumPy from the stored coefficients, the refusals, and prediction from a
mapping of arrays with pandas made unimportable.
"""

import json
import math
import sys
import warnings

import numpy as np
import pytest
from _documents import example

import dazmodel as dm
from dazmodel import InputError, Model, Prediction, UnsupportedError

LEVELS = (0.5, 0.8, 0.95, 0.99)


def _spec(terms, estimates, *, link=None, uncertainty=None, target="y") -> dict:
    spec = {
        "kind": "linear",
        "target": {"series": target},
        "terms": [{**t, "estimate": float(b)} for t, b in zip(terms, estimates, strict=True)],
    }
    if link is not None:
        spec["link"] = link
    if uncertainty is not None:
        spec["uncertainty"] = uncertainty
    return spec


def _expit(x):
    return 1 / (1 + np.exp(-x))


# --- against statsmodels --------------------------------------------------------------------

# The design columns: const, x1, log(x2); the model reads x1 and x2 in levels.
TERMS = [
    {"name": "const", "type": "const"},
    {"name": "x1", "type": "series", "series": "x1"},
    {"name": "log_x2", "type": "series", "series": "x2", "chain": [{"op": "log"}]},
]


def _data(rng, n):
    return {"x1": rng.normal(size=n), "x2": rng.lognormal(mean=0.5, sigma=0.6, size=n)}


def _design(data):
    import statsmodels.api as sm

    return sm.add_constant(np.column_stack([data["x1"], np.log(data["x2"])]), has_constant="add")


def _uncertainty(res, *, residual: bool, family: str | None = None) -> dict:
    covariance = {"type": res.cov_type}
    if res.cov_type == "HAC":
        covariance["maxlags"] = int(res.cov_kwds["maxlags"])
    covariance["matrix"] = np.asarray(res.cov_params()).tolist()
    out = {"covariance": covariance}
    if residual:
        out["residual_sd"] = math.sqrt(res.mse_resid)
    out["df"] = float(res.df_resid)
    out["dist"] = "t" if res.use_t else "normal"
    if family is not None:
        out["family"] = family
    return out


def _assert_close(ours, theirs):
    np.testing.assert_allclose(ours, np.asarray(theirs), rtol=1e-10, atol=1e-12)


def _fit_ols(cov_type):
    import statsmodels.api as sm

    rng = np.random.default_rng(20261217)
    train, new = _data(rng, 300), _data(rng, 25)
    X = _design(train)
    y = X @ [1.5, -0.7, 2.0] + rng.normal(scale=0.8, size=300) * (1 + 0.3 * np.abs(train["x1"]))
    kwargs = {"cov_type": cov_type}
    if cov_type == "HAC":
        kwargs["cov_kwds"] = {"maxlags": 4}
    res = sm.OLS(y, X).fit(**kwargs)
    return res, new


@pytest.mark.oracle("statsmodels")
@pytest.mark.parametrize(
    ("cov_type", "dist"), [("nonrobust", "t"), ("HC3", "normal"), ("HAC", "normal")]
)
def test_ols_means_and_intervals_equal_statsmodels(cov_type, dist):
    res, new = _fit_ols(cov_type)
    model = Model("ols", _spec(TERMS, res.params, uncertainty=_uncertainty(res, residual=True)))
    assert model.spec["uncertainty"]["dist"] == dist

    fc = model.predict(new, levels=LEVELS)

    pred = res.get_prediction(_design(new))
    _assert_close(fc.mean, pred.predicted_mean)
    for i, level in enumerate(LEVELS):
        frame = pred.summary_frame(alpha=1 - level)
        _assert_close(fc.lower[i], frame["obs_ci_lower"])
        _assert_close(fc.upper[i], frame["obs_ci_upper"])


@pytest.mark.oracle("statsmodels")
def test_an_identity_link_without_residual_sd_gives_the_interval_of_the_mean():
    res, new = _fit_ols("nonrobust")
    model = Model("ols", _spec(TERMS, res.params, uncertainty=_uncertainty(res, residual=False)))

    fc = model.predict(new, levels=LEVELS)

    pred = res.get_prediction(_design(new))
    for i, level in enumerate(LEVELS):
        frame = pred.summary_frame(alpha=1 - level)
        _assert_close(fc.lower[i], frame["mean_ci_lower"])
        _assert_close(fc.upper[i], frame["mean_ci_upper"])


def _fit_glm(family_name, use_t=False):
    import statsmodels.api as sm

    rng = np.random.default_rng(17)
    train, new = _data(rng, 400), _data(rng, 25)
    X = _design(train)
    if family_name == "gaussian":
        family, link = sm.families.Gaussian(), None
        y = X @ [0.5, 1.0, -0.4] + rng.normal(scale=0.5, size=400)
    elif family_name == "binomial":
        family, link = sm.families.Binomial(), "logit"
        y = rng.binomial(1, _expit(X @ [-0.3, 0.8, -0.6]))
    else:
        family, link = sm.families.Poisson(), "log"
        y = rng.poisson(np.exp(X @ [0.2, 0.3, 0.5]))
    res = sm.GLM(y, X, family=family).fit(use_t=use_t)
    spec = _spec(
        TERMS,
        res.params,
        link=link,
        uncertainty=_uncertainty(res, residual=False, family=family_name),
    )
    return res, Model(f"glm_{family_name}", spec), new


@pytest.mark.oracle("statsmodels")
@pytest.mark.parametrize("family", ["gaussian", "binomial", "poisson"])
@pytest.mark.parametrize("use_t", [False, True])
def test_glm_means_and_intervals_equal_statsmodels(family, use_t):
    res, model, new = _fit_glm(family, use_t)

    fc = model.predict(new, levels=LEVELS)

    pred = res.get_prediction(_design(new))
    _assert_close(fc.mean, pred.predicted_mean)
    for i, level in enumerate(LEVELS):
        frame = pred.summary_frame(alpha=1 - level)
        _assert_close(fc.lower[i], frame["mean_ci_lower"])
        _assert_close(fc.upper[i], frame["mean_ci_upper"])


@pytest.mark.oracle("statsmodels")
@pytest.mark.parametrize("family", ["gaussian", "binomial", "poisson"])
def test_what_link_equals_statsmodels_linear_prediction(family):
    res, model, new = _fit_glm(family)

    fc = model.predict(new, levels=LEVELS, what="link")

    pred = res.get_prediction(_design(new), which="linear")
    _assert_close(fc.mean, pred.predicted)
    for i, level in enumerate(LEVELS):
        frame = pred.summary_frame(alpha=1 - level)
        _assert_close(fc.lower[i], frame["ci_lower"])
        _assert_close(fc.upper[i], frame["ci_upper"])


@pytest.mark.oracle("statsmodels", "pandas")
def test_a_frame_predicts_as_its_columns_and_keeps_its_index():
    import pandas as pd

    res, model, new = _fit_glm("binomial")
    frame = pd.DataFrame(new, index=pd.Index([f"r{i}" for i in range(25)], name="row"))
    frame["unused"] = "text"  # columns the model does not read are not looked at

    fc = model.predict(frame[["unused", "x2", "x1"]], levels=(0.9,))
    out = fc.frame()

    _assert_close(fc.mean, res.get_prediction(_design(new)).predicted_mean)
    assert list(out.columns) == ["mean", "lower_0.9", "upper_0.9"]
    assert out.index.equals(frame.index)
    np.testing.assert_array_equal(out["mean"].to_numpy(), fc.mean)
    np.testing.assert_array_equal(out["upper_0.9"].to_numpy(), fc.upper[0])


# --- the linear predictor and the links (core) ----------------------------------------------


@pytest.mark.core
@pytest.mark.parametrize(
    ("link", "inverse"), [(None, lambda e: e), ("identity", lambda e: e), ("logit", _expit),
                          ("log", np.exp)]
)  # fmt: skip
def test_the_mean_is_the_inverse_link_of_the_linear_predictor(link, inverse):
    terms = [
        {"name": "const", "type": "const"},
        {"name": "a", "type": "series", "series": "a"},
        {"name": "b", "type": "series", "series": "b", "lag": 0},
    ]
    model = Model("m", _spec(terms, [0.25, -0.5, 0.125], link=link))
    data = {"a": [0.0, 1.0, 2.0, -3.5], "b": np.array([1.0, 0.5, -2.0, 4.0])}

    eta = 0.25 - 0.5 * np.array(data["a"]) + 0.125 * data["b"]

    _assert_close(model.predict(data).mean, inverse(eta))
    _assert_close(model.predict(data, what="link").mean, eta)


@pytest.mark.core
def test_term_chains_transform_their_columns():
    terms = [
        {"name": "log_a", "type": "series", "series": "a", "chain": [{"op": "log"}]},
        {"name": "logit_b", "type": "series", "series": "b", "chain": [{"op": "logit"}]},
        {"name": "bc_a", "type": "series", "series": "a", "chain": [{"op": "boxcox", "lmbda": 0.5}]},
        {"name": "a", "type": "series", "series": "a", "chain": []},
    ]  # fmt: skip
    model = Model("m", _spec(terms, [1.0, 2.0, 3.0, 4.0]))
    a, b = np.array([0.5, 1.0, 4.0]), np.array([0.1, 0.5, 0.75])

    fc = model.predict({"a": a, "b": b})

    expected = np.log(a) + 2 * np.log(b / (1 - b)) + 3 * (np.sqrt(a) - 1) / 0.5 + 4 * a
    _assert_close(fc.mean, expected)


@pytest.mark.core
def test_the_design_examples_check_is_reproduced():
    entry = example("design-example")["models"][1]  # churn: a logit link, uncertainty null
    model = Model.from_dict(entry)
    (check,) = entry["checks"]

    fc = model.predict(check["input"])

    assert fc.mean.shape == (1,)
    # The file stores the exact mean (#49 item 14): equal to the check's tolerance, 1e-10.
    assert fc.mean[0] == pytest.approx(check["mean"], rel=1e-10, abs=1e-10)
    assert fc.mean[0] == check["mean"]
    assert fc.mean[0] == pytest.approx(_expit(-1.12 - 0.034 * 12), rel=1e-15)


@pytest.mark.core
def test_a_constant_model_predicts_one_row_per_row_of_the_data():
    model = Model("c", _spec([{"name": "const", "type": "const"}], [2.5]))

    assert model.predict({}).mean.tolist() == [2.5]
    assert model.predict({"other": [1, 2, 3]}).mean.tolist() == [2.5, 2.5, 2.5]


@pytest.mark.core
def test_scalars_are_one_row_and_lists_and_tuples_are_columns():
    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))

    assert model.predict({"x1": 3}).mean.tolist() == [7.0]
    assert model.predict({"x1": (1, 2)}).mean.tolist() == [3.0, 5.0]
    assert model.predict({"x1": np.float32(0.5)}).mean.tolist() == [2.0]
    assert model.predict({"x1": [True, False]}).mean.tolist() == [3.0, 1.0]


# --- intervals (core) ---------------------------------------------------------------------


def _uncertain(dist="normal", *, residual_sd=None, link=None, matrix=None) -> Model:
    unc = {
        "covariance": {"type": "nonrobust", "matrix": matrix or [[0.04, 0.01], [0.01, 0.09]]},
        "dist": dist,
    }
    if residual_sd is not None:
        unc["residual_sd"] = residual_sd
    if dist == "t":
        unc["df"] = 12.5
    return Model("u", _spec(TERMS[:2], [1.0, 0.5], link=link, uncertainty=unc))


@pytest.mark.core
@pytest.mark.parametrize("dist", ["normal", "t"])
@pytest.mark.parametrize("link", ["identity", "logit", "log"])
def test_intervals_are_the_quantile_times_the_standard_error_on_the_link_scale(dist, link):
    from dazmodel._quantile import normal_quantile, t_quantile

    model = _uncertain(dist, residual_sd=0.7, link=link)
    x = np.array([-1.0, 0.0, 2.5])

    fc = model.predict({"x1": x}, levels=LEVELS, what="link")

    eta = 1.0 + 0.5 * x
    var = 0.04 + 2 * 0.01 * x + 0.09 * x**2 + (0.49 if link == "identity" else 0.0)
    for i, level in enumerate(LEVELS):
        p = (1 + level) / 2
        q = normal_quantile(p) if dist == "normal" else t_quantile(p, 12.5)
        _assert_close(fc.lower[i], eta - q * np.sqrt(var))
        _assert_close(fc.upper[i], eta + q * np.sqrt(var))
    inverse = {"identity": lambda e: e, "logit": _expit, "log": np.exp}[link]
    mean = model.predict({"x1": x}, levels=LEVELS)
    _assert_close(mean.lower, inverse(fc.lower))
    _assert_close(mean.upper, inverse(fc.upper))


@pytest.mark.core
def test_the_default_levels_are_80_and_95_percent():
    fc = _uncertain().predict({"x1": [0.0, 1.0]})

    assert fc.levels == (0.8, 0.95)
    assert fc.lower.shape == fc.upper.shape == (2, 2)
    assert np.all(fc.lower[1] < fc.lower[0]) and np.all(fc.upper[1] > fc.upper[0])


@pytest.mark.core
def test_one_level_may_be_given_as_a_number_and_order_is_kept():
    model = _uncertain()

    assert model.predict({"x1": [1.0]}, levels=0.9).levels == (0.9,)
    assert model.predict({"x1": [1.0]}, levels=[0.99, 0.5]).levels == (0.99, 0.5)
    assert model.predict({"x1": [1.0]}, levels=np.array([0.9])).levels == (0.9,)


@pytest.mark.core
def test_no_levels_gives_no_bounds():
    fc = _uncertain().predict({"x1": [1.0]}, levels=())

    assert fc.levels == () and fc.lower is None and fc.upper is None


@pytest.mark.core
def test_the_mean_does_not_depend_on_levels():
    model = _uncertain("t", residual_sd=0.3)
    data = {"x1": np.linspace(-2, 2, 7)}

    means = [model.predict(data, levels=lv).mean for lv in (None, (), 0.5, (0.8, 0.99, 0.6))]

    for mean in means[1:]:
        np.testing.assert_array_equal(mean, means[0])


@pytest.mark.core
def test_a_model_without_uncertainty_has_no_bounds_by_default():
    for uncertainty in ("null", "absent"):
        model = Model.from_dict(example("design-example")["models"][1])  # uncertainty: null
        if uncertainty == "absent":
            spec = model.to_dict()["spec"]
            del spec["uncertainty"]
            model = Model("churn", spec)

        fc = model.predict({"tenure": [1, 24]})

        assert fc.levels == () and fc.lower is None and fc.upper is None
        assert model.predict({"tenure": [1, 24]}, levels=()).lower is None


@pytest.mark.core
@pytest.mark.parametrize("levels", [0.95, (0.8, 0.95)])
def test_a_model_without_uncertainty_refuses_levels(levels):
    model = Model.from_dict(example("design-example")["models"][1])

    with pytest.raises(InputError, match="no intervals"):
        model.predict({"tenure": [1]}, levels=levels)


@pytest.mark.core
@pytest.mark.parametrize(
    "levels",
    [0, 1, 1.5, -0.2, math.nan, math.inf, True, "0.9", [0.9, 0.9], [0.8, None], [[0.9]],
     np.array(True), object()],
)  # fmt: skip
def test_levels_outside_zero_and_one_or_repeated_are_refused(levels):
    with pytest.raises(InputError, match="level"):
        _uncertain().predict({"x1": [1.0]}, levels=levels)


@pytest.mark.core
def test_a_zero_dimensional_array_is_one_level_as_a_scalar_is_issue_75_item_7():
    model = _uncertain()
    data = {"x1": [0.0, 1.0]}

    for level in (np.array(0.9), np.float64(0.9), np.array([0.9])):
        fc = model.predict(data, levels=level)
        assert fc.levels == (0.9,)
        np.testing.assert_array_equal(fc.lower, model.predict(data, levels=0.9).lower)


@pytest.mark.core
@pytest.mark.parametrize("level", [
    np.float32(0.95), np.array(0.95, dtype=np.float32), np.float16(0.5),
    pytest.param(np.longdouble(0.5), marks=pytest.mark.skipif(
        np.dtype(np.longdouble) == np.float64, reason="long double is binary64 here (Windows, arm64)")),
])  # fmt: skip
def test_a_level_that_is_not_binary64_is_refused_naming_its_value_issue_75_item_7(level):
    # np.float32(0.95) is 0.949999988079071 as a double, which would name the columns
    # (lower_0.949999988079071); it is refused rather than rounded (design §8.5).
    scalar = level[()] if isinstance(level, np.ndarray) else level
    with pytest.raises(InputError) as caught:
        _uncertain().predict({"x1": [1.0]}, levels=level)

    assert str(caught.value) == (
        f"a level is a binary64 number, not a {scalar.dtype}: {scalar!r} is "
        f"{float(scalar)!r} as one, so pass the level as a float"
    )
    for levels in ([level], (0.8, scalar)):
        with pytest.raises(InputError, match="binary64"):
            _uncertain().predict({"x1": [1.0]}, levels=levels)


@pytest.mark.core
@pytest.mark.parametrize("level", [0.9999999999999999, 1 - 2**-53])
def test_a_level_whose_quantile_rounds_to_1_is_an_input_error_issue_49_item_7(level):
    # 1 - (1 - level) / 2, the two-sided quantile's probability, is 1.0 in binary64 for
    # 1 - 2^-53 (and its spellings); the level below it, 1 - 2^-52, still scores.
    assert 1.0 - (1.0 - level) / 2.0 == 1.0
    for model in (_uncertain(), _uncertain("t")):
        with pytest.raises(InputError) as caught:
            model.predict({"x1": [1.0]}, levels=(0.8, level))
        assert str(caught.value) == (
            f"the level {level!r} is too close to 1: its interval's quantile, at "
            "1 - (1 - level) / 2, rounds to 1 in binary64"
        )
    below = 1 - 2**-52
    assert 1.0 - (1.0 - below) / 2.0 < 1.0
    assert np.isfinite(_uncertain().predict({"x1": [1.0]}, levels=below).upper).all()


@pytest.mark.core
def test_a_covariance_that_is_not_positive_semidefinite_is_refused_at_the_row():
    model = _uncertain(matrix=[[0.01, 0.0], [0.0, -1.0]])

    assert model.predict({"x1": [0.0]}, levels=0.9).lower is not None
    with pytest.raises(InputError, match="negative") as caught:
        model.predict({"x1": [0.0, 0.5]}, levels=0.9)
    assert "position 1" in str(caught.value)


def _two_series(matrix, residual_sd=None) -> Model:
    unc = {"covariance": {"type": "nonrobust", "matrix": matrix}, "dist": "normal"}
    if residual_sd is not None:
        unc["residual_sd"] = residual_sd
    terms = [{"name": n, "type": "series", "series": n} for n in ("a", "b")]
    return Model("v", _spec(terms, [1.0, 1.0], uncertainty=unc))


@pytest.mark.core
def test_the_variance_rounding_tolerance_is_the_designs_1e_12_issue_49_item_1():
    from dazmodel._limits import VARIANCE

    assert VARIANCE == 1e-12


@pytest.mark.core
@pytest.mark.parametrize(("k", "scores"), [(0.99, True), (1.0, True), (1.01, False)])
def test_a_variance_negative_within_rounding_is_zero_issue_49_item_1(k, scores):
    # Σ = [[1, -c], [-c, 1]] at x = (1, 1): x'Σx = 2 (1 - c) exactly, |x|'|Σ||x| = 2 (1 + c).
    # c - 1 = δ puts x'Σx at -k · 1e-12 · |x|'|Σ||x| (design §8.5): within rounding up to k = 1.
    delta = 2 * k * 1e-12 / (1 - k * 1e-12)
    c = 1 + delta
    quadratic, scale = 2 * (1 - c), 2 * (1 + c)
    assert (quadratic >= -1e-12 * scale) is scores  # the straddle, written out
    model = _two_series([[1.0, -c], [-c, 1.0]])
    data = {"a": [0.0, 1.0], "b": [1.0, 1.0]}

    if scores:
        fc = model.predict(data, levels=0.9)
        assert fc.lower[0][1] == fc.upper[0][1] == fc.mean[1] == 2.0  # se 0 at the second row
    else:
        with pytest.raises(InputError) as caught:
            model.predict(data, levels=0.9)
        assert str(caught.value) == (
            f"the prediction variance is negative ({quadratic!r}) at position 1: the stored "
            "covariance matrix is not positive semi-definite, past rounding, in that direction"
        )


@pytest.mark.core
def test_the_reviews_rows_along_a_null_direction_score_issue_49_item_1():
    # The stored doubles are positive definite (determinant +5.2e-20); x'Σx along (3, -1) is
    # 0 to rounding, and below 0 at 232 of these 2,000 rows on main.
    model = _two_series([[0.01, 0.03], [0.03, 0.09]])
    t = np.linspace(-50.0, 50.0, 2000)
    data = {"a": 3 * t, "b": -t}

    fc = model.predict(data, levels=0.95)
    quadratic = 0.01 * 9 * t**2 - 2 * 0.03 * 3 * t**2 + 0.09 * t**2  # 0 exactly

    np.testing.assert_allclose(fc.upper[0] - fc.mean, 0.0, atol=1e-5)  # sqrt of rounding
    assert np.all(quadratic == 0.0)
    np.testing.assert_array_equal(fc.mean, model.predict(data, levels=()).mean)


@pytest.mark.core
def test_a_variance_negative_within_rounding_with_a_residual_is_the_residuals_issue_49_item_1():
    # Only a row whose total is negative changes: x'Σx is 0 there, the variance s².
    c = 1 + 2e-12
    model = _two_series([[1.0, -c], [-c, 1.0]], residual_sd=1e-7)
    data = {"a": [1.0, 1.0], "b": [1.0, 0.0]}
    fc = model.predict(data, levels=0.5)
    from dazmodel._quantile import normal_quantile

    half = fc.upper[0] - fc.mean
    assert 2 * (1 - c) + 1e-14 < 0  # the first row's total, negative
    assert half[0] == pytest.approx(normal_quantile(0.75) * 1e-7, rel=1e-15)
    assert half[1] == pytest.approx(normal_quantile(0.75) * math.sqrt(1 + 1e-14), rel=1e-15)


# --- refusals (core) ----------------------------------------------------------------------


@pytest.mark.core
def test_a_missing_column_is_refused_naming_the_series():
    model = Model("m", _spec(TERMS, [1.0, 2.0, 3.0]))

    with pytest.raises(InputError, match="'x2'") as caught:
        model.predict({"x1": [1.0]})
    assert caught.value.series == "x2" and caught.value.period is None


@pytest.mark.core
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_non_finite_input_is_refused_naming_the_series_and_the_row(bad):
    model = Model("m", _spec(TERMS, [1.0, 2.0, 3.0]))

    with pytest.raises(InputError, match="position 2") as caught:
        model.predict({"x1": [1.0, 2.0, 3.0], "x2": [1.0, 1.0, bad]})
    assert caught.value.series == "x2"


@pytest.mark.core
@pytest.mark.parametrize(
    "column",
    [
        np.ma.masked_equal([1.0, -999.0, 3.0], -999.0),
        np.ma.masked_array([1, 2, 3], mask=[False, True, False]),
        np.ma.masked_array([True, False, True], mask=[False, True, False]),
    ],
    ids=["floats", "integers", "booleans"],
)
def test_a_masked_entry_is_refused_as_missing_naming_the_series_and_row_issue_43(column):
    """A masked entry is missing (§8.1), never the data under the mask (#43)."""
    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))

    with pytest.raises(InputError, match=r"not finite.*position 1") as caught:
        model.predict({"x1": column})
    assert caught.value.series == "x1" and caught.value.period is None
    with pytest.raises(InputError, match="position 0") as caught:
        model.predict({"x1": np.ma.masked})
    assert caught.value.series == "x1"


@pytest.mark.core
def test_a_masked_array_with_no_masked_entry_scores_as_its_data_issue_43():
    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))
    column = np.ma.masked_array([1.0, -999.0, 3.0], mask=False)

    np.testing.assert_array_equal(model.predict({"x1": column}).mean, [3.0, -1997.0, 7.0])


@pytest.mark.core
def test_a_masked_entry_is_missing_in_a_chains_input_too_issue_43():
    """The transformations' own arrays (§6): a masked value is refused, not read."""
    chain = dm.parse_chain("diff(lag=1)")

    with pytest.raises(InputError, match="not finite") as caught:
        chain.forward(
            np.ma.masked_equal([1.0, -999.0, 3.0], -999.0), series="x", periods=["a", "b", "c"]
        )
    assert (caught.value.series, caught.value.period) == ("x", "b")
    with pytest.raises(InputError, match="not finite"):
        chain.inverse(np.ma.masked_array([1.0, 2.0], mask=[True, False]), [0.0])


@pytest.mark.core
def test_a_value_outside_a_chains_domain_is_refused_naming_the_series():
    model = Model("m", _spec(TERMS, [1.0, 2.0, 3.0]))

    with pytest.raises(InputError, match="log is not defined") as caught:
        model.predict({"x1": [1.0, 2.0], "x2": [1.0, -1.0]})
    assert caught.value.series == "x2"


@pytest.mark.core
@pytest.mark.parametrize(
    ("value", "words"),
    [
        (["1.5", "2"], "numbers"),
        ([None, 1.0], "numbers"),
        ([[1.0, 2.0]], "one column"),
        ([1.0, [2.0, 3.0]], "numbers"),
    ],
)
def test_a_column_that_is_not_numbers_is_refused(value, words):
    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))

    with pytest.raises(InputError, match=words) as caught:
        model.predict({"x1": value})
    assert caught.value.series == "x1"


@pytest.mark.core
def test_columns_of_different_lengths_are_refused():
    model = Model("m", _spec(TERMS, [1.0, 2.0, 3.0]))

    with pytest.raises(InputError, match="rows"):
        model.predict({"x1": [1.0, 2.0], "x2": [1.0, 2.0, 3.0]})
    with pytest.raises(InputError, match="rows"):
        Model("c", _spec(TERMS[:1], [1.0])).predict({"a": [1, 2], "b": [1, 2, 3]})


@pytest.mark.core
def test_a_mean_that_overflows_is_refused_at_its_row():
    model = Model("m", _spec(TERMS[:2], [0.0, 1.0], link="log"))

    with pytest.raises(InputError, match="position 1"):
        model.predict({"x1": [1.0, 800.0]})


@pytest.mark.core
@pytest.mark.parametrize(
    ("model", "data", "words"),
    [
        # x @ estimates overflows in the matmul
        (Model("m", _spec(TERMS[:2], [0.0, 1e300])), {"x1": [1.0, 1e10]}, "linear predictor"),
        # x'Σx overflows in the product with the covariance
        (_uncertain(matrix=[[1e300, 0.0], [0.0, 1e300]]), {"x1": [1.0, 1e10]}, "bound"),
        # the predictor plus the interval's half width overflows
        (_uncertain(matrix=[[0.0, 0.0], [0.0, 1e-300]]), {"x1": [1.0, 1.7e308]}, "bound"),
    ],
    ids=["predictor", "variance", "bound"],
)
def test_an_overflow_raises_only_the_input_error_14(model, data, words):
    """NumPy's overflow RuntimeWarning does not escape before the InputError (#14)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(InputError, match=f"{words}.*position 1"):
            model.predict(data, levels=0.95 if "uncertainty" in model.spec else None)


@pytest.mark.core
@pytest.mark.parametrize("data", [[1.0, 2.0], "x1", 3.0, None])
def test_data_must_be_a_frame_or_a_mapping(data):
    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))

    with pytest.raises(TypeError, match="mapping"):
        model.predict(data)


@pytest.mark.core
@pytest.mark.parametrize("what", ["response", "", None, "LINK"])
def test_what_is_mean_or_link(what):
    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))

    with pytest.raises(ValueError, match="what"):
        model.predict({"x1": [1.0]}, what=what)


@pytest.mark.core
def test_a_model_with_ar_errors_is_not_scored_yet():
    spec = _spec(TERMS[:2], [1.0, 2.0])
    spec["errors"] = {"ar": [0.5]}

    with pytest.raises(UnsupportedError, match=r"does not score yet"):
        Model("m", spec).predict({"x1": [1.0]})


@pytest.mark.core
def test_a_model_with_a_time_layer_takes_scenarios_not_flat_columns():
    model = Model.from_dict(example("design-example")["models"][0])

    with pytest.raises(TypeError, match="scenario"):
        model.predict({"unemployment": [4.0], "hpi": [190.0]})


# --- Prediction (core) --------------------------------------------------------------------


@pytest.mark.core
def test_prediction_from_a_mapping_of_arrays_works_without_pandas(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)  # `import pandas` now raises ImportError
    model = _uncertain(residual_sd=0.5)

    fc = model.predict({"x1": np.array([0.0, 1.0, 2.0])}, levels=0.9)

    _assert_close(fc.mean, [1.0, 1.5, 2.0])
    assert fc.lower.shape == (1, 3)
    with pytest.raises(ImportError) as caught:
        fc.frame()
    # Mutation testing (v0.2.0, #86): the whole message, not a part of it.
    assert str(caught.value) == (
        "Prediction.frame() needs pandas, which is not installed; "
        "install it with `pip install dazmodel[pandas]`"
    )


@pytest.mark.core
def test_a_prediction_holds_read_only_arrays_and_no_origin():
    fc = _uncertain().predict({"x1": [0.0, 1.0]}, levels=(0.8,))

    assert isinstance(fc, Prediction)
    assert fc.origin is None and fc.notes == ()
    for array in (fc.mean, fc.lower, fc.upper):
        assert isinstance(array, np.ndarray) and array.dtype == np.float64
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1.0
    with pytest.raises(AttributeError, match=r"^a Prediction is immutable; 'mean' cannot be set$"):
        fc.mean = np.zeros(2)


@pytest.mark.core
def test_a_prediction_survives_pickle_and_copy():
    import copy
    import pickle

    fc = _uncertain().predict({"x1": [0.0, 1.0]}, levels=(0.8,))

    for other in (pickle.loads(pickle.dumps(fc)), copy.copy(fc), copy.deepcopy(fc)):
        assert other.to_dict() == fc.to_dict()
        assert not other.mean.flags.writeable and not other.lower.flags.writeable


@pytest.mark.core
def test_rebuilt_keeps_the_notes_and_the_index_through_pickle():
    # Mutation testing (v0.2.0, #86): to_dict holds neither the index nor, here, a note.
    import pickle

    fc = Prediction([1.0, 2.0], notes=["a note"], index=("a", "b"))

    other = pickle.loads(pickle.dumps(fc))

    assert other.notes == ("a note",)
    assert other._index == ("a", "b")


@pytest.mark.core
def test_to_dict_is_plain_json():
    fc = _uncertain().predict({"x1": [0.0, 1.0]}, levels=(0.8, 0.95))

    out = fc.to_dict()

    assert json.loads(json.dumps(out)) == out
    assert list(out) == [
        "mean", "levels", "lower", "upper", "origin", "notes", "scenario", "period", "model",
    ]  # fmt: skip
    assert out["mean"] == fc.mean.tolist()
    assert out["lower"] == fc.lower.tolist() and out["levels"] == [0.8, 0.95]
    assert out["upper"] == fc.upper.tolist()  # Mutation testing (v0.2.0, #86)
    assert out["origin"] is None and out["notes"] == []
    assert out["scenario"] is None and out["period"] is None
    assert out["model"] is None and fc.model is None  # outside a segmented set (#87)
    no_bounds = Model.from_dict(example("design-example")["models"][1]).predict({"tenure": 3})
    assert no_bounds.to_dict()["lower"] is None


@pytest.mark.core
def test_the_repr_gives_rows_and_levels():
    fc = _uncertain().predict({"x1": [0.0, 1.0]}, levels=(0.8,))

    assert repr(fc) == "Prediction(rows=2, levels=(0.8,))"


@pytest.mark.core
def test_prediction_is_exported():
    assert dm.Prediction is Prediction
    assert "Prediction" in dm.__all__


@pytest.mark.oracle("pandas")
def test_frame_without_an_input_frame_has_a_range_index():
    import pandas as pd

    fc = _uncertain().predict({"x1": [0.0, 1.0, 2.0]}, levels=(0.8, 0.95))

    out = fc.frame()

    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["mean", "lower_0.8", "upper_0.8", "lower_0.95", "upper_0.95"]
    assert out.index.equals(pd.RangeIndex(3))
    np.testing.assert_array_equal(out["lower_0.95"].to_numpy(), fc.lower[1])
    assert list(Model("c", _spec(TERMS[:1], [1.0])).predict({}).frame().columns) == ["mean"]


@pytest.mark.oracle("pandas")
def test_a_frame_with_a_missing_value_or_text_is_refused():
    import pandas as pd

    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))
    nullable = pd.DataFrame({"x1": pd.array([1.0, None], dtype="Float64")})
    text = pd.DataFrame({"x1": ["1", "2"]})
    twice = pd.DataFrame([[1.0, 2.0]], columns=["x1", "x1"])

    with pytest.raises(InputError, match="position 1") as caught:
        model.predict(nullable)
    assert caught.value.series == "x1"
    with pytest.raises(InputError, match="numbers"):
        model.predict(text)
    with pytest.raises(InputError, match="two columns"):
        model.predict(twice)
    assert model.predict(pd.DataFrame({"x1": pd.array([1, 2], dtype="Int64")})).mean.tolist() == [
        3.0,
        5.0,
    ]
    assert Model("c", _spec(TERMS[:1], [1.0])).predict(pd.DataFrame(index=range(4))).mean.size == 4


@pytest.mark.core
def test_a_boolean_column_is_a_0_1_indicator_and_a_json_true_is_refused_issue_74():
    # Decided (design §8.1): a boolean column of the caller's data is the indicator 1/0, as
    # pandas' get_dummies returns it; a JSON `true` in a file (a check's input) stays refused.
    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))

    for column in ([True, False], np.array([True, False]), np.array([1, 0], dtype=bool)):
        assert model.predict({"x1": column}).mean.tolist() == [3.0, 1.0]
    assert model.predict({"x1": True}).mean.tolist() == [3.0]
    doc = {"schema": "dazmodel/1",
           "models": [dict(model.to_dict(), checks=[{"input": {"x1": [True]}, "mean": [3.0]}])]}  # fmt: skip
    with pytest.raises(dm.ValidationError) as caught:
        dm.ModelSet.from_dict(doc)
    assert [p for p, _ in caught.value.problems] == ["/models/0/checks/0/input/x1/0"]


@pytest.mark.oracle("pandas")
def test_get_dummies_columns_score_as_their_0_1_values_issue_74():
    import pandas as pd

    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))
    dummies = pd.get_dummies(pd.Series(["a", "x1", "x1"]))
    assert dummies["x1"].dtype == bool

    assert model.predict(dummies).mean.tolist() == [1.0, 3.0, 3.0]
    nullable = pd.DataFrame({"x1": pd.array([True, None], dtype="boolean")})
    with pytest.raises(InputError, match="position 1"):
        model.predict(nullable)


MULTIINDEX = (
    "the frame's columns have 2 levels (a MultiIndex), and a series is named by one string: "
    "flatten them, such as frame.columns = ['_'.join(c) for c in frame.columns]"
)


@pytest.mark.oracle("pandas")
def test_a_frame_with_multiindex_columns_is_refused_as_such_issue_75_item_3():
    import pandas as pd

    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))
    df = pd.DataFrame([[1.0, 2.0]], columns=pd.MultiIndex.from_tuples([("x1", "a"), ("x1", "b")]))

    with pytest.raises(InputError) as caught:
        model.predict(df)
    assert str(caught.value) == MULTIINDEX
    one = pd.DataFrame([[1.0]], columns=pd.MultiIndex.from_tuples([("x1", "a")]))
    with pytest.raises(InputError, match="MultiIndex"):
        model.predict(one)
    one.columns = ["_".join(c) for c in one.columns]
    with pytest.raises(InputError, match="no column 'x1'"):
        model.predict(one)


@pytest.mark.core
@pytest.mark.parametrize("big", [2**64, -(2**63) - 1, 10**30])
def test_an_integer_past_64_bits_is_named_not_called_an_object_issue_75_item_9(big):
    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))

    with pytest.raises(InputError) as caught:
        model.predict({"x1": [1, big]})

    assert str(caught.value) == (
        f"column 'x1' holds the integer {big}, past 64 bits, which NumPy holds only as an "
        "object: give the column as floats"
    )
    assert caught.value.series == "x1"
    assert model.predict({"x1": [1, 2**64 - 1]}).mean[1] == 1.0 + 2.0 * float(2**64 - 1)
    with pytest.raises(InputError, match=r"does not hold numbers \(found dtype object\)"):
        model.predict({"x1": [1, None]})


@pytest.mark.core
def test_a_prediction_built_by_hand_is_checked():
    fc = Prediction(
        [1.0, 2.0], levels=[0.9], lower=[[0.5, 1.5]], upper=[[1.5, 2.5]], origin="2025Q4"
    )

    assert fc.levels == (0.9,) and fc.origin == "2025Q4" and fc.lower.shape == (1, 2)
    with pytest.raises(ValueError, match="1-dimensional"):
        Prediction([[1.0]])
    with pytest.raises(ValueError, match="exactly when"):
        Prediction([1.0], levels=[0.9])
    with pytest.raises(ValueError, match="exactly when"):
        Prediction([1.0], lower=[[0.0]], upper=[[2.0]])
    with pytest.raises(ValueError, match="shape"):
        Prediction([1.0], levels=[0.9], lower=[[0.0, 1.0]], upper=[[2.0, 3.0]])


@pytest.mark.core
@pytest.mark.parametrize(
    ("levels", "message"),
    [
        ([0.9, 0.9], "the level 0.9 is asked for twice"),
        ([1.5, 0.9], "a level is strictly between 0 and 1, not 1.5"),
        ([0.0, 0.9], "a level is strictly between 0 and 1, not 0.0"),
        ([math.nan, 0.9], "a level is strictly between 0 and 1, not nan"),
        ([True, 0.9], "a level is a number between 0 and 1, not True"),
        (["0.9", 0.8], "a level is a number between 0 and 1, not '0.9'"),
        ([np.float32(0.9), 0.8], "a level is a binary64 number, not a float32"),
        ([0.9999999999999999, 0.8], "the level 0.9999999999999999 is too close to 1"),
        (0.9, "levels is a sequence of levels, not 0.9"),
        ("0.9", "levels is a sequence of levels, not '0.9'"),
    ],
)
def test_a_prediction_built_by_hand_checks_its_levels_as_predict_does_issue_73(levels, message):
    # The constructor shares `Model.predict`'s checks (design §8.5), so that a pair of
    # bounds is never dropped from `frame()` by a repeated level.
    bounds = {"lower": [[0.0], [0.0]], "upper": [[2.0], [2.0]]}

    with pytest.raises(InputError) as caught:
        Prediction([1.0], levels=levels, **bounds)

    assert str(caught.value).startswith(message)


@pytest.mark.core
def test_a_prediction_built_by_hand_needs_one_index_label_per_row_issue_73():
    assert Prediction([1.0, 2.0], index=["a", "b"]).to_dict()["mean"] == [1.0, 2.0]
    for index, have in ((["a"], 1), (["a", "b", "c"], 3), ([], 0)):
        with pytest.raises(InputError) as caught:
            Prediction([1.0, 2.0], index=index)
        assert str(caught.value) == f"index needs one label per row (2), and it has {have}"
    with pytest.raises(InputError, match="index is a sequence of row labels, not a int"):
        Prediction([1.0, 2.0], index=3)


@pytest.mark.core
@pytest.mark.parametrize(
    ("model", "message"),
    [
        (["a"], "model needs one name per row (2), and it has 1"),
        (["a", "b", "c"], "model needs one name per row (2), and it has 3"),
        ("ab", "model is a sequence of model names, one per row, not 'ab'"),
        (b"ab", "model is a sequence of model names, one per row, not b'ab'"),
        (3, "model is a sequence of model names, one per row, not 3"),
        (["a", 1], "model holds model names, which are strings, not 1"),
        (["a", None], "model holds model names, which are strings, not None"),
        ([b"a", "b"], "model holds model names, which are strings, not b'a'"),
    ],
)
def test_a_prediction_built_by_hand_checks_its_model_names_issue_87(model, message):
    with pytest.raises(InputError) as caught:
        Prediction([1.0, 2.0], model=model)

    assert str(caught.value) == message


@pytest.mark.core
def test_a_prediction_keeps_one_plain_model_name_per_row_through_pickle_issue_87():
    import enum
    import pickle

    class Name(str, enum.Enum):  # noqa: UP042 - str() is not its value (#54)
        SME = "sme"

    fc = Prediction([1.0, 2.0], model=iter([Name.SME, np.str_("retail")]))

    assert fc.model == ("sme", "retail") and all(type(n) is str for n in fc.model)
    assert pickle.loads(pickle.dumps(fc)).model == ("sme", "retail")
    assert fc.to_dict()["model"] == ["sme", "retail"]
    assert Prediction([], model=[]).model == ()
    with pytest.raises(AttributeError, match="immutable"):
        fc.model = None


@pytest.mark.oracle("pandas")
def test_a_prediction_with_model_names_frames_them_before_the_mean_issue_87():
    fc = Prediction([1.0, 2.0], levels=[0.9], lower=[[0.5, 1.5]], upper=[[1.5, 2.5]],
                    model=["sme", "retail"], scenario=["s", "s"], period=["2026Q1", "2026Q2"])  # fmt: skip

    out = fc.frame()

    assert list(out.columns) == ["scenario", "period", "model", "mean", "lower_0.9", "upper_0.9"]
    assert out["model"].tolist() == ["sme", "retail"]


@pytest.mark.oracle("pandas")
def test_a_prediction_built_by_hand_with_a_pandas_index_frames_it_issue_73():
    import pandas as pd

    index = pd.Index(["a", "b"], name="customer")
    out = Prediction([1.0, 2.0], index=index).frame()

    assert out.index.equals(index)
    with pytest.raises(InputError, match="one label per row"):
        Prediction([1.0, 2.0, 3.0], index=index)


@pytest.mark.core
def test_a_prediction_attribute_cannot_be_deleted_issue_75_item_6():
    fc = Prediction([1.0, 2.0])

    for name in ("_mean", "mean", "_levels", "anything"):
        with pytest.raises(AttributeError, match=f"a Prediction is immutable; {name!r} cannot be"):
            delattr(fc, name)
    assert fc.mean.tolist() == [1.0, 2.0]


@pytest.mark.core
@pytest.mark.parametrize("wrong", ["lower", "upper"])
def test_a_prediction_with_one_bound_of_the_wrong_shape_is_refused_issue_48(wrong):
    bounds = {"lower": [[0.5, 1.5]], "upper": [[1.5, 2.5]]}
    bounds[wrong] = [[0.5, 1.5, 2.5]]

    with pytest.raises(ValueError, match=r"lower and upper must have shape \(1, 2\)"):
        Prediction([1.0, 2.0], levels=[0.9], **bounds)


@pytest.mark.core
@pytest.mark.parametrize(
    ("column", "dtype"),
    [
        (np.ma.masked_array(["a", "b"], mask=[False, True]), "<U1"),
        (np.ma.masked_array(np.array([1, "a"], dtype=object), mask=[True, False]), "object"),
    ],
    ids=["text", "objects"],
)
def test_a_masked_column_that_does_not_hold_numbers_is_refused_as_such_issue_79(column, dtype):
    """Its fill values are kept, and refused as text, not as missing entries (#43, #79)."""
    model = Model("m", _spec(TERMS[:2], [1.0, 2.0]))

    with pytest.raises(InputError) as caught:
        model.predict({"x1": column})

    assert str(caught.value) == f"column 'x1' does not hold numbers (found dtype {dtype})"
    assert (caught.value.series, caught.value.period) == ("x1", None)
