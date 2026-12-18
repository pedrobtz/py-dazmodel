"""`Model.estimates` and `ModelSet.estimates` (design §9, #84): the coefficient table from a file.

The oracle is statsmodels: for every exported form (OLS, WLS, GLS, GLM per
family, Logit, Poisson) under every covariance the format holds (nonrobust,
HC0 to HC3, HAC) and `use_t` both ways, the table equals the results'
`params` and `bse` bit for bit, `tvalues` to a relative 1e-15, `pvalues` to
a relative 1e-12 (the tails are `dazmodel._quantile`'s, scipy's in
statsmodels) and `conf_int(alpha)` to 1e-12 of |estimate| + q · std_error
(the quantile's own 1e-12). A scikit-learn export carries the estimates
alone.

The `core` tests need no oracle: a file loaded from JSON gives a table
whose numbers were computed apart (scipy and mpmath, pasted as literals),
the zero, negative and absent variances give what design §9 settles, the
level is refused as `predict` refuses it, and the rows are plain values in
`spec.terms` order.
"""

import math
import re

import numpy as np
import pytest

import dazmodel as dm
from dazmodel import InputError
from dazmodel._estimates import COLUMNS

FORMS = ["OLS", "WLS", "GLS", "GLM-gaussian", "GLM-binomial", "GLM-poisson", "Logit", "Poisson"]
COVARIANCES = ["nonrobust", "HC0", "HC1", "HC2", "HC3", "HAC"]
LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99, 0.999)


def _fit(form, cov_type, use_t):
    """A statsmodels fit of `form` with `cov_type` and `use_t`, on 300 rows of three terms."""
    import pandas as pd
    import statsmodels.api as sm

    rng = np.random.default_rng(20261218)
    n = 300
    X = pd.DataFrame({"const": 1.0, "x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    eta = X.to_numpy() @ np.array([0.4, 0.8, -0.05])  # x2's p-value is not tiny
    linear = pd.Series(eta + rng.normal(size=n) * (1 + 0.3 * np.abs(X["x1"])), name="y")
    binary = pd.Series(rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float), name="y")
    counts = pd.Series(rng.poisson(np.exp(eta)).astype(float), name="y")
    model = {
        "OLS": lambda: sm.OLS(linear, X),
        "WLS": lambda: sm.WLS(linear, X, weights=1 + X["x1"] ** 2),
        "GLS": lambda: sm.GLS(linear, X, sigma=np.diag(1 + X["x1"] ** 2)),
        "GLM-gaussian": lambda: sm.GLM(linear, X, family=sm.families.Gaussian()),
        "GLM-binomial": lambda: sm.GLM(binary, X, family=sm.families.Binomial()),
        "GLM-poisson": lambda: sm.GLM(counts, X, family=sm.families.Poisson()),
        "Logit": lambda: sm.Logit(binary, X),
        "Poisson": lambda: sm.Poisson(counts, X),
    }[form]()
    kwargs = {"cov_type": cov_type, "use_t": use_t}
    if cov_type == "HAC":
        kwargs["cov_kwds"] = {"maxlags": 4}
    if form in ("Logit", "Poisson"):
        kwargs["disp"] = 0
    return model.fit(**kwargs)


def _column(rows, key):
    return np.array([row[key] for row in rows], dtype=float)


# --- against statsmodels ----------------------------------------------------------------------


@pytest.mark.oracle("statsmodels", "pandas")
@pytest.mark.parametrize("use_t", [True, False], ids=["t", "normal"])
@pytest.mark.parametrize("cov_type", COVARIANCES)
@pytest.mark.parametrize("form", FORMS)
def test_the_table_is_statsmodels_params_bse_tvalues_pvalues_and_conf_int(form, cov_type, use_t):
    res = _fit(form, cov_type, use_t)
    m = dm.ModelSet.from_dict(dm.ModelSet([dm.from_statsmodels(res)]).to_dict())[0]  # as loaded

    for level in LEVELS:
        rows = m.estimates(level)

        assert [row["term"] for row in rows] == list(res.params.index)
        np.testing.assert_array_equal(_column(rows, "estimate"), res.params)
        np.testing.assert_array_equal(_column(rows, "std_error"), res.bse)
        np.testing.assert_allclose(_column(rows, "statistic"), res.tvalues, rtol=1e-15, atol=0)
        np.testing.assert_allclose(_column(rows, "p_value"), res.pvalues, rtol=1e-12, atol=0)
        ci = res.conf_int(alpha=1 - level).to_numpy()
        half = ci[:, 1] - res.params.to_numpy()
        scale = 1e-12 * (np.abs(res.params.to_numpy()) + np.abs(half))
        assert np.all(np.abs(_column(rows, "conf_low") - ci[:, 0]) <= scale), level
        assert np.all(np.abs(_column(rows, "conf_high") - ci[:, 1]) <= scale), level


@pytest.mark.oracle("statsmodels", "pandas")
def test_the_default_level_is_095_as_statsmodels_conf_int():
    res = _fit("OLS", "nonrobust", True)
    m = dm.from_statsmodels(res)

    assert m.estimates() == m.estimates(0.95)
    ci = res.conf_int().to_numpy()
    np.testing.assert_allclose(_column(m.estimates(), "conf_low"), ci[:, 0], rtol=1e-12)


@pytest.mark.oracle("scikit-learn", "pandas")
def test_a_scikit_learn_export_carries_the_estimates_alone():
    import pandas as pd
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x1": rng.normal(size=50), "x2": rng.normal(size=50)})
    est = LinearRegression().fit(X, 1 + X["x1"] - 2 * X["x2"] + rng.normal(size=50))
    m = dm.from_sklearn(est, target="y")

    rows = m.estimates()
    assert [row["term"] for row in rows] == ["const", "x1", "x2"]
    assert [row["estimate"] for row in rows] == [est.intercept_, *est.coef_]
    for row in rows:
        assert [row[key] for key in COLUMNS[2:]] == [None] * 5


# --- from the file alone (core) ---------------------------------------------------------------


def _model(name, estimates, matrix, dist="t", df=17.0, *, uncertainty=True):
    terms = [{"name": "const", "type": "const", "estimate": estimates[0]}]
    terms += [
        {"name": f"x{k}", "type": "series", "series": f"x{k}", "estimate": e}
        for k, e in enumerate(estimates[1:], start=1)
    ]
    spec = {"kind": "linear", "target": {"series": "y"}, "terms": terms}
    if uncertainty:
        spec["uncertainty"] = {
            "covariance": {"type": "nonrobust" if dist == "t" else "HC1", "matrix": matrix},
            "dist": dist,
            **({"df": df} if dist == "t" else {}),
        }
    else:
        spec["uncertainty"] = None
    return dm.Model(name, spec)


def _file():
    """Two models written to JSON and loaded, as a reader without an oracle meets them."""
    t = _model(
        "t", [0.5, 1.2, -0.0123], [[0.04, 0.001, 0.0], [0.001, 0.09, 0.0], [0.0, 0.0, 0.0004]]
    )
    normal = _model("normal", [-1.12, -0.034], [[0.0121, -0.0002], [-0.0002, 0.000144]], "normal")
    return dm.ModelSet([t, normal])


# Computed apart: std_error = sqrt(diagonal), p from mpmath's incomplete beta (t, 17 df) and erfc
# (normal) at 40 digits, the bounds with scipy's t.ppf(0.975, 17) and norm.ppf(0.975).
EXPECTED = {
    "t": [
        ("const", 0.5, 0.2, 2.5, 0.02294780698638493, 0.07803688443333684, 0.9219631155666632),
        ("x1", 1.2, 0.3, 4.0, 0.0009272059728210314, 0.5670553266500052, 1.8329446733499948),
        ("x2", -0.0123, 0.02, -0.615, 0.5466995607012967, -0.05449631155666631,
         0.029896311556666312),
    ],
    "normal": [
        ("const", -1.12, 0.11, -10.181818181818183, 2.3905243601775255e-24, -1.335596038299406,
         -0.9044039617005941),
        ("x1", -0.034, 0.012, -2.8333333333333335, 0.004606532263391769, -0.05751956781448065,
         -0.010480432185519355),
    ],
}  # fmt: skip


@pytest.mark.core
def test_a_loaded_file_gives_the_table_computed_apart(tmp_path):
    _file().save(tmp_path / "models.json")
    ms = dm.load(tmp_path / "models.json")

    for m in ms:
        rows = m.estimates()
        assert [tuple(row) for row in rows] == [COLUMNS] * len(rows)
        for row, expected in zip(rows, EXPECTED[m.name], strict=True):
            term, estimate, se, statistic, p, low, high = expected
            assert (row["term"], row["estimate"], row["std_error"]) == (term, estimate, se)
            assert row["statistic"] == statistic
            assert row["p_value"] == pytest.approx(p, rel=1e-14, abs=0)
            assert row["conf_low"] == pytest.approx(low, rel=1e-14, abs=0)
            assert row["conf_high"] == pytest.approx(high, rel=1e-14, abs=0)


@pytest.mark.core
def test_the_set_table_is_each_models_rows_with_its_name_and_id_first_in_file_order():
    ms = _file()

    rows = ms.estimates(0.9)

    assert rows == [{"model": m.name, "id": m.id, **row} for m in ms for row in m.estimates(0.9)]
    assert [(row["model"], row["term"]) for row in rows] == [
        ("t", "const"), ("t", "x1"), ("t", "x2"), ("normal", "const"), ("normal", "x1")
    ]  # fmt: skip
    assert list(rows[0]) == ["model", "id", *COLUMNS]
    assert rows[0]["conf_low"] == pytest.approx(0.1520786547849855, rel=1e-14)  # t(17) at 0.9
    assert dm.ModelSet().estimates() == []


@pytest.mark.core
def test_rows_are_plain_values_in_term_order():
    m = _model("y", [2, 1], [[1, 0], [0, 4]])  # integer estimates and covariance in the file

    rows = m.estimates()

    assert [row["term"] for row in rows] == [t["name"] for t in m.spec["terms"]]
    for row in rows:
        assert type(row) is dict and type(row["term"]) is str
        assert all(type(row[key]) is float for key in COLUMNS[1:])
    assert (rows[0]["estimate"], rows[0]["std_error"], rows[1]["std_error"]) == (2.0, 1.0, 2.0)


@pytest.mark.core
def test_a_zero_variance_has_a_zero_std_error_no_test_and_its_estimate_as_interval():
    m = _model("y", [0.5, -3.0], [[0.0, 0.0], [0.0, 0.25]])

    zero, other = m.estimates()

    assert zero == {"term": "const", "estimate": 0.5, "std_error": 0.0, "statistic": None,
                    "p_value": None, "conf_low": 0.5, "conf_high": 0.5}  # fmt: skip
    assert other["std_error"] == 0.5 and other["statistic"] == -6.0


@pytest.mark.core
def test_a_negative_variance_has_no_std_error_test_or_interval():
    # The reader does not check semi-definiteness (design §5.3), so such a file loads.
    m = dm.ModelSet.from_dict(
        dm.ModelSet([_model("y", [0.5, 1.0], [[-1e-6, 0], [0, 1]])]).to_dict()
    )[0]

    negative, other = m.estimates()

    assert negative == {"term": "const", "estimate": 0.5, **dict.fromkeys(COLUMNS[2:])}
    assert other["std_error"] == 1.0


@pytest.mark.core
def test_without_uncertainty_every_column_but_the_estimate_is_none():
    m = _model("y", [0.5, 1.0], None, uncertainty=False)

    assert m.estimates() == [
        {"term": "const", "estimate": 0.5, **dict.fromkeys(COLUMNS[2:])},
        {"term": "x1", "estimate": 1.0, **dict.fromkeys(COLUMNS[2:])},
    ]
    assert m.estimates(0.5) == m.estimates()


@pytest.mark.core
def test_a_statistic_past_the_largest_double_has_a_p_value_of_zero():
    m = _model("y", [1e300], [[1e-300]], dist="normal")

    (row,) = m.estimates()

    assert row["std_error"] == 1e-150
    assert (row["statistic"], row["p_value"]) == (math.inf, 0.0)


@pytest.mark.core
@pytest.mark.parametrize("df", [10.0, 30.0, 1e6, 1e9])
@pytest.mark.parametrize("estimate", [1e-200, -1e-200, 1e-20])
def test_a_statistic_near_zero_has_a_p_value_of_one_issue_106(tmp_path, estimate, df):
    # The tail raised a ValueError (log(0)) below 1,000 df and gave p above 1 from 1,264 df.
    _model("y", [estimate], [[1.0]], df=df).save(tmp_path / "tiny.json")
    m = dm.load(tmp_path / "tiny.json")[0]

    (row,) = m.estimates()

    assert (row["statistic"], row["p_value"]) == (estimate, 1.0)


@pytest.mark.core
@pytest.mark.parametrize("dist", ["t", "normal"])
def test_the_interval_is_the_one_predict_gives_a_model_of_that_term_alone(dist):
    # The same quantile as §8.5's intervals: a const-only model without residual_sd.
    m = _model("y", [0.7], [[0.09]], dist=dist, df=4.5)

    for level in LEVELS:
        (row,) = m.estimates(level)
        p = m.predict({}, levels=level)
        assert (row["conf_low"], row["conf_high"]) == (p.lower[0][0], p.upper[0][0])


@pytest.mark.core
@pytest.mark.parametrize(
    "level",
    [0, 1, 1.5, -0.1, math.nan, math.inf, True, "0.9", None, np.float32(0.95), 1 - 1e-17, [0.9]],
)
def test_a_level_is_refused_as_predict_refuses_it(level):
    m = _model("y", [0.5], [[0.04]])
    bare = _model("bare", [0.5], None, uncertainty=False)

    with pytest.raises(InputError) as caught:
        m.estimates(level)
    with pytest.raises(InputError) as expected:  # a sequence of one level, the same message
        m.predict({}, levels=[level])
    assert str(caught.value) == str(expected.value)
    for refused in (bare.estimates, dm.ModelSet().estimates, dm.ModelSet([m, bare]).estimates):
        with pytest.raises(InputError, match=re.escape(str(caught.value))):
            refused(level)


@pytest.mark.core
def test_a_level_may_be_a_0_d_array_as_predict_takes_it():
    m = _model("y", [0.5], [[0.04]])

    assert m.estimates(np.array(0.9)) == m.estimates(0.9)
