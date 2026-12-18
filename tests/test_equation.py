"""`Model.coefficients` and `Model.equation()` (design §9): the estimates, and the equation.

- `coefficients` against statsmodels' own `params` for an exported fit, and
  the spec's terms written out.
- The text equation is evaluated as Python, each operation by
  `dazflow.transforms.forward` and each series read at its period, and
  equals the model's linear predictor (`predict(..., what="link")` with no
  anchoring) to 1e-12; its numbers read back are the file's estimates bit
  for bit (hypothesis, on generated specs); design §11's two equations are
  written out by hand.
- The LaTeX equation: each operation's form and the escaping of every
  special character written out by hand, design §11's equations, and
  balanced braces on generated specs.
"""

import re

import numpy as np
import pytest
from _documents import example

import dazmodel as dm

try:  # absent from the NumPy-only job
    import hypothesis
except ImportError:  # pragma: no cover - only in the core-only environment
    hypothesis = None


def _models(name):
    return list(dm.ModelSet.from_dict(example(name)))


# --- coefficients -----------------------------------------------------------------------------


@pytest.mark.core
def test_coefficients_map_each_term_name_to_its_estimate_in_term_order():
    for name in ("design-example", "time-series", "cross-section", "search"):
        for m in _models(name):
            expected = {t["name"]: float(t["estimate"]) for t in m.spec["terms"]}
            assert dict(m.coefficients) == expected
            assert list(m.coefficients) == [t["name"] for t in m.spec["terms"]]
            assert all(type(v) is float for v in m.coefficients.values())


@pytest.mark.core
def test_coefficients_are_read_only_floats_even_for_an_integer_estimate():
    m = dm.Model("y", {"kind": "linear", "target": {"series": "y"},
                       "terms": [{"name": "const", "type": "const", "estimate": 2}]})  # fmt: skip

    assert m.coefficients == {"const": 2.0} and type(m.coefficients["const"]) is float
    with pytest.raises(TypeError, match="does not support item assignment"):
        m.coefficients["const"] = 3.0  # type: ignore[index]


@pytest.mark.oracle("statsmodels", "pandas")
def test_coefficients_of_an_exported_fit_are_statsmodels_params():
    import pandas as pd
    import statsmodels.api as sm

    rng = np.random.default_rng(20261217)
    df = pd.DataFrame({"x1": rng.normal(size=60), "x2": rng.normal(size=60)})
    y = 1.0 + 0.5 * df["x1"] - 2.0 * df["x2"] + rng.normal(scale=0.1, size=60)
    res = sm.OLS(y.rename("y"), sm.add_constant(df)).fit()

    m = dm.from_statsmodels(res, data=df.assign(y=y))

    assert dict(m.coefficients) == res.params.to_dict()
    assert list(m.coefficients) == list(res.params.index)


# --- the text equation ------------------------------------------------------------------------


@pytest.mark.core
def test_the_design_examples_equations_are_written_out():
    default_rate, churn = _models("design-example")

    assert default_rate.equation() == (
        "diff(logit(default_rate), lag=1)[t] = 0.0021 + 0.231*diff(unemployment, lag=1)[t]"
        " - 1.874*growth(hpi, lag=4)[t-2]"
    )
    assert churn.equation() == "logit(E[churned]) = -1.12 - 0.034*tenure"
    assert default_rate.equation(latex=True) == (
        r"\Delta(\operatorname{logit}(\text{default\_rate}))_{t} = 0.0021"
        r" + 0.231\,\Delta(\text{unemployment})_{t}"
        r" - 1.874\,\operatorname{growth}_{4}(\text{hpi})_{t-2}"
    )
    assert churn.equation(latex=True) == (
        r"\operatorname{logit}(\mathrm{E}[\text{churned}]) = -1.12 - 0.034\,\text{tenure}"
    )


@pytest.mark.core
@pytest.mark.parametrize(
    ("link", "left"),
    [(None, "y = "), ("identity", "y = "), ("logit", "logit(E[y]) = "), ("log", "log(E[y]) = ")],
)
def test_the_left_side_is_the_target_or_the_link_of_its_mean(link, left):
    spec = {"kind": "linear", "target": {"series": "y"},
            "terms": [{"name": "c", "type": "const", "estimate": 0.5}]}  # fmt: skip
    if link is not None:
        spec["link"] = link

    assert dm.Model("m", spec).equation() == left + "0.5"


def _numbers_on_the_right(text: str) -> list[float]:
    """The estimates of a text equation, read back with their signs."""
    right = text.split(" = ", 1)[1]
    pieces = re.split(r" ([+-]) ", right)
    out, sign = [], 1.0
    for k, piece in enumerate(pieces):
        if k % 2:
            sign = -1.0 if piece == "-" else 1.0
            continue
        number = re.match(r"-?[0-9][0-9.e+-]*", piece).group(0)
        out.append(sign * float(number))
    return out


@pytest.mark.core
def test_numbers_are_written_in_shortest_round_trip_form():
    estimates = [0.1, -1 / 3, 1e-20, -2.5e20, 123456789.123, 5e-324, -0.0]
    spec = {"kind": "linear", "target": {"series": "y"},
            "terms": [{"name": f"x{i}", "type": "series", "series": f"x{i}", "estimate": b}
                      for i, b in enumerate(estimates)]}  # fmt: skip

    text = dm.Model("m", spec).equation()

    assert text == (
        "y = 0.1*x0 - 0.3333333333333333*x1 + 1e-20*x2 - 2.5e+20*x3 + 123456789.123*x4"
        " + 5e-324*x5 - 0.0*x6"
    )
    got = _numbers_on_the_right(text)
    assert [g.hex() for g in got] == [float(b).hex() for b in estimates]


if hypothesis is not None:
    from _documents import specs
    from hypothesis import given

    @given(specs())
    def test_the_text_equations_numbers_are_the_estimates_bit_for_bit(drawn):
        spec, _ = drawn
        model = dm.Model("m", spec, _state(spec))

        got = _numbers_on_the_right(model.equation())

        assert [g.hex() for g in got] == [float(t["estimate"]).hex() for t in spec["terms"]]

    @given(specs())
    def test_the_latex_equations_braces_balance(drawn):
        spec, _ = drawn
        text = dm.Model("m", spec, _state(spec)).equation(latex=True)
        unescaped = text.replace(r"\{", "").replace(r"\}", "")

        depth = 0
        for ch in unescaped:
            depth += {"{": 1, "}": -1}.get(ch, 0)
            assert depth >= 0
        assert depth == 0


def _state(spec):
    if spec.get("time") is None:
        return None
    origin = {"Q": "2025Q4", "M": "2025-12", "Y": "2025"}[spec["time"]["frequency"]]
    return {"origin": origin, "gap": 0.0, "anchor": {}}


# Every operation, lagged and not, and a trend: evaluated by dazflow's transforms.
_TERMS = [
    {"name": "const", "type": "const", "estimate": 0.02},
    {"name": "u", "type": "series", "series": "u", "estimate": -0.3},
    {"name": "u_l2", "type": "series", "series": "u", "lag": 2, "estimate": 0.11},
    {"name": "du", "type": "series", "series": "u", "chain": [{"op": "diff", "lag": 1}],
     "estimate": 0.031},
    {"name": "d2u_l1", "type": "series", "series": "u", "chain": [{"op": "diff", "lag": 2}],
     "lag": 1, "estimate": -0.012},
    {"name": "sdu", "type": "series", "series": "u",
     "chain": [{"op": "seasonal_diff", "period": 4}], "estimate": 0.004},
    {"name": "log_h", "type": "series", "series": "h", "chain": [{"op": "log"}], "lag": 1,
     "estimate": 0.25},
    {"name": "ldh", "type": "series", "series": "h", "chain": [{"op": "logdiff", "lag": 1}],
     "estimate": -1.5},
    {"name": "g4h_l2", "type": "series", "series": "h", "chain": [{"op": "growth", "lag": 4}],
     "lag": 2, "estimate": -0.42},
    {"name": "logit_s", "type": "series", "series": "s", "chain": [{"op": "logit"}],
     "estimate": 0.07},
    {"name": "bc_h", "type": "series", "series": "h", "chain": [{"op": "boxcox", "lmbda": 0.5}],
     "estimate": 0.003},
    {"name": "bc0_h", "type": "series", "series": "h", "chain": [{"op": "boxcox", "lmbda": 0}],
     "estimate": 0.002},
    {"name": "dlog_h", "type": "series", "series": "h",
     "chain": [{"op": "log"}, {"op": "diff", "lag": 1}, {"op": "seasonal_diff", "period": 2}],
     "lag": 1, "estimate": 0.9},
    {"name": "trend", "type": "trend", "start": "2020Q1", "estimate": 0.0015},
]  # fmt: skip
_HISTORY = [f"{y}Q{q}" for y in (2024, 2025) for q in (1, 2, 3, 4)]
_LEVELS = {
    "u": [4.4, 4.3, 4.1, 4.0, 4.2, 4.1, 4.3, 4.1],
    "h": [176.0, 178.5, 179.0, 181.2, 182.0, 183.5, 184.1, 184.9],
    "s": [0.31, 0.29, 0.3, 0.33, 0.32, 0.3, 0.28, 0.27],
}
_PATH = {"u": [4.2, 4.4, 4.9, 5.8], "h": [186.0, 183.0, 179.0, 174.5], "s": [0.3, 0.35, 0.4, 0.38]}


def _evaluated(text: str, series: dict, t):
    """The right side of a text equation, evaluated as Python at period `t`."""
    import pandas as pd
    from dazflow import transforms

    def op(name):
        def apply(x, **given):
            text = (
                name if not given else f"{name}({', '.join(f'{k}={v}' for k, v in given.items())})"
            )
            return transforms.forward(x, [text])[0]

        return apply

    def trend(start):
        index = next(iter(series.values())).index
        first = pd.Period(start, freq=index.freq)
        return pd.Series([float((p - first).n + 1) for p in index], index=index)

    names = {k: op(k) for k in ("diff", "seasonal_diff", "log", "logdiff", "growth", "logit")}
    names["boxcox"] = op("boxcox")
    right = text.split(" = ", 1)[1]
    right = re.sub(r"start=([0-9Q-]+)", r"start='\1'", right)
    return eval(right, {"__builtins__": {}}, {**names, **series, "trend": trend, "t": t})


@pytest.mark.oracle("dazflow", "pandas")
def test_the_text_equation_evaluates_to_the_linear_predictor():
    import pandas as pd

    spec = {
        "kind": "linear",
        "target": {"series": "y", "chain": [{"op": "logit"}, {"op": "diff", "lag": 1}]},
        "terms": _TERMS,
        "uncertainty": None,
        "time": {"frequency": "Q", "anchoring": {"rule": "none"}, "correction": "quadrature"},
    }
    spec["uncertainty"] = {
        "covariance": {"type": "nonrobust", "matrix": np.eye(len(_TERMS)).tolist()},
        "dist": "normal",
    }
    state = {"origin": "2025Q4", "gap": 0.0, "anchor": {**_LEVELS, "y": [0.03]}}
    model = dm.Model("m", spec, state)
    link = model.predict({"base": _PATH}, levels=(), what="link")

    index = pd.period_range("2024Q1", periods=len(_HISTORY) + 4, freq="Q")
    series = {k: pd.Series(_LEVELS[k] + _PATH[k], index=index, dtype=float) for k in _LEVELS}
    ours = [_evaluated(model.equation(), series, pd.Period(p, freq="Q")) for p in link.period]

    np.testing.assert_allclose(link.mean, ours, rtol=1e-12, atol=1e-15)


@pytest.mark.oracle("dazflow", "pandas")
def test_a_cross_sectional_text_equation_evaluates_to_the_linear_predictor():
    import pandas as pd

    terms = [t for t in _TERMS if t["type"] != "trend" and "lag" not in t
             and all(o["op"] in ("log", "logit", "boxcox") for o in t.get("chain", ()))]  # fmt: skip
    model = dm.Model("m", {"kind": "linear", "target": {"series": "y"}, "link": "log",
                           "terms": terms})  # fmt: skip
    data = {"u": [4.2, 4.4, 4.9], "h": [186.0, 183.0, 179.0], "s": [0.3, 0.35, 0.4]}
    index = pd.period_range("2026Q1", periods=3, freq="Q")
    series = {k: pd.Series(v, index=index, dtype=float) for k, v in data.items()}

    ours = _evaluated(model.equation(), series, None)

    assert model.equation().startswith("log(E[y]) = ")
    np.testing.assert_allclose(model.predict(data, what="link").mean, ours, rtol=1e-12)


# --- the LaTeX equation -----------------------------------------------------------------------


@pytest.mark.core
@pytest.mark.parametrize(
    ("chain", "latex"),
    [
        ([{"op": "diff", "lag": 1}], r"\Delta(\text{x})"),
        ([{"op": "diff", "lag": 3}], r"\Delta_{3}(\text{x})"),
        ([{"op": "seasonal_diff", "period": 4}], r"\Delta_{4}(\text{x})"),
        ([{"op": "log"}], r"\log(\text{x})"),
        ([{"op": "logdiff", "lag": 1}], r"\Delta \log(\text{x})"),
        ([{"op": "logdiff", "lag": 12}], r"\Delta_{12} \log(\text{x})"),
        ([{"op": "growth", "lag": 4}], r"\operatorname{growth}_{4}(\text{x})"),
        ([{"op": "logit"}], r"\operatorname{logit}(\text{x})"),
        ([{"op": "boxcox", "lmbda": 0.5}], r"\operatorname{boxcox}_{0.5}(\text{x})"),
        (
            [{"op": "boxcox", "lmbda": -1e-13}],
            r"\operatorname{boxcox}_{-1 \times 10^{-13}}(\text{x})",
        ),
        ([{"op": "log"}, {"op": "diff", "lag": 1}], r"\Delta(\log(\text{x}))"),
    ],
)
def test_each_operation_has_its_latex_form(chain, latex):
    spec = {
        "kind": "linear",
        "target": {"series": "y"},
        "terms": [{"name": "x", "type": "series", "series": "x", "chain": chain, "estimate": 1}],
        "time": {"frequency": "Q", "anchoring": {"rule": "none"}, "correction": "none"},
    }
    state = {"origin": "2025Q4", "gap": 0.0, "anchor": {}}

    text = dm.Model("m", spec, state).equation(latex=True)

    assert text == rf"\text{{y}}_{{t}} = 1.0\,{latex}_{{t}}"


@pytest.mark.core
def test_latex_escapes_every_special_character_of_a_series_name():
    name = "a\\b{c}$d&e#f%g_h^i~j k"
    spec = {"kind": "linear", "target": {"series": name},
            "terms": [{"name": "c", "type": "const", "estimate": 1.5e-7}]}  # fmt: skip

    text = dm.Model("m", spec).equation(latex=True)

    assert text == (
        r"\text{a\textbackslash{}b\{c\}\$d\&e\#f\%g\_h\textasciicircum{}i\textasciitilde{}j k}"
        r" = 1.5 \times 10^{-7}"
    )


@pytest.mark.core
def test_a_trend_is_written_from_its_start():
    spec = {"kind": "linear", "target": {"series": "y"},
            "terms": [{"name": "trend", "type": "trend", "start": "2020Q1", "estimate": 0.25}],
            "time": {"frequency": "Q", "anchoring": {"rule": "none"}, "correction": "none"}}  # fmt: skip
    model = dm.Model("m", spec, {"origin": "2025Q4", "gap": 0.0, "anchor": {}})

    assert model.equation() == "y[t] = 0.25*trend(start=2020Q1)[t]"
    assert model.equation(latex=True) == (
        r"\text{y}_{t} = 0.25\,\operatorname{trend}_{\text{2020Q1}}(t)"
    )
