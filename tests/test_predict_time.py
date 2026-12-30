"""Time-series scoring (design §8.1, §8.3, §8.4): scenario paths in levels, back to levels.

The oracle is `dazflow`'s forecast step, piece by piece, fed the same model
and data: its `Design.future` builds the term matrix from the drivers'
levels (chains, lags, trend), its `adjustment` the anchoring, and its
`back_transform` takes the anchored model-scale forecast back to the
target's levels. Only x'Σx + s² and the quantile are computed in the test
(NumPy and scipy). Means and bounds agree to 1e-10 for linear chains,
smearing and simulated `growth` with the same draws and seed. `dazflow`
reads the standard deviation of a simulation from the widest interval
(`_sigma`), so for `growth` the forecast it gets has normal-quantile bounds
that encode exactly the model's standard error (D12).

The `core` tests work the inputs, refusals and labels out by hand.
"""

import enum
import math
import sys
import warnings

import numpy as np
import pytest
from _documents import example

import dazmodel as dm
from dazmodel import InputError, Model, Prediction, UnsupportedError, _periods
from dazmodel._corrections import assigned
from dazmodel._inputs import AGREEMENT

ORIGIN = "2025Q4"
HISTORY_PERIODS = [f"{y}Q{q}" for y in (2024, 2025) for q in (1, 2, 3, 4)]
FUTURE = ["2026Q1", "2026Q2", "2026Q3", "2026Q4", "2027Q1"]

# Levels up to the origin, oldest first (2024Q1..2025Q4).
UNEMPLOYMENT = [4.4, 4.3, 4.1, 4.0, 4.2, 4.1, 4.3, 4.1]
HPI = [176.0, 178.5, 179.0, 181.2, 182.0, 183.5, 184.1, 184.9]
SCENARIOS = {
    "base": {"unemployment": [4.2, 4.4, 4.5, 4.5, 4.4], "hpi": [186.0, 187.1, 188.0, 189.4, 190.2]},
    "adverse": {
        "unemployment": [4.9, 5.8, 6.9, 7.6, 8.0],
        "hpi": [183.0, 179.0, 174.5, 171.0, 169.8],
    },
}
TERMS = [
    {"name": "const", "type": "const", "estimate": 0.02},
    {"name": "d_unemp", "type": "series", "series": "unemployment",
     "chain": [{"op": "diff", "lag": 1}], "estimate": 0.031},
    {"name": "hpi_g4_l2", "type": "series", "series": "hpi",
     "chain": [{"op": "growth", "lag": 4}], "lag": 2, "estimate": -0.42},
    {"name": "trend", "type": "trend", "start": "2020Q1", "estimate": 0.0015},
]  # fmt: skip
MATRIX = [
    [4e-05, -1e-06, 2e-06, -1e-07],
    [-1e-06, 6e-05, -3e-06, 0.0],
    [2e-06, -3e-06, 0.011, 1e-08],
    [-1e-07, 0.0, 1e-08, 4e-09],
]
TARGET_LEVELS = {
    "": [0.031],
    "diff(lag=1)": [0.029, 0.031],
    "seasonal_diff(period=4), diff(lag=1)": [0.03, 0.031, 0.029, 0.03, 0.032],
    "log": [0.031],
    "boxcox(lmbda=0.5)": [0.031],
    "growth(lag=1)": [0.031],
    "growth(lag=4)": [0.03, 0.031, 0.029, 0.03],
}
RESIDUALS = [-0.004, 0.002, 0.003, -0.001, 0.0005]


def _spec(chain_text="", *, dist="t", anchoring=None, correction=None, smearing=None, **time):
    chain = dm.parse_chain(chain_text)
    uncertainty = {
        "covariance": {"type": "nonrobust", "matrix": MATRIX},
        "residual_sd": 0.004,
        "dist": dist,
    }
    if dist == "t":
        uncertainty["df"] = 37.0
    time = {
        "frequency": "Q",
        "anchoring": anchoring or {"rule": "decay", "decay": 0.5},
        "correction": correction or assigned(chain),
        **time,
    }
    if smearing is not None:
        time["smearing"] = smearing
    return {
        "kind": "linear",
        "target": {"series": "rate", "chain": list(chain)},
        "terms": TERMS,
        "uncertainty": uncertainty,
        "time": time,
    }


def _model(chain_text="", *, gap=0.0015, anchor=None, inputs=None, **spec) -> Model:
    state = {
        "origin": ORIGIN,
        "gap": gap,
        "anchor": anchor
        if anchor is not None
        else {
            "rate": TARGET_LEVELS.get(chain_text, [0.031]),
            "unemployment": UNEMPLOYMENT[-1:],
            "hpi": HPI[-6:],
        },
    }
    return Model("m", _spec(chain_text, **spec), state, inputs=inputs)


# --- against dazflow --------------------------------------------------------------------------


def _theirs(model: Model, scenarios, levels, *, simulated=False):
    """dazflow's projection of `model` under `scenarios`: one Forecast per scenario."""
    import pandas as pd
    from dazflow.models import Design, Forecast
    from dazflow.steps.forecast import adjustment, back_transform
    from scipy import stats

    spec, state = model.to_dict()["spec"], model.to_dict()["state"]
    chain = [str(o) for o in dm.parse_chain(str(dm.Chain(spec["target"]["chain"])))]
    target = list(state["anchor"]["rate"])
    n = len(HISTORY_PERIODS)
    rate = [np.nan] * (n - len(target)) + target
    index = pd.PeriodIndex(HISTORY_PERIODS, freq="Q")
    frame = pd.DataFrame({"rate": rate, "unemployment": UNEMPLOYMENT, "hpi": HPI}, index=index)
    design = Design(
        target="rate",
        drivers=("unemployment", "hpi"),
        lags={"hpi": 2},
        chains={"unemployment": ("diff(lag=1)",), "hpi": ("growth(lag=4)",)},
        trend=True,
        trend_start="2020Q1",
        start="2024Q1",
        end=ORIGIN,
    )
    unc, time = spec["uncertainty"], spec["time"]
    law = stats.t(unc["df"]) if unc["dist"] == "t" else stats.norm
    out = {}
    for name, paths in scenarios.items():
        h = len(paths["hpi"])
        ahead = pd.DataFrame(paths, index=pd.period_range("2026Q1", periods=h, freq="Q"))
        future = design.future(frame, ahead, h)
        x = np.column_stack([np.ones(h), future["unemployment"], future["hpi"], future["trend"]])
        eta = x @ np.array([t["estimate"] for t in spec["terms"]])
        sigma = np.sqrt(np.einsum("ij,jk,ik->i", x, np.array(MATRIX), x) + unc["residual_sd"] ** 2)
        anchoring = time["anchoring"]
        z = eta + adjustment(state["gap"], h, anchoring["rule"], anchoring.get("decay", 0.5))
        q = [
            stats.norm.ppf((1 + lv) / 2) if simulated else law.ppf(1 - (1 - lv) / 2)
            for lv in levels
        ]
        fc = Forecast(
            form="ols",
            frequency="Q",
            periods=tuple(str(p) for p in ahead.index),
            mean=tuple(z),
            levels=tuple(levels),
            lower=tuple(tuple(z - qi * sigma) for qi in q),
            upper=tuple(tuple(z + qi * sigma) for qi in q),
        )
        history = frame["rate"].dropna()
        kwargs = {"residuals": RESIDUALS, "correction": "auto"}
        if simulated:
            kwargs.update(correction="simulation", draws=time["draws"], seed=time["seed"])
        out[name] = back_transform(fc, chain, history, **kwargs).forecast
    return out


def _assert_equal_to_dazflow(ours: Prediction, theirs, levels):
    for name, fc in theirs.items():
        rows = [i for i, s in enumerate(ours.scenario) if s == name]
        np.testing.assert_allclose(ours.mean[rows], fc.mean, rtol=1e-10, atol=1e-13)
        assert [ours.period[i] for i in rows] == list(fc.periods)
        for i in range(len(levels)):
            np.testing.assert_allclose(ours.lower[i, rows], fc.lower[i], rtol=1e-10, atol=1e-13)
            np.testing.assert_allclose(ours.upper[i, rows], fc.upper[i], rtol=1e-10, atol=1e-13)


DETERMINISTIC = [
    ("", {"rule": "decay", "decay": 0.5}, None, "t"),
    ("diff(lag=1)", {"rule": "carry"}, None, "t"),
    ("seasonal_diff(period=4), diff(lag=1)", {"rule": "none"}, None, "normal"),
    ("log", {"rule": "decay", "decay": 0.25}, {"factor": float(np.mean(np.exp(RESIDUALS)))}, "t"),
    ("boxcox(lmbda=0.5)", {"rule": "carry"}, {"residuals": RESIDUALS}, "normal"),
]


@pytest.mark.oracle("dazflow", "pandas", "scipy")
@pytest.mark.parametrize(("chain", "anchoring", "smearing", "dist"), DETERMINISTIC)
def test_linear_chains_and_smearing_equal_dazflows_projection(chain, anchoring, smearing, dist):
    levels = (0.5, 0.8, 0.95)
    model = _model(chain, anchoring=anchoring, smearing=smearing, dist=dist)

    ours = model.predict(SCENARIOS, levels=levels)

    _assert_equal_to_dazflow(ours, _theirs(model, SCENARIOS, levels), levels)
    assert ours.origin == ORIGIN


@pytest.mark.oracle("dazflow", "pandas", "scipy")
@pytest.mark.parametrize("chain", ["growth(lag=1)", "growth(lag=4)"])
def test_simulated_growth_paths_equal_dazflows_with_the_same_draws_and_seed(chain):
    levels = (0.8, 0.95)
    model = _model(chain, dist="normal", correction="simulation", draws=400, seed=20261217)

    ours = model.predict(SCENARIOS, levels=levels)

    _assert_equal_to_dazflow(ours, _theirs(model, SCENARIOS, levels, simulated=True), levels)


@pytest.mark.oracle("dazflow")
@pytest.mark.parametrize(
    "anchoring", [{"rule": "carry"}, {"rule": "none"}, {"rule": "decay", "decay": 0.3}]
)
def test_the_anchoring_adds_dazflows_adjustment_on_the_models_scale(anchoring):
    from dazflow.steps.forecast import adjustment

    with_gap = _model(gap=0.004, anchoring=anchoring).predict(SCENARIOS, levels=0.9, what="link")
    without = _model(gap=0.0, anchoring=anchoring).predict(SCENARIOS, levels=0.9, what="link")

    expected = adjustment(0.004, 5, anchoring["rule"], anchoring.get("decay", 0.5))
    np.testing.assert_allclose(with_gap.mean - without.mean, np.tile(expected, 2), atol=1e-15)
    np.testing.assert_allclose(with_gap.lower - without.lower, [np.tile(expected, 2)], atol=1e-15)


# --- the term matrix and the anchoring, by hand (core) ----------------------------------------


@pytest.mark.core
def test_terms_read_the_anchor_then_the_path_through_their_chains_and_lags():
    model = _model(anchoring={"rule": "none"})
    path = SCENARIOS["base"]

    fc = model.predict({"base": path}, levels=(), what="link")

    unemp = np.diff([UNEMPLOYMENT[-1], *path["unemployment"]])
    hpi = np.array(HPI[-6:] + path["hpi"])
    growth = hpi[4:] / hpi[:-4] - 1  # periods 2025Q3..2027Q1; lag 2 starts at 2025Q3
    trend = np.arange(25, 30)  # 2020Q1 is 1, so 2026Q1 is 25
    x = np.column_stack([np.ones(5), unemp, growth[:5], trend])
    np.testing.assert_allclose(fc.mean, x @ [t["estimate"] for t in TERMS], rtol=1e-14)


@pytest.mark.core
@pytest.mark.parametrize(
    ("anchoring", "added"),
    [
        ({"rule": "carry"}, [0.01] * 3),
        ({"rule": "none"}, [0.0] * 3),
        ({"rule": "decay", "decay": 0.5}, [0.005, 0.0025, 0.00125]),
        ({"rule": "decay", "decay": 0.0}, [0.01] * 3),
        ({"rule": "decay", "decay": 1.0}, [0.0] * 3),
    ],
)
def test_horizon_h_adds_the_anchored_gap_to_the_mean_and_both_bounds(anchoring, added):
    path = {"base": {k: v[:3] for k, v in SCENARIOS["base"].items()}}
    gap = _model(gap=0.01, anchoring=anchoring).predict(path, levels=0.8, what="link")
    none = _model(gap=0.0, anchoring=anchoring).predict(path, levels=0.8, what="link")

    np.testing.assert_allclose(gap.mean - none.mean, added, atol=1e-16)
    np.testing.assert_allclose(gap.lower - none.lower, [added], atol=1e-16)
    np.testing.assert_allclose(gap.upper - none.upper, [added], atol=1e-16)


@pytest.mark.core
def test_a_linear_target_cumulates_the_model_scale_path_from_the_anchor():
    model = _model("diff(lag=1)", anchoring={"rule": "carry"})

    link = model.predict(SCENARIOS, levels=(), what="link")
    levels = model.predict(SCENARIOS, levels=())

    for name in SCENARIOS:
        rows = [i for i, s in enumerate(levels.scenario) if s == name]
        np.testing.assert_allclose(levels.mean[rows], 0.031 + np.cumsum(link.mean[rows]))


@pytest.mark.core
def test_a_link_without_a_target_chain_maps_the_path_and_bounds_through_the_link():
    spec = _spec(correction="none")
    spec["link"] = "logit"
    model = Model("m", spec, _model().to_dict()["state"])

    link = model.predict(SCENARIOS, levels=0.9, what="link")
    mean = model.predict(SCENARIOS, levels=0.9)

    np.testing.assert_allclose(mean.mean, 1 / (1 + np.exp(-link.mean)), rtol=1e-15)
    np.testing.assert_allclose(mean.lower, 1 / (1 + np.exp(-link.lower)), rtol=1e-15)
    # Under a link there is no residual variance (design §8.5): x'Σx only.
    rows = _spec(correction="none")
    rows["link"] = "logit"
    rows["uncertainty"].pop("residual_sd")
    plain = Model("m", rows, _model().to_dict()["state"]).predict(SCENARIOS, levels=0.9)
    np.testing.assert_allclose(mean.lower, plain.lower, rtol=1e-15)


# --- the prediction (core) --------------------------------------------------------------------


@pytest.mark.core
def test_rows_are_each_scenarios_periods_scenario_after_scenario():
    data = {"base": SCENARIOS["base"], "short": {k: v[:2] for k, v in SCENARIOS["adverse"].items()}}

    fc = _model().predict(data)

    assert fc.scenario == ("base",) * 5 + ("short",) * 2
    assert fc.period == (*FUTURE, "2026Q1", "2026Q2")
    assert fc.origin == ORIGIN
    assert fc.mean.shape == (7,) and fc.lower.shape == (2, 7)
    assert fc.levels == (0.8, 0.95)
    out = fc.to_dict()
    assert out["scenario"] == list(fc.scenario) and out["period"] == list(fc.period)
    assert out["origin"] == ORIGIN


@pytest.mark.core
def test_a_time_series_prediction_survives_pickle_and_copy():
    import copy
    import pickle

    fc = _model().predict(SCENARIOS)

    for other in (pickle.loads(pickle.dumps(fc)), copy.deepcopy(fc)):
        assert other.to_dict() == fc.to_dict()
        assert other.scenario == fc.scenario and other.period == fc.period


@pytest.mark.core
def test_scenario_and_period_labels_are_checked():
    with pytest.raises(ValueError, match="together"):
        Prediction([1.0], scenario=["a"])
    with pytest.raises(ValueError, match="one label per row"):
        Prediction([1.0, 2.0], scenario=["a"], period=["2026Q1"])


@pytest.mark.oracle("pandas")
def test_frame_starts_with_the_scenario_and_period_columns():
    import pandas as pd

    fc = _model().predict(SCENARIOS, levels=0.9)

    out = fc.frame()

    assert list(out.columns) == ["scenario", "period", "mean", "lower_0.9", "upper_0.9"]
    assert out.index.equals(pd.RangeIndex(10))
    assert out["period"].tolist() == FUTURE * 2
    np.testing.assert_array_equal(out["mean"].to_numpy(), fc.mean)


@pytest.mark.core
def test_values_outside_the_fitted_range_are_scored_and_noted():
    inputs = {"unemployment": {"range": [3.4, 7.0]}, "hpi": {"unit": "index"}}
    model = _model(inputs=inputs)

    fc = model.predict(SCENARIOS)

    assert np.isfinite(fc.mean).all()
    assert fc.notes == (
        "scenario 'adverse': unemployment is outside its fitted range [3.4, 7.0] at 2 periods, "
        "first at 2026Q4 (7.6)",
    )
    assert model.predict({"base": SCENARIOS["base"]}).notes == ()


@pytest.mark.core
def test_values_outside_the_fitted_range_are_noted_without_a_time_layer_too():
    spec = {
        "kind": "linear",
        "target": {"series": "y"},
        "terms": [
            {"name": "const", "type": "const", "estimate": 1.0},
            {"name": "x", "type": "series", "series": "x", "estimate": 2.0},
        ],
    }
    model = Model("m", spec, inputs={"x": {"range": [0.0, 1.0]}})

    fc = model.predict({"x": [0.5, -1.0, 2.0]})

    assert fc.notes == (
        "x is outside its fitted range [0.0, 1.0] at 2 rows, first at position 1 (-1.0)",
    )


@pytest.mark.core
def test_the_design_examples_model_scores_its_scenarios():
    model = Model.from_dict(example("design-example")["models"][0])
    data = {"base": {"unemployment": [4.2, 4.3, 4.4], "hpi": [186.0, 186.8, 187.5]}}

    fc = model.predict(data)

    assert fc.origin == "2025Q4" and fc.period == ("2026Q1", "2026Q2", "2026Q3")
    assert np.all((fc.mean > 0) & (fc.mean < 1))  # a rate, through logit and quadrature
    assert np.all(fc.lower < fc.mean) and np.all(fc.mean < fc.upper)


@pytest.mark.core
def test_the_time_series_examples_score_or_are_refused_as_newer():
    models = {m["name"]: Model.from_dict(m) for m in example("time-series")["models"]}

    sales = models["sales"].predict({"base": {"income": [34.0, 35.2]}})
    share = models["share"].predict({"base": {"x": [0.38, 0.39]}})

    assert sales.period == ("2026", "2027") and share.period == ("2026Q2", "2026Q3")
    assert share.lower is None
    with pytest.raises(UnsupportedError, match=r"does not score yet"):
        models["gdp_growth"].predict({"base": {"rate": [4.0], "spread": [1.0], "price": [101.0]}})


@pytest.mark.core
def test_scoring_needs_no_pandas(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)

    fc = _model("diff(lag=1)").predict(SCENARIOS, history={"unemployment": UNEMPLOYMENT})

    assert fc.mean.shape == (10,)


class _Name(str, enum.Enum):  # noqa: UP042 - the (str, Enum) idiom is under test
    """Names as a common idiom writes them: ``str(_Name.BASE)`` is '_Name.BASE'."""

    BASE = "base"
    UNEMPLOYMENT = "unemployment"
    Q2 = "2026Q2"


@pytest.mark.core
def test_a_str_subclass_scenario_name_or_period_is_labelled_by_its_value_issue_54():
    model = _model("diff(lag=1)")
    fc = model.predict({_Name.BASE: SCENARIOS["base"]})

    assert (
        fc.scenario == ("base",) * 5
        and fc.to_dict() == model.predict({"base": SCENARIOS["base"]}).to_dict()
    )
    assert Prediction([1.0], scenario=[_Name.BASE], period=[_Name.Q2]).period == ("2026Q2",)
    chain = dm.parse_chain("log")
    with pytest.raises(InputError) as caught:
        chain.forward([1.0, -1.0], series=_Name.UNEMPLOYMENT, periods=["2026Q1", _Name.Q2])
    assert caught.value.period == "2026Q2" and "at 2026Q2" in str(caught.value)


# --- history (core) ---------------------------------------------------------------------------


@pytest.mark.core
def test_history_that_agrees_with_the_anchor_gives_the_same_prediction():
    model = _model("diff(lag=1)")
    longer = {"unemployment": UNEMPLOYMENT, "hpi": HPI, "rate": [0.03, 0.029, 0.031]}
    shorter = {"hpi": HPI[-2:]}  # the anchor's six levels are kept

    expected = model.predict(SCENARIOS).to_dict()
    assert model.predict(SCENARIOS, history=longer).to_dict() == expected
    assert model.predict(SCENARIOS, history=shorter).to_dict() == expected


@pytest.mark.core
def test_history_gives_the_levels_the_anchor_lacks():
    state_anchor = {"rate": [0.029, 0.031], "unemployment": [4.1]}  # no hpi
    model = _model("diff(lag=1)", anchor=state_anchor)

    with pytest.raises(InputError, match="needs 6 levels") as caught:
        model.predict(SCENARIOS)
    assert caught.value.series == "hpi" and caught.value.period == ORIGIN

    fc = model.predict(SCENARIOS, history={"hpi": HPI})
    np.testing.assert_allclose(fc.mean, _model("diff(lag=1)").predict(SCENARIOS).mean, rtol=1e-15)


@pytest.mark.core
def test_history_disagreeing_with_the_anchor_is_refused_naming_series_and_period():
    model = _model("diff(lag=1)")
    history = {"hpi": [*HPI[:5], 183.6, *HPI[6:]]}  # 2025Q2 is 183.5 in the anchor

    with pytest.raises(InputError, match="disagree") as caught:
        model.predict(SCENARIOS, history=history)

    assert caught.value.series == "hpi" and caught.value.period == "2025Q2"


@pytest.mark.core
def test_history_agrees_with_the_anchor_to_a_relative_1e_12():
    model = _model()
    a = HPI[-1]

    def at(h):
        return abs(a - h) <= AGREEMENT * max(abs(a), abs(h))

    limit = a * (1 + AGREEMENT)
    while not at(limit):
        limit = math.nextafter(limit, a)
    while at(math.nextafter(limit, math.inf)):
        limit = math.nextafter(limit, math.inf)

    for h in (math.nextafter(limit, a), limit):
        model.predict(SCENARIOS, history={"hpi": [*HPI[:-1], h]})
    with pytest.raises(InputError, match="disagree"):
        model.predict(SCENARIOS, history={"hpi": [*HPI[:-1], math.nextafter(limit, math.inf)]})


@pytest.mark.core
def test_agreeing_takes_a_level_of_0_in_history_and_anchor_as_agreeing():
    # Mutation testing (v0.2.0, #86): |0 - 0| <= 1e-12 * 0 holds, and so they agree.
    model = _model(anchor={"rate": [0.031], "unemployment": [0.0], "hpi": HPI[-6:]})

    fc = model.predict(SCENARIOS, history={"unemployment": [*UNEMPLOYMENT[:-1], 0.0]})

    assert fc.to_dict() == model.predict(SCENARIOS).to_dict()


@pytest.mark.core
def test_the_agreement_tolerance_is_the_designs_relative_1e_12_issue_47():
    # The values written out: the straddle above takes its limit from the constant itself.
    assert AGREEMENT == 1e-12
    model = _model()
    a = HPI[-1]

    for h in (a * (1 + 0.99e-12), a * (1 - 0.99e-12)):
        model.predict(SCENARIOS, history={"hpi": [*HPI[:-1], h]})
    for h in (a * (1 + 1.01e-12), a * (1 - 1.01e-12)):
        with pytest.raises(InputError, match="disagree"):
            model.predict(SCENARIOS, history={"hpi": [*HPI[:-1], h]})


@pytest.mark.core
def test_history_that_agrees_keeps_the_anchors_levels_where_both_give_one_issue_49_item_7():
    # Under a difference of a large level, a history within the agreement tolerance used to
    # replace the anchor's levels and move the forecast (1000.0 became 977.5); the anchor's
    # level is kept where both give one, so a history changes no number (design §8.1).
    level = 2.5e13
    terms = [{"name": "const", "type": "const", "estimate": 0.0}]
    spec = {"kind": "linear", "target": {"series": "y", "chain": [{"op": "diff", "lag": 1}]},
            "terms": terms,
            "time": {"frequency": "Q", "anchoring": {"rule": "none"}, "correction": "none"}}  # fmt: skip
    state = {"origin": ORIGIN, "gap": 0.0, "anchor": {"y": [level]}}
    model = Model("big", spec, state)
    expected = model.predict({"s": {"x": [0.0, 0.0]}}).to_dict()
    near = level * (1 + 0.9e-12)

    for history in ({"y": [near]}, {"y": [1.0, near]}, {"y": [1.0, 2.0, near]}):
        assert model.predict({"s": {"x": [0.0, 0.0]}}, history=history).to_dict() == expected
    assert expected["mean"] == [level, level]


@pytest.mark.core
def test_history_longer_than_the_anchor_gives_only_the_earlier_levels_issue_49_item_7():
    # The anchor holds hpi's last six levels; a history of eight that agrees within the
    # tolerance gives the two before them, and the anchor's six are kept bit for bit.
    model = _model("diff(lag=1)")
    nudged = [h * (1 + 0.5e-12) for h in HPI]
    with_history = model.predict(SCENARIOS, history={"hpi": nudged})
    exact = model.predict(SCENARIOS, history={"hpi": [*nudged[:2], *HPI[2:]]})

    assert with_history.to_dict() == exact.to_dict() == model.predict(SCENARIOS).to_dict()


@pytest.mark.core
def test_history_is_for_time_series_models_only():
    spec = {
        "kind": "linear",
        "target": {"series": "y"},
        "terms": [{"name": "const", "type": "const", "estimate": 1.0}],
    }

    with pytest.raises(InputError, match="history"):
        Model("m", spec).predict({}, history={"y": [1.0]})
    with pytest.raises(TypeError, match="history"):
        _model().predict(SCENARIOS, history=[1.0, 2.0])


@pytest.mark.oracle("pandas")
def test_history_as_a_frame_ends_at_the_origin_without_gaps():
    import pandas as pd

    model = _model("diff(lag=1)")
    index = pd.period_range("2024Q1", periods=8, freq="Q")
    frame = pd.DataFrame({"unemployment": UNEMPLOYMENT, "hpi": HPI}, index=index)

    same = model.predict(SCENARIOS, history=frame)
    assert same.to_dict() == model.predict(SCENARIOS).to_dict()
    with pytest.raises(InputError, match="ends at 2025Q3") as caught:
        model.predict(SCENARIOS, history=frame.iloc[:-1])
    assert caught.value.period == "2025Q3"
    with pytest.raises(InputError, match="2025Q3 after 2024Q4") as caught:
        model.predict(SCENARIOS, history=frame.drop(index[4:6]))
    assert caught.value.period == "2025Q3"


@pytest.mark.oracle("pandas")
def test_history_as_a_frame_one_period_past_the_origin_is_refused_naming_it_issue_48():
    import pandas as pd

    model = _model("diff(lag=1)")
    index = pd.period_range("2024Q2", periods=8, freq="Q")  # 2024Q2 to 2026Q1, the origin 2025Q4
    frame = pd.DataFrame({"unemployment": UNEMPLOYMENT, "hpi": HPI}, index=index)

    with pytest.raises(InputError, match="ends at 2026Q1") as caught:
        model.predict(SCENARIOS, history=frame)

    assert caught.value.period == "2026Q1"


# --- scenarios: what is refused ---------------------------------------------------------------


@pytest.mark.core
@pytest.mark.parametrize(
    ("frequency", "origin", "last"), [("Q", "9999Q2", "9999Q4"), ("M", "9999-10", "9999-12"),
                                      ("Y", "9997", "9999")],
)  # fmt: skip
def test_a_scenario_that_runs_past_the_year_9999_is_refused_issue_49_item_7(
    frequency, origin, last
):
    # A period label has a four-digit year (design §5.4): the path up to 9999's last period
    # scores, one period more is refused, and no label such as 10000Q1 is made.
    spec = {"kind": "linear", "target": {"series": "y"},
            "terms": [{"name": "const", "type": "const", "estimate": 1.0}],
            "time": {"frequency": frequency, "anchoring": {"rule": "none"},
                     "correction": "none"}}  # fmt: skip
    model = Model("far", spec, {"origin": origin, "gap": 0.0, "anchor": {}})

    for n in (1, 2):
        fc = model.predict({"s": {"x": [0.0] * n}})
        assert fc.period[-1] == _periods.label(_periods.ordinal(origin, frequency) + n, frequency)
    assert model.predict({"s": {"x": [0.0] * 2}}).period[-1] == last
    with pytest.raises(InputError) as caught:
        model.predict({"s": {"x": [0.0] * 3}})
    assert str(caught.value) == (
        f"scenario 's' has 3 periods after the origin {origin}, so it runs past {last}, the "
        "last period a label names (design §5.4)"
    )
    assert caught.value.period == last


@pytest.mark.core
def test_a_negative_variance_names_its_period_issue_49_item_1():
    # In a time-series scenario the row is a period: the message names it and sets period.
    spec = _spec()
    matrix = [row[:] for row in MATRIX]
    matrix[0][0] = -1.0  # indefinite along the constant
    spec["uncertainty"]["covariance"]["matrix"] = matrix
    state = _model().state
    model = Model("m", spec, state)

    with pytest.raises(InputError) as caught:
        model.predict(SCENARIOS, levels=0.9)

    assert caught.value.period == "2026Q1"
    assert str(caught.value).startswith("scenario 'base': the prediction variance is negative")
    assert "at 2026Q1: the stored covariance matrix is not positive semi-definite" in str(
        caught.value
    )


@pytest.mark.core
@pytest.mark.parametrize("level", [0.9999999999999999, np.float32(0.9), [0.8, 0.8]])
def test_a_time_series_model_refuses_the_levels_a_row_model_refuses_issue_49_item_7(level):
    with pytest.raises(InputError, match="level"):
        _model().predict(SCENARIOS, levels=level)
    assert _model().predict(SCENARIOS, levels=np.array(0.9)).levels == (0.9,)


@pytest.mark.core
def test_a_boolean_driver_is_a_0_1_indicator_issue_74():
    spec = {"kind": "linear", "target": {"series": "y"},
            "terms": [{"name": "const", "type": "const", "estimate": 1.0},
                      {"name": "d", "type": "series", "series": "d", "estimate": 2.0}],
            "time": {"frequency": "Q", "anchoring": {"rule": "none"}, "correction": "none"}}  # fmt: skip
    model = Model("b", spec, {"origin": ORIGIN, "gap": 0.0, "anchor": {}})

    assert model.predict({"s": {"d": [True, False, True]}}).mean.tolist() == [3.0, 1.0, 3.0]
    assert model.predict({"s": {"d": np.array([1.0, 0.0, 1.0])}}).mean.tolist() == [3.0, 1.0, 3.0]


TIME_CORRECTIONS = [
    ("", None, None),
    ("diff(lag=1)", None, None),
    ("log, diff(lag=1)", "closed_form", None),
    ("log", "smearing", {"factor": float(np.mean(np.exp(RESIDUALS)))}),
    ("boxcox(lmbda=0.5), diff(lag=1)", "quadrature", None),
    ("boxcox(lmbda=0.5)", "smearing", {"residuals": RESIDUALS}),
    ("growth(lag=1)", "simulation", None),
]


@pytest.mark.core
@pytest.mark.parametrize(("chain", "correction", "smearing"), TIME_CORRECTIONS)
def test_a_time_series_mean_does_not_depend_on_levels_issue_49_item_13(chain, correction, smearing):
    # Design §8.4: point forecasts never depend on the seed or on levels, whatever the
    # correction; the bounds of each level asked for are the same with or without the others.
    extra = {"draws": 400, "seed": 7} if correction == "simulation" else {}
    anchor = {"rate": [0.029, 0.031], "unemployment": UNEMPLOYMENT[-1:], "hpi": HPI[-6:]}
    model = _model(chain, anchor=anchor, correction=correction, smearing=smearing,
                   dist="normal", **extra)  # fmt: skip

    fcs = [model.predict(SCENARIOS, levels=lv) for lv in (None, (), (0.5,), 0.95, (0.95, 0.5))]

    for fc in fcs[1:]:
        np.testing.assert_array_equal(fc.mean, fcs[0].mean)
    np.testing.assert_array_equal(fcs[2].lower[0], fcs[4].lower[1])
    np.testing.assert_array_equal(fcs[3].upper[0], fcs[4].upper[0])


@pytest.mark.core
def test_an_empty_scenario_or_mapping_is_one_period_or_row_issue_49_item_7():
    # Decided (design §8.1): a mapping with no column is one row, as a mapping of scalars is,
    # so an intercept-only model's check is written {"input": {}} with one mean.
    spec = {"kind": "linear", "target": {"series": "y"},
            "terms": [{"name": "const", "type": "const", "estimate": 1.5}]}  # fmt: skip
    rows = Model("c", spec)
    timed = Model("c", {**spec, "time": {"frequency": "Q", "anchoring": {"rule": "none"},
                                         "correction": "none"}},
                  {"origin": ORIGIN, "gap": 0.0, "anchor": {}})  # fmt: skip

    assert rows.predict({}).mean.tolist() == [1.5]
    assert rows.predict({"id": 7}).mean.tolist() == [1.5]
    assert timed.predict({"s": {}}).period == ("2026Q1",)
    with pytest.raises(InputError, match="has no period after the origin"):
        timed.predict({"s": {"x": []}})


@pytest.mark.core
def test_a_missing_driver_is_refused_naming_scenario_and_series():
    with pytest.raises(InputError, match="scenario 'adverse'") as caught:
        _model().predict({"base": SCENARIOS["base"], "adverse": {"unemployment": [5.0]}})

    assert caught.value.series == "hpi" and "no column 'hpi'" in str(caught.value)


@pytest.mark.core
def test_a_non_finite_driver_is_refused_naming_series_and_period():
    path = {"unemployment": [4.2, math.nan, 4.5], "hpi": [186.0, 187.0, 188.0]}

    with pytest.raises(InputError, match=r"^scenario 'base': .*not finite") as caught:
        _model().predict({"base": path})

    assert caught.value.series == "unemployment" and caught.value.period == "2026Q2"


@pytest.mark.core
def test_a_masked_driver_entry_is_refused_naming_series_and_period_issue_43():
    """A masked entry is missing (§8.1), never the data under the mask (#43)."""
    path = {
        "unemployment": np.ma.masked_equal([4.2, -999.0, 4.5], -999.0),
        "hpi": np.ma.masked_array([186.0, 187.0, 188.0], mask=False),
    }

    with pytest.raises(InputError, match=r"^scenario 'base': .*not finite") as caught:
        _model().predict({"base": path})
    assert caught.value.series == "unemployment" and caught.value.period == "2026Q2"


@pytest.mark.core
def test_a_masked_history_entry_is_refused_naming_series_and_period_issue_43():
    model = _model("diff(lag=1)")
    history = {"hpi": np.ma.masked_array(HPI, mask=[i == 6 for i in range(8)])}  # 2025Q3

    with pytest.raises(InputError, match="not finite") as caught:
        model.predict(SCENARIOS, history=history)
    assert caught.value.series == "hpi" and caught.value.period == "2025Q3"


@pytest.mark.core
@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_a_history_level_that_is_not_finite_is_refused_where_the_anchor_has_one(bad):
    """Not an agreement with any anchor level (#49 item 7): |a - inf| <= 1e-12 * inf held."""
    model = _model("diff(lag=1)")
    history = {"hpi": [*HPI[-3:-1], bad]}  # shorter than the anchor, which is kept

    with pytest.raises(InputError, match="not finite") as caught:
        model.predict(SCENARIOS, history=history)
    assert caught.value.series == "hpi" and caught.value.period == ORIGIN


@pytest.mark.core
@pytest.mark.parametrize("levels", [None, ()], ids=["intervals", "mean"])
def test_an_overflowing_path_raises_only_the_input_error_14(levels):
    """NumPy's overflow RuntimeWarning does not escape before the InputError (#14)."""
    model = _model()
    spec = model.spec | {"terms": [t | {"estimate": 1e300} for t in model.spec["terms"]]}
    model = Model("m", spec, model.state)
    path = {"unemployment": [4.2, 1e10, 4.5], "hpi": [186.0, 187.0, 188.0]}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(InputError, match=r"^scenario 'base': .*not finite") as caught:
            model.predict({"base": path}, levels=levels)
    assert caught.value.period == "2026Q2"


@pytest.mark.core
def test_a_driver_outside_its_chains_domain_is_refused_naming_series_and_period():
    path = {"unemployment": [4.2, 4.3, 4.5], "hpi": [186.0, 187.0, -1.0]}
    anchor = {"rate": [0.031], "unemployment": [4.1], "hpi": [0.0, *HPI[-5:]]}

    with pytest.raises(InputError, match="growth") as caught:
        _model(anchor=anchor).predict({"base": path})

    assert caught.value.series == "hpi" and caught.value.period == "2024Q3"


@pytest.mark.core
def test_an_anchor_too_short_for_a_chain_and_lag_is_refused():
    anchor = {"rate": [0.031], "unemployment": [4.1], "hpi": HPI[-5:]}

    with pytest.raises(InputError, match="needs 6 levels") as caught:
        _model(anchor=anchor).predict(SCENARIOS)

    assert caught.value.series == "hpi" and caught.value.period == ORIGIN
    assert "growth(lag=4)" in str(caught.value) and "lag is 2" in str(caught.value)


@pytest.mark.core
def test_a_target_anchor_too_short_for_its_chain_is_refused():
    anchor = {"rate": [0.03], "unemployment": [4.1], "hpi": HPI[-6:]}

    with pytest.raises(InputError, match="target chain") as caught:
        _model("seasonal_diff(period=4), diff(lag=1)", anchor=anchor).predict(SCENARIOS)

    assert caught.value.series == "rate"


@pytest.mark.core
@pytest.mark.parametrize(
    ("data", "error", "match"),
    [
        ({}, InputError, "no scenario"),
        ({"base": {"unemployment": [], "hpi": []}}, InputError, "no period"),
        ({"base": {"unemployment": [4.0, 4.1], "hpi": [186.0]}}, InputError, "different numbers"),
        ({"unemployment": [4.2], "hpi": [186.0]}, TypeError, "scenario"),
        ([SCENARIOS["base"]], TypeError, "scenario names"),
        ({1: SCENARIOS["base"]}, TypeError, "string"),
    ],
)
def test_data_that_is_not_scenarios_is_refused(data, error, match):
    with pytest.raises(error, match=match):
        _model().predict(data)


@pytest.mark.oracle("pandas")
def test_a_scenario_or_history_frame_with_multiindex_columns_is_refused_issue_75_item_3():
    import pandas as pd

    index = pd.period_range("2026Q1", periods=5, freq="Q")
    columns = pd.MultiIndex.from_tuples([("unemployment", "u"), ("hpi", "h")])
    frame = pd.DataFrame(np.column_stack([SCENARIOS["base"]["unemployment"],
                                          SCENARIOS["base"]["hpi"]]),
                         index=index, columns=columns)  # fmt: skip

    with pytest.raises(InputError, match=r"^scenario 'base': the frame's columns have 2 levels"):
        _model().predict({"base": frame})
    past = frame.set_axis(pd.period_range("2024Q4", periods=5, freq="Q"))
    with pytest.raises(InputError, match=r"^the frame's columns have 2 levels"):
        _model().predict(SCENARIOS, history=past)


@pytest.mark.oracle("pandas")
def test_a_frame_indexed_by_period_scores_as_the_same_mapping():
    import pandas as pd

    index = pd.period_range("2026Q1", periods=5, freq="Q")
    frames = {k: pd.DataFrame(v, index=index) for k, v in SCENARIOS.items()}
    text = {k: pd.DataFrame(v, index=FUTURE) for k, v in SCENARIOS.items()}

    expected = _model().predict(SCENARIOS).to_dict()
    assert _model().predict(frames).to_dict() == expected
    assert _model().predict(text).to_dict() == expected


@pytest.mark.oracle("pandas")
@pytest.mark.parametrize(
    ("index", "period", "match"),
    [
        (["2026Q1", "2026Q2", "2026Q4", "2027Q1", "2027Q2"], "2026Q4", "after 2026Q2"),
        (["2025Q4", "2026Q1", "2026Q2", "2026Q3", "2026Q4"], "2025Q4", "starts at 2025Q4"),
        (["2026Q2", "2026Q1", "2026Q3", "2026Q4", "2027Q1"], "2026Q2", "starts at 2026Q2"),
        (["2026Q1", "2026Q1", "2026Q2", "2026Q3", "2026Q4"], "2026Q1", "after 2026Q1"),
        (["2026-01", "2026-02", "2026-03", "2026-04", "2026-05"], "2026-01", "not a period"),
        ([0, 1, 2, 3, 4], "0", "not a period"),
    ],
)
def test_a_frame_whose_periods_are_not_those_after_the_origin_is_refused(index, period, match):
    import pandas as pd

    frame = pd.DataFrame(SCENARIOS["base"], index=index)

    with pytest.raises(InputError, match=match) as caught:
        _model().predict({"base": frame})

    assert caught.value.period == period


# --- periods (core) ---------------------------------------------------------------------------


@pytest.mark.core
@pytest.mark.parametrize(
    ("frequency", "text", "after"),
    [
        ("Q", "2025Q4", "2026Q1"),
        ("M", "2025-12", "2026-01"),
        ("Y", "2025", "2026"),
        ("Q", "0999Q1", "0999Q2"),
        ("M", "0999-12", "1000-01"),
        ("Y", "0998", "0999"),
    ],
)
def test_periods_count_and_print_as_pandas_does(frequency, text, after):
    n = _periods.ordinal(text, frequency)

    assert _periods.label(n, frequency) == text
    assert _periods.label(n + 1, frequency) == after
    assert _periods.labels(n, 2, frequency) == [text, after]
    assert _periods.ordinal(text + " ", frequency) is None
    assert _periods.ordinal(4, frequency) is None


@pytest.mark.oracle("pandas")
@pytest.mark.parametrize("frequency", ["Q", "M", "Y"])
def test_period_labels_equal_pandas_periods(frequency):
    import pandas as pd

    index = pd.period_range("1999-01", periods=40, freq=frequency)

    labels = _periods.labels(_periods.ordinal(str(index[0]), frequency), 40, frequency)

    assert labels == [str(p) for p in index]


@pytest.mark.oracle("pandas")
def test_a_period_index_before_the_year_1000_reads_alike_on_every_pandas():
    """pandas before 3.1 prints the year 998 as 998 (998Q1), from 3.1 as 0998 (design §5.4)."""
    import pandas as pd

    state = dict(_model().to_dict()["state"], origin="0997Q4")
    model = Model("m", _spec(), state)
    index = pd.period_range("0998Q1", periods=5, freq="Q")
    frame = pd.DataFrame(SCENARIOS["base"], index=index)
    history = pd.DataFrame({"hpi": HPI}, index=pd.period_range("0996Q1", periods=8, freq="Q"))

    fc = model.predict({"base": frame}, history=history)

    assert fc.period == ("0998Q1", "0998Q2", "0998Q3", "0998Q4", "0999Q1")
    assert fc.to_dict() == model.predict({"base": SCENARIOS["base"]}).to_dict()


@pytest.mark.oracle("pandas")
def test_history_as_a_frame_without_rows_leaves_the_anchor_issue_79():
    import pandas as pd

    model = _model("diff(lag=1)")
    empty = pd.DataFrame(
        {"unemployment": [], "hpi": []}, index=pd.PeriodIndex([], freq="Q"), dtype=float
    )

    assert model.predict(SCENARIOS, history=empty).to_dict() == model.predict(SCENARIOS).to_dict()


@pytest.mark.core
def test_a_period_of_a_year_before_1000_reads_alike_from_every_pandas_issue_79():
    """pandas before 3.1 prints Period("0998Q1") as 998Q1; `_text` pads it as 3.1 does."""
    from dazmodel._inputs import _text

    class Period:  # named as pandas' class, printed as pandas before 3.1 prints it
        year = 998

        def __str__(self):
            return "998Q1"

    assert _text(Period()) == "0998Q1"
    assert _text("998Q1") == "998Q1"  # text is read as it is written
