"""`Model.reanchor` (design §5.4, D25, #94): a new `state` from history, the same id.

The oracle here is the state written out by hand from design §5.4 and §6:
the origin, the anchor (each series' last levels its chains and lags read,
copied from the history) and the gap (the target through its chain, or its
link, minus η at the origin, each term computed apart from the package),
and a model built from that state by hand, whose predictions the
re-anchored model's must equal to a relative 1e-13 (the gap is computed
apart). The stored ids are design §11's (`tests/test_identity.py`). `tests/adapters/test_statsmodels.py` compares a
re-anchored export with an export at the new origin and with `dazflow`'s
projection from it.
"""

import io
import json
import math

import numpy as np
import pytest
from _documents import example

import dazmodel as dm
from dazmodel import InputError, Model, ModelSet, UnsupportedError

pytestmark = pytest.mark.core

DEFAULT_RATE_ID = "sha256:28a8672dbc62a2a0d05b178a03828643b647f52f3ec1e677071c70e65ca20bff"

# default_rate's history to 2026Q2, two quarters past its origin (2025Q4).
RATE = [0.0214, 0.0221, 0.0233]
UNEMPLOYMENT = [4.1, 4.3, 4.6]
HPI = [182.9, 183.5, 184.1, 184.9, 185.6, 186.0, 186.9, 187.3]  # 2024Q3 to 2026Q2
HISTORY = {"default_rate": RATE, "unemployment": UNEMPLOYMENT, "hpi": HPI}
SCENARIO = {"base": {"unemployment": [4.7, 4.8, 4.8], "hpi": [188.0, 188.9, 189.5]}}


def _logit(p):
    return math.log(p / (1 - p))


def _default_rate() -> Model:
    (entry,) = [m for m in example("design-example")["models"] if m["name"] == "default_rate"]
    return Model.from_dict(entry)


def _expected_default_rate_state():
    eta = 0.0021 + 0.231 * (UNEMPLOYMENT[-1] - UNEMPLOYMENT[-2]) - 1.874 * (HPI[-3] / HPI[-7] - 1)
    observed = _logit(RATE[-1]) - _logit(RATE[-2])
    anchor = {"unemployment": UNEMPLOYMENT[-1:], "hpi": HPI[-6:], "default_rate": RATE[-1:]}
    return {"origin": "2026Q2", "gap": observed - eta, "anchor": anchor}


def _same_state(ours, theirs):
    assert ours["origin"] == theirs["origin"]
    assert ours["anchor"] == theirs["anchor"]
    assert ours["gap"] == pytest.approx(theirs["gap"], rel=1e-13, abs=1e-16)


def _gdp(**annotations) -> Model:
    (entry,) = [m for m in example("time-series")["models"] if m["name"] == "gdp_growth"]
    del entry["spec"]["errors"], entry["id"]
    entry.update(annotations)
    return Model.from_dict({**entry, "id": dm.identity(entry["spec"])})


def _share() -> Model:
    (entry,) = [m for m in example("time-series")["models"] if m["name"] == "share"]
    return Model.from_dict(entry)


def _logit_link() -> Model:
    spec = {
        "kind": "linear",
        "target": {"series": "p"},
        "link": "logit",
        "terms": [
            {"name": "const", "type": "const", "estimate": -1.0},
            {"name": "x", "type": "series", "series": "x", "estimate": 0.5},
        ],
        "uncertainty": None,
        "time": {"frequency": "Y", "anchoring": {"rule": "carry"}, "correction": "none"},
    }
    return Model("p", spec, {"origin": "2024", "gap": 0.0, "anchor": {}})


# --- the new state ------------------------------------------------------------------------------


def test_the_new_state_is_the_origin_anchor_and_gap_written_out_by_hand():
    model = _default_rate()

    moved = model.reanchor(HISTORY, origin="2026Q2")

    _same_state(moved.to_dict()["state"], _expected_default_rate_state())


def test_a_reanchored_model_projects_as_a_model_built_with_that_state():
    model = _default_rate()
    expected = _expected_default_rate_state()
    moved = model.reanchor(HISTORY, origin="2026Q2")
    by_hand = Model(model.name, model.spec, expected)  # the gap computed apart (#108)

    ours, theirs = moved.predict(SCENARIO), by_hand.predict(SCENARIO)

    assert ours.origin == "2026Q2" and ours.period == ("2026Q3", "2026Q4", "2027Q1")
    np.testing.assert_allclose(ours.mean, theirs.mean, rtol=1e-13, atol=0)
    np.testing.assert_allclose(ours.lower, theirs.lower, rtol=1e-13, atol=0)
    np.testing.assert_allclose(ours.upper, theirs.upper, rtol=1e-13, atol=0)


def test_a_trend_counts_to_the_new_origin_and_every_chain_reads_its_window():
    model = _gdp()
    rng = np.random.default_rng(3)
    gdp = [101.5, 101.9, 102.4]  # to 2026-03
    rate = [4.0, 3.75, 3.5]
    spread = (1 + rng.random(14) / 2).tolist()
    price = (100 + np.cumsum(rng.random(14))).tolist()

    moved = model.reanchor(
        {"gdp": gdp, "rate": rate, "spread": spread, "price": price}, origin="2026-03"
    )

    trend = (2026 - 2000) * 12 + 2 + 1  # 2026-03 counted from 2000-01, which counts 1
    eta = (
        0.0031
        - 1.2e-05 * trend
        - 0.0042 * (rate[-2] - rate[-3])
        + 0.0011 * (spread[-1] - spread[-13])
        + 0.21 * (math.log(price[-1]) - math.log(price[-13]))
    )
    expected = {
        "origin": "2026-03",
        "gap": (gdp[-1] / gdp[-2] - 1) - eta,
        "anchor": {
            "rate": rate[-2:],
            "spread": spread[-12:],
            "price": price[-12:],
            "gdp": gdp[-1:],
        },
    }
    _same_state(moved.to_dict()["state"], expected)


def test_a_link_takes_the_gap_on_its_scale():
    moved = _logit_link().reanchor({"p": [0.3, 0.25], "x": [1.0, 2.0]}, origin="2026")

    assert moved.state["gap"] == pytest.approx(_logit(0.25) - (-1.0 + 0.5 * 2.0), rel=1e-15)
    assert moved.state["anchor"] == {}


def test_a_target_chain_that_consumes_nothing_anchors_no_target_level():
    # share: a boxcox target, a logit driver; nothing reads a level before a period.
    moved = _share().reanchor({"share": [0.43], "x": [0.4]}, origin="2026Q3")

    gap = (0.43**0.5 - 1) / 0.5 - (-0.3 + 0.12 * _logit(0.4))
    _same_state(moved.to_dict()["state"], {"origin": "2026Q3", "gap": gap, "anchor": {}})


def test_reanchor_reads_a_series_two_terms_read_as_far_back_as_the_farther():
    # Mutation testing (v0.2.0, #86): hpi's level (no chain or lag) after its growth term
    # reads 6 levels back; the anchor keeps the 6, and the term, at 0, moves no gap.
    model = _default_rate()
    level = {"name": "hpi_level", "type": "series", "series": "hpi", "estimate": 0.0}
    spec = {**model.to_dict()["spec"], "terms": [*model.to_dict()["spec"]["terms"], level]}
    matrix = [[*row, 0.0] for row in spec["uncertainty"]["covariance"]["matrix"]]
    covariance = {**spec["uncertainty"]["covariance"], "matrix": [*matrix, [0.0] * 4]}
    spec["uncertainty"] = {**spec["uncertainty"], "covariance": covariance}
    wider = Model("wider", spec, model.to_dict()["state"])

    moved = wider.reanchor(HISTORY, origin="2026Q2")

    _same_state(moved.to_dict()["state"], _expected_default_rate_state())


def test_an_origin_before_the_current_one_is_taken_as_given():
    moved = _default_rate().reanchor({k: v[:-1] for k, v in HISTORY.items()}, origin="2026Q1")

    assert moved.state["origin"] == "2026Q1"
    assert moved.to_dict()["state"]["anchor"]["hpi"] == HPI[-7:-1]


@pytest.mark.oracle("pandas")
def test_an_origin_may_be_a_pandas_period():
    import pandas as pd

    moved = _default_rate().reanchor(HISTORY, origin=pd.Period("2026Q2", freq="Q"))

    assert moved.state["origin"] == "2026Q2"


# --- the model around the state -----------------------------------------------------------------


def test_the_id_is_unchanged_and_the_original_model_untouched():
    model = _default_rate()
    before = model.to_dict()

    moved = model.reanchor(HISTORY, origin="2026Q2")

    assert moved.id == model.id == DEFAULT_RATE_ID == dm.identity(moved.spec)
    assert moved is not model and moved != model
    assert model.to_dict() == before
    assert model.state["origin"] == "2025Q4"


def test_checks_are_dropped_and_every_other_annotation_is_kept():
    model = _gdp(notes={"by": "a newer producer"})
    share = _share()
    assert share.checks

    moved = model.reanchor(
        {"gdp": [1.0, 1.1], "rate": [1.0] * 3, "spread": [1.0] * 13, "price": [1.0] * 13},
        origin="2026-03",
    )
    shared = share.reanchor({"share": [0.43], "x": [0.4]}, origin="2026Q3")

    assert shared.checks is None and "checks" not in shared.annotations
    assert "checks" not in shared.to_dict()
    assert dict(moved.annotations) == dict(model.annotations)
    assert moved.annotations["notes"] == {"by": "a newer producer"}
    assert moved.card == model.card and moved.inputs == model.inputs and moved.fit == model.fit


def test_a_reanchored_model_saves_and_loads_to_itself():
    moved = _default_rate().reanchor(HISTORY, origin="2026Q2")
    buffer = io.BytesIO()

    moved.save(buffer)
    (back,) = dm.load(io.BytesIO(buffer.getvalue()))

    assert back == moved and back.id == DEFAULT_RATE_ID
    assert back.state["origin"] == "2026Q2"


def test_a_model_from_a_set_still_cites_the_set_when_saved():
    ms = ModelSet.from_dict(example("design-example"))
    assert ms.id is not None
    moved = ms["default_rate"].reanchor(HISTORY, origin="2026Q2")
    buffer = io.BytesIO()

    moved.save(buffer)

    (entry,) = json.loads(buffer.getvalue())["models"]
    assert entry["provenance"]["set"] == ms.id
    assert entry["state"]["origin"] == "2026Q2"
    assert "set" not in (moved.provenance or {})


def test_a_model_built_alone_saves_as_it_is():
    moved = _default_rate().reanchor(HISTORY, origin="2026Q2")
    buffer = io.BytesIO()

    moved.save(buffer)

    (entry,) = json.loads(buffer.getvalue())["models"]
    assert entry["provenance"] == dict(moved.provenance)


# --- history as a frame (pandas) ----------------------------------------------------------------


def _periods(start, n):
    import pandas as pd

    return pd.period_range(start, periods=n, freq="Q")


def _frame(index=None, **columns):
    import pandas as pd

    columns = columns or {
        "default_rate": [math.nan] * 5 + RATE,
        "unemployment": [math.nan] * 5 + UNEMPLOYMENT,
        "hpi": HPI,
        "unread": ["a"] * 8,
    }
    if index is None:
        index = pd.period_range("2024Q3", periods=len(next(iter(columns.values()))), freq="Q")
    return pd.DataFrame(columns, index=index)


@pytest.mark.oracle("pandas")
def test_a_frame_indexed_by_period_reanchors_at_its_last_period_as_the_mapping_does():
    model = _default_rate()

    by_frame = model.reanchor(_frame())
    by_text = model.reanchor(_frame(index=[f"{y}Q{q}" for y, q in [(2024, 3), (2024, 4)] + [(2025, q) for q in range(1, 5)] + [(2026, 1), (2026, 2)]]))  # fmt: skip

    assert by_frame == by_text == model.reanchor(HISTORY, origin="2026Q2")


@pytest.mark.oracle("pandas")
def test_a_frame_reanchors_by_default_at_the_last_period_every_series_has():
    import pandas as pd

    frame = _frame()
    frame.loc[pd.Period("2026Q2", freq="Q"), "default_rate"] = math.nan  # not yet observed
    frame.loc[pd.Period("2026Q3", freq="Q")] = [math.nan, 4.8, 188.0, "b"]

    moved = _default_rate().reanchor(frame)

    expected = _default_rate().reanchor({k: v[:-1] for k, v in HISTORY.items()}, origin="2026Q1")
    assert moved == expected and moved.state["origin"] == "2026Q1"


@pytest.mark.oracle("pandas")
def test_a_frame_reanchors_at_an_origin_inside_it():
    moved = _default_rate().reanchor(_frame(), origin="2026Q1")

    expected = _default_rate().reanchor({k: v[:-1] for k, v in HISTORY.items()}, origin="2026Q1")
    assert moved == expected
    # Mutation testing (v0.2.0, #86): the frame's last period, named, is inside it.
    assert _default_rate().reanchor(_frame(), origin="2026Q2") == _default_rate().reanchor(_frame())


@pytest.mark.oracle("pandas")
@pytest.mark.parametrize("origin", ["2024Q2", "2026Q3"])
def test_an_origin_outside_the_frame_is_refused_naming_it(origin):
    with pytest.raises(InputError, match=f"origin {origin} is not in the history, which runs from 2024Q3 to 2026Q2") as info:  # fmt: skip
        _default_rate().reanchor(_frame(), origin=origin)

    assert info.value.period == origin


@pytest.mark.oracle("pandas")
def test_a_frame_reanchors_at_its_first_period_where_the_history_suffices_issue_108():
    # share reads no level before a period, so its first period is a whole history.
    frame = _frame(index=_periods("2026Q3", 2), share=[0.43, 0.5], x=[0.4, 0.45])

    moved = _share().reanchor(frame, origin="2026Q3")

    gap = (0.43**0.5 - 1) / 0.5 - (-0.3 + 0.12 * _logit(0.4))
    _same_state(moved.to_dict()["state"], {"origin": "2026Q3", "gap": gap, "anchor": {}})
    assert moved == _share().reanchor({"share": [0.43], "x": [0.4]}, origin="2026Q3")


@pytest.mark.oracle("pandas")
def test_a_frame_whose_first_period_is_too_short_a_history_is_refused_naming_it_issue_108():
    # At 2024Q3, the frame's first period, unemployment's difference reads 2024Q2.
    with pytest.raises(InputError, match="series 'unemployment' needs 2 levels up to the origin 2024Q3, from 2024Q2") as info:  # fmt: skip
        _default_rate().reanchor(_frame(), origin="2024Q3")

    assert (info.value.series, info.value.period) == ("unemployment", "2024Q2")


@pytest.mark.oracle("pandas")
def test_a_frame_with_no_period_or_no_shared_period_is_refused():
    frame = _frame()

    # Mutation testing (v0.2.0, #86): the whole messages.
    with pytest.raises(InputError, match=r"^history has no periods: give the levels up to the new origin$"):  # fmt: skip
        _default_rate().reanchor(frame.iloc[:0])
    with pytest.raises(InputError) as info:
        _default_rate().reanchor(frame.iloc[:4])
    assert str(info.value) == (
        "history has no period at which every series the model reads has a value: "
        "'unemployment', 'hpi', 'default_rate'"
    )


@pytest.mark.oracle("pandas")
def test_a_frame_whose_periods_are_not_consecutive_is_refused_naming_the_period():
    frame = _frame().drop(index=_frame().index[2])

    with pytest.raises(InputError, match="history has 2025Q2 after 2024Q4") as info:
        _default_rate().reanchor(frame)

    assert info.value.period == "2025Q2"


@pytest.mark.oracle("pandas")
def test_a_frame_not_indexed_by_periods_is_refused():
    with pytest.raises(InputError) as info:
        _default_rate().reanchor(_frame().reset_index(drop=True))

    assert str(info.value) == (  # Mutation testing (v0.2.0, #86): frame_periods' whole message
        "history is indexed by '0', which is not a period of frequency 'Q' (such as 2025Q4): "
        "index it by period, a pandas PeriodIndex or the periods as text"
    )


# --- refusals -----------------------------------------------------------------------------------


def test_a_model_without_a_time_layer_is_refused():
    churn = ModelSet.from_dict(example("design-example"))["churn"]

    with pytest.raises(InputError) as info:
        churn.reanchor({"tenure": [1.0]}, origin="2026Q1")

    assert str(info.value) == (  # Mutation testing (v0.2.0, #86): the whole message
        "re-anchoring moves a time-series model's origin; this model has no time layer "
        "(spec.time), so it has no state"
    )


def test_a_model_with_ar_errors_is_refused():
    (entry,) = [m for m in example("time-series")["models"] if m["name"] == "gdp_growth"]
    model = Model.from_dict(entry)

    with pytest.raises(UnsupportedError) as info:
        model.reanchor({}, origin="2026-03")

    assert str(info.value) == (  # Mutation testing (v0.2.0, #86): the whole message
        "this model has AR errors (spec.errors), whose state dazmodel does not compute yet "
        "(design §4, §5.4)"
    )


def test_a_mapping_without_an_origin_is_refused():
    with pytest.raises(InputError, match="name the period they end at, the new origin"):
        _default_rate().reanchor(HISTORY)


@pytest.mark.parametrize("origin", ["2026-03", "2026", "2026Q5", 2026, ["2026Q2"]])
def test_an_origin_that_is_not_a_period_of_the_frequency_is_refused(origin):
    with pytest.raises(InputError, match="not a period of frequency 'Q'") as info:
        _default_rate().reanchor(HISTORY, origin=origin)

    # Mutation testing (v0.2.0, #86): text names its period; another value names none.
    assert info.value.period == (origin if isinstance(origin, str) else None)


@pytest.mark.parametrize("missing", ["default_rate", "unemployment", "hpi"])
def test_history_without_a_series_the_model_reads_is_refused_naming_it(missing):
    history = {k: v for k, v in HISTORY.items() if k != missing}

    with pytest.raises(InputError) as info:
        _default_rate().reanchor(history, origin="2026Q2")

    assert str(info.value) == (  # Mutation testing (v0.2.0, #86): the whole message
        f"history has no series '{missing}', which the model reads (its target and every "
        "series its terms read, in levels)"
    )

    assert info.value.series == missing


@pytest.mark.parametrize(
    ("series", "short", "period", "levels", "why"),
    [
        ("hpi", HPI[2:], "2024Q4", 7, "its terms' chains and lags"),
        ("unemployment", UNEMPLOYMENT[-1:], "2026Q1", 2, "its terms' chains and lags"),
        ("default_rate", RATE[-1:], "2026Q1", 2, "its chain"),
    ],
)
def test_history_too_short_for_the_chains_and_lags_is_refused_naming_series_and_period(
    series, short, period, levels, why
):
    history = {**HISTORY, series: short}

    with pytest.raises(InputError) as info:
        _default_rate().reanchor(history, origin="2026Q2")

    assert str(info.value) == (  # Mutation testing (v0.2.0, #86): the whole message
        f"series '{series}' needs {levels} levels up to the origin 2026Q2, from {period} "
        f"({why} read {levels - 1} before a period), and history gives {len(short)}"
    )

    assert (info.value.series, info.value.period) == (series, period)


def test_a_level_that_is_not_finite_where_it_is_read_is_refused_naming_series_and_period():
    history = {**HISTORY, "hpi": [*HPI[:-1], math.inf]}

    with pytest.raises(InputError, match="not finite") as info:
        _default_rate().reanchor(history, origin="2026Q2")

    assert (info.value.series, info.value.period) == ("hpi", "2026Q2")


def test_a_target_outside_its_chains_domain_is_refused_naming_series_and_period():
    history = {**HISTORY, "default_rate": [0.02, 1.5]}

    with pytest.raises(InputError, match="between 0 and 1") as info:
        _default_rate().reanchor(history, origin="2026Q2")

    assert (info.value.series, info.value.period) == ("default_rate", "2026Q2")


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_a_gap_with_no_value_on_the_links_scale_is_refused(p):
    with pytest.raises(InputError, match="the gap at the origin 2026 is the observed target") as info:  # fmt: skip
        _logit_link().reanchor({"p": [p], "x": [1.0]}, origin="2026")

    assert (info.value.series, info.value.period) == ("p", "2026")


def test_a_mapping_of_one_level_each_is_too_short_where_a_lag_reads_before_it_issue_108():
    history = {k: v[-1:] for k, v in HISTORY.items()}

    with pytest.raises(InputError, match="series 'unemployment' needs 2 levels up to the origin 2026Q2, from 2026Q1") as info:  # fmt: skip
        _default_rate().reanchor(history, origin="2026Q2")

    assert (info.value.series, info.value.period) == ("unemployment", "2026Q1")


@pytest.mark.parametrize("history", [None, [1.0, 2.0], "2026Q2"])
def test_history_that_is_neither_a_frame_nor_a_mapping_is_a_type_error(history):
    with pytest.raises(TypeError) as info:
        _default_rate().reanchor(history, origin="2026Q2")

    assert str(info.value) == (  # Mutation testing (v0.2.0, #86): the whole message
        "history is a pandas DataFrame indexed by period or a mapping of series names to "
        f"levels ending at the new origin, not a {type(history).__name__}"
    )


def test_history_whose_column_does_not_hold_numbers_is_refused_naming_it():
    with pytest.raises(InputError, match="column 'hpi' does not hold numbers") as info:
        _default_rate().reanchor({**HISTORY, "hpi": ["a"] * 8}, origin="2026Q2")

    assert info.value.series == "hpi"


def test_reanchoring_needs_no_pandas(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pandas", None)

    moved = _default_rate().reanchor(HISTORY, origin="2026Q2")

    _same_state(moved.to_dict()["state"], _expected_default_rate_state())
