"""Model terms: a model that reads other models' predictions (design §5.3, §8.8, D26).

The scoring oracle is NumPy's weighted sum of each member's own
`Model.predict`, whose numbers have their own oracles; the conformance
corpus compares the same sums with statsmodels' and dazflow's means.
"""

import copy
import io
import pickle

import numpy as np
import pytest

import dazmodel as dm
from dazmodel import (
    AmbiguousModelError,
    InputError,
    Model,
    ModelSet,
    UnsupportedError,
    ValidationError,
)

pytestmark = pytest.mark.core

TIME = {"frequency": "Q", "anchoring": {"rule": "none"}, "correction": "none"}
ROWS = {"u": [1.0, 2.0, 4.0], "v": [0.5, 0.25, 3.0]}
PATHS = {"base": {"u": [1.0, 2.0, 4.0], "v": [0.5, 0.25, 3.0]}, "low": {"u": [0.1], "v": [9.0]}}


def model(name, const, series=None, b=0.0, *, link=None, time=False, lag=0, origin="2025Q4",
          target="y", gap=0.0, **kw) -> Model:  # fmt: skip
    terms = [{"name": "const", "type": "const", "estimate": const}]
    if series:
        term = {"name": series, "type": "series", "series": series, "estimate": b}
        terms.append({**term, "lag": lag} if lag else term)
    spec = {"kind": "linear", "target": {"series": target}, "terms": terms}
    if link:
        spec["link"] = link
    state = None
    if time:
        spec["time"] = {**TIME, "anchoring": {"rule": "carry"}}
        anchor = {series: [float(i + 2) for i in range(lag)]} if lag else {}
        state = {"origin": origin, "gap": gap, "anchor": anchor}
    return Model(name, spec, state, **kw)


def top(parts, *, name="top", link=None, time=False, origin="2025Q4", extra=(), given=None,
        spec=None, **kw) -> Model:  # fmt: skip
    """A model of `parts`, each (model, estimate)."""
    terms = [{"name": m.name, "type": "model", "model": m.id, "estimate": b} for m, b in parts]
    body = {"kind": "linear", "target": {"series": "top"}, "terms": [*extra, *terms]}
    if link:
        body["link"] = link
    if time:
        body["time"] = TIME
    state = {"origin": origin, "gap": 0.0, "anchor": {}} if time else None
    given = [m for m, _ in parts] if given is None else given
    return Model(name, {**body, **(spec or {})}, state, members=given, **kw)


A = model("a", 1.0, "u", 0.5)
B = model("b", -1.0, "v", 0.3, link="log")
TA = model("a", 1.0, "u", 0.5, time=True, lag=2)
TB = model("b", -1.0, "v", 0.3, link="log", time=True, gap=0.2)


def pointers(exc) -> list[str]:
    return [p for p, _ in exc.value.problems]


def test_a_model_scores_the_weighted_sum_of_its_members_means():
    own = {"name": "u", "type": "series", "series": "u", "estimate": 2.0}
    m = top([(A, 0.25), (B, 0.75)], extra=[own])
    want = 2.0 * np.array(ROWS["u"]) + 0.25 * A.predict(ROWS).mean + 0.75 * B.predict(ROWS).mean
    got = m.predict(ROWS)
    np.testing.assert_allclose(got.mean, want, rtol=1e-15)
    assert got.levels == () and got.lower is None
    assert m.members == (A, B)
    linked = top([(A, 0.25), (B, 0.75)], link="log")
    eta = 0.25 * A.predict(ROWS).mean + 0.75 * B.predict(ROWS).mean
    np.testing.assert_allclose(linked.predict(ROWS).mean, np.exp(eta), rtol=1e-15)
    np.testing.assert_allclose(linked.predict(ROWS, what="link").mean, eta, rtol=1e-15)


def test_a_time_series_model_scores_each_member_from_its_own_state():
    m = top([(TA, 0.25), (TB, 0.75)], time=True)
    want = 0.25 * TA.predict(PATHS).mean + 0.75 * TB.predict(PATHS).mean
    got = m.predict(PATHS)
    np.testing.assert_allclose(got.mean, want, rtol=1e-15)
    assert got.scenario == ("base",) * 3 + ("low",)
    assert got.period == ("2026Q1", "2026Q2", "2026Q3", "2026Q1")
    # A history reaches the members, whose anchors it must agree with.
    longer = {"u": [7.0, 2.0, 3.0]}
    np.testing.assert_array_equal(m.predict(PATHS, history=longer).mean, got.mean)
    with pytest.raises(InputError, match="model 'a': ") as exc:
        m.predict(PATHS, history={"u": [2.0, 9.0]})
    assert exc.value.series == "u"


def test_members_that_read_no_series_take_the_rows_of_the_data():
    flat, other = model("flat", 2.0), model("other", 4.0)
    m = top([(flat, 0.5), (other, 0.5)])
    assert m.predict({"unread": ["p", "q"]}).mean.tolist() == [3.0, 3.0]
    assert top([(flat, 1.0), (A, 1.0)]).predict(ROWS).mean.tolist() == [3.5, 4.0, 5.0]
    timed = model("flat", 2.0, time=True)
    got = top([(timed, 0.5)], time=True).predict({"s": {"unread": [0, 0, 0]}})
    assert got.mean.tolist() == [1.0, 1.0, 1.0]


def test_a_refusal_and_a_note_name_the_member():
    m = top([(A, 0.5), (B, 0.5)])
    with pytest.raises(InputError, match="no column 'v'"):
        m.predict({"u": [1.0]})
    with pytest.raises(InputError, match=r"^model 'b': .*position 1") as exc:
        m.predict({"u": [1.0, 1.0], "v": [1.0, np.nan]})
    assert exc.value.series == "v"
    with pytest.raises(InputError, match="no uncertainty"):
        m.predict(ROWS, levels=0.9)
    ranged = model("a", 1.0, "u", 0.5, inputs={"u": {"range": [0, 3]}})
    (note,) = top([(ranged, 1.0)]).predict(ROWS).notes
    assert note.startswith("model 'a': u is outside its fitted range")
    timed = model("a", 1.0, "u", 0.5, time=True, inputs={"u": {"range": [0, 3]}})
    (note,) = top([(timed, 1.0)], time=True).predict({"s": {"u": [5.0]}}).notes
    assert note.startswith("model 'a': scenario 's': u is outside")


def test_editing_a_member_changes_the_id_and_a_member_must_be_given():
    edited = model("a", 1.0, "u", 0.5000001)
    assert top([(A, 1.0)]).id != top([(edited, 1.0)]).id
    with pytest.raises(ValidationError, match="pass it in members") as exc:
        top([(A, 1.0)], given=[])
    assert pointers(exc) == ["/spec/terms/0/model"]
    assert top([(A, 1.0)], given=ModelSet([B, A])).members == (A,)  # the others are ignored
    with pytest.raises(TypeError, match=r"members\[0\] is a str"):
        top([(A, 1.0)], given=["a"])
    with pytest.raises(ValidationError, match="two different models"):
        top([(A, 1.0)], given=[A, model("renamed", 1.0, "u", 0.5)])


@pytest.mark.parametrize(
    ("build", "pointer", "message"),
    [
        (lambda: top([(top([(A, 1.0)]), 1.0)], name="outer"), "terms/0/model", "itself"),
        (lambda: top([(TA, 1.0)]), "terms/0/model", "has frequency 'Q' and this one no time"),
        (lambda: top([(A, 1.0)], time=True), "terms/0/model", "no time layer and this one"),
        (lambda: top([(TA, 1.0)], time=True, origin="2026Q1"), "terms/0/model", "same origin"),
        (lambda: top([(TA, 1.0)], time=True, spec={"target": {"series": "u"}}), "terms/0/model",
         "this model's target"),
        (lambda: top([(A, 1.0)], spec={"uncertainty": {
            "covariance": {"type": "nonrobust", "matrix": [[1.0]]}, "dist": "normal"}}),
         "uncertainty", "no uncertainty"),
    ],
)  # fmt: skip
def test_what_a_model_term_may_read(build, pointer, message):
    with pytest.raises(ValidationError, match=message) as exc:
        build()
    assert pointers(exc) == [f"/spec/{pointer}"]


@pytest.mark.parametrize("key", ["series", "lag", "chain", "start"])
def test_a_model_term_has_no_other_key(key):
    value = {"series": "u", "lag": 0, "chain": [], "start": "2025Q1"}[key]
    term = {"name": "a", "type": "model", "model": A.id, "estimate": 1.0, key: value}
    spec = {"kind": "linear", "target": {"series": "y"}, "terms": [term]}
    with pytest.raises(ValidationError) as exc:
        Model("m", spec, members=[A])
    assert f"/spec/terms/0/{key}" in pointers(exc)


def test_a_file_round_trips_whatever_its_order_and_predicts_with_the_reading_model():
    m = top([(TA, 0.25), (TB, 0.75)], time=True)
    want = m.predict(PATHS).mean
    for models in ([m, TA, TB], [TA, m, TB]):
        buffer = io.BytesIO()
        ModelSet(models).save(buffer)
        ms = dm.load(io.BytesIO(buffer.getvalue()))
        assert ms == ModelSet(models)
        assert ms.default == m
        np.testing.assert_array_equal(ms.predict(PATHS).mean, want)
        assert ms["top"].members[0] is ms["a"]
    with pytest.raises(AmbiguousModelError):
        _ = ModelSet([m, TA, TB, model("c", 1.0)]).default


def test_a_saved_or_pickled_model_carries_its_members():
    m = top([(A, 0.25), (B, 0.75)])
    extracted = ModelSet([A, m, B], set={"kind": "collection"})["top"]
    for one in (m, extracted):
        for again in (pickle.loads(pickle.dumps(one)), copy.deepcopy(one)):
            assert again == one and hash(again) == hash(one) and again.members == (A, B)
        buffer = io.BytesIO()
        one.save(buffer)
        ms = dm.load(io.BytesIO(buffer.getvalue()))
        assert ms.names == ("top", "a", "b") and ms.default.id == m.id
        np.testing.assert_array_equal(ms.predict(ROWS).mean, m.predict(ROWS).mean)
    set_id = ModelSet([A, m, B], set={"kind": "collection"}).id
    assert [x.provenance["set"] for x in ms] == [set_id] * 3


def test_a_set_holds_the_members_and_its_own_are_the_ones_read():
    m = top([(TA, 1.0)], time=True)
    with pytest.raises(ValidationError, match="no model of the file") as exc:
        ModelSet([TB, m])
    assert pointers(exc) == ["/models/1/spec/terms/0/model"]
    # The same spec from another state: the set's own model is read, and equality sees it.
    moved = Model(TA.name, TA.spec, {**TA.state, "gap": 5.0})
    ms = ModelSet([moved, m])
    assert ms["top"] != m and ms["top"].id == m.id
    np.testing.assert_array_equal(ms["top"].predict(PATHS).mean, moved.predict(PATHS).mean)
    later = Model(TA.name, TA.spec, {**TA.state, "origin": "2026Q1"})
    with pytest.raises(ValidationError, match="same origin") as exc:
        ModelSet([later, m])
    assert pointers(exc) == ["/models/1/spec/terms/0/model"]


def test_checks_are_rescored_through_the_members():
    good = {"input": ROWS, "mean": A.predict(ROWS).mean.tolist()}
    m = top([(A, 1.0)], checks=[good])
    doc = ModelSet([m, A]).to_dict()
    assert ModelSet.from_dict(doc)["top"] == m
    doc["models"][0]["checks"][0]["mean"][1] += 1e-6
    with pytest.raises(ValidationError) as exc:
        ModelSet.from_dict(doc)
    assert pointers(exc) == ["/models/0/checks/0/mean/1"]
    # A check that held from the member's old state does not from the set's.
    path = {"input": PATHS["base"], "origin": "2025Q4",
            "mean": TA.predict({"s": PATHS["base"]}).mean.tolist()}  # fmt: skip
    timed = top([(TA, 1.0)], time=True, checks=[path])
    moved = Model(TA.name, TA.spec, {**TA.state, "gap": 5.0})
    with pytest.raises(ValidationError) as exc:
        ModelSet([moved, timed])
    assert pointers(exc) == ["/models/1/checks/0/mean/0"]


def test_a_check_is_bounded_by_what_its_members_take_together():
    rows = 1000
    wide = Model("wide", {"kind": "linear", "target": {"series": "y"}, "terms": [
        {"name": f"c{i}", "type": "const", "estimate": 0.0} for i in range(2001)]})  # fmt: skip
    also = Model("also", {**wide.to_dict()["spec"], "link": "log"})
    check = {"input": {"n": [0.0] * rows}, "mean": [0.0] * rows}
    with pytest.raises(ValidationError, match="2 member models take 4002000 values"):
        top([(wide, 1.0), (also, 0.0)], checks=[check])
    assert top([(wide, 1.0)], checks=[check]).checks


def test_a_broken_member_is_reported_alone_and_ar_errors_are_refused():
    doc = ModelSet([top([(A, 1.0)], checks=[{"input": {"u": 1.0}, "mean": 1.5}]), A]).to_dict()
    doc["models"][1]["spec"]["extra"] = 1
    with pytest.raises(ValidationError) as exc:
        ModelSet.from_dict(doc)
    assert pointers(exc) == ["/models/1/spec/extra"]
    ar = Model("ar", {**A.to_dict()["spec"], "errors": {"ar": [0.5]}})
    with pytest.raises(UnsupportedError, match="AR errors"):
        top([(ar, 1.0)]).predict(ROWS)
    with pytest.raises(ValidationError, match="'ar' has AR errors"):
        top([(ar, 1.0)], checks=[{"input": {"u": 1.0}, "mean": 1.5}])


def test_a_segmented_set_routes_to_a_model_with_members():
    m = top([(A, 0.5), (B, 0.5)])
    seg = dm.segmented({"x": m, "y": A}, by="k")
    assert seg.names == ("top", "a", "b")
    got = seg.predict({"k": ["y", "x", "x"], **ROWS})
    want = np.where([True, False, False], A.predict(ROWS).mean, m.predict(ROWS).mean)
    np.testing.assert_allclose(got.mean, want, rtol=1e-15)
    assert got.model == ("a", "top", "top")
    buffer = io.BytesIO()
    seg.save(buffer)
    assert dm.load(io.BytesIO(buffer.getvalue())) == seg
    with pytest.raises(InputError, match=r"model 'top' \(k = 'x'\): model 'b': .*position 2"):
        seg.predict({"k": ["y", "x", "x"], "u": [1.0] * 3, "v": [1.0, 1.0, np.inf]})


def test_reanchoring_and_the_equation():
    m = top([(TA, 0.25), (TB, 0.75)], time=True)
    with pytest.raises(UnsupportedError, match="re-anchor each"):
        m.reanchor({"top": [1.0]}, origin="2026Q1")
    assert m.equation() == "top[t] = 0.25*model(a)[t] + 0.75*model(b)[t]"
    assert r"\widehat{" in m.equation(latex=True)
    assert m.coefficients == {"a": 0.25, "b": 0.75}
    # Re-anchor the members, then build the model again at their origin: the same id.
    moved = [x.reanchor({"u": [2.0, 3.0, 4.0], "v": [1.0], "y": [2.0]}, origin="2026Q1")
             for x in (TA, TB)]  # fmt: skip
    again = Model(m.name, m.spec, {**m.state, "origin": "2026Q1"}, members=moved)
    assert again.id == m.id and again.predict(PATHS).origin == "2026Q1"


def test_the_command_line_predicts_with_the_reading_model(tmp_path, capsys):
    from dazmodel._cli import main

    m = top([(A, 0.25), (B, 0.75)])
    m.save(tmp_path / "m.json")
    lines = [f"{u},{v}" for u, v in zip(ROWS["u"], ROWS["v"], strict=True)]
    (tmp_path / "d.csv").write_text("\n".join(["u,v", *lines]) + "\n")
    assert main(["predict", str(tmp_path / "m.json"), str(tmp_path / "d.csv")]) == 0
    out = capsys.readouterr().out.split()
    assert out[0] == "mean" and [float(v) for v in out[1:]] == m.predict(ROWS).mean.tolist()
    assert main(["show", str(tmp_path / "m.json")]) == 0
    assert "0.25*model(a)" in capsys.readouterr().out
