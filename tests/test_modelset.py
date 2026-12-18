"""`ModelSet` as the loading interface: lookup, the default model, selection, the set id,
extraction, and the `checks` every way in rescores (design §5.6, §8.6, §9, D15).

The oracles: design §11's example and its stored ids; `hashlib` over the
canonical bytes of §5.6's set document, computed here apart from the
package, and the set ids stored below; and `Model.predict` itself, which a
check must reproduce to 1e-10.
"""

import copy
import hashlib
import io
import json
import math
import pickle

import pytest
from _documents import example

import dazmodel as dm
from dazmodel import AmbiguousModelError, Model, ModelSet, Prediction, ValidationError
from dazmodel._limits import CHECK

pytestmark = pytest.mark.core

DEFAULT_RATE = "sha256:28a8672dbc62a2a0d05b178a03828643b647f52f3ec1e677071c70e65ca20bff"
CHURN = "sha256:a93c5d9a51dd8e338d94b84f02205263454d796671c277149c67657624dc1d04"

# The set ids of two example files, computed once with hashlib and struct over §5.6's
# document, encoded by hand as §7.1 says (numbers as big-endian binary64 hex strings).
SEARCH_SET = "sha256:685e004f6d2f13fe04c2374fe09c110d909d16b18fbbee395e7cb858f91d4a45"
DESIGN_SET = "sha256:b7027399dd8a2a5579398b35a41f1c1adc02659af6b4d651f07491ef07c5c4f0"


def _load(doc: dict) -> ModelSet:
    return dm.load(io.BytesIO(json.dumps(doc).encode("utf-8")))


def _problems(doc: dict) -> list[tuple[str, str]]:
    with pytest.raises(ValidationError) as caught:
        _load(doc)
    return list(caught.value.problems)


def _const(name: str, estimate: float, **parts) -> Model:
    spec = {
        "kind": "linear",
        "target": {"series": "y"},
        "terms": [{"name": "const", "type": "const", "estimate": estimate}],
    }
    return Model(name, spec, **parts)


def _set_id(doc: dict) -> str:
    """§5.6's set id, written out from the design: not the package's code."""
    the_set = doc["set"]
    body = {k: the_set[k] for k in ("kind", "entries", "search", "incumbent") if k in the_set}
    hashed = {"dazmodel": 1, "models": [m["id"] for m in doc["models"]], "set": body}
    return "sha256:" + hashlib.sha256(dm.canonical(hashed)).hexdigest()


# --- lookup -----------------------------------------------------------------------------------


def test_a_model_is_found_by_position_name_id_and_unique_id_prefix():
    ms = ModelSet.from_dict(example("design-example"))

    assert ms[0].name == ms[-1 - 1].name == "default_rate"
    assert ms["churn"].id == CHURN
    assert ms[DEFAULT_RATE].name == "default_rate"
    assert ms["sha256:28a8"].name == "default_rate"  # design §9's example
    assert ms["sha256:a"].name == "churn"
    assert [m.name for m in ms[0:2]] == ["default_rate", "churn"]


def test_names_are_the_models_names_in_file_order():
    ms = ModelSet.from_dict(example("search"))

    assert ms.names == ("m1", "m2", "m3")
    assert ModelSet().names == ()


def test_an_unknown_name_or_id_is_a_key_error_naming_it():
    ms = ModelSet.from_dict(example("design-example"))

    with pytest.raises(KeyError, match="no model is named 'gdp'"):
        ms["gdp"]
    with pytest.raises(KeyError, match="no model's id starts with 'sha256:ff'"):
        ms["sha256:ff"]
    with pytest.raises(IndexError, match="index out of range"):
        ms[2]


def _sharing_a_first_digit() -> tuple[Model, Model]:
    """Two models whose ids share their first hex digit, found by trying constants in order."""
    seen: dict[str, Model] = {}
    for k in range(100):
        m = _const(f"m{k}", float(k))
        digit = m.id[len("sha256:")]
        if digit in seen:
            return seen[digit], m
        seen[digit] = m
    raise AssertionError("unreachable: 17 ids always share a digit")


def test_an_id_prefix_that_matches_two_models_is_refused_naming_both():
    a, b = _sharing_a_first_digit()
    ms = ModelSet([a, b])
    prefix = a.id[: len("sha256:") + 1]

    with pytest.raises(AmbiguousModelError) as caught:
        ms[prefix]

    assert a.name in str(caught.value) and b.name in str(caught.value)
    assert isinstance(caught.value, LookupError)
    assert ms[a.id] is not ms[b.id]
    assert ms[a.id].name == a.name


def test_the_bare_id_prefix_is_ambiguous_with_two_models_and_not_with_one():
    ms = ModelSet.from_dict(example("design-example"))

    with pytest.raises(AmbiguousModelError) as caught:
        ms["sha256:"]
    # Mutation testing (v0.2.0, #86): the whole message.
    assert str(caught.value) == (
        "the id prefix 'sha256:' matches 2 models, 'default_rate', 'churn': give more of the id"
    )
    assert ModelSet([ms[1]])["sha256:"].name == "churn"


@pytest.mark.parametrize("key", [1.0, None, ("churn",), b"churn"])
def test_a_key_that_is_not_a_position_name_or_id_is_a_type_error(key):
    ms = ModelSet.from_dict(example("design-example"))

    with pytest.raises(TypeError, match="indexed by position, name or id prefix"):
        ms[key]


def test_in_takes_a_model_a_name_or_an_id_prefix():
    ms = ModelSet.from_dict(example("design-example"))

    assert ms[1] in ms
    assert "churn" in ms
    assert DEFAULT_RATE in ms
    assert "sha256:28a8" in ms
    assert "gdp" not in ms
    assert "sha256:ff" not in ms
    assert 3 not in ms
    # Mutation testing (v0.2.0, #86): a model that is not one of the set's.
    assert Model("other", ms[1].spec) not in ms  # churn's spec, not churn


# --- the default model and predict (D15) ------------------------------------------------------

ROWS = {"tenure": [12, 24]}


def test_the_default_is_the_only_model():
    churn = ModelSet.from_dict(example("design-example"))["churn"]
    ms = ModelSet([churn])

    assert ms.default == churn
    assert ms.default.name == "churn"


def test_the_default_is_the_selected_model():
    ms = ModelSet.from_dict(example("cross-section"))  # selects 'price'

    assert ms.default.name == "price"


def test_two_models_none_selected_have_no_default():
    ms = ModelSet.from_dict(example("design-example"))

    with pytest.raises(AmbiguousModelError, match="2 models and none is selected"):
        _ = ms.default
    with pytest.raises(LookupError, match="no model"):
        _ = ModelSet().default


def test_predict_on_one_model_is_that_models_prediction():
    churn = ModelSet.from_dict(example("design-example"))["churn"]

    got = ModelSet([churn]).predict(ROWS)

    assert type(got) is Prediction
    assert got.to_dict() == churn.predict(ROWS).to_dict()
    # Mutation testing (v0.2.0, #86): `what` is passed on; churn's logit makes it matter.
    link = ModelSet([churn]).predict(ROWS, what="link")
    assert link.to_dict() == churn.predict(ROWS, what="link").to_dict()
    assert link.mean.tolist() != got.mean.tolist()


def test_predict_on_a_selected_model_is_its_prediction_with_every_argument():
    ms = ModelSet.from_dict(example("cross-section"))
    data = {"area": [80.0, 120.0]}

    got = ms.predict(data, levels=0.9, what="link")

    assert type(got) is Prediction
    assert got.to_dict() == ms["price"].predict(data, levels=0.9, what="link").to_dict()


def test_predict_on_two_unselected_models_is_refused_never_a_list():
    ms = ModelSet.from_dict(example("design-example"))

    with pytest.raises(AmbiguousModelError, match="none is selected"):
        ms.predict(ROWS)


def test_predict_on_a_selected_time_series_model_passes_history():
    ms = ModelSet.from_dict(example("design-example")).select("default_rate", date="2026-12-17")
    scenario = {"base": {"unemployment": [4.2, 4.4], "hpi": [186.0, 187.1]}}
    history = {"hpi": [180.0, 181.2, 182.0, 183.5, 184.1, 184.9, 185.6]}

    got = ms.predict(scenario, history=history, levels=())

    assert got.to_dict() == ms[0].predict(scenario, history=history, levels=()).to_dict()
    # Mutation testing (v0.2.0, #86): the history is read, so one that disagrees is refused.
    with pytest.raises(dm.InputError, match="disagree"):
        ms.predict(scenario, history={"hpi": [*history["hpi"][:-1], 999.0]}, levels=())


# --- select -----------------------------------------------------------------------------------


def test_select_returns_a_new_set_recording_the_choice():
    ms = ModelSet.from_dict(example("design-example"))

    chosen = ms.select("default_rate", reviewer="pb", date="2026-12-17", reason="signs as expected")

    assert chosen is not ms
    assert ms.set["selected"] is None
    assert chosen.to_dict()["set"] == {
        "kind": "collection",
        "selected": {
            "id": DEFAULT_RATE,
            "reviewer": "pb",
            "date": "2026-12-17",
            "reason": "signs as expected",
        },
    }
    assert chosen.default.name == "default_rate"


@pytest.mark.parametrize("key", ["churn", CHURN, "sha256:a9", 1, -1])
def test_select_takes_whatever_indexing_takes(key):
    ms = ModelSet.from_dict(example("design-example"))

    assert ms.select(key, date="2026-12-17").set["selected"]["id"] == CHURN


def test_select_keeps_the_set_id_and_every_model_id():
    ms = ModelSet.from_dict(example("search"))

    chosen = ms.select("m2", reviewer="pb", reason="fewer terms")

    assert chosen.id == ms.id
    assert [m.id for m in chosen] == [m.id for m in ms]
    assert chosen.set["entries"] == ms.set["entries"]
    assert chosen.set["full_results"] == "search-3.parquet"
    assert chosen.select("m3").id == ms.id


def test_select_dates_the_choice_today_unless_told(monkeypatch):
    monkeypatch.setattr(dm._container, "_today", lambda: "2031-01-02")
    ms = ModelSet.from_dict(example("search"))

    assert ms.select("m1").set["selected"] == {"id": ms["m1"].id, "date": "2031-01-02"}


def test_select_without_a_set_starts_a_collection():
    churn = ModelSet.from_dict(example("design-example"))["churn"]

    chosen = ModelSet([churn]).select("churn", date="2026-12-17")

    assert chosen.to_dict()["set"] == {
        "kind": "collection",
        "selected": {"id": CHURN, "date": "2026-12-17"},
    }


def test_select_refuses_what_indexing_refuses():
    ms = ModelSet.from_dict(example("design-example"))

    with pytest.raises(KeyError, match="no model is named 'gdp'"):
        ms.select("gdp")
    with pytest.raises(AmbiguousModelError, match=r"^the id prefix 'sha256:' matches 2 models"):
        ms.select("sha256:")
    with pytest.raises(ValidationError) as caught:
        ms.select("churn", reviewer=7)
    assert caught.value.problems[0][0] == "/set/selected/reviewer"


def test_a_selected_set_saves_and_loads_with_its_choice():
    ms = ModelSet.from_dict(example("search")).select("m3", reviewer="pb", date="2026-12-17")
    out = io.BytesIO()

    ms.save(out)
    back = dm.load(io.BytesIO(out.getvalue()))

    assert back == ms
    assert back.default.name == "m3"


# --- the set id (§5.6) ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "stored"), [("search", SEARCH_SET), ("design-example", DESIGN_SET)]
)
def test_the_set_id_is_the_hash_of_section_5_6s_document(name, stored):
    doc = example(name)

    assert ModelSet.from_dict(doc).id == _set_id(doc) == stored


def test_a_set_without_a_set_block_has_no_id():
    assert ModelSet.from_dict(example("time-series")).id is None
    assert ModelSet().id is None


def test_the_set_id_ignores_selected_full_results_and_unknown_keys():
    doc = example("search")
    base = ModelSet.from_dict(doc).id
    doc["set"]["selected"] = {"id": doc["models"][0]["id"], "reviewer": "pb"}
    doc["set"]["full_results"] = "elsewhere.parquet"
    doc["set"]["x_note"] = [1, 2]

    assert ModelSet.from_dict(doc).id == base


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["set"].update(kind="challenge"),
        lambda d: d["set"]["entries"][d["models"][0]["id"]].update(rank=4),
        lambda d: d["set"]["search"].update(engine="greedy"),
        lambda d: d["set"].update(incumbent={"id": d["models"][0]["id"]}),
        lambda d: d["models"].reverse(),
        lambda d: d["models"].pop(),
        lambda d: d["set"].pop("entries"),
    ],
    ids=["kind", "entries", "search", "incumbent", "model order", "a model less", "no entries"],
)
def test_the_set_id_changes_with_what_it_hashes(edit):
    doc = example("search")
    base = ModelSet.from_dict(doc).id
    edit(doc)
    if len(doc["models"]) < 3:
        doc["set"]["entries"].pop(next(reversed(doc["set"]["entries"])))

    assert ModelSet.from_dict(doc).id == _set_id(doc) != base


def test_the_set_id_changes_with_a_models_spec_but_not_its_state():
    doc = example("design-example")
    base = ModelSet.from_dict(doc).id
    doc["models"][0]["state"]["gap"] = 0.5
    assert ModelSet.from_dict(doc).id == base

    doc["models"][1]["spec"]["terms"][0]["estimate"] = -1.13
    doc["models"][1]["id"] = dm.identity(doc["models"][1]["spec"])
    del doc["models"][1]["checks"]
    assert ModelSet.from_dict(doc).id != base


# --- add and table ----------------------------------------------------------------------------


def test_add_returns_a_new_set_with_the_model_last_and_the_set_kept():
    ms = ModelSet.from_dict(example("search"))
    extra = _const("m4", 0.1)

    grown = ms.add(extra)

    assert grown is not ms and len(ms) == 3
    assert grown.names == ("m1", "m2", "m3", "m4")
    assert grown.set == ms.set
    assert grown["m4"] == extra
    assert grown.id == _set_id(grown.to_dict()) != ms.id


def test_add_refuses_a_second_model_of_one_name_or_one_id():
    ms = ModelSet([_const("a", 1.0)])

    with pytest.raises(ValidationError) as by_name:
        ms.add(_const("a", 2.0))
    with pytest.raises(ValidationError) as by_id:
        ms.add(_const("b", 1.0))
    with pytest.raises(TypeError) as not_a_model:
        ms.add({"name": "c"})
    # Mutation testing (v0.2.0, #86): the whole message.
    assert str(not_a_model.value) == (
        "models[1] is a dict, not a Model; read a model entry with Model.from_dict"
    )

    assert [p for p, _ in by_name.value.problems] == ["/models/1/name"]
    assert [p for p, _ in by_id.value.problems] == ["/models/1/id"]
    assert "'a'" in by_id.value.problems[0][1]


def test_table_has_one_row_per_model_with_its_fit_statistics():
    ms = ModelSet.from_dict(example("design-example"))

    assert ms.table() == [
        {
            "name": "default_rate",
            "id": DEFAULT_RATE,
            "estimator": "statsmodels.OLS",
            "terms": ("const", "d_unemp", "hpi_g4_l2"),
            "r2": 0.62,
        },
        {
            "name": "churn",
            "id": CHURN,
            "estimator": "sklearn.LogisticRegression",
            "terms": ("const", "tenure"),
            "r2": None,
        },
    ]


def test_table_lists_every_numeric_fit_statistic_in_first_seen_order():
    ms = ModelSet.from_dict(example("cross-section"))

    rows = ms.table()

    assert [list(r) for r in rows] == [["name", "id", "estimator", "terms", "deviance"]] * 3
    assert [r["deviance"] for r in rows] == [1803.2, None, None]
    assert [r["estimator"] for r in rows] == ["statsmodels.GLM", None, None]
    assert json.loads(json.dumps(rows)) == [dict(r, terms=list(r["terms"])) for r in rows]


def test_table_keeps_a_models_name_id_and_terms_over_fit_numbers_so_named():
    # Mutation testing (v0.2.0, #86): `fit` may hold any key (§7.2), a number named like a
    # column of the table among them; the column stays the model's, and is not listed twice.
    doc = example("design-example")
    doc["models"][0]["fit"].update(name=1.0, id=2.0, terms=3.0, aic=4.0)

    rows = ModelSet.from_dict(doc).table()

    assert [list(r) for r in rows] == [["name", "id", "estimator", "terms", "aic", "r2"]] * 2
    assert rows[0]["name"] == "default_rate" and rows[0]["id"] == DEFAULT_RATE
    assert rows[0]["terms"] == ("const", "d_unemp", "hpi_g4_l2") and rows[0]["aic"] == 4.0


# --- extraction -------------------------------------------------------------------------------


def test_extraction_keeps_the_model_id_and_cites_the_set():
    ms = ModelSet.from_dict(example("search"))
    out = io.BytesIO()

    ms["m2"].save(out)
    back = dm.load(io.BytesIO(out.getvalue()))

    assert back[0].id == ms["m2"].id
    assert back.set is None
    assert dict(back[0].provenance) == {
        "producer": "dazsubset 0.1.0",
        "search": "search-3",
        "set": ms.id,
        "inference": "post_selection_naive",
    }


def test_extraction_after_selection_cites_the_same_set_id():
    ms = ModelSet.from_dict(example("search"))
    out = io.BytesIO()

    ms.select("m3", date="2026-12-17")["m3"].save(out)

    assert dm.load(io.BytesIO(out.getvalue()))[0].provenance["set"] == ms.id


def test_extraction_adds_provenance_to_a_model_that_had_none():
    ms = ModelSet.from_dict(example("search"))
    out = io.BytesIO()

    ms["m3"].save(out)

    assert json.loads(out.getvalue())["models"][0]["provenance"] == {"set": ms.id}


def test_a_model_outside_a_set_block_saves_unchanged():
    ms = ModelSet.from_dict(example("time-series"))
    alone = _const("a", 1.0)
    for m in (ms["sales"], alone):
        out = io.BytesIO()
        m.save(out)
        assert json.loads(out.getvalue()) == {"schema": "dazmodel/1", "models": [m.to_dict()]}


def test_a_member_still_cites_its_set_after_pickle_and_copy():
    ms = ModelSet.from_dict(example("search"))
    for m in (pickle.loads(pickle.dumps(ms["m3"])), copy.copy(ms["m3"]), copy.deepcopy(ms["m3"])):
        out = io.BytesIO()
        m.save(out)
        assert m == ms["m3"]
        assert json.loads(out.getvalue())["models"][0]["provenance"] == {"set": ms.id}


def test_the_model_in_memory_is_the_model_in_the_file():
    ms = ModelSet.from_dict(example("search"))

    assert ms["m1"] == Model.from_dict(example("search")["models"][0])
    assert "set" not in ms["m1"].provenance
    assert ms["m1"].to_dict() == example("search")["models"][0]


# --- one id, one model; names that are not ids --------------------------------------------------


def test_a_file_with_two_models_of_one_spec_is_refused_at_the_second_id():
    doc = example("search")
    doc["models"].append(dict(doc["models"][0], name="m1_again"))

    (problem,) = _problems(doc)

    assert problem[0] == "/models/3/id"
    assert "/models/0" in problem[1] and "'m1'" in problem[1]


def test_a_model_set_of_two_models_of_one_spec_is_refused():
    with pytest.raises(ValidationError) as caught:
        ModelSet([_const("a", 1.0), _const("b", 2.0), _const("c", 1.0)])

    assert [p for p, _ in caught.value.problems] == ["/models/2/id"]


@pytest.mark.parametrize("name", ["sha256:", "sha256:28a8", "sha256:x"])
def test_a_name_that_reads_as_an_id_is_refused(name):
    doc = example("design-example")
    doc["models"][1]["name"] = name

    (problem,) = _problems(doc)

    assert problem[0] == "/models/1/name"
    assert "read as an id" in problem[1]
    with pytest.raises(ValidationError) as caught:
        _const(name, 1.0)
    assert caught.value.problems[0][0] == "/name"


@pytest.mark.parametrize("name", ["sha256", "SHA256:x", "x sha256:", "Sha256:1"])
def test_a_name_that_only_looks_like_an_id_loads(name):
    assert _const(name, 1.0).name == name


# --- checks (§8.6) ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["design-example", "cross-section", "time-series"])
def test_the_example_files_checks_rescore_with_predict(name):
    doc = example(name)
    ms = _load(doc)
    checked = 0
    for m in ms:
        for check in m.checks or ():
            data = {"check": check["input"]} if m.state is not None else check["input"]
            got = m.predict(_plain(data), levels=())
            assert list(got.mean) == pytest.approx(_list(check["mean"]), rel=0, abs=1e-12)
            checked += 1
    assert checked


def _plain(x):
    if isinstance(x, tuple):
        return list(x)
    if hasattr(x, "items"):
        return {k: _plain(v) for k, v in x.items()}
    return x


def _list(x):
    return list(x) if isinstance(x, tuple | list) else [x]


def test_a_file_whose_check_fails_is_refused_naming_the_model():
    doc = example("design-example")
    doc["models"][1]["checks"][0]["mean"] = 0.1783  # the rounded figure: off by 1.4e-5

    ((pointer, message),) = _problems(doc)

    assert pointer == "/models/1/checks/0/mean"
    assert "'churn'" in message
    assert "0.1782864981307029" in message


def test_a_check_is_rescored_from_the_files_state():
    doc = example("time-series")
    doc["models"][2]["state"]["gap"] = 0.003

    pointers = [p for p, _ in _problems(doc)]

    assert pointers == ["/models/2/checks/0/mean/0"]


def test_every_failing_check_is_reported_with_every_other_problem():
    doc = example("cross-section")
    doc["models"][0]["checks"][0]["mean"] = 0.4
    doc["models"][1]["checks"].append({"input": {"area": [1, 2]}, "mean": [12.81, 13.0]})
    doc["models"][2]["name"] = "claims"

    assert [p for p, _ in _problems(doc)] == [
        "/models/2/name",
        "/models/0/checks/0/mean",
        "/models/1/checks/1/mean/1",
    ]


def _zero(mean, **extra) -> dict:
    """A file of one model whose mean is 0.0 exactly, with one check of `mean`."""
    m = _const("zero", 0.0)
    entry = dict(m.to_dict(), checks=[{"input": {}, "mean": mean, **extra}])
    return {"schema": "dazmodel/1", "models": [entry]}


def _big(mean) -> dict:
    m = _const("big", 1e6)
    return {
        "schema": "dazmodel/1",
        "models": [dict(m.to_dict(), checks=[{"input": {}, "mean": mean}])],
    }


@pytest.mark.parametrize("mean", [0.0, 0.99 * CHECK, CHECK, -CHECK, 5e-324])
def test_a_check_within_the_tolerance_loads(mean):
    assert len(_load(_zero(mean))) == 1


@pytest.mark.parametrize(
    "mean", [math.nextafter(CHECK, 1), -math.nextafter(CHECK, 1), 1.01 * CHECK]
)
def test_a_check_past_the_tolerance_is_refused(mean):
    assert [p for p, _ in _problems(_zero(mean))] == ["/models/0/checks/0/mean"]


def test_the_tolerance_is_relative_above_one():
    assert CHECK == 1e-10
    assert len(_load(_big(1e6 + 2 * CHECK))) == 1  # 2e-10 apart: absolute would refuse it
    assert len(_load(_big(1e6 * (1 + 0.99 * CHECK)))) == 1
    assert [p for p, _ in _problems(_big(1e6 * (1 + 1.01 * CHECK)))] == ["/models/0/checks/0/mean"]


def test_a_check_with_several_rows_is_compared_row_by_row():
    doc = example("design-example")
    m = Model.from_dict(doc["models"][1])
    rows = m.predict({"tenure": [12, 24, 36]}).mean.tolist()
    doc["models"][1]["checks"] = [{"input": {"tenure": [12, 24, 36]}, "mean": rows}]
    assert len(_load(doc)) == 2

    doc["models"][1]["checks"][0]["mean"] = rows[:2]
    ((pointer, message),) = _problems(doc)
    assert pointer == "/models/1/checks/0/mean"
    assert "2 values" in message and "3 rows" in message


def test_a_check_whose_input_cannot_be_scored_is_refused_at_its_input():
    doc = example("design-example")
    doc["models"][1]["checks"][0]["input"] = {"age": 12}

    ((pointer, message),) = _problems(doc)

    assert pointer == "/models/1/checks/0/input"
    assert "'churn'" in message and "'tenure'" in message


def test_a_check_value_that_is_not_a_number_is_refused_by_the_schema():
    doc = example("design-example")
    doc["models"][1]["checks"][0]["input"] = {"tenure": "12"}

    assert [p for p, _ in _problems(doc)] == ["/models/1/checks/0/input/tenure"]


def test_a_time_series_check_needs_the_states_origin():
    doc = example("time-series")
    del doc["models"][2]["checks"][0]["origin"]
    assert [p for p, _ in _problems(doc)] == ["/models/2/checks/0/origin"]

    doc = example("time-series")
    doc["models"][2]["checks"][0]["origin"] = "2025Q4"
    ((pointer, message),) = _problems(doc)
    assert pointer == "/models/2/checks/0/origin"
    assert "2026Q1" in message


def test_a_check_that_is_not_an_object_is_the_schemas_problem_alone():
    doc = example("time-series")
    doc["models"][2]["checks"][0] = 1

    assert [p for p, _ in _problems(doc)] == ["/models/2/checks/0"]


def test_a_check_without_a_time_layer_has_no_origin():
    doc = example("design-example")
    doc["models"][1]["checks"][0]["origin"] = "2025Q4"

    assert [p for p, _ in _problems(doc)] == ["/models/1/checks/0/origin"]


def test_a_simulated_check_follows_the_stored_seed():
    doc = example("time-series")
    gdp = doc["models"][0]
    del gdp["spec"]["errors"]
    gdp["id"] = dm.identity(gdp["spec"])
    scenario = {"rate": [4.0, 3.75], "spread": [1.3, 1.4], "price": [101.5, 101.9]}
    mean = Model.from_dict(gdp).predict({"check": scenario}, levels=()).mean.tolist()
    gdp["checks"] = [{"origin": "2025-12", "input": scenario, "mean": mean}]
    assert len(_load(doc)) == 3

    gdp["spec"]["time"]["seed"] += 1
    gdp["id"] = dm.identity(gdp["spec"])
    assert _problems(doc)[0][0].startswith("/models/0/checks/0/mean")


def test_a_check_on_a_model_with_ar_errors_needs_a_newer_dazmodel():
    doc = example("time-series")
    doc["models"][0]["checks"] = [{"origin": "2025-12", "input": {"rate": [4.0]}, "mean": [101.0]}]

    ((pointer, message),) = _problems(doc)

    assert pointer == "/models/0/checks"
    assert "needs a newer dazmodel" in message


def test_a_model_that_fails_its_schema_is_not_rescored():
    doc = example("design-example")
    doc["models"][1]["spec"]["terms"][1]["estimate"] = "big"
    doc["models"][1]["id"] = "sha256:" + "0" * 64

    assert [p for p, _ in _problems(doc)] == ["/models/1/spec/terms/1/estimate"]


def test_the_model_constructor_rescores_its_checks():
    with pytest.raises(ValidationError) as caught:
        _const("zero", 0.0, checks=[{"input": {}, "mean": 1.0}])

    ((pointer, message),) = caught.value.problems
    assert pointer == "/checks/0/mean"
    assert "'zero'" in message
    assert _const("zero", 0.0, checks=[{"input": {}, "mean": 0.0}]).checks[0]["mean"] == 0.0
    with pytest.raises(ValidationError) as caught:
        Model.from_dict(dict(_const("zero", 0.0).to_dict(), checks=[{"input": {}, "mean": 1}]))
    assert [p for p, _ in caught.value.problems] == ["/checks/0/mean"]
