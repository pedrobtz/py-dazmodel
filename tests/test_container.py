"""`Model` and `ModelSet` as frozen data, built in Python rather than read from a file (design §9).

The stored ids of design §11 (computed apart from the package, in
`tests/test_identity.py`) are the oracle for the ids the constructor
computes; the rest compares objects with the documents they were built from.
"""

import copy
import io
import pickle

import numpy as np
import pytest
from _documents import example

import dazmodel as dm
from dazmodel import Model, ModelSet, ValidationError
from dazmodel._limits import MAX_MODELS

pytestmark = pytest.mark.core

STORED = {
    "default_rate": "sha256:28a8672dbc62a2a0d05b178a03828643b647f52f3ec1e677071c70e65ca20bff",
    "churn": "sha256:a93c5d9a51dd8e338d94b84f02205263454d796671c277149c67657624dc1d04",
}


def _const(name: str, estimate: float) -> Model:
    spec = {
        "kind": "linear",
        "target": {"series": "y"},
        "terms": [{"name": "const", "type": "const", "estimate": estimate}],
    }
    return Model(name, spec)


def _entry(name: str = "churn") -> dict:
    return next(m for m in example("design-example")["models"] if m["name"] == name)


def _parts(entry: dict) -> dict:
    """The constructor's arguments for a model entry."""
    keys = ("inputs", "fit", "provenance", "card", "checks")
    return {
        "name": entry["name"],
        "spec": entry["spec"],
        "state": entry.get("state"),
        **{k: entry[k] for k in keys if k in entry},
    }


def _problems(call, *args, **kwargs) -> list[tuple[str, str]]:
    with pytest.raises(ValidationError) as caught:
        call(*args, **kwargs)
    return list(caught.value.problems)


# --- Model ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["default_rate", "churn"])
def test_the_constructor_computes_the_stored_id(name):
    m = Model(**_parts(_entry(name)))

    assert m.id == STORED[name]
    assert dm.identity(m) == m.id
    assert m == Model.from_dict(_entry(name))


def test_a_model_exposes_its_parts():
    entry = _entry("default_rate")

    m = Model.from_dict(entry)

    assert m.name == "default_rate"
    assert m.to_dict()["spec"] == entry["spec"]
    assert m.spec["terms"][1]["chain"][0] == {"op": "diff", "lag": 1}
    assert m.state["anchor"]["hpi"][-1] == 185.6
    assert m.inputs["unemployment"]["range"] == (3.4, 10.1)
    assert m.fit["sample"]["n"] == 84
    assert m.provenance["inference"] == "post_selection_naive"
    assert m.card is None
    assert m.checks is None
    assert set(m.annotations) == {"inputs", "fit", "provenance"}


def test_a_model_without_time_has_no_state():
    m = Model.from_dict(_entry("churn"))

    assert m.state is None
    assert m.checks[0]["mean"] == 0.1782864981307029
    assert "state" not in m.to_dict()


def test_to_dict_gives_the_entry_back_as_plain_json():
    entry = _entry("default_rate")

    out = Model.from_dict(entry).to_dict()

    assert out == entry
    assert type(out["spec"]["terms"]) is list
    assert type(out["spec"]) is dict
    assert list(out) == ["name", "id", "spec", "state", "inputs", "fit", "provenance"]


def test_a_model_is_frozen():
    m = Model.from_dict(_entry("default_rate"))

    with pytest.raises(AttributeError, match=r"^a Model is immutable; 'name' cannot be set$"):
        m.name = "other"
    with pytest.raises(AttributeError, match=r"^a Model is immutable; 'extra' cannot be set$"):
        m.extra = 1
    with pytest.raises(TypeError, match="'mappingproxy' object does not support item assignment"):
        m.spec["kind"] = "other"
    with pytest.raises(AttributeError, match="'tuple' object has no attribute 'append'"):
        m.spec["terms"].append({})
    with pytest.raises(TypeError, match="'tuple' object does not support item assignment"):
        m.state["anchor"]["hpi"][0] = 0.0


def test_a_model_does_not_share_the_callers_objects():
    entry = _entry("default_rate")
    m = Model.from_dict(entry)
    before = m.to_dict()

    entry["spec"]["terms"][0]["estimate"] = 99.0
    entry["state"]["anchor"]["hpi"].append(1.0)
    out = m.to_dict()
    out["spec"]["terms"][0]["estimate"] = 98.0

    assert m.to_dict() == before


def test_numpy_scalars_and_tuples_are_read_as_json():
    parts = _parts(_entry("churn"))
    parts["spec"]["terms"][1]["estimate"] = np.float64(-0.034)
    parts["spec"]["terms"] = tuple(parts["spec"]["terms"])
    parts["checks"][0]["input"]["tenure"] = np.int64(12)

    m = Model(**parts)

    assert m.id == STORED["churn"]
    assert type(m.spec["terms"][1]["estimate"]) is float
    assert type(m.checks[0]["input"]["tenure"]) is int


def test_integral_floats_in_integer_fields_become_integers():
    entry = _entry("default_rate")
    entry["spec"]["terms"][1]["lag"] = 0.0
    entry["spec"]["target"]["chain"][1]["lag"] = 1.0
    entry["spec"]["uncertainty"]["covariance"]["maxlags"] = 3.0
    entry["fit"]["sample"]["n"] = 84.0

    m = Model.from_dict(entry)

    assert type(m.spec["terms"][1]["lag"]) is int
    assert type(m.spec["target"]["chain"][1]["lag"]) is int
    assert type(m.spec["uncertainty"]["covariance"]["maxlags"]) is int
    assert type(m.fit["sample"]["n"]) is int
    assert (
        type(m.spec["uncertainty"]["df"]) is int
    )  # written 81 in the file: a number field keeps it
    assert m.id == STORED["default_rate"]


def test_constructor_problems_point_into_the_entry():
    parts = _parts(_entry("default_rate"))
    parts["spec"]["terms"][0]["estimate"] = float("nan")
    parts["fit"]["r2"] = float("inf")

    assert [p for p, _ in _problems(Model, **parts)] == ["/spec/terms/0/estimate", "/fit/r2"]

    parts = _parts(_entry("default_rate"))
    parts["spec"]["terms"][0]["series"] = "x"
    del parts["state"]

    assert [p for p, _ in _problems(Model, **parts)] == ["/spec/terms/0/series", "/state"]


def test_the_constructor_refuses_a_spec_that_is_not_an_object():
    assert _problems(Model, "m", [1, 2]) == [("/spec", "expected an object, found an array")]


def test_from_dict_needs_the_id_and_checks_it():
    entry = _entry("churn")
    del entry["id"]

    assert [p for p, _ in _problems(Model.from_dict, entry)] == ["/id"]

    entry["id"] = STORED["default_rate"]

    assert [p for p, _ in _problems(Model.from_dict, entry)] == ["/id"]


@pytest.mark.parametrize(
    ("value", "words"),
    [({1, 2}, "not a JSON value"), (b"x", "not a JSON value"), ({1: "a"}, "not a string")],
)
def test_values_that_are_not_json_are_refused(value, words):
    entry = _entry("churn")
    entry["fit"]["params"] = value

    ((pointer, message),) = _problems(Model.from_dict, entry)

    assert pointer == "/fit/params"
    assert words in message


def test_equal_values_make_equal_models():
    a = Model.from_dict(_entry("default_rate"))
    entry = _entry("default_rate")
    entry["spec"]["uncertainty"]["df"] = 81.0
    entry["state"]["gap"] = 0.004
    b = Model.from_dict(entry)

    assert a == b
    assert hash(a) == hash(b)
    assert a != Model.from_dict(_entry("churn"))
    assert a != "default_rate"


def test_true_is_not_one():
    entry = _entry("churn")
    entry["fit"]["params"] = {"C": 1}
    flagged = _entry("churn")
    flagged["fit"]["params"] = {"C": True}

    assert Model.from_dict(entry) != Model.from_dict(flagged)


def test_a_model_survives_pickle_and_copy():
    m = Model.from_dict(_entry("default_rate"))

    assert pickle.loads(pickle.dumps(m)) == m
    assert copy.copy(m) is m
    assert copy.deepcopy(m) is m


def test_the_repr_names_the_model():
    assert (
        repr(Model.from_dict(_entry("churn"))) == "Model(name='churn', id='sha256:a93c5d9a51dd...')"
    )


def test_numpy_booleans_are_booleans_and_a_surrogate_key_is_refused():
    entry = _entry("churn")
    entry["fit"]["params"] = {"fit_intercept": np.bool_(True)}

    assert Model.from_dict(entry).fit["params"]["fit_intercept"] is True

    entry["fit"]["params"] = {"\ud800": 1}
    ((pointer, message),) = _problems(Model.from_dict, entry)
    assert pointer == "/fit/params/\ud800"
    assert "surrogate" in message


def test_names_of_the_wrong_type_are_schema_problems_only():
    entry = _entry("churn")
    entry["name"] = 7
    entry["spec"]["terms"][1]["name"] = None

    assert [p for p, _ in _problems(Model.from_dict, entry)] == ["/name", "/spec/terms/1/name"]

    doc = example("design-example")
    doc["models"][0]["name"] = ["default_rate"]
    assert [p for p, _ in _problems(ModelSet.from_dict, doc)] == ["/models/0/name"]


def test_attributes_cannot_be_deleted():
    m = Model.from_dict(_entry("churn"))
    ms = ModelSet([m])

    with pytest.raises(AttributeError, match=r"^a Model is immutable; 'name' cannot be deleted$"):
        del m.name
    with pytest.raises(AttributeError, match=r"^a ModelSet is immutable; 'set' cannot be deleted$"):
        del ms.set


# --- ModelSet ---------------------------------------------------------------------------------


def _models() -> list[Model]:
    return [Model.from_dict(_entry("default_rate")), Model.from_dict(_entry("churn"))]


def test_a_model_set_is_a_read_only_sequence_of_models():
    models = _models()

    ms = ModelSet(models, set={"kind": "collection", "selected": None})

    assert len(ms) == 2
    assert list(ms) == models
    # Equal, not the same object: a member of a set block knows the set it is in (§5.6).
    assert ms[0] == models[0]
    assert ms[-1] == models[1]
    assert models[1] in ms
    assert ms[0:1] == (models[0],)
    assert ms != models
    assert ms.set == {"kind": "collection", "selected": None}
    with pytest.raises(IndexError, match="index out of range"):
        ms[2]
    with pytest.raises(AttributeError, match=r"^a ModelSet is immutable; 'extra' cannot be set$"):
        ms.extra = 1
    with pytest.raises(TypeError, match="'mappingproxy' object does not support item assignment"):
        ms.set["kind"] = "search"


def test_a_model_set_equals_the_document_it_was_built_from():
    doc = example("design-example")

    ms = ModelSet(_models(), set=doc["set"])

    assert ms == ModelSet.from_dict(doc)
    assert hash(ms) == hash(ModelSet.from_dict(doc))
    assert ms.to_dict() == doc
    assert ms != ModelSet(_models())


def test_an_empty_model_set_exists_but_does_not_save():
    ms = ModelSet()

    assert len(ms) == 0
    assert ms.set is None
    assert _problems(ms.save, io.BytesIO()) == [("/models", "a file needs at least one model")]


def test_a_model_set_holds_models_only():
    with pytest.raises(TypeError, match=r"models\[1\].*from_dict"):
        ModelSet([_models()[0], _entry("churn")])


def test_a_model_set_refuses_two_models_of_one_name():
    m = _models()[1]
    other = Model.from_dict(dict(_entry("default_rate"), name=m.name))

    ((pointer, message),) = _problems(ModelSet, [m, other])

    assert pointer == "/models/1/name"
    assert "/models/0" in message


def test_a_model_set_holds_at_most_the_limit():
    models = [_const(f"m{i}", float(i)) for i in range(MAX_MODELS + 1)]  # one id each

    assert len(ModelSet(models[:MAX_MODELS])) == MAX_MODELS
    ((pointer, message),) = _problems(ModelSet, models)
    assert pointer == "/models"
    assert f"at most {MAX_MODELS}" in message


def test_a_model_sets_set_is_validated_against_its_models():
    models = _models()
    unknown = "sha256:" + "2" * 64

    assert [p for p, _ in _problems(ModelSet, models, set={"kind": "bag"})] == ["/set/kind"]
    assert [
        p
        for p, _ in _problems(ModelSet, models, set={"kind": "search", "selected": {"id": unknown}})
    ] == ["/set/selected/id"]
    assert [
        p for p, _ in _problems(ModelSet, models, set={"kind": "search", "x": float("nan")})
    ] == ["/set/x"]


def test_from_dict_problems_point_into_the_document():
    doc = example("design-example")
    doc["models"][1]["spec"]["terms"][0]["estimate"] = "1"

    assert [p for p, _ in _problems(ModelSet.from_dict, doc)] == ["/models/1/spec/terms/0/estimate"]


def test_a_model_set_survives_pickle_and_copy():
    ms = ModelSet.from_dict(example("search"))

    assert pickle.loads(pickle.dumps(ms)) == ms
    assert copy.deepcopy(ms) is ms
    assert copy.copy(ms) is ms


def test_the_repr_names_the_models():
    assert repr(ModelSet(_models())) == "ModelSet(['default_rate', 'churn'])"


def test_the_names_are_exported():
    assert {"Model", "ModelSet", "load"} <= set(dm.__all__)


def test_equation_passes_latex_on():
    # Mutation testing (v0.2.0, #86): tests/test_equation.py, outside mutmut's selection,
    # checks the text itself; here, that `latex` reaches it.
    churn = ModelSet.from_dict(example("design-example"))["churn"]

    assert churn.equation() == "logit(E[churned]) = -1.12 - 0.034*tenure"
    assert churn.equation(latex=True) == (
        r"\operatorname{logit}(\mathrm{E}[\text{churned}]) = -1.12 - 0.034\,\text{tenure}"
    )
