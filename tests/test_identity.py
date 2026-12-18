"""`identity()`: a model's id is the hash of its `spec`, and only its `spec` (design §7.1).

The stored ids of the two models of design §11 were computed apart from
the package (`hashlib` over the bytes §7.1 describes), so a change to the
canonical form shows as a changed id here.
"""

import copy
import enum
import hashlib
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
import pytest

import dazmodel as dm
from dazmodel import ValidationError, canonical, identity

pytestmark = pytest.mark.core

# The two models of design §11, as a reader parses them from the file.
DEFAULT_RATE = json.loads("""
{"name": "default_rate", "id": "sha256:28a8672dbc62a2a0d05b178a03828643b647f52f3ec1e677071c70e65ca20bff",
 "spec": {"kind": "linear",
   "target": {"series": "default_rate",
              "chain": [{"op": "logit"}, {"op": "diff", "lag": 1}]},
   "terms": [
     {"name": "const", "type": "const", "estimate": 0.0021},
     {"name": "d_unemp", "type": "series", "series": "unemployment",
      "chain": [{"op": "diff", "lag": 1}], "lag": 0, "estimate": 0.231},
     {"name": "hpi_g4_l2", "type": "series", "series": "hpi",
      "chain": [{"op": "growth", "lag": 4}], "lag": 2, "estimate": -1.874}],
   "uncertainty": {"covariance": {"type": "HAC", "maxlags": 3,
                                  "matrix": [[1.6e-05, -2.1e-06, 9.4e-06],
                                             [-2.1e-06, 0.00168, -0.00061],
                                             [9.4e-06, -0.00061, 0.262]]},
                   "residual_sd": 0.061, "df": 81, "dist": "normal"},
   "time": {"frequency": "Q", "anchoring": {"rule": "decay", "decay": 0.5},
            "correction": "quadrature"}},
 "state": {"origin": "2025Q4", "gap": 0.004,
           "anchor": {"default_rate": [0.0214], "unemployment": [4.1],
                      "hpi": [181.2, 182.0, 183.5, 184.1, 184.9, 185.6]}},
 "inputs": {"default_rate": {"unit": "rate"},
            "unemployment": {"unit": "%", "range": [3.4, 10.1], "expected_sign": 1},
            "hpi": {"unit": "index", "expected_sign": -1}},
 "fit": {"estimator": "statsmodels.OLS", "library": "statsmodels 0.15.0",
         "sample": {"start": "2005Q1", "end": "2025Q4", "n": 84}, "r2": 0.62},
 "provenance": {"producer": "dazsubset 0.1.0", "data": "dazflow.dataset/1:9b1e…40aa",
                "inference": "post_selection_naive"}}
""")

CHURN = json.loads("""
{"name": "churn", "id": "sha256:a93c5d9a51dd8e338d94b84f02205263454d796671c277149c67657624dc1d04",
 "spec": {"kind": "linear", "target": {"series": "churned"},
          "link": "logit",
          "terms": [
            {"name": "const", "type": "const", "estimate": -1.12},
            {"name": "tenure", "type": "series", "series": "tenure", "estimate": -0.034}],
          "uncertainty": null},
 "fit": {"estimator": "sklearn.LogisticRegression",
         "library": "scikit-learn 1.8.0", "params": {"C": 1.0}},
 "checks": [{"input": {"tenure": 12}, "mean": 0.1782864981307029}]}
""")

STORED = {
    "default_rate": "sha256:28a8672dbc62a2a0d05b178a03828643b647f52f3ec1e677071c70e65ca20bff",
    "churn": "sha256:a93c5d9a51dd8e338d94b84f02205263454d796671c277149c67657624dc1d04",
}

DESIGN = Path(__file__).resolve().parents[1] / ".agents" / "design.md"


@pytest.mark.parametrize("model", [DEFAULT_RATE, CHURN], ids=lambda m: m["name"])
def test_the_ids_of_the_design_example_are_reproduced(model):
    assert identity(model["spec"]) == STORED[model["name"]]
    assert identity(model) == STORED[model["name"]]


@pytest.mark.skipif(not DESIGN.is_file(), reason="design.md is not shipped in the sdist")
def test_the_design_example_shows_the_stored_ids():
    text = DESIGN.read_text(encoding="utf-8").split("## 11. Example")[1]
    shown = dict(re.findall(r'"name": "(\w+)", "id": "(sha256:[0-9a-f]{64})"', text))

    assert shown == STORED


def test_the_id_is_sha256_of_the_canonical_spec_document():
    spec = CHURN["spec"]
    expected = hashlib.sha256(canonical({"dazmodel": 1, "spec": spec})).hexdigest()

    assert identity(spec) == "sha256:" + expected
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", identity(spec))


def test_integers_and_floats_of_one_value_give_one_id():
    spec = copy.deepcopy(DEFAULT_RATE["spec"])
    as_float = copy.deepcopy(spec)
    as_float["uncertainty"]["df"] = 81.0
    as_float["terms"][1]["lag"] = 0.0
    as_float["target"]["chain"][1]["lag"] = 1.0

    assert identity(as_float) == identity(spec)

    assert identity({"kind": "linear", "lag": 2}) == identity({"kind": "linear", "lag": 2.0})
    assert identity({"kind": "linear", "lag": 2}) == identity(
        {"kind": "linear", "lag": np.int64(2)}
    )


def test_zero_and_negative_zero_give_one_id():
    spec = copy.deepcopy(CHURN["spec"])
    spec["terms"][0]["estimate"] = 0.0
    negative = copy.deepcopy(spec)
    negative["terms"][0]["estimate"] = -0.0

    assert identity(negative) == identity(spec)


def _numbers(obj, path=()):
    """Every number in `obj`, by its path of keys and indices."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numbers(v, (*path, k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _numbers(v, (*path, i))
    elif isinstance(obj, int | float) and not isinstance(obj, bool):
        yield path, obj


def _last_digit_changed(value):
    """`value` with the last digit of its decimal form moved by one: 0.231 to 0.232."""
    text = repr(value)
    mantissa, e, exponent = text.partition("e")
    i = max(j for j, ch in enumerate(mantissa) if ch.isdigit())
    mantissa = mantissa[:i] + str((int(mantissa[i]) + 1) % 10) + mantissa[i + 1 :]
    return type(value)(mantissa + e + exponent) if e else type(value)(mantissa)


def _set(obj, path, value):
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value


@pytest.mark.parametrize("model", [DEFAULT_RATE, CHURN], ids=lambda m: m["name"])
def test_a_changed_digit_in_any_number_of_the_spec_changes_the_id(model):
    spec = model["spec"]
    numbers = list(_numbers(spec))
    assert len(numbers) >= 2

    for path, value in numbers:
        for changed in (
            _last_digit_changed(value),
            math.nextafter(float(value), math.inf),
            value + 1,
        ):
            edited = copy.deepcopy(spec)
            _set(edited, path, changed)
            assert identity(edited) != identity(spec), (path, value, changed)


def test_the_smallest_change_to_a_float_changes_the_id():
    x = 0.231
    a = identity({"kind": "linear", "estimate": x})
    b = identity({"kind": "linear", "estimate": math.nextafter(x, 1.0)})
    c = identity({"kind": "linear", "estimate": struct.unpack(">d", struct.pack(">d", x))[0]})

    assert a != b
    assert a == c


@pytest.mark.parametrize("part", ["state", "inputs", "fit", "provenance", "name", "id"])
def test_editing_anything_outside_spec_keeps_the_id(part):
    model = copy.deepcopy(DEFAULT_RATE)
    model[part] = {"edited": [1, 2.5, "x"]} if part not in ("name", "id") else "edited"

    assert identity(model) == STORED["default_rate"]


def test_checks_and_annotations_stay_out_of_the_id():
    model = copy.deepcopy(CHURN)
    model["checks"][0]["mean"] = 0.5
    model["fit"]["params"]["C"] = 10.0
    model["card"] = {"owner": "someone"}

    assert identity(model) == STORED["churn"]


def test_a_typed_card_stays_out_of_the_id_issue_93():
    model = copy.deepcopy(CHURN)
    model["card"] = {
        "purpose": "Flag customers likely to leave",
        "owner": "retention",
        "limitations": ["Retail customers only"],
        "approval": {"reviewer": "A. Reviewer", "date": "2026-12-01"},
        "review_date": "2027-06-30",
        "x_tier": 2,
    }

    assert identity(model) == STORED["churn"]


def test_an_object_with_a_spec_attribute_is_a_model():
    class Model:
        spec = CHURN["spec"]

    assert identity(Model()) == STORED["churn"]


def test_key_order_does_not_change_the_id():
    spec = CHURN["spec"]
    reversed_spec = dict(reversed(list(spec.items())))

    assert identity(reversed_spec) == identity(spec)


@pytest.mark.parametrize("spec", [[1, 2], "linear", 3, None])
def test_a_spec_that_is_not_an_object_is_refused(spec):
    with pytest.raises(ValidationError) as info:
        identity(spec)

    assert [p for p, _ in info.value.problems] == [""]


def test_a_model_whose_spec_is_not_an_object_is_refused_at_spec():
    with pytest.raises(ValidationError) as info:
        identity({"name": "x", "spec": [1]})

    assert [p for p, _ in info.value.problems] == ["/spec"]


def test_refusals_point_into_the_argument_given():
    spec = copy.deepcopy(CHURN["spec"])
    spec["terms"][1]["estimate"] = math.nan

    with pytest.raises(ValidationError) as info:
        identity(spec)
    assert [p for p, _ in info.value.problems] == ["/terms/1/estimate"]

    with pytest.raises(ValidationError) as info:
        identity({"name": "churn", "spec": spec})
    assert [p for p, _ in info.value.problems] == ["/spec/terms/1/estimate"]


def test_identity_is_exported():
    assert dm.identity is identity
    assert "identity" in dm.__all__


class _Series(str, enum.Enum):  # noqa: UP042 - the (str, Enum) idiom is under test
    """Series names as a common idiom writes them: ``str(_Series.RATE)`` is '_Series.RATE'."""

    RATE = "rate"
    CONST = "const"


class _Op(enum.StrEnum):
    LOG = "log"


def test_a_spec_of_str_subclasses_has_the_id_of_their_values_issue_54():
    """The id hashes a string's value (§7.1): a (str, Enum) member is the string it equals."""
    members = {"kind": "linear", "target": {"series": _Series.RATE},
               "terms": [{"name": _Series.CONST, "type": "const", "estimate": 1.0},
                         {"name": "x", "type": "series", "series": "x",
                          "chain": [{"op": _Op.LOG}], "estimate": 2.0}]}  # fmt: skip
    values = json.loads(json.dumps(members))

    model = dm.Model("m", members)
    assert identity(members) == identity(values) == model.id
    assert model.spec["target"]["series"] == "rate"
    assert type(model.spec["target"]["series"]) is str
    assert model.to_dict()["spec"] == values
    keyed = dm.Model("m", values, inputs={_Series.RATE: {"unit": _Series.CONST}})
    assert keyed.inputs == {"rate": {"unit": "const"}}
    assert [type(k) for k in keyed.inputs] == [str]
