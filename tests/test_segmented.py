"""Segmented sets: one model per segment, each row scored by its route's model (design §5.6, §8.7, D17).

The scoring oracle is each model's own `Model.predict` on its segment's rows
alone, put back in the rows' order: a segmented prediction must equal it
bit for bit, mean and bounds, for one and two key columns, shuffled rows,
key columns that are also inputs, and the fallback. The load refusals are
checked by their JSON pointers, written out from design §5.6, and the set id
against `hashlib` over §5.6's document, computed here apart from the
package. Statsmodels and scikit-learn reach these sets through the
conformance cases (tests/test_conformance.py), the command line through
tests/test_cli.py.
"""

import copy
import decimal
import enum
import fractions
import hashlib
import io
import json
import math
import pickle

import numpy as np
import pytest
from _documents import FILES, example

import dazmodel as dm
from dazmodel import AmbiguousModelError, InputError, ModelSet, UnsupportedError, ValidationError

try:  # absent from the NumPy-only job
    import hypothesis
except ImportError:  # pragma: no cover - only in the core-only environment
    hypothesis = None


COVARIANCE = [[1e-4, -2e-5, 1e-6], [-2e-5, 4e-5, 0.0], [1e-6, 0.0, 9e-6]]

# tests/files/segmented.json's set id, computed once with hashlib over §5.6's document
# (`_set_id` below, run apart from the package; the models and `by` sorted since #55).
SEGMENTED_SET_ID = "sha256:4a1231438640860f746e82fc577cae8eab8f5a902539a5bf4b9708b8802303d9"


def model(name, b, *, link=None, uncertainty=True, series=("ltv", "band"), inputs=None,
          errors=None) -> dm.Model:  # fmt: skip
    """A model of a constant and one term per series, estimates `b`."""
    spec = {"kind": "linear", "target": {"series": "pd"}}
    if link is not None:
        spec["link"] = link
    spec["terms"] = [{"name": "const", "type": "const", "estimate": b[0]}] + [
        {"name": s, "type": "series", "series": s, "estimate": e}
        for s, e in zip(series, b[1:], strict=True)
    ]
    if errors is not None:
        spec["errors"] = errors
    if uncertainty:
        k = len(spec["terms"])
        spec["uncertainty"] = {
            "covariance": {"type": "nonrobust", "matrix": [row[:k] for row in COVARIANCE[:k]]},
            "residual_sd": 0.01,
            "df": 40,
            "dist": "t",
        }
    return dm.Model(name, spec, inputs=inputs)


RETAIL = model("retail", [0.012, 0.018, 0.001])
SME = model("sme", [-3.1, 0.9, 0.2], link="logit")
POOLED = model("pooled", [0.02, 0.015, 0.0])


def rows(n=12, seed=0) -> dict:
    """A mapping of columns, `n` rows: segments, regions, an integer band, an ltv."""
    rng = np.random.default_rng(seed)
    return {
        "segment": list(rng.choice(["retail", "sme"], size=n)),
        "region": list(rng.choice(["north", "south"], size=n)),
        "band": rng.integers(1, 3, size=n),
        "ltv": rng.uniform(0.2, 1.1, size=n),
        "note": ["text the models do not read"] * n,
    }


def oracle(routes: dict, data: dict, by: list[str], *, fallback=None, **kwargs) -> dict:
    """Each route's rows scored by its model's predict, and the rows of no route by the fallback's.

    The segments are the routes' keys, and the rows no route takes, together: each is
    scored by one call on its rows alone, and the results are put back in the rows' order.
    """
    n = len(data[by[0]])
    keys = list(zip(*(data[c] for c in by), strict=True))
    segment = [key if len(by) > 1 else key[0] for key in keys]
    segment = [s if s in routes else "<fallback>" for s in segment]
    mean = np.full(n, np.nan)
    names: list[str | None] = [None] * n
    lower = upper = None
    for name in dict.fromkeys(segment):
        m = fallback if name == "<fallback>" else routes[name]
        if m is None:
            continue
        mask = np.array([s == name for s in segment])
        sub = {c: np.asarray(v)[mask] for c, v in data.items()}
        got = m.predict(sub, **kwargs)
        mean[mask] = got.mean
        for i in np.flatnonzero(mask).tolist():
            names[i] = m.name
        if got.lower is not None:
            if lower is None:
                lower = np.full((len(got.levels), n), np.nan)
                upper = np.full((len(got.levels), n), np.nan)
            lower[:, mask], upper[:, mask] = got.lower, got.upper
    if n == 0:  # no row: the bounds' shape is a model's on no row
        first = next(iter(routes.values()))
        got = first.predict({c: np.asarray(v)[:0] for c, v in data.items()}, **kwargs)
        lower, upper = got.lower, got.upper
    return {"mean": mean, "lower": lower, "upper": upper, "model": tuple(names)}


def assert_same(prediction: dm.Prediction, expected: dict) -> None:
    """Bit for bit: equal arrays, no tolerance; and each row's model by name (#87)."""
    np.testing.assert_array_equal(prediction.mean, expected["mean"])
    assert prediction.model == expected["model"]
    for key in ("lower", "upper"):
        got = getattr(prediction, key)
        if expected[key] is None:
            assert got is None
        else:
            np.testing.assert_array_equal(got, expected[key])


def pointers(error: ValidationError) -> list[str]:
    return sorted(p for p, _ in error.problems)


def load_refusal(doc: dict) -> list[str]:
    with pytest.raises(ValidationError) as info:
        dm.load(io.StringIO(json.dumps(doc)))
    with pytest.raises(ValidationError) as again:
        ModelSet.from_dict(doc)
    assert pointers(info.value) == pointers(again.value)
    return pointers(info.value)


# --- scoring, against each model's own predict -------------------------------------------------


@pytest.mark.core
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_one_key_column_scores_each_segments_rows_with_its_model_in_row_order(seed):
    data = rows(15, seed)
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")

    p = seg.predict(data)

    assert_same(p, oracle({"retail": RETAIL, "sme": SME}, data, ["segment"]))
    assert p.levels == (0.8, 0.95)
    assert (p.origin, p.scenario, p.period, p.notes) == (None, None, None, ())


@pytest.mark.core
def test_shuffled_rows_give_the_same_numbers_in_their_new_order():
    data = rows(20)
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")
    order = np.random.default_rng(5).permutation(20)
    shuffled = {k: np.asarray(v)[order] for k, v in data.items()}

    p, q = seg.predict(data), seg.predict(shuffled)

    np.testing.assert_array_equal(q.mean, p.mean[order])
    np.testing.assert_array_equal(q.lower, p.lower[:, order])
    np.testing.assert_array_equal(q.upper, p.upper[:, order])


@pytest.mark.core
def test_two_key_columns_route_by_tuples_and_one_model_may_serve_two_keys():
    data = rows(16, 3)
    routes = {
        ("north", 1): RETAIL,
        ("south", 1): POOLED,
        ("north", 2): SME,
        ("south", 2): SME,
    }

    seg = dm.segmented(routes, by=["region", "band"])

    assert seg.names == ("retail", "pooled", "sme")  # first appearance, each once
    assert len(seg.set["routes"]) == 4
    assert_same(seg.predict(data), oracle(routes, data, ["region", "band"]))


@pytest.mark.core
def test_a_key_column_may_be_an_input_of_the_models():
    data = rows(10, 4)
    by_band = {1: RETAIL, 2: POOLED}  # both read band, the key column, as a term
    assert any(t.get("series") == "band" for t in RETAIL.spec["terms"])

    seg = dm.segmented(by_band, by="band")

    assert_same(seg.predict(data), oracle(by_band, data, ["band"]))


@pytest.mark.core
def test_link_and_explicit_levels_are_passed_to_every_model():
    data = rows(11, 6)
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")
    routes = {"retail": RETAIL, "sme": SME}

    for kwargs in ({"what": "link"}, {"levels": (0.5, 0.99)}, {"levels": 0.9, "what": "link"}):
        p = seg.predict(data, **kwargs)
        assert_same(p, oracle(routes, data, ["segment"], **kwargs))
    assert seg.predict(data, levels=()).lower is None


@pytest.mark.core
def test_the_fallback_scores_unmatched_and_missing_keys_and_adds_a_note():
    data = rows(8, 7)
    data["segment"][1] = "corporate"
    data["segment"][4] = None
    data["segment"][6] = "corporate"
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment", fallback=POOLED)

    p = seg.predict(data)

    expected = oracle({"retail": RETAIL, "sme": SME}, data, ["segment"], fallback=POOLED)
    assert not np.isnan(expected["mean"]).any()
    assert_same(p, expected)
    assert p.notes == (
        "3 rows have no route and are scored by the fallback model 'pooled': segment = "
        "'corporate' (2 rows, first at position 1), segment missing (1 row, at position 4)",
    )


@pytest.mark.oracle("pandas")
def test_a_frame_is_routed_by_position_and_keeps_its_index():
    import pandas as pd

    data = rows(14, 8)
    df = pd.DataFrame(data, index=[f"r{i}" for i in range(14)][::-1])
    df = df.sample(frac=1.0, random_state=3)
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")

    p = seg.predict(df)

    # The oracle on the frame itself: each segment's rows, as pandas selects them.
    for name, m in (("retail", RETAIL), ("sme", SME)):
        part = df[df["segment"] == name]
        mine = df.index.get_indexer(part.index)
        got = m.predict(part)
        np.testing.assert_array_equal(p.mean[mine], got.mean)
        np.testing.assert_array_equal(p.lower[:, mine], got.lower)
    assert list(p.frame().index) == list(df.index)
    assert_same(p, oracle({"retail": RETAIL, "sme": SME}, {c: df[c] for c in df}, ["segment"]))


@pytest.mark.oracle("pandas")
def test_pandas_missing_values_and_nullable_columns_route_as_their_values():
    import pandas as pd

    one, two, other = (model(n, b, series=("ltv",)) for n, b in
                       (("one", [0.1, 0.2]), ("two", [0.3, 0.4]), ("other", [0.5, 0.6])))  # fmt: skip
    seg = dm.segmented({1: one, 2: two}, by="band", fallback=other)
    ltv = [0.4, 0.5, 0.6, 0.7]
    nullable = pd.DataFrame({"band": pd.array([1, None, 2, 1], dtype="Int64"), "ltv": ltv})
    floats = pd.DataFrame({"band": [1.0, np.nan, 2.0, 1.0], "ltv": ltv})  # a gap makes floats
    objects = pd.DataFrame({"band": pd.Series([1, None, 2, 1], dtype=object), "ltv": ltv})

    p = seg.predict(nullable)

    assert p.mean.tolist() == [one.predict({"ltv": 0.4}).mean[0], other.predict({"ltv": 0.5}).mean[0],
                               two.predict({"ltv": 0.6}).mean[0], one.predict({"ltv": 0.7}).mean[0]]  # fmt: skip
    for same in (floats, objects):
        assert_same(seg.predict(same), {"mean": p.mean, "lower": p.lower, "upper": p.upper,
                                       "model": p.model})  # fmt: skip
    assert p.notes[-1].endswith("band missing (1 row, at position 1)")
    assert (
        seg.predict(nullable.assign(band=[pd.NA] * 4))
        .notes[-1]
        .startswith(
            "4 rows have no route and are scored by the fallback model 'other': band missing (4 rows"
        )
    )
    by_name = dm.segmented({"retail": one, "sme": two}, by="segment")
    categorical = pd.DataFrame({"segment": pd.Categorical(["sme", "retail"]), "ltv": [0.3, 0.3]})
    assert by_name.predict(categorical).mean.tolist() == [
        two.predict({"ltv": 0.3}).mean[0], one.predict({"ltv": 0.3}).mean[0]]  # fmt: skip
    strings = pd.DataFrame({"segment": pd.array(["sme", None], dtype="string"), "ltv": [0.3] * 2})
    with pytest.raises(InputError, match=r"segment missing \(1 row, at position 1\)"):
        by_name.predict(strings)


def _pandas_column(form: str, column):
    """`column`, a frame's column, as one of the array-likes a mapping may hold (#51)."""
    import pandas as pd

    return {
        "values": lambda: column.values,  # a StringArray in pandas 3, an ndarray before
        "array": lambda: column.array,
        "categorical": lambda: pd.Categorical(column),
        "index": lambda: pd.Index(column),
        "Int64": lambda: pd.array(column, dtype="Int64"),
        "numpy": lambda: column.to_numpy(),
    }[form]()


@pytest.mark.oracle("pandas")
@pytest.mark.parametrize("n", [1, 7])
@pytest.mark.parametrize("fallback", [None, POOLED], ids=["no-fallback", "fallback"])
@pytest.mark.parametrize("form", ["values", "array", "categorical", "index", "Int64"])
def test_a_mappings_pandas_arrays_route_as_the_frame_does_issue_51(form, fallback, n):
    """A mapping's key and input columns are read as arrays, whatever their array type (#51)."""
    import pandas as pd

    if form == "Int64":
        by, keys, routes = "band", [2, 1, 1, 2, 3, 1, 2], {1: RETAIL, 2: SME}
    else:
        by, keys = "segment", ["sme", "retail", "retail", "sme", "corp", "retail", "sme"]
        routes = {"retail": RETAIL, "sme": SME}
    rng = np.random.default_rng(n)
    df = pd.DataFrame({"segment": ["sme", "retail", "retail", "sme", "corp", "retail", "sme"],
                       "band": [2, 1, 1, 2, 3, 1, 2], "ltv": rng.uniform(0.2, 1.1, size=7)})[:n]  # fmt: skip
    df[by] = keys[:n]
    if fallback is None:
        df = df[df[by] != keys[4]]  # every key routed
    df = df.reset_index(drop=True)
    seg = dm.segmented(routes, by=by, fallback=fallback)
    data = {c: _pandas_column("numpy", df[c]) for c in df}
    data[by] = _pandas_column(form, df[by])
    data["ltv"] = pd.array(df["ltv"], dtype="Float64")

    expected = seg.predict(df)
    got = seg.predict(data)

    assert_same(got, {"mean": expected.mean, "lower": expected.lower, "upper": expected.upper,
                      "model": expected.model})  # fmt: skip
    assert got.notes == expected.notes


@pytest.mark.oracle("pandas")
@pytest.mark.parametrize("form", ["values", "array", "categorical", "index"])
def test_models_that_read_no_column_count_a_pandas_key_columns_rows_issue_51(form):
    import pandas as pd

    def flat(name, b):
        return dm.Model(name, {"kind": "linear", "target": {"series": "pd"},
                               "terms": [{"name": "const", "type": "const", "estimate": b}]})  # fmt: skip

    seg = dm.segmented({"a": flat("a", 1.0), "b": flat("b", 2.0)}, by="s", fallback=flat("c", 9.0))
    frame = pd.DataFrame({"s": ["a", "b", "x", "a"]})

    got = seg.predict({"s": _pandas_column(form, frame["s"])})

    assert got.mean.tolist() == seg.predict(frame).mean.tolist() == [1.0, 2.0, 9.0, 1.0]
    assert got.notes == seg.predict(frame).notes


@pytest.mark.core
@pytest.mark.parametrize(
    ("value", "matches"),
    [
        (1, True),
        (1.0, True),  # JSON equality: 1 = 1.0
        (np.int64(1), True),
        (np.float32(1.0), True),
        (1.5, False),
        (True, False),  # true is not 1
        (np.True_, False),
        ("1", False),  # a string is not a number
        (float("inf"), False),
        (2**60, False),
    ],
)
def test_an_integer_key_matches_numbers_equal_to_it_and_nothing_else(value, matches):
    _matches_one(value, matches)


@pytest.mark.core
@pytest.mark.parametrize(
    "value",
    [
        fractions.Fraction(1, 1),
        fractions.Fraction(3, 2),
        decimal.Decimal(1),
        decimal.Decimal("1.0"),
    ],
    ids=repr,
)
def test_a_number_that_is_not_a_json_value_matches_nothing_issue_55(value):
    # Neither a Fraction nor a Decimal is a JSON number: both match no key, alike (#55 item 6).
    _matches_one(value, False)


def _matches_one(value, matches):
    one, other = (
        model("one", [0.1, 0.2], series=("ltv",)),
        model("other", [0.3, 0.4], series=("ltv",)),
    )
    seg = dm.segmented({1: one}, by="band", fallback=other)

    p = seg.predict({"band": np.array([value], dtype=object), "ltv": [0.5]})

    assert (p.notes == ()) is matches


@pytest.mark.core
@pytest.mark.parametrize(
    ("value", "matches"),
    [("sme", True), (np.str_("sme"), True), ("SME", False), ("sme ", False), (b"sme", False)],
)
def test_a_string_key_matches_the_same_string_only(value, matches):
    seg = dm.segmented({"sme": SME}, by="segment", fallback=POOLED)

    p = seg.predict({"segment": np.array([value], dtype=object), "ltv": [0.5], "band": [1]})

    assert (p.notes == ()) is matches


class _Segment(str, enum.Enum):  # noqa: UP042 - the (str, Enum) idiom is under test
    """Segment labels as a common idiom writes them: ``str(_Segment.SME)`` is '_Segment.SME'."""

    RETAIL = "retail"
    SME = "sme"


class _StrSegment(enum.StrEnum):
    RETAIL = "retail"
    SME = "sme"


class _Column(str, enum.Enum):  # noqa: UP042 - the (str, Enum) idiom is under test
    SEGMENT = "segment"


@pytest.mark.core
@pytest.mark.parametrize("kind", [_Segment, _StrSegment], ids=["str-enum", "StrEnum"])
def test_str_subclass_keys_are_written_and_matched_by_their_value_issue_54(kind):
    """A string is its value (§5.6, as JSON and the id read it), whatever its __str__ says."""
    seg = dm.segmented({kind.RETAIL: RETAIL, kind.SME: SME}, by=_Column.SEGMENT)
    data = rows()

    the_set = seg.to_dict()["set"]
    assert the_set["by"] == ["segment"] and type(the_set["by"][0]) is str
    assert [r["key"] for r in the_set["routes"]] == [{"segment": "retail"}, {"segment": "sme"}]
    assert all(type(r["key"]["segment"]) is str for r in the_set["routes"])
    assert seg == dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")
    expected = oracle({"retail": RETAIL, "sme": SME}, data, ["segment"])
    assert_same(seg.predict(data), expected)
    members = {**data, "segment": [kind(s) for s in data["segment"]]}
    assert_same(seg.predict(members), expected)


@pytest.mark.oracle("pandas")
def test_a_mapping_may_hold_series_zero_dimensional_arrays_and_missing_times():
    import pandas as pd

    one, other = (
        model("one", [0.1, 0.2], series=("ltv",)),
        model("other", [0.3, 0.4], series=("ltv",)),
    )
    seg = dm.segmented({"a": one}, by="segment", fallback=other)
    index = pd.Index([10, 11, 12])

    p = seg.predict({"segment": pd.Series(["a", "b", "a"], index=index),
                     "ltv": pd.Series([0.1, 0.2, 0.3], index=index)})  # fmt: skip
    q = seg.predict({"segment": np.array("a"), "ltv": np.array([0.4])})
    r = dm.segmented({"a": one}, by="when", fallback=other).predict(
        {"when": np.array(["NaT"], dtype="datetime64[D]"), "ltv": [0.5]}
    )

    assert p.mean.tolist() == [one.predict({"ltv": [0.1, 0.3]}).mean[0],
                               other.predict({"ltv": [0.2]}).mean[0],
                               one.predict({"ltv": [0.1, 0.3]}).mean[1]]  # fmt: skip
    assert q.mean.tolist() == one.predict({"ltv": [0.4]}).mean.tolist()
    assert r.notes[-1].endswith("when missing (1 row, at position 0)")


@pytest.mark.core
def test_a_scalar_mapping_is_one_row():
    seg = dm.segmented({"sme": SME, "retail": RETAIL}, by="segment")

    p = seg.predict({"segment": "sme", "ltv": 0.5, "band": 2})

    assert p.mean.tolist() == SME.predict({"ltv": 0.5, "band": 2}).mean.tolist()


@pytest.mark.core
def test_a_model_that_reads_no_column_scores_its_rows_by_the_key_columns_count():
    flat = dm.Model("flat", {"kind": "linear", "target": {"series": "pd"},
                             "terms": [{"name": "const", "type": "const", "estimate": 0.03}]})  # fmt: skip
    seg = dm.segmented({"retail": flat, "sme": SME}, by="segment")

    p = seg.predict({"segment": ["retail", "sme", "retail"], "ltv": [0.2, 0.3, 0.4],
                     "band": [1, 1, 1]})  # fmt: skip

    assert p.mean[[0, 2]].tolist() == [0.03, 0.03]
    assert p.levels == ()  # flat has no uncertainty


@pytest.mark.core
def test_a_model_that_gets_no_row_is_not_called_and_reads_no_column():
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")

    p = seg.predict({"segment": ["sme"], "ltv": [0.5], "band": [1]})
    empty = seg.predict({"segment": [], "ltv": [], "band": []})

    assert p.mean.tolist() == SME.predict({"ltv": [0.5], "band": [1]}).mean.tolist()
    assert empty.mean.shape == (0,) and empty.lower.shape == (2, 0)
    only = dm.segmented({"retail": RETAIL, "other": model("other", [1.0, 2.0], series=("z",))},
                        by="segment")  # fmt: skip
    assert only.predict({"segment": ["retail"], "ltv": [0.1], "band": [2]}).mean.shape == (1,)


# --- the model of each row (#87) -------------------------------------------------------------


@pytest.mark.core
def test_each_row_names_the_model_that_scored_it_the_fallbacks_included_issue_87():
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment", fallback=POOLED)
    data = {"segment": ["sme", "corporate", "retail", None, "sme"], "ltv": [0.5] * 5,
            "band": [1, 2, 1, 2, 1]}  # fmt: skip

    p = seg.predict(data)

    # Written out from design §8.7: a route's rows are its model's, the others the fallback's.
    assert p.model == ("sme", "pooled", "retail", "pooled", "sme")
    assert all(type(name) is str for name in p.model)
    assert p.to_dict()["model"] == list(p.model)
    assert seg.predict({"segment": [], "ltv": [], "band": []}).model == ()


@pytest.mark.core
def test_a_prediction_outside_a_segmented_set_names_no_model_issue_87():
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")
    data = {"segment": ["sme"], "ltv": [0.5], "band": [1]}

    assert seg["sme"].predict(data).model is None  # one member, as `--model` scores it
    assert SME.predict(data).model is None
    assert ModelSet([RETAIL]).predict(data).model is None  # a set of another kind
    assert dm.load(FILES / "segmented.json").predict(
        {"region": ["north"], "band": [1], "ltv": [0.4]}).model == ("retail_north",)  # fmt: skip


@pytest.mark.oracle("pandas")
def test_a_segmented_frame_names_each_rows_model_before_the_mean_issue_87():
    import pandas as pd

    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment", fallback=POOLED)
    df = pd.DataFrame({"segment": ["sme", "corp", "retail"], "ltv": [0.5, 0.6, 0.7],
                       "band": [1, 2, 1]}, index=["c", "a", "b"])  # fmt: skip

    out = seg.predict(df).frame()

    assert list(out.columns) == ["model", "mean", "lower_0.8", "upper_0.8", "lower_0.95",
                                 "upper_0.95"]  # fmt: skip
    assert out["model"].tolist() == ["sme", "pooled", "retail"]
    assert list(out.index) == ["c", "a", "b"]
    assert "model" not in SME.predict(df).frame().columns  # one model's frame is unchanged


# --- the levels of a set --------------------------------------------------------------------


@pytest.mark.core
def test_default_levels_are_the_sets_none_when_a_model_has_no_uncertainty():
    plain = model("plain", [0.01, 0.02, 0.0], uncertainty=False)
    seg = dm.segmented({"retail": RETAIL, "sme": plain}, by="segment")
    data = rows(9, 9)

    p = seg.predict(data)

    assert p.levels == () and p.lower is None
    assert_same(p, oracle({"retail": RETAIL, "sme": plain}, data, ["segment"], levels=()))
    with pytest.raises(InputError, match="model 'plain' has no uncertainty") as info:
        seg.predict(data, levels=0.9)
    assert (info.value.series, info.value.period) == (None, None)
    # Decided by the set, not by which rows came: no retail row changes nothing.
    assert seg.predict({"segment": ["sme"], "ltv": [0.3], "band": [1]}).levels == ()


@pytest.mark.core
@pytest.mark.parametrize("levels", [1.5, (0.9, 0.9), "0.9", True])
def test_levels_are_checked_as_for_one_model(levels):
    seg = dm.segmented({"retail": RETAIL}, by="segment")
    with pytest.raises(InputError) as alone:
        RETAIL.predict({"ltv": [], "band": []}, levels=levels)

    with pytest.raises(InputError) as caught:
        seg.predict({"segment": [], "ltv": [], "band": []}, levels=levels)

    assert str(caught.value) == str(alone.value)
    assert (caught.value.series, caught.value.period) == (None, None)


# --- rows without a route -------------------------------------------------------------------


@pytest.mark.core
def test_an_unmatched_key_without_a_fallback_is_refused_naming_it():
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")
    data = {"segment": ["sme", "corporate", "retail", "corporate"], "ltv": [0.5] * 4,
            "band": [1] * 4}  # fmt: skip

    with pytest.raises(InputError) as info:
        seg.predict(data)

    assert str(info.value) == (
        "set.routes has no route for the key of 2 rows: segment = 'corporate' (2 rows, first "
        "at position 1); the set has no fallback model (set.fallback) to score them"
    )
    assert (info.value.series, info.value.period) == ("segment", None)


@pytest.mark.core
@pytest.mark.parametrize("missing", [None, float("nan"), np.nan, np.float32("nan")])
def test_a_missing_key_counts_as_unmatched(missing):
    seg = dm.segmented({"retail": RETAIL}, by="segment")

    with pytest.raises(InputError, match=r"segment missing \(1 row, at position 1\)"):
        seg.predict({"segment": ["retail", missing], "ltv": [0.5, 0.5], "band": [1, 1]})


@pytest.mark.core
def test_with_two_key_columns_the_refusal_names_each_value_and_no_series():
    seg = dm.segmented({("north", 1): RETAIL}, by=["region", "band"])

    with pytest.raises(InputError) as info:
        seg.predict({"region": ["north", "south", None], "band": [1, 1, 2], "ltv": [0.1] * 3})

    assert "region = 'south', band = 1 (1 row, at position 1), region missing, band = 2" in str(
        info.value
    )
    assert info.value.series is None


@pytest.mark.core
@pytest.mark.parametrize(
    ("n", "tail"),
    [(4, "band = 4 (1 row, at position 3);"), (5, "band = 5 (1 row, at position 4);"),
     (6, "band = 5 (1 row, at position 4) and 1 more key;"),
     (8, "band = 5 (1 row, at position 4) and 3 more keys;")],
)  # fmt: skip
def test_at_most_five_unmatched_keys_are_listed_and_the_rest_counted(n, tail):
    seg = dm.segmented({0: RETAIL}, by="band")

    with pytest.raises(InputError) as info:
        seg.predict({"band": list(range(1, n + 1)), "ltv": [0.5] * n})

    text = str(info.value)
    assert f"for the key of {n} rows: band = 1 (1 row, at position 0), " in text
    assert tail in text
    assert "band = 6" not in text


# --- what the models raise, and their notes -------------------------------------------------


@pytest.mark.core
def test_a_models_error_names_the_model_its_key_and_the_position_in_the_data():
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment", fallback=POOLED)
    data = {"segment": ["sme", "retail", "x", "retail"], "ltv": [0.5, 0.4, 0.3, np.inf],
            "band": [1, 1, 1, 1]}  # fmt: skip

    with pytest.raises(InputError) as info:
        seg.predict(data)
    assert str(info.value) == (
        "model 'retail' (segment = 'retail'): a value is not finite (inf) in series 'ltv' at "
        "position 3"
    )
    assert (info.value.series, info.value.period) == ("ltv", None)

    data["ltv"][3], data["ltv"][2] = 0.5, np.nan
    with pytest.raises(InputError, match=r"^model 'pooled' \(fallback\): .* at position 2$"):
        seg.predict(data)

    logged = dm.segmented({"retail": model("logged", [0.1, 0.2], series=("ltv",))}, by="segment")
    spec = logged["logged"].to_dict()["spec"]
    spec["terms"][1]["chain"] = [{"op": "log"}]
    logged = dm.segmented({"a": RETAIL, "b": dm.Model("log_ltv", spec)}, by="segment")
    with pytest.raises(InputError, match="at position 2") as info:
        logged.predict({"segment": ["a", "b", "b"], "ltv": [-1.0, 1.0, -1.0], "band": [1] * 3})
    assert info.value.period is None  # a position is not a period


@pytest.mark.core
def test_a_masked_input_entry_is_missing_and_a_masked_key_unmatched_issue_43():
    """A masked entry is missing (§8.1) in an input as in a key: never the data under the mask."""
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment", fallback=POOLED)
    ltv = np.ma.masked_equal([0.5, 0.4, -999.0, 0.6], -999.0)
    data = {"segment": ["sme", "retail", "retail", "sme"], "ltv": ltv, "band": [1, 1, 1, 2]}

    with pytest.raises(InputError, match=r"^model 'retail' .*not finite.* position 2$") as info:
        seg.predict(data)
    assert info.value.series == "ltv"
    keys = np.ma.masked_array(["sme", "retail", "retail", "sme"], mask=[0, 0, 1, 0])
    data = {"segment": keys, "ltv": [0.5, 0.4, 0.3, 0.6], "band": [1, 1, 1, 2]}
    assert seg.predict(data).notes[-1] == (
        "1 row has no route and is scored by the fallback model 'pooled': segment missing "
        "(1 row, at position 2)"
    )


@pytest.mark.core
def test_a_missing_column_or_rows_of_another_length_are_refused():
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")

    with pytest.raises(InputError, match=r"model 'sme' .* the data has no column 'band'"):
        seg.predict({"segment": ["sme"], "ltv": [0.5]})
    with pytest.raises(InputError, match="no column 'segment', which routes the rows") as info:
        seg.predict({"ltv": [0.5], "band": [1]})
    assert info.value.series == "segment"
    with pytest.raises(InputError, match="'segment' has 2, 'ltv' has 1") as info:
        seg.predict({"segment": ["sme", "sme"], "ltv": [0.5], "band": [1, 1]})
    assert info.value.series == "ltv"
    two = dm.segmented({("a", 1): RETAIL}, by=["segment", "band"])
    with pytest.raises(InputError, match="key columns have different numbers of rows"):
        two.predict({"segment": ["a", "a"], "band": [1], "ltv": [0.5, 0.5]})
    with pytest.raises(InputError, match="is not one column"):
        seg.predict({"segment": np.array([["sme"]]), "ltv": [0.5], "band": [1]})


@pytest.mark.oracle("pandas")
def test_a_frame_with_two_key_columns_of_one_name_is_refused():
    import pandas as pd

    seg = dm.segmented({"sme": SME}, by="segment")
    df = pd.DataFrame([["sme", "sme", 0.5, 1]], columns=["segment", "segment", "ltv", "band"])

    with pytest.raises(InputError, match="two columns named 'segment'"):
        seg.predict(df)


@pytest.mark.oracle("pandas")
def test_a_frame_with_multiindex_columns_is_refused_as_such_issue_75_item_3():
    import pandas as pd

    seg = dm.segmented({"sme": SME}, by="segment")
    df = pd.DataFrame([["sme", 0.5, 1]],
                      columns=pd.MultiIndex.from_tuples([("segment", ""), ("ltv", ""),
                                                         ("band", "")]))  # fmt: skip

    with pytest.raises(InputError) as caught:
        seg.predict(df)
    assert str(caught.value) == (
        "the frame's columns have 2 levels (a MultiIndex), and a series is named by one "
        "string: flatten them, such as frame.columns = ['_'.join(c) for c in frame.columns]"
    )


@pytest.mark.core
def test_notes_name_the_model_its_key_and_the_position_in_the_data():
    ranged = model("ranged", [0.01, 0.02, 0.0], inputs={"ltv": {"range": [0.0, 1.0]}})
    seg = dm.segmented({"retail": RETAIL, "sme": ranged}, by="segment")

    p = seg.predict({"segment": ["retail", "sme", "sme", "sme"], "ltv": [2.0, 0.5, 1.5, 1.7],
                     "band": [1] * 4})  # fmt: skip

    assert p.notes == (
        "model 'ranged' (segment = 'sme'): ltv is outside its fitted range [0.0, 1.0] at 2 "
        "rows, first at position 2 (1.5)",
    )


@pytest.mark.core
def test_history_what_and_data_of_another_type_are_refused_before_routing():
    seg = dm.segmented({"retail": RETAIL}, by="segment")
    data = {"segment": [], "ltv": [], "band": []}

    with pytest.raises(InputError, match="no time layer"):
        seg.predict(data, history={"ltv": [1.0]})
    with pytest.raises(ValueError, match="what is 'mean' or 'link'"):
        seg.predict(data, what="mode")
    with pytest.raises(TypeError, match="not a list"):
        seg.predict([1, 2])


@pytest.mark.core
def test_a_model_with_ar_errors_is_unsupported_whatever_rows_come():
    ar = model("ar", [0.1, 0.2], series=("ltv",), errors={"ar": [0.5]})
    seg = dm.segmented({"retail": RETAIL, "ar": ar}, by="segment")

    with pytest.raises(UnsupportedError, match="model 'ar' has AR errors"):
        seg.predict({"segment": ["retail"], "ltv": [0.5], "band": [1]})


# --- the constructor ------------------------------------------------------------------------


@pytest.mark.core
def test_segmented_writes_the_block_of_design_5_6():
    seg = dm.segmented({"retail": RETAIL, ("sme",): SME}, by="segment", fallback=POOLED)

    assert seg.to_dict()["set"] == {
        "kind": "segmented",
        "by": ["segment"],
        "routes": [
            {"key": {"segment": "retail"}, "id": RETAIL.id},
            {"key": {"segment": "sme"}, "id": SME.id},
        ],
        "fallback": POOLED.id,
    }
    assert seg.names == ("retail", "sme", "pooled")
    assert dm.segmented({"retail": RETAIL}, by=["segment"]).set["fallback"] is None
    assert dm.segmented({"retail": RETAIL}, by="segment", fallback=RETAIL).names == ("retail",)


@pytest.mark.core
def test_numpy_keys_are_written_as_the_values_they_hold():
    seg = dm.segmented({(np.str_("north"), np.int64(2)): RETAIL}, by=("region", "band"))

    key = seg.to_dict()["set"]["routes"][0]["key"]

    assert key == {"region": "north", "band": 2}
    assert type(key["band"]) is int and type(key["region"]) is str


@pytest.mark.core
@pytest.mark.parametrize(
    ("models", "by", "fallback", "message"),
    [
        # The whole message (mutation testing, v0.2.0, #86).
        (
            [RETAIL],
            "segment",
            None,
            r"^models maps each key to its Model, as \{'retail': m\}, not a list$",
        ),
        ({"retail": RETAIL.to_dict()}, "segment", None, "the model of key 'retail' is a dict"),
        ({"retail": RETAIL}, "segment", "pooled", "fallback is a Model or None, not a str"),
        ({"retail": RETAIL}, 3, None, "by is a column name or a sequence"),
        ({"retail": RETAIL}, ["a", 1], None, "by is a column name or a sequence"),
    ],
)
def test_segmented_refuses_what_is_not_a_mapping_of_models(models, by, fallback, message):
    with pytest.raises(TypeError, match=message):
        dm.segmented(models, by=by, fallback=fallback)


@pytest.mark.core
def test_segmented_refuses_by_pointer_what_load_refuses():
    with pytest.raises(ValidationError) as info:
        dm.segmented({("north", 1): RETAIL, "south": SME}, by=["region", "band"])
    assert pointers(info.value) == ["/set/routes/1/key"]
    assert "has 1 value, and set.by names 2 columns ('region', 'band')" in str(info.value)

    cases = [
        ({True: RETAIL}, "segment", ["/set/routes/0/key/segment"]),
        ({1.5: RETAIL}, "segment", ["/set/routes/0/key/segment"]),
        ({"": RETAIL}, "segment", ["/set/routes/0/key/segment"]),
        ({"a": RETAIL, 1: SME}, "segment", ["/set/routes/1/key/segment"]),
        ({("a",): RETAIL}, [], ["/set/by", "/set/routes/0/key"]),
        ({("a", "a"): RETAIL}, ["s", "s"], ["/set/by/1"]),
        ({"a": RETAIL, "b": model("retail", [1.0, 2.0], series=("x",))}, "s", ["/models/1/name"]),
    ]
    for models, by, expected in cases:
        with pytest.raises(ValidationError) as info:
            dm.segmented(models, by=by)
        assert pointers(info.value) == expected, (models, by)


@pytest.mark.core
def test_segmented_with_a_time_series_model_needs_a_newer_dazmodel():
    ts = next(m for m in dm.load(FILES / "design-example.json") if m.state is not None)

    with pytest.raises(UnsupportedError, match="its model 'default_rate' has a time layer"):
        dm.segmented({"a": RETAIL, "b": ts}, by="segment")
    with pytest.raises(UnsupportedError, match="needs a newer dazmodel"):
        ModelSet([RETAIL, ts], set=dm.segmented({"a": RETAIL}, by="s").to_dict()["set"] | {
            "routes": [{"key": {"s": "a"}, "id": RETAIL.id}, {"key": {"s": "b"}, "id": ts.id}]
        })  # fmt: skip


@pytest.mark.core
def test_the_time_layer_refusal_agrees_in_number_with_its_models_issue_55_style():
    ts = next(m for m in dm.load(FILES / "design-example.json") if m.state is not None)
    spec = ts.to_dict()["spec"]
    spec["terms"][0]["estimate"] = 0.5
    other = dm.Model("other_rate", spec, ts.state)

    with pytest.raises(UnsupportedError) as one:
        dm.segmented({"a": RETAIL, "b": ts}, by="segment")
    with pytest.raises(UnsupportedError) as two:
        dm.segmented({"a": other, "b": ts}, by="segment")

    assert str(one.value) == (
        "a segmented set routes the rows of one frame, and its model 'default_rate' has a time "
        "layer (spec.time): routing scenarios to time-series models needs a newer dazmodel"
    )
    assert str(two.value) == (
        "a segmented set routes the rows of one frame, and its models 'other_rate', "
        "'default_rate' have a time layer (spec.time): routing scenarios to time-series models "
        "needs a newer dazmodel"
    )


@pytest.mark.core
def test_a_repeated_key_column_is_refused_at_its_repeat_not_as_a_key_length_issue_75_item_8():
    # The schema's uniqueItems names the repeat (design §5.6); the keys' length against two
    # columns of one name is not what is wrong, and is not reported.
    for by in (["s", "s"], ["s", "t", "s"]):
        with pytest.raises(ValidationError) as caught:
            dm.segmented({"a": RETAIL, ("b",): SME}, by=by)
        assert [p for p, _ in caught.value.problems] == [f"/set/by/{len(by) - 1}"]
    with pytest.raises(ValidationError) as caught:  # distinct columns: the key's length
        dm.segmented({"a": RETAIL}, by=["s", "t"])
    assert [p for p, _ in caught.value.problems] == ["/set/routes/0/key"]


@pytest.mark.core
@pytest.mark.parametrize("rows", [0, 1, 3])
def test_a_column_a_model_reads_is_checked_against_the_keys_whatever_rows_route_issue_55_item_5(
    rows,
):
    # Model.predict refuses columns of different lengths; a segmented set refuses them too,
    # with no row, and when no row routes to the model that reads the column.
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")
    data = {"segment": ["retail"] * rows, "ltv": [0.5] * rows, "band": [1] * (rows + 2)}

    with pytest.raises(InputError) as caught:
        seg.predict(data)

    assert str(caught.value) == (
        f"the columns have different numbers of rows: 'segment' has {rows}, 'band' has {rows + 2}"
    )
    assert caught.value.series == "band"
    with pytest.raises(InputError, match="different numbers of rows"):
        RETAIL.predict(data)
    data["note"] = ["a column no model reads"] * 7  # not looked at, as by Model.predict
    data["band"] = [1] * rows
    assert seg.predict(data).mean.shape == (rows,)
    xs = dm.segmented({"retail": RETAIL, "x": model("xs", [0.1, 0.2], series=("x",))},
                      by="segment")  # fmt: skip
    with pytest.raises(InputError) as caught:  # no row routes to the model that reads x
        xs.predict({**data, "x": [1.0] * (rows + 1)})
    assert str(caught.value) == (
        f"the columns have different numbers of rows: 'segment' has {rows}, 'x' has {rows + 1}"
    )


@pytest.mark.core
def test_notes_follow_the_routes_then_the_fallbacks_issue_55_item_9():
    # Design §8.7: the notes follow the routes' order, then the fallback's, then the note of
    # the rows the fallback scored, whatever the rows' order (mutation: `groups.sort` dropped).
    ranged = {"ltv": {"range": [0.0, 1.0]}}
    seg = dm.segmented(
        {"retail": model("r", [0.01, 0.02, 0.0], inputs=ranged),
         "sme": model("s", [0.02, 0.02, 0.0], inputs=ranged)},
        by="segment", fallback=model("f", [0.03, 0.02, 0.0], inputs=ranged),
    )  # fmt: skip
    data = {"segment": ["x", "sme", "retail", "x"], "ltv": [3.0, 2.0, 1.5, 0.5], "band": [1] * 4}

    p = seg.predict(data)

    assert p.notes == (
        "model 'r' (segment = 'retail'): ltv is outside its fitted range [0.0, 1.0] at 1 row, "
        "first at position 2 (1.5)",
        "model 's' (segment = 'sme'): ltv is outside its fitted range [0.0, 1.0] at 1 row, "
        "first at position 1 (2.0)",
        "model 'f' (fallback): ltv is outside its fitted range [0.0, 1.0] at 1 row, first at "
        "position 0 (3.0)",
        "2 rows have no route and are scored by the fallback model 'f': segment = 'x' (2 rows, "
        "first at position 0)",
    )


@pytest.mark.core
def test_a_routes_first_row_is_its_first_in_the_data_past_16_rows_issue_55_item_9():
    # Mutation: argsort's kind "stable" for "quicksort", which past 16 rows reorders a route's
    # positions (route 'b' here would start at row 56), so its notes and errors would name a
    # later row as the first.
    ranged = {"ltv": {"range": [0.0, 1.0]}}
    seg = dm.segmented({"a": model("a", [0.03, 0.02, 0.0]),
                        "b": model("b", [0.01, 0.02, 0.0], inputs=ranged),
                        "c": model("c", [0.02, 0.02, 0.0])}, by="segment")  # fmt: skip
    segment = [["a", "b", "c"][k] for k in np.random.default_rng(0).integers(0, 3, size=200)]
    b = [i for i, v in enumerate(segment) if v == "b"]
    ltv = [2.0 if v == "b" else 0.5 for v in segment]
    data = {"segment": segment, "ltv": ltv, "band": [1] * 200}

    p = seg.predict(data)

    assert b[0] == 1
    assert p.notes == (
        f"model 'b' (segment = 'b'): ltv is outside its fitted range [0.0, 1.0] at {len(b)} "
        "rows, first at position 1 (2.0)",
    )
    data["ltv"] = [math.nan if i in b[1:] else v for i, v in enumerate(ltv)]
    with pytest.raises(InputError, match=f"at position {b[1]}$"):
        seg.predict(data)


@pytest.mark.core
def test_a_string_key_and_an_integer_key_written_as_a_float_are_refused_as_mixed_issue_55_item_9():
    # Mutation: `_kind_of` without float. The reader's checks run before an integral float
    # becomes an integer, so 2.0 is an integer here, and mixing it with a string is refused.
    doc = segmented_doc()
    doc["set"]["routes"][0]["key"]["band"] = "one"
    doc["set"]["routes"][1]["key"]["band"] = 2.0

    with pytest.raises(ValidationError) as caught:
        ModelSet.from_dict(doc)

    assert ("/set/routes/1/key/band", "is an integer, but /set/routes/0/key/band is a string: "
            "one key column's values are all strings or all integers") in caught.value.problems  # fmt: skip
    assert load_refusal(doc) == pointers(caught.value)


@pytest.mark.core
def test_repeated_keys_the_schema_refuses_are_not_also_reported_as_repeats_issue_55_item_9():
    # Mutation: the guard `f"{here}/key" not in refused` dropped. Two routes with the same key,
    # each refused by the schema (a boolean band), are reported once each, at the value.
    doc = segmented_doc()
    for k in (0, 1):
        doc["set"]["routes"][k]["key"] = {"region": "north", "band": True}

    assert load_refusal(doc) == ["/set/routes/0/key/band", "/set/routes/1/key/band"]


@pytest.mark.core
def test_a_negative_variance_names_the_rows_position_in_the_data_issue_55_item_9():
    # Mutation: no `rows` passed to `_variance`. An indefinite covariance's refusal names the
    # row's position in the caller's data, not within its route.
    bad = model("bad", [0.1, 0.2], series=("ltv",))
    spec = bad.to_dict()["spec"]
    spec["uncertainty"]["covariance"]["matrix"] = [[1e-4, 0.0], [0.0, -1.0]]
    seg = dm.segmented({"a": RETAIL, "b": dm.Model("bad", spec)}, by="segment")
    data = {"segment": ["a", "a", "b", "a", "b"], "ltv": [0.5, 0.5, 0.0, 0.5, 0.7],
            "band": [1] * 5}  # fmt: skip

    with pytest.raises(InputError) as caught:
        seg.predict(data, levels=0.9)

    assert str(caught.value) == (
        "model 'bad' (segment = 'b'): the prediction variance is negative (-0.48979999999999996) at "
        "position 4: the stored covariance matrix is not positive semi-definite, past rounding, "
        "in that direction"
    )


# --- loading: the refusals by pointer ---------------------------------------------------------


def segmented_doc() -> dict:
    return example("segmented")


@pytest.mark.core
def test_the_example_file_loads_and_scores_each_key_with_its_model():
    ms = dm.load(FILES / "segmented.json")
    data = {"region": ["south", "north", "east", "north", "south"], "band": [2, 1, 1, 2, 1],
            "ltv": [0.3, 0.6, 0.9, 0.2, 0.5]}  # fmt: skip
    routes = {("north", 1): ms["retail_north"], ("south", 1): ms["retail_south"],
              ("north", 2): ms["sme"], ("south", 2): ms["sme"]}  # fmt: skip

    p = ms.predict(data)

    assert ms.names == ("retail_north", "retail_south", "sme", "pooled")
    assert_same(p, oracle(routes, data, ["region", "band"], fallback=ms["pooled"], levels=()))
    assert p.notes == (
        "1 row has no route and is scored by the fallback model 'pooled': region = 'east', "
        "band = 1 (1 row, at position 2)",
    )


@pytest.mark.core
@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (lambda s, d: s["routes"][1].update(id="sha256:" + "0" * 64), ["/set/routes/1/id"]),
        (lambda s, d: s.update(fallback="sha256:" + "1" * 64), ["/set/fallback"]),
        (lambda s, d: s["routes"][0]["key"].pop("band"), ["/set/routes/0/key/band"]),
        (lambda s, d: s["routes"][0]["key"].update(x=1), ["/set/routes/0/key/x"]),
        (lambda s, d: s["routes"][0]["key"].update({"a/b~c": 1}),
         ["/set/routes/0/key/a~1b~0c"]),  # Mutation testing (v0.2.0, #86): RFC 6901's escapes
        (lambda s, d: s["routes"][3]["key"].update(region="north"), ["/set/routes/3/key"]),
        (lambda s, d: s["routes"][3]["key"].update(band=2.0, region="north"),
         ["/set/routes/3/key"]),  # 2.0 is 2
        (lambda s, d: s["routes"][1]["key"].update(band="1"), ["/set/routes/1/key/band"]),
        (lambda s, d: s.update(routes=s["routes"][1:]), ["/models/0"]),
        (lambda s, d: s.update(fallback=None), ["/models/3"]),
        (lambda s, d: s.update(selected={"id": d["models"][0]["id"]}), ["/set/selected"]),
        (lambda s, d: s.update(entries={}), ["/set/entries"]),
        (lambda s, d: s.update(search={}, incumbent={}), ["/set/incumbent", "/set/search"]),
        (lambda s, d: s.update(by=["region", "region"]), ["/set/by/1"]),
        (lambda s, d: s.update(by=[]), ["/set/by"]),
        (lambda s, d: s.update(routes=[]), ["/set/routes"]),
        (lambda s, d: s.pop("by"), ["/set/by"]),
        (lambda s, d: s.pop("routes"), ["/set/routes"]),
        (lambda s, d: s["routes"][0]["key"].update(band=True), ["/set/routes/0/key/band"]),
        (lambda s, d: s["routes"][0]["key"].update(band=1.5), ["/set/routes/0/key/band"]),
        (lambda s, d: s["routes"][0]["key"].update(region=""), ["/set/routes/0/key/region"]),
        (lambda s, d: s["routes"][0]["key"].update(region=None), ["/set/routes/0/key/region"]),
        (lambda s, d: s["routes"][0].pop("id"), ["/set/routes/0/id"]),
        (lambda s, d: s["routes"].__setitem__(0, 1), ["/set/routes/0"]),
        (lambda s, d: s.update(kind="collection"), ["/set/by", "/set/fallback", "/set/routes"]),
        (lambda s, d: s.update(kind="stacked"), ["/set/kind"]),
    ],
)  # fmt: skip
def test_each_refusal_of_a_segmented_set_is_at_its_pointer(edit, expected):
    doc = segmented_doc()
    edit(doc["set"], doc)

    assert load_refusal(doc) == expected


@pytest.mark.core
@pytest.mark.parametrize(
    ("value", "refused"),
    [(2**53 - 1, False), (2**53, True), (2**53 + 2, True), (-(2**53), True), (1e300, True),
     (1.152921504606847e18, True)],
)  # fmt: skip
def test_an_integer_key_of_2_53_or_more_is_refused_at_its_pointer_issue_55_item_2(value, refused):
    # A key is exactly representable (design §5.6): an integer below 2^53, as strict parsing
    # requires of an integer token, also when written as an integral float (9007199254740992.0).
    doc = segmented_doc()
    doc["set"]["routes"][0]["key"]["band"] = float(value)
    text = json.dumps(doc)
    assert f'"band": {float(value)!r}' in text

    if refused:
        message = (
            f"is {float(value)!r}, an integer of magnitude 2^53 or more, which a double does not "
            "hold exactly: a key is an integer below 2^53 (design §5.6)"
        )
        for call in (lambda: dm.load(io.StringIO(text)), lambda: ModelSet.from_dict(doc)):
            with pytest.raises(ValidationError) as caught:
                call()
            assert caught.value.problems == (("/set/routes/0/key/band", message),)
        with pytest.raises(ValidationError) as caught:
            dm.segmented({("north", float(value)): RETAIL}, by=["region", "band"])
        assert caught.value.problems == (("/set/routes/0/key/band", message),)
    else:
        ms = dm.load(io.StringIO(text))
        assert ms.set["routes"][0]["key"]["band"] == value
        assert isinstance(ms.set["routes"][0]["key"]["band"], int)
        p = ms.predict({"region": ["north"], "band": [float(value)], "ltv": [0.5]})
        assert p.notes == ()  # routed, not the fallback's


@pytest.mark.core
def test_an_integral_float_of_2_53_in_another_integer_field_stays_a_float_issue_55_item_2():
    # Mutation testing (_schema.py, `<` for `<=`): a float of 2^53 in a field the schema types
    # as an integer is not made an integer, which `save` would write as a token `load` refuses.
    doc = example("design-example")
    doc["models"][1]["fit"]["sample"] = {"start": None, "end": None, "n": float(2**53)}
    ms = ModelSet.from_dict(doc)
    buffer = io.BytesIO()
    ms.save(buffer)

    assert b'"n": 9007199254740992.0' in buffer.getvalue()
    assert dm.load(io.BytesIO(buffer.getvalue())) == ms
    doc["models"][1]["fit"]["sample"]["n"] = float(2**53 - 1)
    assert ModelSet.from_dict(doc).to_dict()["models"][1]["fit"]["sample"]["n"] == 2**53 - 1


@pytest.mark.core
def test_the_refusals_say_why():
    doc = segmented_doc()
    doc["set"]["routes"][3]["key"]["region"] = "north"
    doc["set"]["routes"][1]["key"]["band"] = "1"
    doc["set"]["kind"] = "segmented"

    with pytest.raises(ValidationError) as info:
        dm.load(io.StringIO(json.dumps(doc)))

    text = str(info.value)
    assert "/set/routes/3/key: the key {region = 'north', band = 2} is already that of " in text
    assert (
        "/set/routes/1/key/band: is a string, but /set/routes/0/key/band is an integer: one key "
        "column's values are all strings or all integers"
    ) in text
    stacked = segmented_doc()
    stacked["set"]["kind"] = "stacked"
    with pytest.raises(ValidationError, match="does not know needs a newer dazmodel"):
        ModelSet.from_dict(stacked)


@pytest.mark.core
def test_a_segmented_file_of_time_series_models_needs_a_newer_dazmodel():
    doc = segmented_doc()
    ts = example("design-example")["models"][0]
    doc["models"][3] = ts
    doc["set"]["fallback"] = ts["id"]

    with pytest.raises(UnsupportedError, match="its model 'default_rate' has a time layer"):
        dm.load(io.StringIO(json.dumps(doc)))
    doc["set"]["routes"][0]["id"] = "sha256:" + "0" * 64  # another problem comes first
    with pytest.raises(ValidationError) as caught:
        ModelSet.from_dict(doc)
    assert pointers(caught.value) == ["/set/routes/0/id"]


@pytest.mark.core
def test_a_routes_annotation_and_unknown_set_keys_are_kept_and_ignored():
    ms = dm.load(FILES / "segmented.json")
    buffer = io.BytesIO()
    ms.save(buffer)

    saved = json.loads(buffer.getvalue())

    assert saved["set"]["routes"][2]["x_label"] == "small business"
    assert saved["set"]["x_set_note"] == "unknown keys of a set are kept"
    assert dm.load(io.BytesIO(buffer.getvalue())) == ms


@pytest.mark.core
def test_each_members_checks_are_rescored_on_its_own_input():
    doc = segmented_doc()
    doc["models"][0]["checks"][0]["mean"][1] += 1e-6

    assert load_refusal(doc) == ["/models/0/checks/0/mean/1"]


# --- the set id -----------------------------------------------------------------------------


def _hex(x: float) -> str:
    import struct

    return '"' + struct.pack(">d", float(x) + 0.0).hex() + '"'


def _canonical(value) -> str:
    """§7.1's canonical form, written here apart from the package."""
    if isinstance(value, bool) or value is None:
        return json.dumps(value)
    if isinstance(value, int | float):
        return _hex(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, list):
        return "[" + ",".join(_canonical(v) for v in value) + "]"
    return "{" + ",".join(json.dumps(k) + ":" + _canonical(value[k]) for k in sorted(value)) + "}"


def _set_id(doc: dict) -> str:
    """§5.6's set id of a segmented set: the model ids and `by` sorted, as sets (#55)."""
    the_set = doc["set"]
    body = {k: the_set[k] for k in ("kind", "entries", "search", "incumbent") if k in the_set}
    body["by"] = sorted(the_set["by"])
    routes = [{"key": r["key"], "id": r["id"]} for r in the_set["routes"]]
    body["routes"] = sorted(routes, key=_canonical)
    if the_set.get("fallback") is not None:
        body["fallback"] = the_set["fallback"]
    document = {"dazmodel": 1, "models": sorted(m["id"] for m in doc["models"]), "set": body}
    return "sha256:" + hashlib.sha256(_canonical(document).encode("ascii")).hexdigest()


@pytest.mark.core
def test_the_set_id_hashes_the_routing_as_section_5_6_says():
    doc = segmented_doc()

    assert dm.load(FILES / "segmented.json").id == _set_id(doc) == SEGMENTED_SET_ID


@pytest.mark.core
def test_the_set_id_does_not_change_with_the_routes_order_or_annotations():
    base = dm.load(FILES / "segmented.json").id
    for edit in (
        lambda s: s["routes"].reverse(),
        lambda s: s["routes"][0].update(x_note="kept, not hashed"),
        lambda s: s.pop("selected"),
        lambda s: s.update(x_set_note="other"),
        lambda s: s["routes"][1]["key"].update(band=1.0),  # 1.0 is 1
    ):
        doc = segmented_doc()
        edit(doc["set"])
        assert ModelSet.from_dict(doc).id == base


@pytest.mark.core
def test_the_set_id_does_not_change_with_the_models_or_the_by_columns_order_issue_55():
    """Neither the models' order nor `by`'s routes a row differently (§5.6, 2026-12-17)."""
    base = dm.load(FILES / "segmented.json").id
    for edit in (
        lambda d: d["models"].reverse(),
        lambda d: d["set"]["by"].reverse(),
        lambda d: d["models"].insert(0, d["models"].pop()) or d["set"]["routes"].reverse(),
    ):
        doc = segmented_doc()
        edit(doc)
        assert ModelSet.from_dict(doc).id == _set_id(doc) == base
    one = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment", fallback=POOLED)
    other = dm.segmented({"sme": SME, "retail": RETAIL}, by="segment", fallback=POOLED)
    assert one.names != other.names and one.id == other.id
    two = dm.segmented({("north", 1): RETAIL, ("south", 2): SME}, by=["region", "band"])
    swapped = dm.segmented({(1, "north"): RETAIL, (2, "south"): SME}, by=["band", "region"])
    assert two.set["routes"] == swapped.set["routes"] and two.id == swapped.id


@pytest.mark.core
def test_null_and_absent_fallbacks_are_one_set_id():
    seg = dm.segmented({"retail": RETAIL, "sme": SME}, by="segment")
    the_set = seg.to_dict()["set"]
    del the_set["fallback"]

    assert ModelSet(list(seg), set=the_set).id == seg.id


@pytest.mark.core
@pytest.mark.parametrize(
    "edit",
    [
        lambda s, d: s["routes"][0]["key"].update(band=3),
        lambda s, d: s["routes"].__setitem__(3, {**s["routes"][3], "id": d["models"][1]["id"]}),
        lambda s, d: s.update(fallback=None) or s["routes"].append(
            {"key": {"region": "east", "band": 1}, "id": d["models"][3]["id"]}),
        lambda s, d: s["routes"].append(
            {"key": {"region": "east", "band": 1}, "id": d["models"][3]["id"]}),
    ],
)  # fmt: skip
def test_the_set_id_changes_with_the_routing(edit):
    doc = segmented_doc()
    edit(doc["set"], doc)

    assert ModelSet.from_dict(doc).id not in (None, SEGMENTED_SET_ID)
    assert ModelSet.from_dict(doc).id == _set_id(doc)


# --- the rest of the set's interface ----------------------------------------------------------


@pytest.mark.core
def test_a_segmented_set_has_no_default_even_with_one_model():
    for seg in (
        dm.segmented({"retail": RETAIL}, by="segment"),
        dm.load(FILES / "segmented.json"),
    ):
        with pytest.raises(AmbiguousModelError, match="so it has no default model"):
            _ = seg.default


@pytest.mark.core
def test_select_and_add_are_refused_and_lookup_is_as_for_any_set():
    ms = dm.load(FILES / "segmented.json")

    with pytest.raises(ValidationError) as info:
        ms.select("sme")
    assert pointers(info.value) == ["/set/selected"]
    with pytest.raises(ValidationError) as info:
        ms.add(model("new", [1.0, 2.0], series=("x",)))
    assert pointers(info.value) == ["/models/4"]
    assert ms["sme"] is ms[2] and ms[ms["sme"].id[:12]] is ms[2] and "pooled" in ms
    assert [row["name"] for row in ms.table()] == list(ms.names)
    assert list(ms.table()[0]) == ["name", "id", "estimator", "terms", "r2"]


@pytest.mark.core
def test_extraction_keeps_the_model_id_and_cites_the_segmented_set(tmp_path):
    ms = dm.load(FILES / "segmented.json")

    ms["sme"].save(tmp_path / "sme.json")
    alone = dm.load(tmp_path / "sme.json")

    assert alone[0].id == ms["sme"].id
    assert alone[0].provenance["set"] == ms.id == SEGMENTED_SET_ID
    assert alone.set is None


@pytest.mark.core
def test_a_segmented_set_saves_loads_pickles_and_copies_to_an_equal_set():
    seg = dm.segmented({("north", 1): RETAIL, ("south", 2): SME}, by=["region", "band"],
                       fallback=POOLED)  # fmt: skip
    buffer = io.BytesIO()
    seg.save(buffer)

    again = dm.load(io.BytesIO(buffer.getvalue()))

    assert again == seg and again.id == seg.id
    assert pickle.loads(pickle.dumps(seg)) == seg
    assert copy.deepcopy(seg) is seg
    data = {"region": ["south", "north", "west"], "band": [2, 1, 1], "ltv": [0.1, 0.2, 0.3]}
    assert_same(again.predict(data), {"mean": seg.predict(data).mean,
                                      "lower": seg.predict(data).lower,
                                      "upper": seg.predict(data).upper,
                                      "model": ("sme", "retail", "pooled")})  # fmt: skip
    assert not math.isnan(again.predict(data).mean.sum())


# --- generated: any keys, any order ---------------------------------------------------------

if hypothesis is not None:
    from hypothesis import given
    from hypothesis import strategies as st

    @pytest.mark.core
    @given(
        st.lists(
            st.tuples(st.sampled_from(["a", "b", "c", "d"]), st.integers(1, 3),
                      st.floats(0.05, 2.0)),
            max_size=30,
        ),
        st.booleans(),
    )  # fmt: skip
    def test_any_rows_equal_each_segments_own_prediction(table, with_fallback):
        routes = {("a", 1): RETAIL, ("b", 1): SME, ("b", 2): SME, ("c", 3): POOLED}
        fallback = POOLED if with_fallback else None
        seg = dm.segmented(routes, by=["segment", "band"], fallback=fallback)
        data = {
            "segment": [r[0] for r in table],
            "band": np.array([r[1] for r in table], dtype=np.int64),
            "ltv": np.array([r[2] for r in table], dtype=np.float64),
        }
        keys = set(zip(data["segment"], data["band"].tolist(), strict=True))
        if not with_fallback and keys - set(routes):
            with pytest.raises(InputError, match="has no route"):
                seg.predict(data)
            return

        got = seg.predict(data)

        assert_same(got, oracle(routes, data, ["segment", "band"], fallback=fallback))

    class _Shouting(str):
        """A str subclass whose text is not its value (#54)."""

        def __str__(self):
            return self.upper()

    def _json_equal(a, b) -> bool:
        """JSON equality of two key values, written apart from the package (§5.6)."""
        if isinstance(a, bool) or isinstance(b, bool):  # true is not 1, and only true is true
            return isinstance(a, bool) and isinstance(b, bool) and a == b
        if isinstance(a, str) or isinstance(b, str):
            return isinstance(a, str) and isinstance(b, str) and str.__eq__(a, b)
        return a == b  # numbers: 1 is 1.0, and a missing value (NaN) is equal to nothing

    def _routed(table, routes, with_fallback, frame):
        """The route each row takes by `_json_equal` ("fallback", or None when it has none)."""
        out = []
        for segment, band, _ in table:
            band = float("nan") if band is None and frame else band
            hits = [key for key in routes
                    if band is not None and _json_equal(key[0], segment)
                    and _json_equal(key[1], band)]  # fmt: skip
            out.append(hits[0] if hits else ("fallback" if with_fallback else None))
        return out

    # Models that read no key column, each its own coefficients.
    _LTV_ONLY = model("ltv_only", [0.02, 0.015], series=("ltv",))
    _KEY_ROUTES = {
        ("a", 1): model("a1", [0.01, 0.02], series=("ltv",)),
        ("b", 1): model("b", [-0.5, 0.3], series=("ltv",), link="logit"),
        ("c", 3): model("c3", [0.03, 0.01], series=("ltv",)),
    }
    _KEY_ROUTES[("b", 2)] = _KEY_ROUTES[("b", 1)]

    _BANDS = st.sampled_from([1, 2, 3, 1.0, 2.0, 2.5, None, True, False])
    _SEGMENTS = st.sampled_from(["a", "b", "c"]).flatmap(
        lambda v: st.sampled_from([v, _Shouting(v)])
    )

    @given(st.lists(st.tuples(_SEGMENTS, _BANDS, st.floats(0.05, 2.0)), max_size=20),
           st.booleans(), st.booleans())  # fmt: skip
    def _any_keys(frame, table, with_fallback, as_floats):
        """Rows of any key value against an oracle that matches by JSON equality (#55 item 11).

        Missing values, integral floats, booleans and str subclasses, in lists, float arrays
        and frames; the oracle matches with `_json_equal`, not with a dict's `in`, which
        takes True for 1. The models read ltv alone, so a key column of mixed values is
        only a key (a model reading it would refuse it as `predict` would, #51).
        """
        routes = _KEY_ROUTES
        fallback = _LTV_ONLY if with_fallback else None
        seg = dm.segmented(routes, by=["segment", "band"], fallback=fallback)
        bands = [r[1] for r in table]
        if as_floats:  # a float column: no boolean, and NaN for a missing value
            table = [(s, b, x) for s, b, x in table if not isinstance(b, bool)]
            bands = np.array([np.nan if r[1] is None else r[1] for r in table], dtype=float)
        data = {"segment": [r[0] for r in table], "band": bands,
                "ltv": np.array([r[2] for r in table], dtype=np.float64)}  # fmt: skip
        if frame:
            import pandas as pd

            data = pd.DataFrame(data)
        taken = _routed(table, routes, with_fallback, frame or as_floats)
        if None in taken:
            with pytest.raises(InputError, match="has no route"):
                seg.predict(data)
            return

        got = seg.predict(data)

        ltv = np.array([r[2] for r in table], dtype=np.float64)
        want = np.full(len(table), np.nan)
        for route in dict.fromkeys(taken):  # one call per route, on its rows alone (§8.7)
            mask = np.array([t == route for t in taken])
            m = _LTV_ONLY if route == "fallback" else routes[route]
            want[mask] = m.predict({"ltv": ltv[mask]}).mean
        np.testing.assert_array_equal(got.mean, want)
        names = tuple((_LTV_ONLY if t == "fallback" else routes[t]).name for t in taken)
        assert got.model == names  # each row's model, by the oracle's routing (#87)

    @pytest.mark.core
    def test_any_key_values_route_as_json_equality_says_issue_55_item_11():
        _any_keys(False)

    @pytest.mark.oracle("pandas")
    def test_any_key_values_in_a_frame_route_as_json_equality_says_issue_55_item_11():
        _any_keys(True)


@pytest.mark.core
@pytest.mark.parametrize(
    ("column", "rows"),
    [("ltv", [0.5, 0.6]), ("ltv", []), ("band", [1, 1]), ("band", [])],
    ids=["read-longer", "read-shorter", "other-longer", "other-shorter"],
)
def test_a_column_longer_or_shorter_than_the_keys_is_refused_issue_77(column, rows):
    seg = dm.segmented({"sme": SME}, by="segment")
    data = {"segment": ["sme"], "ltv": [0.5], "band": [1]}
    data[column] = rows

    with pytest.raises(InputError) as caught:
        seg.predict(data)

    assert str(caught.value) == (
        f"the columns have different numbers of rows: 'segment' has 1, {column!r} has {len(rows)}"
    )
    assert (caught.value.series, caught.value.period) == (column, None)


@pytest.mark.core
@pytest.mark.parametrize(
    ("routes", "why"),
    [(["r", "r"], "is not a column of numbers"),  # both rows: still ragged
     (["r", "s"], "is not one column: its shape is (1, 1)")],  # r's one row is a list
    ids=["one-route", "two-routes"],
)  # fmt: skip
def test_a_ragged_column_is_counted_by_its_items_and_refused_by_its_model_issue_79(routes, why):
    """`_scalar`, `_length` and `_take` read a ragged column's rows as its items (#51, #79)."""
    spec = {"kind": "linear", "target": {"series": "y"},
            "terms": [{"name": "x", "type": "series", "series": "x", "estimate": 1.0}]}  # fmt: skip
    one, other = (
        dm.Model("r", spec),
        dm.Model("s", dict(spec, terms=[dict(spec["terms"][0], estimate=2.0)])),
    )
    seg = dm.segmented({"r": one, "s": other}, by="k")

    with pytest.raises(InputError) as caught:
        seg.predict({"k": routes, "x": [[0.5], [0.6, 0.7]]})
    assert str(caught.value) == f"model 'r' (k = 'r'): column 'x' {why}"
    assert caught.value.series == "x"

    with pytest.raises(InputError) as caught:  # three items for two keys: counted, not read
        seg.predict({"k": routes, "x": [[0.5], [0.6, 0.7], [1.0]]})
    assert str(caught.value) == ("the columns have different numbers of rows: 'k' has 2, 'x' has 3")
