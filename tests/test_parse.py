"""Strict parsing: what `load` refuses, and where it says the problem is (design §7.3).

Every refusal is one `ValidationError` whose `problems` name each problem by
JSON pointer into the file; the expected pointers are written out here by
hand from design §5 and §7. Each limit of `dazmodel._limits` is tried just
below, at and just above its value.
"""

import copy
import io
import json
import math
import re

import pytest
from _documents import FILES, example

import dazmodel as dm
from dazmodel import Model, ModelSet, UnsupportedError, ValidationError
from dazmodel._limits import MAX_BYTES, MAX_DEPTH, MAX_DRAWS, MAX_MODELS, SYMMETRY

pytestmark = pytest.mark.core


def _load_text(text: str) -> ModelSet:
    return dm.load(io.BytesIO(text.encode("utf-8")))


def _problems(source) -> list[tuple[str, str]]:
    """The problems `load` (text or bytes) or `ModelSet.from_dict` (a document) reports."""
    with pytest.raises(ValidationError) as caught:
        if isinstance(source, bytes):
            dm.load(io.BytesIO(source))
        elif isinstance(source, str):
            _load_text(source)
        else:
            ModelSet.from_dict(source)
    assert caught.value.problems, "a ValidationError lists at least one problem"
    return list(caught.value.problems)


def _pointers(source) -> list[str]:
    return [pointer for pointer, _ in _problems(source)]


def _text(name: str) -> str:
    return json.dumps(example(name))


def _refit(doc: dict) -> dict:
    """`doc` with every model's id recomputed, so that only the edit under test is a problem.

    A model whose spec was edited loses its checks too: they were computed
    from the spec before the edit (design §8.6).
    """
    for model in doc["models"]:
        refit = dm.identity(model["spec"])
        if refit != model["id"]:
            model.pop("checks", None)
        model["id"] = refit
    return doc


# --- what loads -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["design-example", "time-series", "cross-section", "search", "segmented"]
)
def test_every_example_file_loads(name):
    path = FILES / f"{name}.json"

    ms = dm.load(path)

    assert isinstance(ms, ModelSet)
    assert [m.name for m in ms] == [m["name"] for m in example(name)["models"]]
    assert [m.id for m in ms] == [m["id"] for m in example(name)["models"]]


def test_load_takes_a_path_string_a_binary_file_and_a_text_file(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(_text("design-example"), encoding="utf-8")

    by_str = dm.load(str(path))
    with path.open("rb") as binary:
        by_binary = dm.load(binary)
    with path.open(encoding="utf-8") as text:
        by_text = dm.load(text)

    assert by_str == by_binary == by_text == dm.load(path)


def test_load_refuses_bytes_and_other_objects():
    with pytest.raises(TypeError, match="BytesIO"):
        dm.load(_text("design-example").encode())
    with pytest.raises(TypeError, match=r"^load takes a path or a file, not a int$"):
        dm.load(42)


def test_a_missing_file_is_the_os_error():
    with pytest.raises(FileNotFoundError) as caught:
        dm.load("/nonexistent/models.json")
    assert caught.value.filename == "/nonexistent/models.json"


# --- duplicate keys ---------------------------------------------------------------------------


def test_duplicate_keys_are_refused_at_their_pointer():
    text = _text("design-example")
    text = text.replace('"estimate": 0.231', '"estimate": 0.231, "estimate": 0.5', 1)
    text = text.replace('"r2": 0.62', '"r2": 0.62, "r2": 0.7', 1)
    text = text.replace(
        '"schema": "dazmodel/1"', '"schema": "dazmodel/1", "schema": "dazmodel/1"', 1
    )

    problems = _problems(text)

    assert [p for p, _ in problems] == [
        "/schema",
        "/models/0/spec/terms/1/estimate",
        "/models/0/fit/r2",
    ]
    assert all("duplicate key" in message for _, message in problems)


def test_a_duplicate_key_that_escapes_is_pointed_to_escaped():
    doc = example("design-example")
    text = json.dumps(doc).replace('"inputs": {', '"inputs": {"a/b": {}, "a/b": {}, ', 1)

    assert _pointers(text) == ["/models/0/inputs/a~1b"]


# --- numbers ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("literal", "words"),
    [("NaN", "NaN"), ("Infinity", "Infinity"), ("-Infinity", "-Infinity")],
)
def test_non_finite_literals_are_refused_in_spec_and_annotations(literal, words):
    text = _text("design-example")
    text = text.replace('"estimate": 0.0021', f'"estimate": {literal}', 1)
    text = text.replace('"r2": 0.62', f'"r2": {literal}', 1)

    problems = _problems(text)

    assert [p for p, _ in problems] == ["/models/0/spec/terms/0/estimate", "/models/0/fit/r2"]
    assert all(words in message and "not a number" in message for _, message in problems)


def test_a_number_that_overflows_binary64_is_refused():
    text = _text("design-example").replace('"gap": 0.004', '"gap": -1e400', 1)

    (problem,) = _problems(text)

    assert problem[0] == "/models/0/state/gap"
    assert "overflows" in problem[1]


@pytest.mark.parametrize("digits", [str(2**53), str(-(2**53)), "9" * 5000])
def test_integers_at_or_beyond_2_to_the_53_are_refused_anywhere(digits):
    text = _text("design-example").replace('"n": 84', f'"n": {digits}', 1)

    (problem,) = _problems(text)

    assert problem[0] == "/models/0/fit/sample/n"
    assert "2^53" in problem[1]


def test_an_integer_just_below_2_to_the_53_loads():
    text = _text("design-example").replace('"n": 84', f'"n": {2**53 - 1}', 1)

    assert _load_text(text)[0].fit["sample"]["n"] == 2**53 - 1


# --- text -------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "{", '{"schema": "dazmodel/1",}', "[1] [2]", "nul"])
def test_text_that_is_not_json_is_refused_at_the_root(text):
    (problem,) = _problems(text)

    assert problem[0] == ""
    assert problem[1].startswith("not JSON")


def test_a_byte_order_mark_is_refused():
    (problem,) = _problems(b"\xef\xbb\xbf" + _text("design-example").encode())

    assert problem[0] == ""
    assert "byte order mark" in problem[1]


def test_bytes_that_are_not_utf8_are_refused():
    (problem,) = _problems(_text("design-example").encode().replace(b"churn", b"ch\xffrn"))

    assert problem[0] == ""
    assert "not UTF-8" in problem[1]


def test_an_unpaired_surrogate_is_refused_at_its_pointer():
    text = _text("design-example").replace('"unit": "rate"', '"unit": "\\ud800"', 1)

    (problem,) = _problems(text)

    assert problem[0] == "/models/0/inputs/default_rate/unit"
    assert "surrogate" in problem[1]


def test_an_unpaired_surrogate_in_a_text_file_is_a_validation_error_issue_48():
    # Not escaped: the character itself, which only a text file (a str) can hold.
    text = _text("design-example").replace('"unit": "rate"', '"unit": "\ud800"', 1)

    with pytest.raises(ValidationError) as caught:
        dm.load(io.StringIO(text))

    ((pointer, message),) = caught.value.problems
    assert pointer == "" and "not UTF-8" in message


def test_non_ascii_text_loads():
    text = _text("design-example").replace('"unit": "rate"', '"unit": "taux, \\u00e9t\\u00e9 …"', 1)

    assert _load_text(text)[0].inputs["default_rate"]["unit"] == "taux, été …"


# --- the root and the version ---------------------------------------------------------------


@pytest.mark.parametrize("text", ["[]", "null", '"dazmodel/1"', "1"])
def test_a_root_that_is_not_an_object_is_refused(text):
    (problem,) = _problems(text)

    assert problem == ("", problem[1])
    assert "expected an object" in problem[1]


def test_a_newer_major_version_is_unsupported():
    doc = example("design-example")
    doc["schema"] = "dazmodel/2"

    with pytest.raises(UnsupportedError, match=r"dazmodel/2.*newer dazmodel"):
        _load_text(json.dumps(doc))
    with pytest.raises(UnsupportedError) as caught:
        ModelSet.from_dict(doc)
    assert str(caught.value) == (
        "this file is dazmodel/2; this dazmodel reads dazmodel/1, so the file needs a newer "
        "dazmodel"
    )


@pytest.mark.parametrize("value", ["dazmodel/0", "dazmodel/1.1", "dazmodel", None])
def test_any_other_schema_value_is_refused_at_its_pointer(value):
    doc = example("design-example")
    doc["schema"] = value

    assert _pointers(doc) == ["/schema"]


def test_a_file_without_models_is_refused():
    assert _pointers({"schema": "dazmodel/1"}) == ["/models"]
    assert _pointers({"schema": "dazmodel/1", "models": []}) == ["/models"]


# --- unknown keys: refused in spec and state, ignored elsewhere -------------------------------


@pytest.mark.parametrize(
    "where",
    [
        ("spec",),
        ("spec", "target"),
        ("spec", "terms", 1),
        ("spec", "terms", 1, "chain", 0),
        ("spec", "uncertainty"),
        ("spec", "uncertainty", "covariance"),
        ("spec", "time"),
        ("spec", "time", "anchoring"),
        ("state",),
    ],
)
def test_an_unknown_key_in_spec_or_state_is_refused_as_newer(where):
    doc = example("design-example")
    node = doc["models"][0]
    for step in where:
        node = node[step]
    node["reversion"] = {"level": 0.02, "periods": 8}
    _refit(doc)
    pointer = "/models/0/" + "/".join(map(str, where)) + "/reversion"

    (problem,) = _problems(doc)

    assert problem[0] == pointer
    assert "this model needs a newer dazmodel" in problem[1]


def test_an_unknown_operation_is_refused_at_its_pointer():
    doc = example("design-example")
    doc["models"][0]["spec"]["terms"][1]["chain"][0] = {"op": "ewma", "lag": 1}
    _refit(doc)

    (problem,) = _problems(doc)

    assert problem[0] == "/models/0/spec/terms/1/chain/0/op"
    assert "'ewma'" in problem[1] or '"ewma"' in problem[1]


def test_unknown_annotation_keys_load_and_are_kept():
    doc = example("design-example")
    doc["x_root"] = {"ignored": True}
    model = doc["models"][1]
    model["x_note"] = [1, "two"]
    model["fit"]["x_fit"] = None
    doc["models"][0]["inputs"]["hpi"]["x_source"] = "ons"
    doc["models"][0]["provenance"]["x_ticket"] = 17
    doc["set"]["x_set"] = {"a": 1}

    ms = ModelSet.from_dict(doc)

    assert ms[1].annotations["x_note"] == (1, "two")
    assert ms[1].fit["x_fit"] is None
    assert ms[0].inputs["hpi"]["x_source"] == "ons"
    assert ms.set["x_set"] == {"a": 1}
    assert "x_root" not in ms.to_dict()


# --- the card (#93) ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("edit", "where"),
    [
        ({"owner": 3}, "/owner"),
        ({"purpose": ["a"]}, "/purpose"),
        ({"limitations": "one"}, "/limitations"),
        ({"limitations": ["one", 2]}, "/limitations/1"),
        ({"approval": "A. Reviewer"}, "/approval"),
        ({"approval": {"reviewer": "A. Reviewer"}}, "/approval/date"),
        ({"approval": {"date": "2026-12-01"}}, "/approval/reviewer"),
        ({"approval": {"reviewer": 1, "date": "2026-12-01"}}, "/approval/reviewer"),
        ({"approval": {"reviewer": "A", "date": "1 December 2026"}}, "/approval/date"),
        ({"review_date": "2027-6-30"}, "/review_date"),
        ({"review_date": "2027-06-30T00:00:00"}, "/review_date"),
        ({"review_date": 20270630}, "/review_date"),
    ],
)
def test_a_wrongly_typed_card_field_is_refused_at_its_pointer(edit, where):
    doc = example("cross-section")
    doc["models"][1]["card"].update(edit)

    assert _pointers(doc) == [f"/models/1/card{where}"]
    assert _pointers(json.dumps(doc)) == [f"/models/1/card{where}"]


@pytest.mark.parametrize(
    ("edit", "where"),
    [
        ({"review_date": "2027-02-29"}, "/review_date"),
        # Year 0, which RFC 3339 allows: the calendar starts at year 1 (D23, #110).
        ({"review_date": "0000-01-01"}, "/review_date"),
        ({"approval": {"reviewer": "A", "date": "2026-11-31"}}, "/approval/date"),
        # A century is a leap year only when divisible by 400 (#110).
        ({"review_date": "1900-02-29"}, "/review_date"),
        ({"approval": {"reviewer": "A", "date": "2100-02-29"}}, "/approval/date"),
    ],
)
def test_a_card_date_the_calendar_has_not_is_refused(edit, where):
    """The schema's pattern allows the 31st of any month; the reader checks the day."""
    doc = example("cross-section")
    doc["models"][1]["card"].update(edit)

    (problem,) = _problems(doc)

    assert problem[0] == f"/models/1/card{where}"
    assert "is not a day of the calendar" in problem[1]


def test_card_problems_checks_the_approval_date_of_a_card_without_a_review_date():
    # Mutation testing (v0.2.0, #86): a review date that is absent does not end the check.
    doc = example("cross-section")
    del doc["models"][1]["card"]["review_date"]
    doc["models"][1]["card"]["approval"]["date"] = "2026-11-31"

    assert _problems(doc) == [
        ("/models/1/card/approval/date", "'2026-11-31' is not a day of the calendar (§5.5)")
    ]


@pytest.mark.parametrize(
    "edit",
    [
        {"review_date": "2000-02-29"},
        {"approval": {"reviewer": "A", "date": "2024-02-29"}},
        {"review_date": "0001-01-01", "approval": {"reviewer": "A", "date": "9999-12-31"}},
    ],
)
def test_a_card_date_on_a_leap_day_or_the_calendars_ends_loads_issue_110(edit):
    doc = example("cross-section")
    doc["models"][1]["card"].update(edit)

    card = ModelSet.from_dict(doc)[1].card
    loaded = dm.load(io.BytesIO(json.dumps(doc).encode("utf-8")))[1].card

    for key in edit:
        assert card[key] == loaded[key] == edit[key]


@pytest.mark.parametrize("where", ["review_date", "approval"])
def test_a_card_date_with_a_trailing_newline_is_refused_naming_the_form_issue_110(where):
    # Python's `$` matches before a final newline, so the schema's pattern lets it through
    # (as jsonschema does); the reader refuses it as not of the form, not as not a day.
    doc = example("cross-section")
    date = "2024-01-01\n"
    card = (
        {"review_date": date}
        if where == "review_date"
        else {"approval": {"reviewer": "A", "date": date}}
    )
    doc["models"][1]["card"].update(card)
    pointer = "/models/1/card/" + ("review_date" if where == "review_date" else "approval/date")

    assert _problems(doc) == [
        (pointer, "'2024-01-01\\n' is not a date of the form YYYY-MM-DD (§5.5)")
    ]
    assert _pointers(json.dumps(doc)) == [pointer]


def test_a_card_on_a_model_with_a_broken_spec_is_still_checked():
    doc = example("cross-section")
    doc["models"][1]["spec"] = []
    doc["models"][1]["card"]["review_date"] = "2027-02-30"

    assert "/models/1/card/review_date" in _pointers(doc)


@pytest.mark.parametrize("entry", [3, "m", None, []])
def test_a_model_entry_that_is_not_an_object_is_one_problem_at_its_pointer(entry):
    doc = example("cross-section")
    doc["models"][1] = entry

    pointers = _pointers(doc)

    assert "/models/1" in pointers  # the set's references to it may follow
    assert not [p for p in pointers if p.startswith("/models/1/")]


def test_model_validates_its_card_through_the_same_path():
    good = {"owner": "pricing", "review_date": "2028-02-29", "x_tier": 2}
    assert Model("m", SPEC, card=good).card == good

    for card, where in (
        ({"owner": 3}, "/card/owner"),
        ({"review_date": "2027-02-29"}, "/card/review_date"),
        ("a card", "/card"),
    ):
        with pytest.raises(ValidationError) as caught:
            Model("m", SPEC, card=card)
        assert [p for p, _ in caught.value.problems] == [where]


def test_unknown_card_keys_load_and_are_kept():
    ms = dm.load(FILES / "cross-section.json")
    card = ms["price"].card

    assert card["x_tier"] == 2
    assert card["approval"]["x_ticket"] == "MRM-12"
    assert card["limitations"] == ("Flats of 20 to 300 square metres", "Not for new builds")
    assert ms["price"].to_dict()["card"]["approval"] == {
        "reviewer": "A. Reviewer",
        "date": "2026-12-01",
        "x_ticket": "MRM-12",
    }


# --- ids --------------------------------------------------------------------------------------


def test_an_id_wrong_for_its_spec_and_a_duplicate_is_one_problem_issue_48():
    doc = example("design-example")
    doc["models"][1]["id"] = doc["models"][0]["id"]

    ((pointer, message),) = _problems(doc)

    assert pointer == "/models/1/id"
    assert message.startswith("does not match the spec, whose id is sha256:")


def test_a_wrong_id_is_refused_naming_the_right_one():
    doc = example("design-example")
    right = doc["models"][1]["id"]
    doc["models"][1]["id"] = "sha256:" + "0" * 64

    (problem,) = _problems(doc)

    assert problem[0] == "/models/1/id"
    assert right in problem[1]


def test_an_edited_number_in_spec_without_a_new_id_is_refused():
    text = _text("design-example").replace('"estimate": -1.874', '"estimate": -1.875', 1)

    assert _pointers(text) == ["/models/0/id"]


def test_editing_state_and_annotations_keeps_the_ids_valid():
    doc = example("design-example")
    doc["models"][0]["state"]["gap"] = 0.5
    doc["models"][0]["state"]["origin"] = "2026Q1"
    doc["models"][0]["fit"]["r2"] = 0.1

    assert [m.id for m in ModelSet.from_dict(doc)] == [
        m["id"] for m in example("design-example")["models"]
    ]


@pytest.mark.parametrize("value", ["sha256:ABC", "28a8672d", 7, None])
def test_an_id_of_the_wrong_form_is_refused(value):
    doc = example("design-example")
    doc["models"][0]["id"] = value

    assert _pointers(doc) == ["/models/0/id"]


def test_a_missing_id_is_refused():
    doc = example("design-example")
    del doc["models"][0]["id"]

    assert _pointers(doc) == ["/models/0/id"]


# --- the schema's conditional rules -----------------------------------------------------------


def _edit(edit, name="design-example") -> list[str]:
    doc = example(name)
    edit(doc)
    return _pointers(_refit(doc))


def test_a_model_with_time_needs_a_state_and_one_without_has_none():
    def no_state(doc):
        del doc["models"][0]["state"]

    def stray_state(doc):
        doc["models"][1]["state"] = {"origin": "2025Q4", "gap": 0, "anchor": {}}

    assert _edit(no_state) == ["/models/0/state"]
    assert _edit(stray_state) == ["/models/1/state"]


def test_a_trend_term_needs_the_time_layer():
    def trend(doc):
        doc["models"][1]["spec"]["terms"].append(
            {"name": "trend", "type": "trend", "start": "2000", "estimate": 0.1}
        )

    assert _edit(trend) == ["/models/1/spec/terms/2/type"]


def test_a_logit_or_log_link_refuses_a_target_chain():
    # A model with time, whose target may otherwise have a chain: only the link rule applies.
    def chained(doc):
        doc["models"][2]["spec"]["link"] = "logit"

    assert _edit(chained, "time-series") == ["/models/2/spec/target/chain"]


# Without time, rows are independent and have no anchor (design §5.3, §8.1, 2026-12-17).


def _cross_sectional_term(**fields) -> dict:
    return {"name": "x", "type": "series", "series": "x", **fields, "estimate": 0.5}


@pytest.mark.parametrize("lag", [1, 2, 8])
def test_without_time_a_term_has_no_lag(lag):
    def lagged(doc):
        doc["models"][1]["spec"]["terms"].append(_cross_sectional_term(lag=lag))

    assert _edit(lagged) == ["/models/1/spec/terms/2/lag"]


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "diff", "lag": 1},
        {"op": "seasonal_diff", "period": 4},
        {"op": "logdiff", "lag": 1},
        {"op": "growth", "lag": 4},
    ],
)
def test_without_time_a_term_chain_has_stateless_operations_only(operation):
    def chained(doc):
        doc["models"][1]["spec"]["terms"].append(
            _cross_sectional_term(chain=[{"op": "log"}, operation])
        )

    assert _edit(chained) == ["/models/1/spec/terms/2/chain/1/op"]


def test_without_time_the_stateless_operations_and_lag_zero_load():
    doc = example("design-example")
    doc["models"][1]["spec"]["terms"] += [
        _cross_sectional_term(chain=[{"op": "log"}], lag=0),
        {**_cross_sectional_term(chain=[{"op": "logit"}, {"op": "boxcox", "lmbda": 0.5}]),
         "name": "y"},
    ]  # fmt: skip
    _refit(doc)

    assert len(ModelSet.from_dict(doc)) == 2


@pytest.mark.parametrize("chain", [[{"op": "log"}], [{"op": "diff", "lag": 1}]])
def test_without_time_the_target_has_no_chain(chain):
    def chained(doc):
        del doc["set"]  # it selects `price` by its id, which the edit changes
        doc["models"][1]["spec"]["target"]["chain"] = chain  # `price`, an identity link

    assert _edit(chained, "cross-section") == ["/models/1/spec/target/chain"]


def test_without_time_an_empty_target_chain_loads():
    doc = example("cross-section")
    del doc["set"]
    doc["models"][1]["spec"]["target"]["chain"] = []

    assert len(ModelSet.from_dict(_refit(doc))) == 3


def test_with_time_lags_differences_and_a_target_chain_load():
    doc = example("design-example")
    term = doc["models"][0]["spec"]["terms"][2]

    assert term["lag"] == 2 and term["chain"] == [{"op": "growth", "lag": 4}]
    assert doc["models"][0]["spec"]["target"]["chain"][1] == {"op": "diff", "lag": 1}
    assert len(ModelSet.from_dict(doc)) == 2


# With time, a term on the target's own series is refused until a lagged target is scored
# from its projection (#37; design §5.3, 2026-12-17), as dazflow refuses such a driver.
_TARGET_TERM = "/models/0/spec/terms/2/series"


def _target_term(lag) -> dict:
    doc = example("design-example")
    term = doc["models"][0]["spec"]["terms"][2]
    term["series"] = doc["models"][0]["spec"]["target"]["series"]
    if lag is None:
        term.pop("lag")
    else:
        term["lag"] = lag
    return _refit(doc)


@pytest.mark.parametrize("lag", [None, 0, 1, 2])
def test_a_term_on_the_targets_own_series_is_refused_at_its_pointer_issue_45(lag):
    doc = _target_term(lag)
    entry = {k: v for k, v in doc["models"][0].items() if k != "checks"}

    for problems in (
        _problems(doc),
        _problems(json.dumps(doc)),
        _model_problems(lambda: dm.Model.from_dict(entry)),
        _model_problems(lambda: dm.Model(entry["name"], entry["spec"], entry["state"])),
    ):
        ((pointer, message),) = [p for p in problems if p[0].endswith("/spec/terms/2/series")]
        assert _TARGET_TERM.endswith(pointer)
        assert "'default_rate' is the target's series" in message and "§5.3" in message


def test_the_issues_lagged_target_is_refused_and_not_scored_from_the_scenario_issue_45():
    spec = {
        "kind": "linear",
        "target": {"series": "y"},
        "terms": [
            {"name": "c", "type": "const", "estimate": 1.0},
            {"name": "y_lag1", "type": "series", "series": "y", "lag": 1, "estimate": 0.5},
        ],
        "time": {"frequency": "Q", "anchoring": {"rule": "none"}, "correction": "none"},
    }
    state = {"origin": "2025Q4", "gap": 0.0, "anchor": {"y": [2.0]}}

    problems = _model_problems(lambda: dm.Model("ar", spec, state))

    assert [pointer for pointer, _ in problems] == ["/spec/terms/1/series"]


def test_without_time_a_term_may_read_a_column_named_as_the_target_issue_45():
    # Rows are independent without time: the column is the caller's data, not a projection.
    spec = example("cross-section")["models"][1]["spec"]
    spec["terms"][1]["series"] = spec["target"]["series"]

    assert dm.Model("m", spec).id == dm.identity(spec)


def _model_problems(build) -> list[tuple[str, str]]:
    with pytest.raises(ValidationError) as caught:
        build()
    return list(caught.value.problems)


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (lambda s: s["terms"].append(_cross_sectional_term(lag=1)), "row order"),
        (
            lambda s: s["terms"].append(_cross_sectional_term(chain=[{"op": "diff", "lag": 1}])),
            "log, logit and boxcox",
        ),
        (lambda s: s["target"].update(chain=[{"op": "log"}]), "log link"),
    ],
)
def test_without_time_the_message_gives_the_reason(edit, reason):
    doc = example("cross-section")
    del doc["set"]
    doc["models"][1]["spec"]["uncertainty"] = None  # its matrix would not fit a new term
    edit(doc["models"][1]["spec"])

    ((_, message),) = _problems(_refit(doc))

    assert "without spec.time" in message
    assert reason in message


def test_lag_zero_and_no_lag_load_alike_but_have_different_ids():
    """Design §7.1: writing a default and leaving it out are different specs."""
    with_default = example("cross-section")["models"][0]["spec"]
    without = example("cross-section")["models"][0]["spec"]
    del without["terms"][2]["lag"]
    with_empty_chain = example("cross-section")["models"][0]["spec"]
    with_empty_chain["terms"][2]["chain"] = []

    ids = {dm.identity(s) for s in (with_default, without, with_empty_chain)}

    assert len(ids) == 3
    for spec in (with_default, without, with_empty_chain):
        assert dm.Model("m", spec).id == dm.identity(spec)


@pytest.mark.parametrize(
    ("edit", "pointers"),
    [
        (lambda t: t.update(draws=10), ["/models/0/spec/time/draws"]),
        (lambda t: t.update(correction="simulation", draws=10), ["/models/0/spec/time/seed"]),
        (lambda t: t.update(correction="smearing"), ["/models/0/spec/time/smearing"]),
        (lambda t: t["anchoring"].pop("decay"), ["/models/0/spec/time/anchoring/decay"]),
        (lambda t: t["anchoring"].update(rule="carry"), ["/models/0/spec/time/anchoring/decay"]),
    ],
)
def test_the_time_layer_rules(edit, pointers):
    assert _edit(lambda doc: edit(doc["models"][0]["spec"]["time"])) == pointers


def test_covariance_and_distribution_rules():
    def no_maxlags(doc):
        del doc["models"][0]["spec"]["uncertainty"]["covariance"]["maxlags"]

    def t_without_df(doc):
        unc = doc["models"][0]["spec"]["uncertainty"]
        unc["dist"] = "t"
        del unc["df"]

    assert _edit(no_maxlags) == ["/models/0/spec/uncertainty/covariance/maxlags"]
    assert _edit(t_without_df) == ["/models/0/spec/uncertainty/df"]


def test_term_and_operation_shapes():
    def const_with_series(doc):
        doc["models"][0]["spec"]["terms"][0]["series"] = "x"

    def series_without_series(doc):
        del doc["models"][0]["spec"]["terms"][1]["series"]

    def diff_without_lag(doc):
        del doc["models"][0]["spec"]["terms"][1]["chain"][0]["lag"]

    def zero_lag_diff(doc):
        doc["models"][0]["spec"]["terms"][1]["chain"][0]["lag"] = 0

    assert _edit(const_with_series) == ["/models/0/spec/terms/0/series"]
    assert _edit(series_without_series) == ["/models/0/spec/terms/1/series"]
    assert _edit(diff_without_lag) == ["/models/0/spec/terms/1/chain/0/lag"]
    assert _edit(zero_lag_diff) == ["/models/0/spec/terms/1/chain/0/lag"]


def test_the_message_gives_the_formats_reason():
    doc = example("design-example")
    del doc["models"][0]["state"]

    ((pointer, message),) = _problems(doc)

    assert pointer == "/models/0/state"
    assert message == "'state' is required: a model with spec.time has a state (§5.4)"


# --- what a schema cannot state ---------------------------------------------------------------


def test_model_names_are_unique():
    doc = example("design-example")
    doc["models"][1]["name"] = "default_rate"

    ((pointer, message),) = _problems(doc)

    assert pointer == "/models/1/name"
    assert "/models/0" in message


def test_term_names_are_unique_within_a_spec():
    def twice(doc):
        doc["models"][0]["spec"]["terms"][2]["name"] = "const"

    assert _edit(twice) == ["/models/0/spec/terms/2/name"]


def test_the_covariance_matrix_has_one_row_and_column_per_term():
    def short_row(doc):
        doc["models"][0]["spec"]["uncertainty"]["covariance"]["matrix"][1].pop()

    def extra_row(doc):
        doc["models"][0]["spec"]["uncertainty"]["covariance"]["matrix"].append([0, 0, 0])

    assert _edit(short_row) == ["/models/0/spec/uncertainty/covariance/matrix/1"]
    assert _edit(extra_row) == [
        "/models/0/spec/uncertainty/covariance/matrix",
    ]


def test_a_covariance_matrix_with_fewer_rows_than_terms_is_refused_issue_78():
    def missing_row(doc):
        doc["models"][0]["spec"]["uncertainty"]["covariance"]["matrix"].pop()

    doc = example("design-example")
    missing_row(doc)
    problems = _problems(_refit(doc))

    assert problems == [
        ("/models/0/spec/uncertainty/covariance/matrix", "has 2 rows; the spec has 3 terms")
    ]


def test_count_names_one_row_in_the_singular_and_entries_in_the_plural():
    # Mutation testing (v0.2.0, #86): "1 row", not "1 rows"; "1 entry" and "2 entries", not "2 entrys".
    doc = example("design-example")
    del doc["models"][0]["spec"]["uncertainty"]["covariance"]["matrix"][1:]
    assert _problems(_refit(doc)) == [
        ("/models/0/spec/uncertainty/covariance/matrix", "has 1 row; the spec has 3 terms")
    ]

    doc = example("design-example")
    matrix = doc["models"][0]["spec"]["uncertainty"]["covariance"]["matrix"]
    matrix[2] = matrix[2][:2]
    assert _problems(_refit(doc)) == [
        ("/models/0/spec/uncertainty/covariance/matrix/2", "has 2 entries; the spec has 3 terms")
    ]

    matrix[2] = matrix[2][:1]
    assert _problems(_refit(doc)) == [
        ("/models/0/spec/uncertainty/covariance/matrix/2", "has 1 entry; the spec has 3 terms")
    ]


@pytest.mark.parametrize("origin", ["2025-12", "2025", "2025Q4\n"])
def test_periods_are_of_the_models_frequency(origin):
    def wrong(doc):
        doc["models"][0]["state"]["origin"] = origin

    pointers = _edit(wrong)

    assert pointers[-1] == "/models/0/state/origin"


def test_trend_starts_and_check_origins_are_of_the_models_frequency():
    def wrong(doc):
        doc["models"][0]["spec"]["terms"][1]["start"] = "2000Q1"
        doc["models"][2]["checks"][0]["origin"] = "2026-03"

    assert _edit(wrong, "time-series") == [
        "/models/0/spec/terms/1/start",
        "/models/2/checks/0/origin",
    ]


@pytest.mark.parametrize("frequency", [[], ["Q"], {"Q": 1}, None, 4, "W"])
def test_29_a_frequency_that_is_not_one_is_refused_by_the_schema_not_a_type_error(frequency):
    def wrong(doc):
        doc["models"][0]["spec"]["time"]["frequency"] = frequency

    for read in (ModelSet.from_dict, lambda doc: dm.load(io.BytesIO(json.dumps(doc).encode()))):
        doc = example("time-series")
        wrong(doc)
        with pytest.raises(ValidationError) as caught:
            read(doc)

        assert "/models/0/spec/time/frequency" in [p for p, _ in caught.value.problems]


def test_set_entries_and_the_selected_model_are_models_of_the_file():
    doc = example("search")
    other = "sha256:" + "1" * 64
    doc["set"]["entries"][other] = {"rank": 4}
    doc["set"]["selected"] = {"id": other}

    assert _pointers(doc) == [f"/set/entries/{other}", "/set/selected/id"]


def test_set_problems_escape_an_entries_key_in_its_pointer():
    # Mutation testing (v0.2.0, #86): "~" and "/" in a key are "~0" and "~1" in a JSON
    # pointer (RFC 6901), in the problem the schema reports and in the one `load` adds.
    doc = example("search")
    doc["set"]["entries"]["a/b~c"] = {"rank": 4}

    problems = _problems(doc)

    assert [p for p, _ in problems] == ["/set/entries/a~1b~0c"] * 2
    assert problems[1][1] == "no model of the file has this id"


def test_every_problem_is_reported_at_once():
    doc = example("design-example")
    doc["models"][0]["spec"]["x_new"] = 1
    doc["models"][1]["id"] = "sha256:" + "0" * 64
    doc["models"][1]["name"] = "default_rate"
    doc["set"]["kind"] = "bag"

    pointers = _pointers(doc)

    assert sorted(pointers) == [
        "/models/0/spec/x_new",
        "/models/1/id",
        "/models/1/name",
        "/set/kind",
    ]


# --- the correction a target chain takes (design §8.4) ----------------------------------------

D1, D4 = {"op": "diff", "lag": 1}, {"op": "diff", "lag": 4}
S4 = {"op": "seasonal_diff", "period": 4}
LOG, LOGIT, BOXCOX = {"op": "log"}, {"op": "logit"}, {"op": "boxcox", "lmbda": 0.5}
LD1, LD4 = {"op": "logdiff", "lag": 1}, {"op": "logdiff", "lag": 4}
G1, G4 = {"op": "growth", "lag": 1}, {"op": "growth", "lag": 4}

# §8.4's table, every row, written out by hand: (target chain, the correction it takes).
ASSIGNED = [
    ([], "none"),
    ([D1], "none"),
    ([S4, D1], "none"),
    ([LOG], "smearing"),
    ([LOG, D1], "closed_form"),
    ([LD1], "closed_form"),
    ([LD4, S4], "closed_form"),
    ([BOXCOX], "smearing"),
    ([BOXCOX, D1], "quadrature"),
    ([LOGIT], "quadrature"),
    ([LOGIT, D1, D4], "quadrature"),
    ([G1], "simulation"),
    ([LOG, G4], "simulation"),
    ([D1, G1], "simulation"),
]
UNASSIGNED = [[D1, LOG], [LOG, LOGIT], [LOG, LD1], [LD1, LD1], [S4, LOGIT], [BOXCOX, LOG, D1]]
CORRECTIONS = ["none", "smearing", "closed_form", "quadrature", "simulation"]


def _time(correction: str, chain: list) -> dict:
    """A `time` block stating `correction`, with the values the schema then requires."""
    time = {"frequency": "Q", "anchoring": {"rule": "carry"}, "correction": correction}
    if correction == "smearing":
        time["smearing"] = {"residuals": [0.01, -0.01]} if BOXCOX in chain else {"factor": 1.01}
    if correction == "simulation":
        time.update(draws=100, seed=7)
    return time


def _targeted(chain: list, correction: str, **spec) -> dict:
    """The design example's time-series model with this target chain and correction."""
    doc = example("design-example")
    model = doc["models"][0]
    model["spec"]["target"]["chain"] = chain
    model["spec"]["time"] = _time(correction, chain)
    model["spec"].update(spec)
    return _refit(doc)


def _chain_id(value):
    return (str(dm.Chain(value)) or "empty") if isinstance(value, list) else str(value)


@pytest.mark.parametrize(("chain", "correction"), ASSIGNED, ids=_chain_id)
def test_a_target_chain_loads_with_the_correction_section_8_4_assigns(chain, correction):
    assert len(ModelSet.from_dict(_targeted(chain, correction))) == 2


@pytest.mark.parametrize(("chain", "correction"), ASSIGNED, ids=_chain_id)
def test_any_other_correction_is_refused_naming_the_one_the_chain_takes(chain, correction):
    for other in CORRECTIONS:
        if other == correction:
            continue
        ((pointer, message),) = _problems(_targeted(chain, other))

        assert pointer == "/models/0/spec/time/correction"
        assert f"is {other!r}" in message and f"assigns {correction!r}" in message
        assert str(dm.Chain(chain)) in message and "§8.4" in message


@pytest.mark.parametrize("chain", UNASSIGNED, ids=_chain_id)
def test_a_target_chain_section_8_4_has_no_correction_for_is_refused(chain):
    for correction in CORRECTIONS:
        ((pointer, message),) = _problems(_targeted(chain, correction))

        assert pointer == "/models/0/spec/target/chain"
        assert "§8.4 assigns no correction" in message and str(dm.Chain(chain)) in message
        assert (
            "a target chain is at most one of log, logit and boxcox followed by differences "
            "(diff, seasonal_diff; logdiff counts as log then diff), or a chain with a growth"
        ) in message


def test_a_log_target_smears_by_a_factor_and_a_boxcox_target_over_residuals():
    log_with_residuals = _targeted([LOG], "smearing")
    log_with_residuals["models"][0]["spec"]["time"]["smearing"] = {"residuals": [0.01]}
    boxcox_with_factor = _targeted([BOXCOX], "smearing")
    boxcox_with_factor["models"][0]["spec"]["time"]["smearing"] = {"factor": 1.01}

    ((pointer, message),) = _problems(_refit(log_with_residuals))
    assert pointer == "/models/0/spec/time/smearing"
    assert "one stored factor" in message
    ((pointer, message),) = _problems(_refit(boxcox_with_factor))
    assert pointer == "/models/0/spec/time/smearing"
    assert "residuals" in message


@pytest.mark.parametrize(
    ("chain", "correction"),
    [([LOG, D1], "closed_form"), ([LOGIT], "quadrature"), ([G1], "simulation")],
)
@pytest.mark.parametrize("uncertainty", ["null", "absent"])
def test_a_correction_that_integrates_over_the_error_needs_uncertainty(
    chain, correction, uncertainty
):
    doc = _targeted(chain, correction)
    spec = doc["models"][0]["spec"]
    if uncertainty == "null":
        spec["uncertainty"] = None
    else:
        del spec["uncertainty"]

    ((pointer, message),) = _problems(_refit(doc))

    assert pointer == "/models/0/spec/time/correction"
    assert "spec.uncertainty" in message and "standard error" in message


@pytest.mark.parametrize(("chain", "correction"), [([D1], "none"), ([BOXCOX], "smearing")])
def test_a_linear_or_smeared_target_needs_no_uncertainty(chain, correction):
    doc = _targeted(chain, correction, uncertainty=None)

    assert len(ModelSet.from_dict(doc)) == 2


def _symmetric_case(off_diagonal: float) -> dict:
    """The design example with variances 4 and 16 for its first two terms (scale 8)."""
    doc = example("design-example")
    doc["models"][0]["spec"]["uncertainty"]["covariance"]["matrix"] = [
        [4.0, 0.0, 0.0],
        [off_diagonal, 16.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    return _refit(doc)


def test_the_covariance_matrix_is_symmetric_to_its_tolerance():
    at = SYMMETRY * math.sqrt(4.0 * 16.0)  # the reader's own expression, so the limit is exact

    for value in (math.nextafter(at, 0.0), at, -at):
        assert len(ModelSet.from_dict(_symmetric_case(value))) == 2
    for value in (math.nextafter(at, 1.0), 2 * at, 0.5):
        ((pointer, message),) = _problems(_symmetric_case(value))

        assert pointer == "/models/0/spec/uncertainty/covariance/matrix/0/1"
        assert "/matrix/1/0" in message and "not symmetric" in message


def test_the_symmetry_tolerance_is_the_designs_1e_10_issue_47():
    # The values written out: the straddle above takes its limit from the constant itself.
    assert SYMMETRY == 1e-10
    for value in (7.92e-10, -7.92e-10):  # 0.99 of 1e-10 times sqrt(4 times 16)
        assert len(ModelSet.from_dict(_symmetric_case(value))) == 2
    for value in (8.08e-10, -8.08e-10):  # 1.01 of it
        assert _pointers(_symmetric_case(value)) == [
            "/models/0/spec/uncertainty/covariance/matrix/0/1"
        ]


def test_every_asymmetric_pair_is_reported_once():
    doc = example("design-example")
    matrix = doc["models"][0]["spec"]["uncertainty"]["covariance"]["matrix"]
    matrix[1][0], matrix[2][1] = 1.0, -1.0

    pointers = _pointers(_refit(doc))

    assert pointers == [
        "/models/0/spec/uncertainty/covariance/matrix/0/1",
        "/models/0/spec/uncertainty/covariance/matrix/1/2",
    ]


def test_an_indefinite_but_symmetric_covariance_loads():
    """Design §5.3 (2026-12-17): positive semi-definiteness is not checked at load."""
    doc = example("design-example")
    doc["models"][0]["spec"]["uncertainty"]["covariance"]["matrix"] = [
        [1.0, 2.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
    ]

    assert len(ModelSet.from_dict(_refit(doc))) == 2


# --- limits -----------------------------------------------------------------------------------


def _nested(depth: int) -> str:
    """A valid file whose deepest container is at `depth` (the root object is at 1).

    The nesting goes in `fit.params`, an open annotation: root (1), models (2),
    the model (3), fit (4), params (5), then arrays.
    """
    doc = example("design-example")
    doc["models"][0]["fit"]["params"] = {}
    text = json.dumps(doc)
    arrays = depth - 5
    return text.replace(
        '"params": {}', '"params": {"deep": ' + "[" * arrays + "]" * arrays + "}", 1
    )


@pytest.mark.parametrize("depth", [MAX_DEPTH - 1, MAX_DEPTH])
def test_nesting_up_to_the_limit_loads(depth):
    assert len(_load_text(_nested(depth))) == 2


def test_nesting_past_the_limit_is_refused_at_the_first_container_too_deep():
    (problem,) = _problems(_nested(MAX_DEPTH + 1))

    assert problem[0] == "/models/0/fit/params/deep" + "/0" * (MAX_DEPTH + 1 - 6)
    assert f"deeper than {MAX_DEPTH}" in problem[1]


@pytest.mark.parametrize("depth", [10_000, 1_000_000])
def test_very_deep_nesting_is_a_validation_error_not_a_recursion_error(depth):
    (problem,) = _problems("[" * depth + "]" * depth)

    assert f"deeper than {MAX_DEPTH}" in problem[1]


def test_deep_python_objects_are_refused_by_from_dict_and_canonical():
    deep: list = []
    for _ in range(100_000):
        deep = [deep]
    doc = example("design-example")
    doc["models"][0]["fit"]["params"] = {"deep": deep}

    with pytest.raises(ValidationError, match=f"deeper than {MAX_DEPTH}"):
        ModelSet.from_dict(doc)
    with pytest.raises(ValidationError, match=f"deeper than {MAX_DEPTH}"):
        dm.canonical(deep)
    with pytest.raises(ValidationError, match=f"deeper than {MAX_DEPTH}"):
        dm.identity({"kind": "linear", "x": deep})


def _padded(size: int) -> bytes:
    data = _text("design-example").encode()
    return data + b" " * (size - len(data))


@pytest.mark.parametrize("size", [MAX_BYTES - 1, MAX_BYTES])
def test_a_file_up_to_the_size_limit_loads(size):
    assert len(dm.load(io.BytesIO(_padded(size)))) == 2


def test_a_file_past_the_size_limit_is_refused(tmp_path):
    path = tmp_path / "big.json"
    path.write_bytes(_padded(MAX_BYTES + 1))

    for source in (path, io.BytesIO(_padded(MAX_BYTES + 1))):
        with pytest.raises(ValidationError) as caught:
            dm.load(source)
        ((pointer, message),) = caught.value.problems
        assert pointer == ""
        assert f"{MAX_BYTES} bytes" in message


def _crlf_padded(size: int) -> bytes:
    """The example in `size` bytes, its padding CRLF line ends, which a text file reads as LF."""
    data = _text("design-example").encode()
    pad = size - len(data)
    return data + b"\r\n" * (pad // 2) + b" " * (pad % 2)


@pytest.mark.parametrize(
    ("size", "loads"), [(MAX_BYTES - 1, True), (MAX_BYTES, True), (MAX_BYTES + 1, False)]
)
def test_a_text_file_is_measured_in_its_bytes_as_a_path_is_issue_71(size, loads, tmp_path):
    # The size limit is the file's bytes (design §7.3), whichever way it is opened: a text
    # file's newline translation turns each CRLF into one character, which once let a file
    # past the limit load from `open(path)` that `load(path)` refused.
    path = tmp_path / "crlf.json"
    path.write_bytes(_crlf_padded(size))
    assert path.stat().st_size == size

    for opened in (
        lambda: path,
        lambda: path.open("rb"),
        lambda: path.open(encoding="utf-8"),
        lambda: path.open(encoding="utf-8", newline=""),
    ):
        source = opened()
        try:
            if loads:
                assert len(dm.load(source)) == 2
            else:
                with pytest.raises(ValidationError) as caught:
                    dm.load(source)
                assert caught.value.problems == (
                    ("", f"the file is larger than {MAX_BYTES} bytes (64 MiB), the reader's limit"),
                )
        finally:
            if hasattr(source, "close"):
                source.close()


def test_a_text_file_is_read_as_its_bytes_whatever_its_encoding_issue_71(tmp_path):
    # As `save` writes UTF-8 bytes to a text file's buffer (#62), `load` reads them from it: a
    # file opened as cp1252 holds the UTF-8 bytes a path gives, and loads the same.
    path = tmp_path / "name.json"
    doc = example("design-example")
    doc["models"][0]["description"] = "caf\u00e9 \u2013 \u00fc"
    path.write_bytes(json.dumps(doc, ensure_ascii=False).encode("utf-8"))

    with path.open(encoding="cp1252") as text:
        assert dm.load(text).to_dict() == dm.load(path).to_dict()


def _simulated(draws: int) -> dict:
    doc = example("time-series")
    doc["models"][0]["spec"]["time"]["draws"] = draws
    return _refit(doc)


@pytest.mark.parametrize("draws", [MAX_DRAWS - 1, MAX_DRAWS])
def test_draws_up_to_the_limit_load(draws):
    assert ModelSet.from_dict(_simulated(draws))[0].spec["time"]["draws"] == draws


def test_draws_past_the_limit_are_refused():
    ((pointer, message),) = _problems(_simulated(MAX_DRAWS + 1))

    assert pointer == "/models/0/spec/time/draws"
    assert re.search(f"maximum, {MAX_DRAWS}$", message)


def _many(n: int) -> dict:
    doc = example("design-example")
    churn = doc["models"][1]
    del churn["checks"]
    models = []
    for i in range(n):  # one spec, and so one id, each (design §5.6)
        model = copy.deepcopy(dict(churn, name=f"m{i}"))
        model["spec"]["terms"][0]["estimate"] = float(i)
        model["id"] = dm.identity(model["spec"])
        models.append(model)
    doc["models"] = models
    doc["set"] = {"kind": "collection"}
    return doc


@pytest.mark.parametrize("n", [MAX_MODELS - 1, MAX_MODELS])
def test_models_up_to_the_limit_load(n):
    assert len(_load_text(json.dumps(_many(n)))) == n


def test_models_past_the_limit_are_refused():
    ((pointer, message),) = _problems(json.dumps(_many(MAX_MODELS + 1)))

    assert pointer == "/models"
    assert f"at most {MAX_MODELS}" in message


def _deep_list(depth: int) -> list:
    value: list = []
    for _ in range(depth - 1):
        value = [value]
    return value


def test_canonical_takes_nesting_up_to_the_limit_and_refuses_one_more():
    assert dm.canonical(_deep_list(MAX_DEPTH)) == b"[" * MAX_DEPTH + b"]" * MAX_DEPTH

    with pytest.raises(ValidationError) as caught:
        dm.canonical(_deep_list(MAX_DEPTH + 1))
    assert caught.value.problems == (
        ("/0" * MAX_DEPTH, f"nested deeper than {MAX_DEPTH} levels, the reader's limit"),
    )


def _deep_object(depth: int) -> dict:
    out: dict = {}
    for _ in range(depth - 1):
        out = {"a": out}
    return out


def test_canonical_counts_the_depth_of_objects_as_of_arrays():
    # Mutation testing (Stage 11): only arrays were nested to the limit.
    assert dm.canonical(_deep_object(MAX_DEPTH)) == b'{"a":' * (MAX_DEPTH - 1) + b"{}" + b"}" * (
        MAX_DEPTH - 1
    )

    with pytest.raises(ValidationError) as caught:
        dm.canonical(_deep_object(MAX_DEPTH + 1))
    assert caught.value.problems == (
        ("/a" * MAX_DEPTH, f"nested deeper than {MAX_DEPTH} levels, the reader's limit"),
    )


# --- depth from the file's root in the constructors (design §7.3, #63) ----------------------

SPEC = {
    "kind": "linear",
    "target": {"series": "y"},
    "terms": [{"name": "const", "type": "const", "estimate": 1.0}],
}


def _card_at(depth: int) -> dict:
    """A card whose deepest container is at `depth` of the file a model is saved in.

    Root (1), models (2), the model (3), card (4), then nested lists.
    """
    return {"n": _deep_list(depth - 4)}


def _note_at(depth: int) -> dict:
    """A set block whose deepest container is at `depth` of the file: root (1), set (2)."""
    return {"kind": "collection", "note": _deep_list(depth - 2)}


def _saved_and_loaded(target) -> ModelSet:
    buffer = io.BytesIO()
    target.save(buffer)
    return dm.load(io.BytesIO(buffer.getvalue()))


def _entry_at(depth: int) -> dict:
    return {"name": "m", "id": dm.identity(SPEC), "spec": SPEC, "card": _card_at(depth)}


_DEPTH_WAYS = {
    "Model": lambda depth: Model("m", SPEC, card=_card_at(depth)),
    "Model.from_dict": lambda depth: Model.from_dict(_entry_at(depth)),
    "ModelSet(set=)": lambda depth: ModelSet([Model("m", SPEC)], set=_note_at(depth)),
}


@pytest.mark.parametrize("depth", [MAX_DEPTH - 1, MAX_DEPTH], ids=["limit-1", "limit"])
@pytest.mark.parametrize("way", list(_DEPTH_WAYS))
def test_a_value_up_to_the_depth_limit_in_the_file_saves_and_loads_issue_63(way, depth):
    built = _DEPTH_WAYS[way](depth)

    back = _saved_and_loaded(built)

    assert back == (built if isinstance(built, ModelSet) else ModelSet([built]))


@pytest.mark.parametrize("way", list(_DEPTH_WAYS))
def test_a_value_past_the_depth_limit_in_the_file_is_refused_by_its_constructor_issue_63(way):
    with pytest.raises(ValidationError) as caught:
        _DEPTH_WAYS[way](MAX_DEPTH + 1)

    ((pointer, message),) = caught.value.problems
    first = "/note" if way == "ModelSet(set=)" else "/card/n"
    prefix = "/set" if way == "ModelSet(set=)" else ""
    deepest = MAX_DEPTH + 1 - (2 if way == "ModelSet(set=)" else 4)  # lists below the value
    assert pointer == prefix + first + "/0" * (deepest - 1)
    assert message == f"nested deeper than {MAX_DEPTH} levels, the reader's limit"


def test_the_depth_limit_counts_the_same_in_load_issue_63():
    doc = ModelSet([Model("m", SPEC)]).to_dict()
    doc["models"][0]["card"] = _card_at(MAX_DEPTH + 1)

    ((pointer, _),) = _problems(json.dumps(doc))

    assert pointer == "/models/0/card/n" + "/0" * (MAX_DEPTH + 1 - 5)


# --- the problems a ValidationError keeps (design §7.3, #67) ----------------------------------

PROBLEM_LIMIT = 100  # design §7.3, written out: `_limits.MAX_PROBLEMS` must say the same


def test_the_problem_limit_is_the_designs_issue_67():
    from dazmodel._limits import MAX_PROBLEMS

    assert MAX_PROBLEMS == PROBLEM_LIMIT


def _bad_check(n: int) -> list[dict]:
    """One check whose input holds `n` strings: `n` problems, one an item."""
    return [{"input": {"x": ["a"] * n}, "mean": 0}]


def _bad_document(n: int) -> dict:
    entry = {"name": "m", "id": dm.identity(SPEC), "spec": SPEC, "checks": _bad_check(n)}
    return {"schema": "dazmodel/1", "models": [entry]}


def _expected(n: int, base: str) -> list[tuple[str, str]]:
    found = [
        (f"{base}/checks/0/input/x/{i}", "expected a number, found a string") for i in range(n)
    ]
    if n <= PROBLEM_LIMIT:
        return found
    more = n - PROBLEM_LIMIT
    return [*found[:PROBLEM_LIMIT], ("", f"and {more} more problem{'s' if more > 1 else ''}")]


_PROBLEM_WAYS = {
    "load": (lambda n: _load_text(json.dumps(_bad_document(n))), "/models/0"),
    "ModelSet.from_dict": (lambda n: ModelSet.from_dict(_bad_document(n)), "/models/0"),
    "Model.from_dict": (lambda n: Model.from_dict(_bad_document(n)["models"][0]), ""),
    "Model": (lambda n: Model("m", SPEC, checks=_bad_check(n)), ""),
}


@pytest.mark.parametrize(
    "n", [PROBLEM_LIMIT - 1, PROBLEM_LIMIT, PROBLEM_LIMIT + 1, 10_000],
    ids=["limit-1", "limit", "limit+1", "many"],
)  # fmt: skip
@pytest.mark.parametrize("way", list(_PROBLEM_WAYS))
def test_a_refusal_keeps_the_first_hundred_problems_and_counts_the_rest_issue_67(way, n):
    build, base = _PROBLEM_WAYS[way]

    with pytest.raises(ValidationError) as caught:
        build(n)

    assert list(caught.value.problems) == _expected(n, base)
    lines = str(caught.value).splitlines()
    assert lines[0] == f"{min(n, PROBLEM_LIMIT + 1)} problems:"
    assert len(lines) == min(n, PROBLEM_LIMIT + 1) + 1


@pytest.mark.parametrize(
    "n", [PROBLEM_LIMIT - 1, PROBLEM_LIMIT, PROBLEM_LIMIT + 1], ids=["limit-1", "limit", "limit+1"]
)
def test_a_set_block_refusal_keeps_the_first_hundred_problems_issue_67(n):
    entries = {"sha256:" + f"{i:064x}": {"note": ""} for i in range(n)}

    with pytest.raises(ValidationError) as caught:
        ModelSet([Model("m", SPEC)], set={"kind": "collection", "entries": entries})

    problems = caught.value.problems
    assert len(problems) == min(n, PROBLEM_LIMIT + 1)
    assert all(p.startswith("/set/entries/") for p, _ in problems[:PROBLEM_LIMIT])
    if n > PROBLEM_LIMIT:
        assert problems[-1] == ("", "and 1 more problem")


def _scaling(run, n: int) -> float:
    """How much longer `run(4 n)` takes than `run(n)`: about 4 when linear, 16 when quadratic.

    The least of three timings each (#81 item 3): a ratio of two runs on one machine, not a
    wall-clock bound, which a slow runner would fail on linear code.
    """
    import time

    def best(k: int) -> float:
        times = []
        for _ in range(3):
            start = time.perf_counter()
            run(k)
            times.append(time.perf_counter() - start)
        return min(times)

    return best(4 * n) / best(n)


def _many_models(k: int) -> str:
    entry = _bad_document(500)["models"][0]
    return json.dumps({"schema": "dazmodel/1",
                       "models": [dict(entry, name=f"m{i}") for i in range(k)]})  # fmt: skip


def test_many_models_with_many_problems_are_reported_in_linear_time_issue_67():
    """400 models of 500 problems each: the scans were quadratic, some 25 s; now linear."""
    with pytest.raises(ValidationError) as caught:
        _load_text(_many_models(400))
    assert caught.value.problems[-1] == ("", f"and {400 * 500 + 399 - PROBLEM_LIMIT} more problems")

    def run(k):
        text = _many_models(k)
        with pytest.raises(ValidationError):
            _load_text(text)

    ratio = _scaling(run, 50)
    assert ratio < 8, f"4 times the models took {ratio:.1f} times as long: quadratic"


# --- set.by (design §5.6, §7.3, #52) ----------------------------------------------------------

BY_LIMIT = 64  # design §7.3, written out: `_limits.MAX_BY` must say the same


def _by(n: int) -> tuple[list[dm.Model], dict]:
    """One constant model, routed by a key of `n` columns, and the segmented document."""
    m = dm.Model("a", {"kind": "linear", "target": {"series": "y"},
                       "terms": [{"name": "const", "type": "const", "estimate": 1.0}]})  # fmt: skip
    columns = [f"c{i}" for i in range(n)]
    doc = {"schema": "dazmodel/1", "models": [m.to_dict()],
           "set": {"kind": "segmented", "by": columns,
                   "routes": [{"key": dict.fromkeys(columns, "v"), "id": m.id}]}}  # fmt: skip
    return [m], doc


def _every_way_in(n: int) -> list:
    """`load`, `ModelSet.from_dict`, the constructor and `segmented()` on a key of `n` columns."""
    models, doc = _by(n)
    columns = doc["set"]["by"]
    return [
        lambda: _load_text(json.dumps(doc)),
        lambda: ModelSet.from_dict(doc),
        lambda: ModelSet(models, set=doc["set"]),
        lambda: dm.segmented({("v",) * n: models[0]}, by=columns),
    ]


def test_the_by_limit_is_the_designs_issue_52():
    from dazmodel import _limits

    assert _limits.MAX_BY == BY_LIMIT


@pytest.mark.parametrize("n", [BY_LIMIT - 1, BY_LIMIT])
def test_by_up_to_the_limit_loads_by_every_way_in_issue_52(n):
    for way in _every_way_in(n):
        assert len(way().set["by"]) == n


def test_by_past_the_limit_is_refused_at_set_by_by_every_way_in_issue_52():
    for way in _every_way_in(BY_LIMIT + 1):
        with pytest.raises(ValidationError) as caught:
            way()
        assert caught.value.problems == (
            ("/set/by", f"has {BY_LIMIT + 1} items; at most {BY_LIMIT} allowed"),
        )


def test_a_long_by_is_refused_in_linear_time_issue_52():
    """`uniqueItems` and the key checks were quadratic: 16,000 columns took 32 s (#52)."""
    _, doc = _by(200_000)
    doc["set"]["by"][-1] = "c0"  # one repeated column, found too

    assert _problems(json.dumps(doc)) == [
        ("/set/by", f"has 200000 items; at most {BY_LIMIT} allowed"),
        ("/set/by/199999", '"c0" repeats /set/by/0'),
    ]

    def run(k):
        _, doc = _by(k)
        doc["set"]["by"][-1] = "c0"
        _problems(json.dumps(doc))

    ratio = _scaling(run, 25_000)
    assert ratio < 8, f"4 times the columns took {ratio:.1f} times as long: quadratic"


# --- a simulated check's draws times periods (design §7.3, §8.6, #42) -------------------------

SIMULATED_LIMIT = 4_000_000  # design §7.3, written out: `_limits.MAX_RESCORED` must say the same


def _growth_entry(draws: int, periods: int, *, driver: bool = False, unread: int = 0) -> dict:
    """A `growth` model whose check simulates `draws` paths of `periods` (sigma 0: each is 1.0).

    With `driver`, the model reads a series x, which the check gives for `periods`, and an
    `unread` column of another length that the model does not read.
    """
    terms = [{"name": "c", "type": "const", "estimate": 0.0}]
    if driver:
        terms.append({"name": "x", "type": "series", "series": "x", "estimate": 0.0})
    k = len(terms)
    spec = {
        "kind": "linear",
        "target": {"series": "y", "chain": [{"op": "growth", "lag": 1}]},
        "terms": terms,
        "uncertainty": {"covariance": {"type": "nonrobust", "matrix": [[0.0] * k] * k},
                        "dist": "normal", "residual_sd": 0.0},
        "time": {"frequency": "M", "anchoring": {"rule": "none"}, "correction": "simulation",
                 "draws": draws, "seed": 0},
    }  # fmt: skip
    check_input = {"x" if driver else "w": [0.0] * periods}
    if unread:
        check_input["note"] = [0.0] * unread
    return {
        "name": "m",
        "id": dm.identity(spec),
        "spec": spec,
        "state": {"origin": "2025-12", "gap": 0.0, "anchor": {"y": [1.0]}},
        "checks": [{"origin": "2025-12", "input": check_input, "mean": [1.0] * periods}],
    }


def _ways_in(entry: dict) -> list:
    """`load`, `ModelSet.from_dict`, `Model(...)` and `Model.from_dict`, with the base pointer."""
    doc = {"schema": "dazmodel/1", "models": [entry]}
    parts = {k: v for k, v in entry.items() if k not in ("name", "id", "spec", "state")}
    return [
        ("/models/0", lambda: _load_text(json.dumps(doc))[0]),
        ("/models/0", lambda: ModelSet.from_dict(doc)[0]),
        ("", lambda: dm.Model(entry["name"], entry["spec"], entry.get("state"), **parts)),
        ("", lambda: dm.Model.from_dict(entry)),
    ]


def test_the_simulated_check_limit_is_the_designs_issue_42():
    from dazmodel import _limits

    assert _limits.MAX_RESCORED == SIMULATED_LIMIT


@pytest.mark.parametrize(
    ("draws", "periods", "options"),
    [
        (173_913, 23, {}),  # the limit - 1
        (1_000_000, 4, {}),  # the limit
        (800_000, 5, {"driver": True, "unread": 50}),  # the limit: only the series read count
    ],
)
def test_a_simulated_check_up_to_the_limit_is_rescored_by_every_way_in_issue_42(
    draws, periods, options
):
    assert draws * periods == SIMULATED_LIMIT - (draws == 173_913)
    for _, way in _ways_in(_growth_entry(draws, periods, **options)):
        assert way().checks[0]["mean"] == (1.0,) * periods


@pytest.mark.parametrize(
    ("draws", "periods", "options"),
    [
        (97_561, 41, {}),  # the limit + 1
        (1_000_000, 1_000, {}),  # #42's 4 KB check, which needed some 30 GiB
        (1_000_000, 5, {"driver": True}),
    ],
)
def test_a_simulated_check_past_the_limit_is_refused_before_simulating_issue_42(
    draws, periods, options
):
    import tracemalloc

    for base, way in _ways_in(_growth_entry(draws, periods, **options)):
        tracemalloc.start()
        try:
            with pytest.raises(ValidationError) as caught:
                way()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert caught.value.problems == (
            (
                f"{base}/checks/0/input",
                f"model 'm': the check simulates {draws} draws of {periods} periods, "
                f"{draws * periods} values; a reader rescores at most {SIMULATED_LIMIT} "
                "(§7.3)",
            ),
        )
        assert peak < 32 * 2**20, f"{peak / 2**20:.0f} MiB: the check was simulated"


# --- every value a check's rescoring allocates (design §7.3, §8.6, #65, #66) ------------------

RESCORED_LIMIT = SIMULATED_LIMIT  # one limit on every product (#66)
_SD0 = {
    "covariance": {"type": "nonrobust", "matrix": [[0.0]]},
    "dist": "normal",
    "residual_sd": 0.0,
}


def _wide_entry(terms: int, rows: int) -> dict:
    """`terms` const terms of estimate 0, without a time layer: a check of `rows` zeros."""
    spec = {
        "kind": "linear",
        "target": {"series": "y"},
        "terms": [{"name": f"c{i}", "type": "const", "estimate": 0.0} for i in range(terms)],
    }
    return {"name": "m", "id": dm.identity(spec), "spec": spec,
            "checks": [{"input": {"z": [0.0] * rows}, "mean": [0.0] * rows}]}  # fmt: skip


def _timed_entry(chain: list, time: dict, anchor: list, periods: int, mean: float) -> dict:
    """A const-only time-series model of sigma 0 whose check holds `periods` levels `mean`."""
    spec = {
        "kind": "linear",
        "target": {"series": "y", "chain": chain},
        "terms": [{"name": "c", "type": "const", "estimate": 0.0 if mean != 2.25 else 1.0}],
        "uncertainty": _SD0 if time["correction"] != "smearing" else None,
        "time": {"frequency": "M", "anchoring": {"rule": "none"}, **time},
    }
    # Monthly from 0001-12: up to 119,976 periods fit before 9999-12, the last a label names.
    return {"name": "m", "id": dm.identity(spec), "spec": spec,
            "state": {"origin": "0001-12", "gap": 0.0, "anchor": {"y": anchor}},
            "checks": [{"origin": "0001-12", "input": {"z": [0.0] * periods},
                        "mean": [mean] * periods}]}  # fmt: skip


def _smeared(residuals: int, periods: int) -> dict:
    # boxcox(0.5) of the const 1 is 2.25 whatever the zero residuals.
    time = {"correction": "smearing", "smearing": {"residuals": [0.0] * residuals}}
    return _timed_entry([{"op": "boxcox", "lmbda": 0.5}], time, [1.0], periods, 2.25)


def _integrated(periods: int) -> dict:
    # Two differences: the closed form needs the periods-by-periods linear part (#65).
    chain = [{"op": "log"}, {"op": "diff", "lag": 1}, {"op": "diff", "lag": 1}]
    return _timed_entry(chain, {"correction": "closed_form"}, [1.0, 1.0], periods, 1.0)


def _nodes(periods: int) -> dict:
    # logit of a zero mean of spread 0: each node gives 1/2, the weights sum to 1 (to 1e-16).
    return _timed_entry([{"op": "logit"}], {"correction": "quadrature"}, [0.5], periods, 0.5)


RESCORED = {
    # (the entry, its values, what the refusal says)
    "rows-by-terms": [
        (lambda: _wide_entry(1999, 2001), 3_999_999, None),
        (lambda: _wide_entry(2000, 2000), 4_000_000, None),
        (lambda: _wide_entry(41, 97_561), 4_000_001, "the check's 97561 rows of 41 terms are"),
    ],
    "residuals-by-periods": [
        (lambda: _smeared(1999, 2001), 3_999_999, None),
        (lambda: _smeared(2000, 2000), 4_000_000, None),
        (lambda: _smeared(97_561, 41), 4_000_001,
         "the check smears 97561 residuals over 41 periods,"),
    ],
    "periods-by-periods": [  # a square: 1999², 2000² and 2001²
        (lambda: _integrated(1999), 1999**2, None),
        (lambda: _integrated(2000), 2000**2, None),
        (lambda: _integrated(2001), 2001**2,
         "the check integrates 2001 periods through 2 differences, 2001 by 2001,"),
    ],
    "nodes-by-periods": [  # 40 nodes: 40 x 99,999, 40 x 100,000 and 40 x 100,001
        (lambda: _nodes(99_999), 3_999_960, None),
        (lambda: _nodes(100_000), 4_000_000, None),
        (lambda: _nodes(100_001), 4_000_040,
         "the check integrates 40 nodes at each of 100001 periods,"),
    ],
}  # fmt: skip


@pytest.mark.parametrize("which", [0, 1], ids=["limit-1", "limit"])
@pytest.mark.parametrize("product", list(RESCORED))
def test_a_check_up_to_the_rescoring_limit_is_rescored_by_every_way_in_issue_66(product, which):
    build, values, _ = RESCORED[product][which]
    assert values <= RESCORED_LIMIT
    entry = build()
    for _, way in _ways_in(entry):
        assert way().checks[0]["mean"] == tuple(entry["checks"][0]["mean"])


@pytest.mark.parametrize("product", list(RESCORED))
def test_a_check_past_the_rescoring_limit_is_refused_before_scoring_issue_66(product, monkeypatch):
    from dazmodel import _predict

    def scored(*args, **kwargs):
        raise AssertionError("the check was scored")

    build, values, what = RESCORED[product][2]
    assert values > RESCORED_LIMIT
    entry = build()
    monkeypatch.setattr(_predict, "predict", scored)  # what Model.predict calls
    for base, way in _ways_in(entry):
        with pytest.raises(ValidationError) as caught:
            way()
        assert caught.value.problems == (
            (
                f"{base}/checks/0/input",
                f"model 'm': {what} {values} values; a reader rescores at most {RESCORED_LIMIT} "
                "(§7.3)",
            ),
        )


@pytest.mark.parametrize("periods", [16_000])
def test_a_long_check_through_one_difference_rescores_in_linear_memory_issue_65(periods):
    """#65's 65 KB check of 16,000 periods took 25 s and 3.2 GiB: S_h is now a cumulative sum."""
    import tracemalloc

    entry = _timed_entry(
        [{"op": "log"}, {"op": "diff", "lag": 1}],
        {"correction": "closed_form"},
        [1.0],
        periods,
        1.0,
    )
    tracemalloc.start()
    try:
        model = dm.Model.from_dict(entry)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert model.checks[0]["mean"] == (1.0,) * periods
    assert peak < 400 * periods + 32 * 2**20, f"{peak / 2**20:.0f} MiB"
