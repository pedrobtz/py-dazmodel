"""`save` and `load`: a round trip keeps values and ids, and `save` is deterministic (design §9).

Two oracles besides the package itself: Python's `json`, reading the bytes
`save` wrote and compared with the document that was saved (floats bit for
bit); and the document's own values, saved again after a change of layout
only (key order, whitespace, `2` for `2.0` in an integer field), which must
give the same bytes.
"""

import io
import json
import math
import struct

import pytest
from _documents import EXAMPLES, example

import dazmodel as dm
from dazmodel import Model, ModelSet

try:  # absent from the NumPy-only job
    import hypothesis
except ImportError:  # pragma: no cover - only in the core-only environment
    hypothesis = None


def _saved(ms: ModelSet) -> bytes:
    buffer = io.BytesIO()
    ms.save(buffer)
    return buffer.getvalue()


def _reversed_keys(value):
    """`value` with the keys of every object in reverse order: the same JSON value."""
    if isinstance(value, dict):
        return {k: _reversed_keys(value[k]) for k in reversed(list(value))}
    if isinstance(value, list):
        return [_reversed_keys(v) for v in value]
    return value


def _bits(value):
    """`value` with every float replaced by its binary64 bits, so that -0.0 and 0.0 differ."""
    if isinstance(value, dict):
        return {k: _bits(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_bits(v) for v in value]
    if isinstance(value, float):
        return ("float", struct.pack(">d", value).hex())
    return value


def _without_root_extras(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k in ("schema", "models", "set")}


# --- examples (core) --------------------------------------------------------------------------


@pytest.mark.core
@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_save_then_load_gives_equal_values_and_ids(name, tmp_path):
    ms = ModelSet.from_dict(example(name))
    path = tmp_path / "models.json"

    ms.save(path)
    back = dm.load(path)

    assert back == ms
    assert [m.id for m in back] == [m["id"] for m in example(name)["models"]]
    assert back.to_dict() == _without_root_extras(example(name))


@pytest.mark.core
@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_pythons_json_reads_back_what_was_saved(name):
    saved = json.loads(_saved(ModelSet.from_dict(example(name))))

    assert _bits(saved) == _bits(_without_root_extras(example(name)))


@pytest.mark.core
@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_saving_twice_and_saving_what_was_loaded_give_the_same_bytes(name):
    ms = ModelSet.from_dict(example(name))
    first = _saved(ms)

    assert _saved(ms) == first
    assert _saved(dm.load(io.BytesIO(first))) == first


@pytest.mark.core
@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_a_file_loads_by_its_values_not_its_layout(name):
    doc = example(name)
    relaid = json.dumps(_reversed_keys(doc), indent=7).encode()

    assert _saved(dm.load(io.BytesIO(relaid))) == _saved(ModelSet.from_dict(doc))


@pytest.mark.core
def test_integral_floats_in_integer_fields_save_as_integers():
    doc = example("time-series")
    as_floats = example("time-series")
    as_floats["models"][0]["spec"]["terms"][2]["lag"] = 1.0
    as_floats["models"][0]["spec"]["time"]["draws"] = 10000.0
    as_floats["models"][0]["fit"]["sample"]["n"] = 299.0

    saved = _saved(ModelSet.from_dict(as_floats))

    assert saved == _saved(ModelSet.from_dict(doc))
    assert b'"draws": 10000,' in saved


@pytest.mark.core
def test_keys_are_written_in_schema_order_then_in_code_point_order():
    doc = example("cross-section")
    doc["models"][0]["inputs"] = {"zeta": {}, "alpha": {"unit": "u", "expected_sign": 1}}

    saved = json.loads(_saved(ModelSet.from_dict(doc)))
    claims = saved["models"][0]

    assert list(saved) == ["schema", "models", "set"]
    assert list(claims) == [
        "name",
        "id",
        "spec",
        "inputs",
        "fit",
        "provenance",
        "checks",
        "x_review",
    ]
    assert list(claims["spec"]) == ["kind", "target", "terms", "link", "uncertainty"]
    assert list(claims["spec"]["uncertainty"]) == ["covariance", "df", "dist", "family"]
    assert list(claims["inputs"]) == ["alpha", "zeta"]
    assert list(claims["inputs"]["alpha"]) == ["unit", "expected_sign"]
    assert list(claims["provenance"])[-1] == "x_extra"
    assert list(saved["set"]) == ["kind", "selected", "x_set_note"]
    ts = json.loads(_saved(ModelSet.from_dict(example("time-series"))))["models"][0]
    assert list(ts["spec"]["terms"][1]) == ["name", "type", "start", "estimate"]
    assert list(ts["spec"]["terms"][2]) == ["name", "type", "series", "chain", "lag", "estimate"]
    assert list(ts["spec"]["time"]) == ["frequency", "anchoring", "correction", "draws", "seed"]
    assert list(ts["state"]) == ["origin", "gap", "anchor"]
    assert list(ts["state"]["anchor"]) == ["gdp", "price", "rate", "spread"]


@pytest.mark.core
@pytest.mark.parametrize(
    "x",
    [
        0.1,
        0.1 + 0.2,
        1 / 3,
        1e-05,
        5e-324,
        2.2250738585072014e-308,
        1.7976931348623157e308,
        -0.0,
        1e16,
    ],
)
def test_numbers_are_written_in_shortest_round_trip_form(x):
    doc = example("design-example")
    doc["models"][0]["state"]["gap"] = x

    text = _saved(ModelSet.from_dict(doc)).decode()

    assert f'"gap": {x!r},' in text
    back = dm.load(io.StringIO(text))[0].state["gap"]
    assert struct.pack(">d", back) == struct.pack(">d", x)
    assert math.copysign(1, back) == math.copysign(1, x)


@pytest.mark.core
def test_the_file_is_utf8_indented_and_ends_with_a_newline():
    doc = example("design-example")
    doc["models"][0]["inputs"]["default_rate"]["unit"] = "taux …"

    data = _saved(ModelSet.from_dict(doc))

    assert "taux …".encode() in data
    assert data.endswith(b"}\n")
    assert data.startswith(b'{\n  "schema": "dazmodel/1",\n  "models": [\n    {\n')


@pytest.mark.core
def test_save_writes_to_a_path_string_and_to_a_text_file(tmp_path):
    ms = ModelSet.from_dict(example("search"))
    path = tmp_path / "set.json"
    text = io.StringIO()

    ms.save(str(path))
    ms.save(text)

    assert path.read_bytes() == _saved(ms)
    assert text.getvalue().encode() == _saved(ms)


@pytest.mark.core
def test_a_model_saves_alone_with_its_id(tmp_path):
    ms = ModelSet.from_dict(example("design-example"))
    path = tmp_path / "churn.json"

    ms[1].save(path)
    back = dm.load(path)

    assert len(back) == 1
    assert back.set is None
    assert back[0].id == ms[1].id
    # Extracted from a set block, it cites the set (design §5.6); nothing else changes.
    assert back[0].to_dict() == {**ms[1].to_dict(), "provenance": {"set": ms.id}}


@pytest.mark.core
def test_a_model_built_in_python_saves_as_its_entry():
    entry = example("design-example")["models"][1]
    m = Model("churn", entry["spec"], fit=entry["fit"], checks=entry["checks"])

    saved = json.loads(_saved(ModelSet([m])))

    assert saved == {"schema": "dazmodel/1", "models": [entry]}


# --- generated files (hypothesis) -------------------------------------------------------------


if hypothesis is not None:
    from _documents import documents
    from hypothesis import given

    @given(documents())
    def test_generated_files_round_trip_to_equal_values_ids_and_bytes(doc):
        ms = ModelSet.from_dict(doc)
        first = _saved(ms)
        back = dm.load(io.BytesIO(first))

        assert back == ms
        assert [m.id for m in back] == [m["id"] for m in doc["models"]]
        assert _bits(json.loads(first)) == _bits(json.loads(json.dumps(ms.to_dict())))
        assert json.loads(first) == doc
        assert _saved(back) == first

    @given(documents())
    def test_generated_files_save_by_value_whatever_their_key_order(doc):
        assert _saved(ModelSet.from_dict(_reversed_keys(doc))) == _saved(ModelSet.from_dict(doc))


# --- the size limit, which save keeps to as load does (design §7.3) ---------------------------

SIZE_LIMIT = 64 * 2**20  # design §7.3, written out so that a changed MAX_BYTES fails here


def _ways_out(n: int):
    """Each way a file is written, holding a model whose fit note is `n` characters long."""
    spec = example("cross-section")["models"][0]["spec"]

    def a_set():
        return ModelSet([Model("m", spec, fit={"note": "x" * n})])

    def a_model_of_a_set():  # extraction cites the set: Model.save's other path
        model = Model("m", spec, fit={"note": "x" * n})
        return ModelSet([model], set={"kind": "collection"})[0]

    return {
        "set-to-a-path": (a_set, "path"),
        "set-to-a-binary-file": (a_set, "binary"),
        "set-to-a-text-file": (a_set, "text"),
        "model-to-a-path": (lambda: a_set()[0], "path"),
        "model-of-a-set-to-a-path": (a_model_of_a_set, "path"),
    }


def _write(target, kind: str, tmp_path):
    path = tmp_path / "out.json"
    if kind == "path":
        target.save(path)
        return path.read_bytes()
    buffer = io.BytesIO() if kind == "binary" else io.StringIO()
    target.save(buffer)
    out = buffer.getvalue()
    return out if kind == "binary" else out.encode("utf-8")


@pytest.mark.core
def test_the_size_limit_is_the_designs_issue_46():
    from dazmodel._limits import MAX_BYTES

    assert MAX_BYTES == SIZE_LIMIT


def _padding(way: str, size: int, tmp_path) -> int:
    """The note length that makes `way` write `size` bytes: the bytes grow one per character."""
    build, kind = _ways_out(0)[way]
    return size - len(_write(build(), kind, tmp_path))


@pytest.mark.core
@pytest.mark.parametrize("below", [1, 0], ids=["limit-1", "limit"])
@pytest.mark.parametrize("way", list(_ways_out(0)))
def test_a_file_up_to_the_size_limit_saves_and_loads_issue_46(way, below, tmp_path):
    size = SIZE_LIMIT - below
    build, kind = _ways_out(_padding(way, size, tmp_path))[way]
    target = build()

    data = _write(target, kind, tmp_path)

    assert len(data) == size
    back = dm.load(io.BytesIO(data))
    model = target[0] if isinstance(target, ModelSet) else target
    assert back[0].id == model.id and back[0].fit == model.fit


@pytest.mark.core
@pytest.mark.parametrize("way", list(_ways_out(0)))
def test_a_file_past_the_size_limit_is_refused_and_not_written_issue_46(way, tmp_path):
    size = SIZE_LIMIT + 1
    build, kind = _ways_out(_padding(way, size, tmp_path))[way]
    target = build()
    path = tmp_path / "past.json"
    buffer = io.BytesIO() if kind == "binary" else io.StringIO()

    with pytest.raises(dm.ValidationError) as caught:
        target.save(path if kind == "path" else buffer)

    assert caught.value.problems == (
        ("", f"the file would be {size} bytes, larger than {SIZE_LIMIT} bytes (64 MiB), the "
             "reader's limit: load would refuse it (§7.3)"),
    )  # fmt: skip
    assert not path.exists() and buffer.getvalue() in (b"", "")
