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
def test_a_card_is_saved_in_the_schemas_order_unknown_keys_last_issue_93():
    """As every annotation: the fields the schema names in its order, then the rest sorted."""
    card = {
        "x_tier": 2,
        "review_date": "2027-06-30",
        "approval": {"x_ticket": "MRM-12", "date": "2026-12-01", "reviewer": "A. Reviewer"},
        "limitations": ["b", "a"],
        "a_note": None,
        "owner": "pricing",
        "purpose": "Price a flat",
    }
    model = Model("m", example("cross-section")["models"][1]["spec"], card=card)
    buffer = io.BytesIO()
    model.save(buffer)

    saved = json.loads(buffer.getvalue())["models"][0]["card"]

    assert saved == card
    assert list(saved) == [
        "purpose", "owner", "limitations", "approval", "review_date", "a_note", "x_tier"
    ]  # fmt: skip
    assert list(saved["approval"]) == ["reviewer", "date", "x_ticket"]
    assert dm.load(io.BytesIO(buffer.getvalue()))[0] == model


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


# --- text files: UTF-8 bytes, LF, whatever the stream's encoding (design §7.3, §9, #62) -------

CAFE = {
    "kind": "linear",
    "target": {"series": "y"},
    "terms": [{"name": "const", "type": "const", "estimate": 1.0}],
}


def _cafe() -> ModelSet:
    """A set whose bytes are not ASCII and hold many newlines: a name in cp1252, one beyond."""
    return ModelSet(
        [Model("café", CAFE), Model("名", dict(CAFE, terms=[dict(CAFE["terms"][0], estimate=2.0)]))]
    )


_TEXT_FILES = {
    "utf-8": {"encoding": "utf-8"},
    "cp1252": {"encoding": "cp1252"},  # Windows' default for a bare open(p, "w")
    "latin-1": {"encoding": "latin-1"},
    "ascii": {"encoding": "ascii"},
    "utf-8-crlf": {"encoding": "utf-8", "newline": "\r\n"},
    "cp1252-crlf": {"encoding": "cp1252", "newline": "\r\n"},
    "utf-8-cr": {"encoding": "utf-8", "newline": "\r"},
    "utf-8-sig": {"encoding": "utf-8-sig"},
    "utf-16": {"encoding": "utf-16"},
}


@pytest.mark.core
@pytest.mark.parametrize("options", list(_TEXT_FILES.values()), ids=list(_TEXT_FILES))
@pytest.mark.parametrize("what", ["set", "model", "model-of-a-set"])
def test_a_text_file_gets_the_bytes_a_binary_file_gets_issue_62(what, options, tmp_path):
    ms = _cafe()
    target = {
        "set": ms,
        "model": ms[0],
        "model-of-a-set": ModelSet(ms, set={"kind": "collection"})[0],
    }[what]
    path = tmp_path / "text.json"
    expected = io.BytesIO()
    target.save(expected)

    with open(path, "w", **options) as f:
        target.save(f)

    assert path.read_bytes() == expected.getvalue()
    back = dm.load(path)
    assert [m.name for m in back] == [m.name for m in (target if what == "set" else [target])]


@pytest.mark.core
def test_text_written_before_and_after_keeps_its_place_issue_62(tmp_path):
    path = tmp_path / "around.txt"
    with open(path, "w", encoding="cp1252", newline="\r\n") as f:
        f.write("before\n")
        _cafe().save(f)
        f.write("after\n")

    assert path.read_bytes() == b"before\r\n" + _saved(_cafe()) + b"after\r\n"


@pytest.mark.core
def test_a_string_buffer_that_does_not_translate_newlines_gets_the_text_issue_62():
    for newline in (None, "", "\n"):
        buffer = io.StringIO(newline=newline)
        _cafe().save(buffer)
        assert buffer.getvalue().encode("utf-8") == _saved(_cafe())
        assert dm.load(io.StringIO(buffer.getvalue())) == _cafe()


@pytest.mark.core
def test_refuse_changing_takes_a_text_writer_without_an_encoding():
    # Mutation testing (v0.2.0, #86): a duck-typed writer of characters, with no `encoding`
    # attribute, gets the text.
    class Writer:
        def __init__(self):
            self.parts = []

        def write(self, s):
            if not isinstance(s, str):
                raise TypeError("characters only")
            self.parts.append(s)
            return len(s)

    writer = Writer()
    _cafe().save(writer)

    assert "".join(writer.parts).encode("utf-8") == _saved(_cafe())


class _Latin1Sink(io.TextIOBase):
    """A text stream with no binary buffer under it, in latin-1."""

    def __init__(self):
        self.parts = []

    @property
    def encoding(self):
        return "latin-1"

    def writable(self):
        return True

    def write(self, s):
        self.parts.append(s)
        return len(s)


@pytest.mark.core
@pytest.mark.parametrize(
    ("make", "why"),
    [
        (lambda: io.StringIO(newline="\r\n"), "translates newlines to '\\r\\n'"),
        (lambda: io.StringIO(newline="\r"), "translates newlines to '\\r'"),
        (_Latin1Sink, "is in 'latin-1'"),
    ],
    ids=["crlf", "cr", "latin-1"],
)
@pytest.mark.parametrize("what", ["set", "model"])
def test_a_text_stream_without_a_buffer_that_would_change_the_bytes_is_refused_issue_62(
    what, make, why
):
    stream = make()
    target = _cafe() if what == "set" else _cafe()[0]

    with pytest.raises(dm.UnsupportedError) as caught:
        target.save(stream)

    assert str(caught.value) == (
        f"save writes UTF-8 with LF line endings, and this text stream, which has no binary "
        f"buffer, {why}: open the file in binary mode ('wb'), or as text with "
        "encoding='utf-8' and newline='\\n' (§9)"
    )
    written = stream.getvalue() if isinstance(stream, io.StringIO) else "".join(stream.parts)
    assert written == ""


class _Characters:
    """A text sink that is not an `io` class: it refuses bytes, as a text file does."""

    def __init__(self, encoding=None):
        self.encoding = encoding
        self.parts = []

    def write(self, s):
        if not isinstance(s, str):
            raise TypeError("write() argument must be str")
        self.parts.append(s)


class _Bytes:
    """A binary sink that is not an `io` class."""

    def __init__(self):
        self.parts = []

    def write(self, b):
        self.parts.append(bytes(b))


@pytest.mark.core
@pytest.mark.parametrize("encoding", [None, "utf-8", "UTF8"])
def test_a_text_sink_in_utf_8_or_of_characters_gets_the_text_issue_62(encoding):
    sink = _Characters(encoding)

    _cafe().save(sink)

    assert "".join(sink.parts).encode("utf-8") == _saved(_cafe())


@pytest.mark.core
def test_a_text_sink_in_another_encoding_is_refused_before_writing_issue_62():
    sink = _Characters("cp1252")

    with pytest.raises(dm.UnsupportedError, match="this text stream, which has no binary buffer, "
                                                  "is in 'cp1252'"):  # fmt: skip
        _cafe().save(sink)
    assert sink.parts == []


@pytest.mark.core
def test_a_binary_sink_that_is_not_an_io_class_gets_the_bytes_issue_62():
    sink = _Bytes()

    _cafe().save(sink)

    assert b"".join(sink.parts) == _saved(_cafe())
