"""`canonical()`: the bytes that ids hash (design §7.1).

The oracle is `dazflow`'s canonical serialiser, the JSON form its
`Dataset.fingerprint()` hashes (its design §5.1.1, D16). Its float values,
column names, strings, booleans and nulls are compared byte for byte on
generated datasets. Integers are where the two forms differ on purpose
(design §7.1): `dazflow` writes a typed integer column as JSON integers,
`dazmodel` writes every number as binary64 hex.

The NumPy-only job has no hypothesis, so the generated tests are defined
only where it is installed; the refusals below are `core`.
"""

import json
import math
import struct
from decimal import Decimal
from unittest import mock

import numpy as np
import pytest

import dazmodel as dm
from dazmodel import ValidationError, canonical

try:  # absent from the NumPy-only job
    import hypothesis
except ImportError:  # pragma: no cover - only in the core-only environment
    hypothesis = None


def _hex(x: float) -> str:
    return struct.pack(">d", x).hex()


# --- the form itself (core) ---------------------------------------------------------------


@pytest.mark.core
def test_canonical_writes_sorted_keys_compact_ascii_and_hex_numbers():
    obj = {"b": [1, -0.0, None, True, False], "a": "é\n", "c": {"z": 0.5, "y": []}}

    assert canonical(obj) == (
        b'{"a":"\\u00e9\\n",'
        b'"b":["3ff0000000000000","0000000000000000",null,true,false],'
        b'"c":{"y":[],"z":"3fe0000000000000"}}'
    )


@pytest.mark.core
def test_canonical_returns_ascii_bytes():
    out = canonical({"name": "π ≈ 3.14159 🙂"})

    assert isinstance(out, bytes)
    assert out.decode("ascii") == '{"name":"\\u03c0 \\u2248 3.14159 \\ud83d\\ude42"}'


@pytest.mark.core
def test_every_number_is_its_binary64_value_in_big_endian_hex():
    values = [0.1, -2.5, 1e-300, 5e-324, 1.7976931348623157e308, 2.0**53, -7, 123456789]

    out = json.loads(canonical(values))

    assert out == [_hex(float(v)) for v in values]
    assert [struct.unpack(">d", bytes.fromhex(h))[0] for h in out] == [float(v) for v in values]


@pytest.mark.core
def test_integers_and_floats_of_one_value_give_the_same_bytes():
    assert canonical({"lag": 2}) == canonical({"lag": 2.0})
    assert canonical([0, -0, 0.0, -0.0]) == canonical([0.0, 0.0, 0.0, 0.0])


@pytest.mark.core
def test_numpy_scalars_are_written_as_the_python_values():
    obj = [np.float64(0.25), np.float32(0.5), np.int64(3), np.bool_(True), np.float64(-0.0)]

    assert canonical(obj) == canonical([0.25, 0.5, 3, True, 0.0])


@pytest.mark.core
def test_booleans_are_not_numbers():
    assert canonical([True, False]) == b"[true,false]"
    assert canonical([True]) != canonical([1])


@pytest.mark.core
def test_tuples_are_arrays_and_key_order_does_not_matter():
    assert canonical((1, "a")) == canonical([1, "a"])
    assert canonical({"a": 1, "b": 2}) == canonical({"b": 2, "a": 1})


# --- refusals (core) ----------------------------------------------------------------------


def _problems(obj) -> list[tuple[str, str]]:
    with pytest.raises(ValidationError) as info:
        canonical(obj)
    return list(info.value.problems)


@pytest.mark.core
@pytest.mark.parametrize(
    ("value", "words"),
    [
        (math.nan, "NaN"),
        (math.inf, "infinity"),
        (-math.inf, "infinity"),
        (np.float64("nan"), "NaN"),
    ],
)
def test_non_finite_numbers_are_refused_with_their_path(value, words):
    problems = _problems({"terms": [{"name": "x", "estimate": value}]})

    assert len(problems) == 1
    pointer, message = problems[0]
    assert pointer == "/terms/0/estimate"
    assert words in message


@pytest.mark.core
@pytest.mark.parametrize("value", [2**53, -(2**53), 2**53 + 1, 10**30, np.int64(2**53)])
def test_integers_at_or_beyond_2_to_the_53_are_refused_with_their_path(value):
    problems = _problems({"time": {"seed": value}})

    assert [p for p, _ in problems] == ["/time/seed"]
    assert "2^53" in problems[0][1]


@pytest.mark.core
@pytest.mark.parametrize("value", [2**53 - 1, -(2**53 - 1)])
def test_integers_just_below_2_to_the_53_are_accepted(value):
    assert json.loads(canonical({"seed": value})) == {"seed": _hex(float(value))}


@pytest.mark.core
def test_a_float_at_2_to_the_53_is_not_an_integer_and_is_accepted():
    assert json.loads(canonical([2.0**53, 1e300])) == [_hex(2.0**53), _hex(1e300)]


@pytest.mark.core
def test_every_problem_is_reported_at_once():
    problems = _problems({"a": [math.nan, 1, math.inf], "b": {"c": 2**60}})

    assert [p for p, _ in problems] == ["/a/0", "/a/2", "/b/c"]


@pytest.mark.core
def test_the_root_is_pointer_empty_string():
    assert [p for p, _ in _problems(math.nan)] == [""]


@pytest.mark.core
def test_pointers_escape_tilde_and_slash():
    problems = _problems({"a/b": {"c~d": math.nan}})

    assert [p for p, _ in problems] == ["/a~1b/c~0d"]


@pytest.mark.core
@pytest.mark.parametrize("key", [1, 1.5, None, ("a",)])
def test_non_string_keys_are_refused(key):
    problems = _problems({"terms": {key: 1}})

    assert [p for p, _ in problems] == ["/terms"]
    assert "key" in problems[0][1]


@pytest.mark.core
@pytest.mark.parametrize("value", [{1, 2}, Decimal("1.5"), b"bytes", object(), 1j])
def test_values_that_are_not_json_are_refused(value):
    problems = _problems({"x": [value]})

    assert [p for p, _ in problems] == ["/x/0"]
    assert type(value).__name__ in problems[0][1]


@pytest.mark.core
@pytest.mark.parametrize(
    ("value", "message"),
    [
        (math.nan, "NaN is not a finite number"),
        (math.inf, "infinity is not a finite number"),
        (-math.inf, "-infinity is not a finite number"),
        (
            2**53,
            "the integer 9007199254740992 is at or beyond 2^53 in magnitude, where integers "
            "stop having distinct binary64 values",
        ),
        (
            -(2**53),
            "the integer -9007199254740992 is at or beyond 2^53 in magnitude, where integers "
            "stop having distinct binary64 values",
        ),
    ],
)
def test_a_refused_number_is_named_with_its_sign(value, message):
    # Mutation testing (Stage 11): the sign of an infinity and each message were unasserted.
    assert _problems({"x": value}) == [("/x", message)]


@pytest.mark.core
def test_a_key_that_is_not_a_string_does_not_hide_the_problems_after_it():
    problems = _problems({1: "a", "b": math.nan, "c": [math.inf]})

    assert problems == [
        ("", "the key 1 is not a string"),
        ("/b", "NaN is not a finite number"),
        ("/c/0", "infinity is not a finite number"),
    ]


@pytest.mark.core
@pytest.mark.parametrize(
    ("argument", "pointer"),
    [
        (type("Model", (), {"spec": [1]})(), ""),
        ({"name": "m", "spec": [1]}, "/spec"),
        ([1], ""),
    ],
    ids=["an attribute", "a model entry", "the spec itself"],
)
def test_identity_refuses_a_spec_that_is_not_an_object_at_its_pointer(argument, pointer):
    with pytest.raises(ValidationError) as caught:
        dm.identity(argument)

    assert list(caught.value.problems) == [(pointer, "a spec must be a JSON object, not list")]


@pytest.mark.core
def test_the_error_message_lists_every_pointer():
    with pytest.raises(ValidationError) as info:
        canonical({"a": math.nan, "b": math.inf})

    assert "/a" in str(info.value)
    assert "/b" in str(info.value)


@pytest.mark.core
def test_canonical_is_exported():
    assert dm.canonical is canonical
    assert "canonical" in dm.__all__


# --- against dazflow and Python's json (hypothesis) ---------------------------------------


@pytest.mark.oracle("dazflow", "pandas")
def test_integers_differ_from_dazflow_on_purpose():
    """Design §7.1: dazflow writes a typed integer column as JSON integers; we do not."""
    import pandas as pd
    from dazflow.core import dataset as dazflow_dataset

    ds = dazflow_dataset.Dataset(
        pd.DataFrame({"n": [2]}, index=pd.period_range("2020Q1", periods=1, freq="Q"))
    )
    theirs = _dazflow_bytes(dazflow_dataset, ds)
    doc = json.loads(theirs)

    assert doc["columns"][0]["values"] == [2]
    assert json.loads(canonical(doc))["columns"][0]["values"] == [_hex(2.0)]


def _dazflow_bytes(module, ds) -> bytes:
    """The bytes `ds.fingerprint()` hashes, recorded from its call to SHA-256."""
    seen: list[bytes] = []

    class _Recorder:
        def __init__(self, data: bytes):
            seen.append(data)

        def hexdigest(self) -> str:
            return ""

    with mock.patch.object(module, "hashlib", mock.Mock(sha256=_Recorder)):
        ds.fingerprint()
    assert len(seen) == 1
    return seen[0]


if hypothesis is not None:
    from hypothesis import given
    from hypothesis import strategies as st

    _finite = st.floats(allow_nan=False, allow_infinity=False)
    _text = st.text(max_size=8)

    @st.composite
    def _frames(draw):
        """A dazflow dataset's columns: float (with NaN), bool and string, any names."""
        n = draw(st.integers(1, 4))
        names = draw(st.lists(st.text(min_size=1, max_size=6), min_size=1, max_size=4, unique=True))
        columns = {}
        for name in names:
            kind = draw(st.sampled_from(["float", "bool", "string"]))
            if kind == "float":
                elems = st.one_of(_finite, st.just(math.nan), st.just(-0.0))
                columns[name] = ("float", draw(st.lists(elems, min_size=n, max_size=n)))
            elif kind == "bool":
                columns[name] = ("bool", draw(st.lists(st.booleans(), min_size=n, max_size=n)))
            else:
                elems = st.one_of(_text, st.none())
                columns[name] = ("string", draw(st.lists(elems, min_size=n, max_size=n)))
        meta = {
            name: {
                "role": draw(st.sampled_from(["target", "driver", "other"])),
                "unit": draw(st.none() | _text),
                "source": draw(st.none() | _text),
                "frequency": draw(st.none() | _text),
                "transforms": draw(st.lists(_text, max_size=2)),
            }
            for name in names
        }
        return n, columns, meta

    @pytest.mark.oracle("dazflow", "pandas")
    @given(_frames())
    def test_canonical_bytes_equal_dazflows_canonical_serialiser(frame):
        """dazflow's fingerprint document, with its floats given back as numbers."""
        import pandas as pd
        from dazflow.core import dataset as dazflow_dataset

        n, columns, meta = frame
        index = pd.period_range("2020Q1", periods=n, freq="Q")
        data = {
            name: pd.Series(
                values, index=index, dtype={"float": "float64", "bool": "bool"}.get(kind, object)
            )
            for name, (kind, values) in columns.items()
        }
        ds = dazflow_dataset.Dataset(pd.DataFrame(data, index=index), meta)
        theirs = _dazflow_bytes(dazflow_dataset, ds)

        doc = json.loads(theirs)
        for column in doc["columns"]:
            kind, values = columns[column["name"]]
            if kind == "float":
                column["values"] = [None if math.isnan(v) else v for v in values]

        assert canonical(doc) == theirs

    _json = st.recursive(
        st.none() | st.booleans() | _finite | st.integers(-(2**53) + 1, 2**53 - 1) | st.text(),
        lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(), inner, max_size=4),
        max_leaves=20,
    )

    def _as_hashed(obj):
        """What `json.loads` of the canonical bytes must give for `obj`."""
        if isinstance(obj, dict):
            return {k: _as_hashed(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_as_hashed(v) for v in obj]
        if isinstance(obj, bool) or obj is None or isinstance(obj, str):
            return obj
        return _hex(float(obj) + 0.0)

    @given(_json)
    def test_canonical_parses_back_to_the_object_with_sorted_keys(obj):
        """Python's json reads the bytes back; every object's keys arrive sorted."""
        out = canonical(obj)

        def sorted_pairs(pairs):
            keys = [k for k, _ in pairs]
            assert keys == sorted(keys)
            return dict(pairs)

        assert json.loads(out.decode("ascii"), object_pairs_hook=sorted_pairs) == _as_hashed(obj)
        assert json.dumps(json.loads(out), separators=(",", ":"), ensure_ascii=True).encode() == out
