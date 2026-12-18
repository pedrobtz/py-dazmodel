"""The reader fuzzed (design §7.3, §12): bytes and JSON text, and mutated files through `load`.

Two oracles. Python's `json` reads the same text, with the rules of
design §7.3 applied to what it returns, written out here apart from
`dazmodel._json`: no duplicate key, no ``NaN`` or ``Infinity``, no number
that overflows binary64, no integer of magnitude 2^53 or more, no unpaired
surrogate, nesting at most 64 deep. `parse` must return what `json` returns
whenever those rules hold, and refuse with a `ValidationError` otherwise.
And `jsonschema`: a mutated generated file goes through `ModelSet.from_dict`
and `load`, which refuse it with a `DazmodelError` whenever `jsonschema`
says it is invalid, and never raise anything else.
"""

import contextlib
import io
import json
import math
from importlib.resources import files

import pytest

import dazmodel as dm
from dazmodel import DazmodelError, ModelSet, ValidationError
from dazmodel._json import parse
from dazmodel._limits import MAX_DEPTH

try:  # absent from the NumPy-only job
    import hypothesis
except ImportError:  # pragma: no cover - only in the core-only environment
    hypothesis = None


class _Refused(Exception):
    """The oracle's verdict: the reader must refuse this text."""


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise _Refused("duplicate key")
    return dict(pairs)


def _no_constant(name):
    raise _Refused(name)


def _unicode(s: str) -> bool:
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _follows_the_rules(value, depth: int = 1) -> bool:
    """Design §7.3's rules on a value Python's `json` returned."""
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, int):
        return abs(value) < 2**53
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, str):
        return _unicode(value)
    if depth > MAX_DEPTH:
        return False
    if isinstance(value, list):
        return all(_follows_the_rules(v, depth + 1) for v in value)
    return all(_unicode(k) and _follows_the_rules(v, depth + 1) for k, v in value.items())


def _pythons_reading(text: str):
    """What Python's `json` reads in `text` under the rules, or `_Refused`."""
    try:
        value = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except (_Refused, ValueError, RecursionError):  # JSONDecodeError, and int()'s digit limit
        return _Refused
    return value if _follows_the_rules(value) else _Refused


def _same(a, b) -> bool:
    """Equal values of equal types, all the way down: 1 is not 1.0, -0.0 is not 0.0."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return math.copysign(1.0, a) == math.copysign(1.0, b) and a == b
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    return a == b


def _resolves(value, pointer: str) -> bool:
    """Whether `pointer` names a value in `value` (RFC 6901)."""
    for token in pointer.split("/")[1:]:
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and token in value:
            value = value[token]
        elif isinstance(value, list) and token.isdigit() and int(token) < len(value):
            value = value[int(token)]
        else:
            return False
    return True


def _agrees(text: str) -> None:
    expected = _pythons_reading(text)
    if expected is _Refused:
        with pytest.raises(ValidationError) as caught:
            parse(text.encode("utf-8"))
        # Text that is not JSON is refused at the root; a value the rules refuse, where it is.
        try:
            read = json.loads(text, parse_int=lambda _: 0)  # its digit limit is not JSON's
        except (ValueError, RecursionError):
            assert [p for p, _ in caught.value.problems] == [""]
        else:
            for pointer, _ in caught.value.problems:
                assert _resolves(read, pointer), pointer
    else:
        assert _same(parse(text.encode("utf-8")), expected)


@pytest.mark.core
@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1, "a": 2}',
        "[NaN]",
        "[-Infinity]",
        "[1e400]",
        "[9007199254740992]",
        "[-9007199254740991]",
        '["\\ud800"]',
        '{"\\udfff": 0}',
        "[1.0, 1, -0.0, 0]",
        '{"b": [true, false, null], "a": "\\u00e9"}',
        "[" * MAX_DEPTH + "]" * MAX_DEPTH,
        "[" * (MAX_DEPTH + 1) + "]" * (MAX_DEPTH + 1),
        "[" + "9" * 5000 + "]",
        "",
        "{",
        "\ufeff{}",
    ],
)
def test_parse_agrees_with_pythons_json_under_the_rules_on_listed_text(text):
    _agrees(text)


if hypothesis is not None:
    from _documents import documents, json_values, paths, replaced
    from hypothesis import given
    from hypothesis import strategies as st

    # Text near JSON: its tokens and their pieces, so that much of it parses.
    _TOKENS = st.sampled_from(
        ["{", "}", "[", "]", ":", ",", " ", "\n", '"', '"a"', '"\\u', "\\", "d800", "00e9",
         "0", "1", "-", ".", "e", "+", "9" * 16, "400", "true", "false", "null",
         "NaN", "Infinity", "-0.0"]
    )  # fmt: skip
    _NEAR_JSON = st.lists(_TOKENS, max_size=40).map("".join)
    # Arrays nested around the depth limit, and far past Python's recursion limit.
    _DEEP = (st.integers(min_value=60, max_value=70) | st.just(5000)).map(
        lambda d: "[" * d + "]" * d
    )
    # Any value Python's json writes, NaN, infinities and integers of any size included.
    _ANY_VALUE = st.recursive(
        st.none() | st.booleans() | st.floats() | st.integers() | st.text(max_size=5),
        lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=3), inner),
        max_leaves=20,
    )
    # JSON text written piece by piece, so that it holds what Python's json never writes:
    # duplicate keys, NaN and the infinities, overflowing numbers, integers past 2^53 and
    # escaped unpaired surrogates, in keys and values, at any depth.
    _SCALARS = st.sampled_from(
        ["null", "true", "false", "0", "-0.0", "1.5", "1e400", "-1e400", "9007199254740991",
         "-9007199254740992", "1" + "0" * 25, "NaN", "Infinity", "-Infinity", '"x"', '"\\ud800"',
         '"\\u00e9"']
    )  # fmt: skip
    _KEYS = st.sampled_from(["a", "b", "~/", "\\udfff"])
    _WRITTEN = st.recursive(
        _SCALARS,
        lambda inner: (
            st.lists(inner, max_size=4).map(lambda xs: "[" + ",".join(xs) + "]")
            | st.lists(st.tuples(_KEYS, inner), max_size=4).map(
                lambda kvs: "{" + ",".join(f'"{k}":{v}' for k, v in kvs) + "}"
            )
        ),
        max_leaves=12,
    )

    @pytest.mark.core
    @given(st.binary(max_size=200))
    def test_load_refuses_arbitrary_bytes_with_a_dazmodel_error_or_reads_them(data):
        with contextlib.suppress(DazmodelError):
            dm.load(io.BytesIO(data))

    @pytest.mark.core
    @given(st.one_of(st.text(max_size=60), _NEAR_JSON, _DEEP))
    def test_parse_agrees_with_pythons_json_under_the_rules_on_text_near_json(text):
        _agrees(text)

    @pytest.mark.core
    @given(_WRITTEN)
    def test_parse_agrees_with_pythons_json_on_what_pythons_json_never_writes(text):
        _agrees(text)

    @pytest.mark.core
    @given(_ANY_VALUE)
    def test_parse_reads_what_pythons_json_writes_as_python_reads_it(value):
        _agrees(json.dumps(value, indent=1))

    @pytest.mark.oracle("jsonschema")
    @given(documents(), st.data())
    def test_a_mutated_file_loads_or_is_refused_and_is_refused_when_jsonschema_refuses_it(
        doc, data
    ):
        import jsonschema

        schema = json.loads((files("dazmodel") / "schema" / "dazmodel-1.json").read_text("utf-8"))
        where = data.draw(st.sampled_from(list(paths(doc))))
        mutated = replaced(doc, where, data.draw(json_values))
        valid = jsonschema.Draft202012Validator(schema).is_valid(mutated)
        for read in (
            lambda: ModelSet.from_dict(mutated),
            lambda: dm.load(io.BytesIO(json.dumps(mutated).encode("utf-8"))),
        ):
            try:
                read()
            except DazmodelError:
                continue
            assert valid, "a file jsonschema refuses was loaded"

    def test_the_hypothesis_profiles_are_those_the_workflows_ask_for():
        # ci.yml's full profile and mutation.yml rely on these (tests/conftest.py).
        import os

        from hypothesis import settings

        assert settings.get_profile("quick").max_examples == 100
        assert settings.get_profile("full").max_examples == 1000
        assert settings.get_profile("mutation").derandomize
        chosen = settings.get_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))
        assert settings().max_examples == chosen.max_examples
