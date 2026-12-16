"""The published JSON Schema, and `dazmodel`'s own validator against `jsonschema` (design §12.1).

The oracle is `jsonschema` on the shipped schema file: on every example
file, on deterministic mutations of each (every value replaced by every JSON
type, every key deleted, an unknown key added everywhere), and on generated
files and mutations of them (hypothesis), the package's validator and
`jsonschema` must give the same verdict. Only the schema's verdict is
compared here; the checks a schema cannot state (ids, unique names, the
covariance shape, periods against the frequency) are in `tests/test_parse.py`.
"""

import json
import re
from importlib.resources import files
from pathlib import Path

import pytest
from _documents import EXAMPLES, example, mutations

from dazmodel import _schema
from dazmodel._limits import MAX_DRAWS, MAX_MODELS

try:  # absent from the NumPy-only job
    import jsonschema
except ImportError:  # pragma: no cover - only in the core-only environment
    jsonschema = None

try:  # absent from the NumPy-only job
    import hypothesis
except ImportError:  # pragma: no cover - only in the core-only environment
    hypothesis = None

SCHEMA_FILE = files("dazmodel") / "schema" / "dazmodel-1.json"
DESIGN = Path(__file__).resolve().parents[1] / ".agents" / "design.md"

# What the package's validator implements; anything else in the schema would be ignored by it.
APPLICATORS = {"$ref", "allOf", "if", "then", "else", "properties", "additionalProperties",
               "propertyNames", "items", "prefixItems"}  # fmt: skip
ASSERTIONS = {"type", "enum", "const", "required", "minItems", "maxItems", "minLength", "pattern",
              "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minProperties",
              "maxProperties"}  # fmt: skip
ANNOTATIONS = {"$schema", "$id", "$defs", "$comment", "title", "description"}


def _schema_document() -> dict:
    return json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))


def _subschemas(node, path=""):
    """Every schema object in the schema document, with its location."""
    if isinstance(node, dict):
        yield path, node
        for key, value in node.items():
            if key in ("properties", "$defs"):
                for name, sub in value.items():
                    yield from _subschemas(sub, f"{path}/{key}/{name}")
            elif key in ("allOf", "prefixItems"):
                for i, sub in enumerate(value):
                    yield from _subschemas(sub, f"{path}/{key}/{i}")
            elif key in ("additionalProperties", "items", "if", "then", "else", "propertyNames"):
                yield from _subschemas(value, f"{path}/{key}")


# --- the schema file (core) -----------------------------------------------------------------


@pytest.mark.core
def test_the_schema_ships_with_the_package_as_json_schema_2020_12():
    schema = _schema_document()

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["$id"].endswith("/dazmodel-1.json")
    assert schema["properties"]["schema"] == {"const": "dazmodel/1"}


@pytest.mark.core
def test_the_schema_uses_only_keywords_the_validator_implements():
    unknown = {
        f"{path}/{key}"
        for path, node in _subschemas(_schema_document())
        for key in node
        if key not in APPLICATORS | ASSERTIONS | ANNOTATIONS
    }

    assert unknown == set()


@pytest.mark.core
def test_unknown_keys_are_refused_only_inside_spec_and_state():
    """Design §5.2: refused in `spec` and `state`, ignored everywhere else."""
    schema = _schema_document()
    strict = {"spec", "target", "term", "operation", "errors", "uncertainty", "covariance", "time",
              "anchoring", "smearing", "state"}  # fmt: skip
    closed = {
        path.split("/")[2]
        for path, node in _subschemas(schema)
        if node.get("additionalProperties") is False
    }
    open_ = {
        name
        for name, node in schema["$defs"].items()
        if "properties" in node and node.get("additionalProperties") is not False
    }

    assert closed == strict
    assert open_ & strict == set()
    assert schema.get("additionalProperties") is None  # the root is open too


@pytest.mark.core
def test_the_schema_states_the_readers_limits():
    schema = _schema_document()

    assert schema["properties"]["models"]["maxItems"] == MAX_MODELS
    assert schema["$defs"]["time"]["properties"]["draws"]["maximum"] == MAX_DRAWS


@pytest.mark.core
def test_the_validator_reads_the_shipped_file():
    assert _schema_document() == _schema.SCHEMA


@pytest.mark.core
@pytest.mark.skipif(not DESIGN.is_file(), reason="design.md is not shipped in the sdist")
def test_the_design_example_is_the_fixture():
    text = DESIGN.read_text(encoding="utf-8").split("## 11. Example")[1]
    block = re.search(r"```json\n(.*?)```", text, re.DOTALL).group(1)

    assert json.loads(block) == EXAMPLES["design-example"]


@pytest.mark.core
@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_every_example_passes_the_validator(name):
    assert _schema.problems(example(name)) == []


# --- against jsonschema ---------------------------------------------------------------------


def _jsonschema_valid(doc) -> bool:
    return jsonschema.Draft202012Validator(_schema_document()).is_valid(doc)


def _verdict(doc) -> bool:
    return not _schema.problems(doc)


@pytest.mark.oracle("jsonschema")
def test_the_schema_is_a_valid_2020_12_schema():
    jsonschema.Draft202012Validator.check_schema(_schema_document())


@pytest.mark.oracle("jsonschema")
@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_every_example_is_valid_for_jsonschema(name):
    assert _jsonschema_valid(example(name))


@pytest.mark.oracle("jsonschema")
@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_verdicts_equal_jsonschemas_on_mutated_examples(name):
    validator = jsonschema.Draft202012Validator(_schema_document())
    disagree = []
    invalid = 0
    for what, doc in mutations(example(name)):
        theirs = validator.is_valid(doc)
        invalid += not theirs
        if _verdict(doc) != theirs:
            disagree.append(f"{what}: jsonschema says {'valid' if theirs else 'invalid'}")

    assert disagree == []
    assert invalid > 100  # the mutations do reach the schema's refusals


@pytest.mark.oracle("jsonschema")
def test_the_problems_point_where_jsonschema_does():
    """Each jsonschema error lies at, or under, a pointer the package reports."""
    validator = jsonschema.Draft202012Validator(_schema_document())
    for _, doc in mutations(example("design-example")):
        ours = [p for p, _ in _schema.problems(doc)]
        for error in validator.iter_errors(doc):
            if error.validator in ("if", "then", "else", "allOf", "$ref"):
                continue
            where = "".join(
                "/" + str(s).replace("~", "~0").replace("/", "~1") for s in error.absolute_path
            )
            assert any(p == where or p.startswith(where + "/") for p in ours), (where, ours)


if hypothesis is not None:
    from _documents import documents, json_values, paths, replaced
    from hypothesis import given
    from hypothesis import strategies as st

    @pytest.mark.oracle("jsonschema")
    @given(documents())
    def test_generated_files_are_valid_for_both(doc):
        assert _jsonschema_valid(doc)
        assert _schema.problems(doc) == []

    @pytest.mark.oracle("jsonschema")
    @given(documents(), st.data())
    def test_verdicts_equal_jsonschemas_on_mutated_generated_files(doc, data):
        locations = list(paths(doc))
        where = data.draw(st.sampled_from(locations))
        mutated = replaced(doc, where, data.draw(json_values))

        assert _verdict(mutated) == _jsonschema_valid(mutated)

    @pytest.mark.oracle("jsonschema")
    @given(json_values)
    def test_verdicts_equal_jsonschemas_on_arbitrary_json(value):
        assert _verdict(value) == _jsonschema_valid(value)
