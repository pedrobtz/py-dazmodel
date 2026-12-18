"""The published JSON Schema, and the package's own validator of it (design §7.3).

`jsonschema` is a test oracle, never a runtime dependency: this module
interprets the subset of JSON Schema 2020-12 that `schema/dazmodel-1.json`
uses, and `tests/test_schema.py` checks that its verdicts equal
`jsonschema`'s. A keyword outside that subset is never silently ignored: the
same tests fail when the schema uses one.

Problems are ``(pointer, message)`` pairs. A missing key or an unknown one is
reported at the key's own pointer, so ``/models/0/spec/foo`` names the key to
delete and ``/models/0/spec/terms`` the one to add. When the schema object
whose keyword failed has a ``$comment``, the message ends with it: the
comments are the reasons the format gives for its conditional rules.
"""

import json
import re
from collections.abc import Iterable, Mapping
from functools import cache
from importlib.resources import files
from typing import Any

__all__ = ["SCHEMA", "Found", "problems", "shaped"]

SCHEMA: dict = json.loads(
    (files("dazmodel") / "schema" / "dazmodel-1.json").read_text(encoding="utf-8")
)

Problem = tuple[str, str]


class Found:
    """The pointers of some problems, indexed by every prefix: is a part under one? (#67).

    ``pointer in found`` is True when a problem is at `pointer` or inside it,
    in constant time, so a reader that asks it once per model or route stays
    linear in the problems.
    """

    __slots__ = ("_prefixes",)

    def __init__(self, problems: Iterable[Problem] = ()) -> None:
        self._prefixes: set[str] = set()
        self.add(problems)

    def add(self, problems: Iterable[Problem]) -> None:
        """Index more problems."""
        prefixes = self._prefixes
        for pointer, _ in problems:
            p = pointer
            while p not in prefixes:  # a prefix already there has had its own prefixes added
                prefixes.add(p)
                cut = p.rfind("/")
                if cut < 0:
                    break
                p = p[:cut]

    def __contains__(self, pointer: object) -> bool:
        return pointer in self._prefixes


# Integral floats in integer fields are written as integers, below this magnitude only:
# from 2^53 on, an integer would no longer be accepted by the reader (design §7.1).
_INTEGER_LIMIT = 2**53

_ARTICLES = {
    "null": "null",
    "boolean": "a boolean",
    "integer": "an integer",
    "number": "a number",
    "string": "a string",
    "array": "an array",
    "object": "an object",
}


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _resolve(ref: str) -> Any:
    """The schema at a local reference: ``#`` or ``#/$defs/<name>``."""
    node: Any = SCHEMA
    for token in filter(None, ref[1:].split("/")):
        node = node[token.replace("~1", "/").replace("~0", "~")]
    return node


@cache
def _pattern(text: str) -> re.Pattern:
    return re.compile(text)


def _json_type(x: Any) -> str:
    if x is None:
        return "null"
    if isinstance(x, bool):
        return "boolean"
    if isinstance(x, int):
        return "integer"
    if isinstance(x, float):
        return "number"
    if isinstance(x, str):
        return "string"
    if isinstance(x, list | tuple):
        return "array"
    return "object"  # `plain` lets no other value through


def _is_number(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def _is_type(x: Any, name: str) -> bool:
    if name == "integer":
        return _is_number(x) and (isinstance(x, int) or x.is_integer())
    if name == "number":
        return _is_number(x)
    return _json_type(x) == name


def _equal(a: Any, b: Any) -> bool:
    """JSON equality: 1 equals 1.0, but true is not 1 (as `jsonschema` compares)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if _is_number(a) and _is_number(b):
        return a == b
    return a is None and b is None


def _hashed(x: Any) -> Any:
    """`x` as a hashable value equal for two JSON values exactly when `_equal` says so.

    Numbers compare by value (1 is 1.0: both are below 2^53, so exactly binary64),
    and a boolean is never a number; arrays keep their order, objects do not.
    """
    if isinstance(x, bool):
        return ("boolean", x)
    if _is_number(x):
        return ("number", x)
    if isinstance(x, str):
        return ("string", x)
    if isinstance(x, list | tuple):
        return ("array", tuple(_hashed(v) for v in x))
    if isinstance(x, Mapping):
        return ("object", frozenset((k, _hashed(v)) for k, v in x.items()))
    return ("null",)


def _show(x: Any) -> str:
    text = json.dumps(x, ensure_ascii=False, default=repr)
    return text if len(text) <= 60 else text[:57] + "..."


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _check(x: Any, schema: Any, pointer: str, out: list[Problem]) -> None:
    if schema is True:
        return
    if schema is False:
        out.append((pointer, "not allowed here"))
        return
    comment = schema.get("$comment")

    def add(where: str, message: str) -> None:
        out.append((where, f"{message}: {comment}" if comment else message))

    if "$ref" in schema:
        _check(x, _resolve(schema["$ref"]), pointer, out)

    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(x, t) for t in types):
            wanted = " or ".join(_ARTICLES[t] for t in types)
            add(pointer, f"expected {wanted}, found {_ARTICLES[_json_type(x)]}")
    if "enum" in schema and not any(_equal(x, v) for v in schema["enum"]):
        add(pointer, f"{_show(x)} is not one of {', '.join(_show(v) for v in schema['enum'])}")
    if "const" in schema and not _equal(x, schema["const"]):
        add(pointer, f"expected {_show(schema['const'])}, found {_show(x)}")

    if _is_number(x):
        if "minimum" in schema and x < schema["minimum"]:
            add(pointer, f"{_show(x)} is below the minimum, {_show(schema['minimum'])}")
        if "maximum" in schema and x > schema["maximum"]:
            add(pointer, f"{_show(x)} is above the maximum, {_show(schema['maximum'])}")
        if "exclusiveMinimum" in schema and x <= schema["exclusiveMinimum"]:
            add(pointer, f"{_show(x)} is not above {_show(schema['exclusiveMinimum'])}")

    if isinstance(x, str):
        if "minLength" in schema and len(x) < schema["minLength"]:
            add(pointer, f"shorter than {_count(schema['minLength'], 'character')}")
        if "pattern" in schema and not _pattern(schema["pattern"]).search(x):
            add(pointer, f"{_show(x)} does not match {schema['pattern']}")

    if isinstance(x, list | tuple):
        if "minItems" in schema and len(x) < schema["minItems"]:
            add(pointer, f"has {_count(len(x), 'item')}; at least {schema['minItems']} needed")
        if "maxItems" in schema and len(x) > schema["maxItems"]:
            add(pointer, f"has {_count(len(x), 'item')}; at most {schema['maxItems']} allowed")
        if schema.get("uniqueItems") is True:
            first: dict[Any, int] = {}  # each item by its JSON value: linear, not quadratic (#52)
            for j, item in enumerate(x):
                i = first.setdefault(_hashed(item), j)
                if i != j:
                    add(f"{pointer}/{j}", f"{_show(item)} repeats {pointer}/{i}")
        prefix = schema.get("prefixItems", [])
        for i, item in enumerate(x):
            if i < len(prefix):
                _check(item, prefix[i], f"{pointer}/{i}", out)
            elif "items" in schema:
                _check(item, schema["items"], f"{pointer}/{i}", out)

    if isinstance(x, Mapping):
        for key in schema.get("required", []):
            if key not in x:
                add(f"{pointer}/{_escape(key)}", f"{key!r} is required")
        properties = schema.get("properties", {})
        for key, value in x.items():
            where = f"{pointer}/{_escape(key)}"
            if key in properties:
                if properties[key] is False:
                    add(where, f"{key!r} is not allowed")
                else:
                    _check(value, properties[key], where, out)
            elif schema.get("additionalProperties") is False:
                add(where, f"unknown key {key!r}: this model needs a newer dazmodel")
            elif "additionalProperties" in schema:
                _check(value, schema["additionalProperties"], where, out)
            if "propertyNames" in schema:
                _check(key, schema["propertyNames"], where, out)
        if "minProperties" in schema and len(x) < schema["minProperties"]:
            add(pointer, f"has {_count(len(x), 'key')}; at least {schema['minProperties']} needed")
        if "maxProperties" in schema and len(x) > schema["maxProperties"]:
            add(pointer, f"has {_count(len(x), 'key')}; at most {schema['maxProperties']} allowed")

    for sub in schema.get("allOf", []):
        _check(x, sub, pointer, out)
    if "if" in schema:
        trial: list[Problem] = []
        _check(x, schema["if"], pointer, trial)
        branch = schema.get("then" if not trial else "else")
        if branch is not None:
            _check(x, branch, pointer, out)


def problems(instance: Any, ref: str = "#", pointer: str = "") -> list[Problem]:
    """Every way `instance` fails the schema at `ref`, by JSON pointer, in document order.

    Parameters
    ----------
    instance
        A parsed JSON value: dicts, lists, strings, numbers, booleans, None.
    ref
        The schema to apply: ``"#"`` for a whole file, ``"#/$defs/model"``
        for one model entry, ``"#/$defs/set"`` for a set.
    pointer
        The pointer of `instance` in the document it came from; every
        reported pointer starts with it.
    """
    out: list[Problem] = []
    _check(instance, _resolve(ref), pointer, out)
    return list(dict.fromkeys(out))


def _target(schema: Any) -> Any:
    while isinstance(schema, dict) and "$ref" in schema:
        schema = _resolve(schema["$ref"])
    return schema


def shaped(instance: Any, ref: str = "#") -> Any:
    """A copy of a valid `instance` laid out as `save` writes it (design §9).

    Keys the schema names come first, in the schema's order; any other key
    (a series name, a model id, an unknown annotation) follows in code point
    order, so the layout depends on the values only. An integral float in a
    field the schema types as an integer becomes an integer.
    """
    return _shaped(instance, _resolve(ref))


def _shaped(x: Any, schema: Any) -> Any:
    schema = _target(schema)
    node = schema if isinstance(schema, dict) else {}
    if isinstance(x, Mapping):
        properties = node.get("properties", {})
        extra = node.get("additionalProperties", True)
        keys = [k for k in properties if k in x] + sorted(k for k in x if k not in properties)
        return {k: _shaped(x[k], properties.get(k, extra)) for k in keys}
    if isinstance(x, list | tuple):
        prefix = node.get("prefixItems", [])
        items = node.get("items", True)
        return [_shaped(v, prefix[i] if i < len(prefix) else items) for i, v in enumerate(x)]
    types = node.get("type", [])
    integer = types == "integer" or (isinstance(types, list) and "integer" in types)
    if integer and isinstance(x, float) and x.is_integer() and abs(x) < _INTEGER_LIMIT:
        return int(x)
    return x
