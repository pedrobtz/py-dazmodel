"""The canonical form and model ids (design §7.1)."""

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from dazmodel._errors import ValidationError
from dazmodel._limits import MAX_DEPTH

__all__ = ["canonical", "identity", "set_identity"]

# Integers are hashed as binary64; from 2^53 on, two integers can share one value.
_INTEGER_LIMIT = 2**53

# The version of the document an id hashes: {"dazmodel": 1, "spec": <spec>}.
_ID_DOCUMENT_VERSION = 1

# The keys of a `set` its id hashes as the file has them (design §5.6); a segmented set's
# `routes` and `fallback` are hashed too, as `set_identity` says; `selected` and
# `full_results` are not.
_SET_HASHED = ("kind", "entries", "search", "incumbent")


def _escape(key: str) -> str:
    """A key as one JSON pointer (RFC 6901) reference token."""
    return key.replace("~", "~0").replace("/", "~1")


def _number(x: float) -> str:
    """The 16 lowercase hex digits of `x` as a big-endian IEEE-754 binary64, -0.0 as 0.0."""
    return struct.pack(">d", 0.0 if x == 0.0 else x).hex()


def _encode(value: Any, pointer: str, problems: list[tuple[str, str]], depth: int = 1) -> Any:
    """`value` with every number replaced by its hex string; problems appended, not raised.

    `depth` is that of `value` if it is a container, the outermost being 1; past
    `MAX_DEPTH` the container is refused and not entered, so the recursion is bounded.
    """
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        n = int(value)
        if not -_INTEGER_LIMIT < n < _INTEGER_LIMIT:
            problems.append(
                (
                    pointer,
                    f"the integer {n} is at or beyond 2^53 in magnitude, where integers "
                    "stop having distinct binary64 values",
                )
            )
            return None
        return _number(float(n))
    if isinstance(value, float | np.floating):
        x = float(value)
        if math.isnan(x):
            problems.append((pointer, "NaN is not a finite number"))
            return None
        if math.isinf(x):
            problems.append((pointer, f"{'-' if x < 0 else ''}infinity is not a finite number"))
            return None
        return _number(x)
    if isinstance(value, Mapping | list | tuple) and depth > MAX_DEPTH:
        problems.append((pointer, f"nested deeper than {MAX_DEPTH} levels, the reader's limit"))
        return None
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                problems.append((pointer, f"the key {key!r} is not a string"))
                continue
            out[key] = _encode(item, f"{pointer}/{_escape(key)}", problems, depth + 1)
        return out
    if isinstance(value, list | tuple):
        return [
            _encode(item, f"{pointer}/{i}", problems, depth + 1) for i, item in enumerate(value)
        ]
    problems.append((pointer, f"a {type(value).__name__} is not a JSON value"))
    return None


def _encoded(obj: Any, pointer: str) -> Any:
    """`obj` ready for `_dumps`, or a `ValidationError` listing every problem below `pointer`."""
    problems: list[tuple[str, str]] = []
    encoded = _encode(obj, pointer, problems)
    if problems:
        raise ValidationError(problems)
    return encoded


def _dumps(encoded: Any) -> bytes:
    text = json.dumps(
        encoded, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return text.encode("ascii")


def canonical(obj: Any) -> bytes:
    """The canonical JSON bytes of a JSON-like object, the form ids hash.

    Keys sorted, separators ``,`` and ``:``, ASCII only (``\\uXXXX``
    escapes), and every number, integers included, written as a JSON string
    of the 16 lowercase hex digits of its big-endian IEEE-754 binary64
    value, with -0.0 written as 0.0 (design §7.1). So ``2`` and ``2.0``
    give the same bytes, as do ``0.0`` and ``-0.0``.

    Parameters
    ----------
    obj
        ``dict`` (string keys), ``list`` or ``tuple``, ``str``, ``int``,
        ``float``, ``bool`` or ``None``, nested; NumPy scalars are read as
        the Python values they hold.

    Returns
    -------
    bytes
        ASCII bytes of one JSON document, with no whitespace.

    Raises
    ------
    ValidationError
        Listing every problem by JSON pointer into `obj`: NaN or an
        infinity, an integer at or beyond 2^53 in magnitude, a key that is
        not a string, a value that is not JSON (a set, bytes, a
        ``Decimal``), or nesting deeper than 64 arrays and objects (the
        reader's limit, design §7.3).

    Examples
    --------
    >>> import dazmodel as dm
    >>> dm.canonical({"lag": 2, "op": "diff"})
    b'{"lag":"4000000000000000","op":"diff"}'
    >>> dm.canonical({"lag": 2.0, "op": "diff"}) == dm.canonical({"op": "diff", "lag": 2})
    True
    """
    return _dumps(_encoded(obj, ""))


def identity(spec_or_model: Any) -> str:
    """A model's id: ``"sha256:"`` and the SHA-256 of its canonical `spec` document.

    The hashed document is ``{"dazmodel": 1, "spec": <spec>}`` in the form
    of `canonical` (design §7.1). Only `spec` is hashed: `name`, `state`
    and the annotations (`inputs`, `fit`, `provenance`, `card`, `checks`)
    can change without changing the id.

    Parameters
    ----------
    spec_or_model
        A `spec` mapping; a model entry, i.e. a mapping with a ``"spec"``
        key (a `spec` never has one); or an object with a ``spec``
        attribute.

    Returns
    -------
    str
        ``"sha256:"`` followed by 64 lowercase hex digits.

    Raises
    ------
    ValidationError
        When `spec` is not a mapping, or `canonical` refuses it. Pointers
        are into the argument: ``/terms/0/estimate`` for a `spec`,
        ``/spec/terms/0/estimate`` for a model entry.

    Examples
    --------
    >>> import dazmodel as dm
    >>> spec = {"kind": "linear", "target": {"series": "y"},
    ...         "terms": [{"name": "const", "type": "const", "estimate": 1.5}]}
    >>> dm.identity(spec) == dm.identity({"name": "m", "spec": spec, "fit": {"r2": 0.5}})
    True
    """
    if isinstance(spec_or_model, Mapping):
        if "spec" in spec_or_model:
            spec, pointer = spec_or_model["spec"], "/spec"
        else:
            spec, pointer = spec_or_model, ""
    elif hasattr(spec_or_model, "spec"):
        spec, pointer = spec_or_model.spec, ""
    else:
        spec, pointer = spec_or_model, ""
    if not isinstance(spec, Mapping):
        raise ValidationError(
            [(pointer, f"a spec must be a JSON object, not {type(spec).__name__}")]
        )
    # Encoded on its own, so that problems point into `spec_or_model`.
    document = {"dazmodel": _number(float(_ID_DOCUMENT_VERSION)), "spec": _encoded(spec, pointer)}
    return "sha256:" + hashlib.sha256(_dumps(document)).hexdigest()


def set_identity(the_set: Mapping[str, Any], model_ids: Sequence[str]) -> str:
    """The id of a file's `set` (design §5.6): what a model extracted from it cites.

    ``"sha256:"`` and the hex SHA-256 of the canonical form of
    ``{"dazmodel": 1, "models": [<model ids in file order>], "set": {...}}``,
    where the set holds its ``kind``, ``entries``, ``search`` and
    ``incumbent`` as the file has them, absent keys left out.

    A segmented set routes each row by its key alone, so nothing in the id
    depends on an order that routes no row differently (design §5.6, #55):
    its model ids and its ``by`` columns are hashed sorted, as sets; its
    ``routes`` as each route's ``key`` and ``id`` alone, sorted by their
    canonical form, so their order in the file and their annotations do not
    change the id; its ``fallback`` only when it is an id, so ``null`` and no
    fallback are one id. ``selected``, ``full_results`` and unknown keys are
    not hashed, so recording a choice keeps the id.
    """
    body = {k: the_set[k] for k in _SET_HASHED if k in the_set}
    models = list(model_ids)
    if the_set.get("kind") == "segmented":
        models.sort()
        body["by"] = sorted(the_set["by"])
        routes = [{"key": r["key"], "id": r["id"]} for r in the_set["routes"]]
        body["routes"] = sorted(routes, key=canonical)
        if the_set.get("fallback") is not None:
            body["fallback"] = the_set["fallback"]
    document = {"dazmodel": _ID_DOCUMENT_VERSION, "models": models, "set": body}
    return "sha256:" + hashlib.sha256(canonical(document)).hexdigest()
