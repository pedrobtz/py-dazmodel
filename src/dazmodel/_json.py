"""Strict JSON: reading a file, and checking that a value is plain JSON (design §7.3).

Python's `json` keeps the last of two duplicate keys, reads ``NaN`` and
``Infinity``, turns ``1e400`` into infinity and recurses without a bound.
`parse` refuses all of them, by JSON pointer, and `plain` applies the same
rules to a Python object (NumPy scalars and tuples accepted), so a model
built in Python meets the rules of a model read from a file.
"""

import io
import json
import math
import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from dazmodel._errors import ValidationError
from dazmodel._limits import MAX_BYTES, MAX_DEPTH

__all__ = ["dumps", "parse", "plain", "read", "text"]

_INTEGER_LIMIT = 2**53

# A decimal integer this long is past 2^53 (16 digits); longer ones are not converted at
# all, because `int()` refuses more than 4,300 digits with a plain ValueError.
_INTEGER_DIGITS = 20

_BOM = b"\xef\xbb\xbf"

Problem = tuple[str, str]


class _Constant(str):
    """``NaN``, ``Infinity`` or ``-Infinity`` as written in the file."""


class _HugeInteger(str):
    """An integer literal too long to convert."""


class _Duplicated(dict):
    """An object that had a key more than once; the value kept is the last."""

    duplicates: list[str]


def _pairs(pairs: list[tuple[str, Any]]) -> dict:
    out: dict = {}
    duplicates = []
    for key, value in pairs:
        if key in out:
            duplicates.append(key)
        out[key] = value
    if not duplicates:
        return out
    marked = _Duplicated(out)
    marked.duplicates = duplicates
    return marked


def _integer(text: str) -> int | _HugeInteger:
    return int(text) if len(text) <= _INTEGER_DIGITS else _HugeInteger(text)


def text(x: Any) -> str:
    """A string's value as a plain `str`, as JSON writes it and the id hashes it (#54).

    ``str(x)`` is not the value of a `str` subclass that overrides ``__str__``,
    such as a ``(str, Enum)`` member: ``str(Segment.SME)`` is ``'Segment.SME'``
    where ``Segment.SME == 'sme'``. Anything else is ``str(x)``.
    """
    return str.__str__(x) if isinstance(x, str) else str(x)


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _too_deep() -> str:
    return f"nested deeper than {MAX_DEPTH} levels, the reader's limit"


def _integer_problem(n: int) -> str:
    return (
        f"the integer {n} is at or beyond 2^53 in magnitude, where integers stop having "
        "distinct binary64 values"
    )


def _unicode_problem(text: str) -> str | None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        return f"the string has an unpaired surrogate ({text[exc.start]!r}) and is not Unicode text"
    return None


def _plain(x: Any, pointer: str, depth: int, parsed: bool, out: list[Problem]) -> Any:
    if x is None or isinstance(x, bool):
        return x
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, _Constant):
        out.append((pointer, f"{x!s} is not a number in JSON"))
        return None
    if isinstance(x, _HugeInteger):
        digits = len(x.lstrip("-"))
        out.append((pointer, f"the integer of {digits} digits is at or beyond 2^53 in magnitude"))
        return None
    if isinstance(x, str):
        problem = _unicode_problem(x)
        if problem:
            out.append((pointer, problem))
        return text(x)
    if isinstance(x, int | np.integer):
        n = int(x)
        if not -_INTEGER_LIMIT < n < _INTEGER_LIMIT:
            out.append((pointer, _integer_problem(n)))
        return n
    if isinstance(x, float | np.floating):
        f = float(x)
        if math.isnan(f):
            out.append((pointer, "NaN is not a finite number"))
        elif math.isinf(f):
            if parsed:
                out.append((pointer, "the number overflows binary64 (it reads as infinity)"))
            else:
                out.append((pointer, f"{'-' if f < 0 else ''}infinity is not a finite number"))
        return f
    if isinstance(x, Mapping | list | tuple):
        if depth > MAX_DEPTH:
            out.append((pointer, _too_deep()))
            return None
        if isinstance(x, list | tuple):
            return [_plain(v, f"{pointer}/{i}", depth + 1, parsed, out) for i, v in enumerate(x)]
        for key in getattr(x, "duplicates", ()):
            out.append((f"{pointer}/{_escape(key)}", f"duplicate key {key!r}"))
        result = {}
        for key, value in x.items():
            if not isinstance(key, str):
                out.append((pointer, f"the key {key!r} is not a string"))
                continue
            where = f"{pointer}/{_escape(key)}"
            problem = _unicode_problem(key)
            if problem:
                out.append((where, f"the key {problem.removeprefix('the string ')}"))
            result[text(key)] = _plain(value, where, depth + 1, parsed, out)
        return result
    out.append((pointer, f"a {type(x).__name__} is not a JSON value"))
    return None


def plain(obj: Any, pointer: str = "", *, parsed: bool = False, depth: int = 1) -> Any:
    """A fresh copy of `obj` as plain JSON values, or a `ValidationError` listing every problem.

    Dicts with string keys, lists (tuples become lists), strings, finite
    floats, integers below 2^53 in magnitude, booleans and None; NumPy
    scalars become the Python values they hold. Nesting deeper than
    `MAX_DEPTH` is refused at the first container past it, without
    recursing further. `depth` is `obj`'s depth in the file, the root
    counting as 1: 3 for a model entry, 2 for the ``set`` block (#63).
    """
    out: list[Problem] = []
    value = _plain(obj, pointer, depth, parsed, out)
    if out:
        raise ValidationError(out)
    return value


def read(source: Any) -> bytes:
    """The bytes of a file given by path or file object, at most `MAX_BYTES` + 1 of them.

    A text file over a binary buffer is read from the buffer, as `save` writes to it (#62,
    #71); a text stream with none (a `StringIO`) gives its characters as UTF-8.
    """
    if isinstance(source, bytes | bytearray):
        raise TypeError("load takes a path or a file; wrap bytes in io.BytesIO")
    if isinstance(source, str | os.PathLike):
        with open(source, "rb") as f:
            return f.read(MAX_BYTES + 1)
    if hasattr(source, "read"):
        buffer = getattr(source, "buffer", None)
        if isinstance(source, io.TextIOBase) and buffer is not None and hasattr(buffer, "read"):
            # A text file over bytes (`open(path)`): its bytes, as a path gives them, so neither
            # newline translation nor its encoding changes what is measured or parsed (#71).
            return bytes(buffer.read(MAX_BYTES + 1))
        data = source.read(MAX_BYTES + 1)
        if isinstance(data, str):
            # A text file: its characters as UTF-8. An unpaired surrogate is kept as bytes
            # that are not UTF-8, so `parse` refuses it.
            data = data.encode("utf-8", "surrogatepass")
        return bytes(data)
    raise TypeError(f"load takes a path or a file, not a {type(source).__name__}")


def parse(data: bytes) -> Any:
    """The JSON value in `data`, as `plain` values, or a `ValidationError` listing every problem."""
    if len(data) > MAX_BYTES:
        raise ValidationError(
            [("", f"the file is larger than {MAX_BYTES} bytes (64 MiB), the reader's limit")]
        )
    if data.startswith(_BOM):
        raise ValidationError(
            [("", "the file starts with a byte order mark; JSON is UTF-8 without one")]
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError([("", f"not UTF-8: byte {exc.start} ({exc.reason})")]) from None
    try:
        value = json.loads(
            text, object_pairs_hook=_pairs, parse_int=_integer, parse_constant=_Constant
        )
    except RecursionError:
        raise ValidationError([("", _too_deep())]) from None
    except json.JSONDecodeError as exc:
        raise ValidationError(
            [("", f"not JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}")]
        ) from None
    return plain(value, parsed=True)


def dumps(doc: Any) -> bytes:
    """`doc` as `save` writes it: UTF-8, two-space indent, shortest round-trip numbers."""
    return json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
