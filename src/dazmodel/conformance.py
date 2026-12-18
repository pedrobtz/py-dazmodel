"""The conformance runner: score the cases of a conformance directory (design §12).

A conformance directory holds ``files/``, dazmodel/1 files valid or not,
and ``cases/``, one JSON object per case, which `tools/make_conformance.py`
in the repository writes from the oracles of design §12.1. A case names a
file, optionally a model and a prediction to make (with no model, the set's:
its default model, or a segmented set's routes), and what to expect: the
models the file loads (names and ids, in order) and its set id, or the error
that refuses it, and then the prediction (with the name of the model that
scored each row, when the case states it) or the error that refuses it. An
error is its class and, for a `ValidationError`, the JSON pointers of its
problems (all of them, in any order); for an `InputError`, its ``series``
and ``period``.
Numbers agree when ``|got - expected| <= relative * |expected| + absolute``,
the case's ``tolerance`` (1e-12 and 1e-14), plus ``k`` times the case's
Monte Carlo standard error for a simulated ``growth`` target. A prediction's notes are not
compared.

From the command line, with the corpus of a checkout or an sdist::

    python -m dazmodel.conformance [DIRECTORY]

prints each failing case and a count, and exits with 1 if any fails.
DIRECTORY defaults to ``conformance`` in the current directory.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._container import load
from ._errors import DazmodelError, InputError, ValidationError

__all__ = ["Result", "main", "run", "run_case"]


@dataclass(frozen=True)
class Result:
    """The outcome of one case: its name and what did not match, if anything.

    Attributes
    ----------
    case : str
        The case's name, its file name without ``.json``.
    problems : tuple of str
        What differs from the case's expectations; empty when it passes.
    """

    case: str
    problems: tuple[str, ...] = field(default=())

    @property
    def passed(self) -> bool:
        """True when nothing differs from the case's expectations."""
        return not self.problems


def run(directory: Any = "conformance") -> list[Result]:
    """Score every case of a conformance directory, in the order of their names.

    Parameters
    ----------
    directory
        The directory holding ``files/`` and ``cases/``.

    Returns
    -------
    list of Result

    Raises
    ------
    FileNotFoundError
        `directory` has no ``cases/`` directory of cases.
    """
    root = Path(directory)
    cases = sorted((root / "cases").glob("*.json")) if (root / "cases").is_dir() else []
    if not cases:
        raise FileNotFoundError(f"{root} has no cases/ directory of conformance cases")
    return [run_case(root, path) for path in cases]


def run_case(root: Any, path: Any) -> Result:
    """Score one case, read from `path`, its file named relative to `root`.

    Parameters
    ----------
    root
        The conformance directory: the case's ``file`` is relative to it.
    path
        The case's JSON file, usually ``root / "cases" / "<name>.json"``.

    Returns
    -------
    Result
        Named after the case's file, with every difference from what the
        case expects.
    """
    path = Path(path)
    case = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    expect = case["expect"]
    try:
        ms = load(io.BytesIO(_source(Path(root), case["file"])))
    except DazmodelError as exc:
        if "models" in expect:
            problems.append(f"the file is refused: {type(exc).__name__}: {exc}")
        else:
            problems += _error(exc, expect)
        return Result(path.stem, tuple(problems))
    if "models" not in expect:
        problems.append(f"the file loads, where {expect['error']} was expected")
        return Result(path.stem, tuple(problems))
    got = [[m.name, m.id] for m in ms]
    if got != expect["models"]:
        problems.append(f"the models are {got}, not {expect['models']}")
    if "set_id" in expect and ms.id != expect["set_id"]:
        problems.append(f"the set id is {ms.id!r}, not {expect['set_id']!r}")
    if "predict" not in case:
        return Result(path.stem, tuple(problems))
    target = ms[case["model"]] if "model" in case else ms
    ask = case["predict"]
    kwargs = {k: ask[k] for k in ("levels", "what") if k in ask}
    if "history" in ask:
        kwargs["history"] = _arrays(ask["history"])
    try:
        pred = target.predict(_arrays(ask["data"]), **kwargs)
    except DazmodelError as exc:
        if "prediction" in expect:
            problems.append(f"predict refuses: {type(exc).__name__}: {exc}")
        else:
            problems += _error(exc, expect)
        return Result(path.stem, tuple(problems))
    if "prediction" not in expect:
        problems.append(f"predict succeeds, where {expect['error']} was expected")
    else:
        problems += _prediction(pred, expect["prediction"], case["tolerance"])
    if "model" in expect:  # compared only when the case states it (#87, D19)
        got = None if pred.model is None else list(pred.model)
        if got != expect["model"]:
            problems.append(f"the model of each row is {got!r}, not {expect['model']!r}")
    return Result(path.stem, tuple(problems))


def _source(root: Path, file: Any) -> bytes:
    """The file's bytes; ``{"path": ..., "pad_to": n}`` pads it with spaces to n bytes."""
    if isinstance(file, str):
        return (root / file).read_bytes()
    data = (root / file["path"]).read_bytes()
    return data + b" " * (int(file["pad_to"]) - len(data))


# A typed column's type, and whether its values stay a list (null as None) or become floats.
_TYPES = {"number": False, "integer": True, "string": True, "boolean": True}


def _typed(value: Any) -> bool:
    """A typed column, ``{"type": <type>, "values": [...]}``: never a scenario, whose values
    are mappings, nor columns named ``type`` and ``values``, which hold lists."""
    return (
        isinstance(value, Mapping)
        and set(value) == {"type", "values"}
        and isinstance(value["type"], str)
        and isinstance(value["values"], list)
    )


def _arrays(value: Any) -> Any:
    """Lists as float arrays (null as NaN) and mappings of them, as `predict` reads them.

    A list holding a string is a segmented set's key column: it stays a list,
    null in it a missing key (None), as the design's §12 says. A typed column
    (`_typed`) of numbers is a float array too; of integers, strings or booleans
    it is a list of them as written, null in it None.
    """
    if _typed(value):
        if value["type"] not in _TYPES:
            raise ValueError(f"a typed column of an unknown type: {value['type']!r}")
        if _TYPES[value["type"]]:
            return list(value["values"])
        return _arrays(value["values"])
    if isinstance(value, Mapping):
        return {k: _arrays(v) for k, v in value.items()}
    if isinstance(value, list):
        if any(isinstance(v, str) for v in value):
            return list(value)
        return np.array([math.nan if v is None else v for v in value], dtype=np.float64)
    return value


def _error(exc: DazmodelError, expect: Mapping[str, Any]) -> list[str]:
    name = type(exc).__name__
    if "error" not in expect:
        return [f"refused: {name}: {exc}"]
    if name != expect["error"]:
        return [f"{name} ({exc}), where {expect['error']} was expected"]
    out = []
    if "pointers" in expect:
        got = sorted(p for p, _ in exc.problems) if isinstance(exc, ValidationError) else []
        if got != sorted(expect["pointers"]):
            out.append(f"the problems are at {got}, not {sorted(expect['pointers'])}: {exc}")
    if isinstance(exc, InputError):
        for key in ("series", "period"):
            if key in expect and getattr(exc, key) != expect[key]:
                out.append(f"the {key} is {getattr(exc, key)!r}, not {expect[key]!r}: {exc}")
    return out


def _prediction(pred: Any, expect: Mapping[str, Any], tolerance: Mapping[str, Any]) -> list[str]:
    out = []
    relative = float(tolerance.get("relative", 1e-12))
    absolute = float(tolerance.get("absolute", 0.0))
    mc = tolerance.get("monte_carlo")
    k = float(mc["k"]) if mc else 0.0
    if list(pred.levels) != list(expect["levels"]):
        out.append(f"the levels are {list(pred.levels)}, not {expect['levels']}")
        return out
    for key in ("origin", "scenario", "period"):
        got = getattr(pred, key)
        got = list(got) if isinstance(got, tuple) else got
        if got != expect.get(key):
            out.append(f"{key} is {got!r}, not {expect.get(key)!r}")
    out += _numbers("mean", pred.mean, expect["mean"], relative, absolute, k, mc and mc["mean"])
    for key in ("lower", "upper"):
        got = getattr(pred, key)
        if key not in expect:
            if got is not None:
                out.append(f"{key} is given, where no levels were expected")
            continue
        if got is None:
            out.append(f"{key} is missing")
            continue
        out += _numbers(key, got, expect[key], relative, absolute, k, mc and mc[key])
    return out


def _numbers(
    name: str, got: Any, expected: Sequence, relative: float, absolute: float, k: float, se: Any
) -> list[str]:
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(expected, dtype=np.float64)
    if got.shape != want.shape:
        return [f"{name} has shape {got.shape}, not {want.shape}"]
    allowed = relative * np.abs(want) + absolute
    if se:
        allowed = allowed + k * np.asarray(se, dtype=np.float64)
    bad = ~(np.abs(got - want) <= allowed)
    if not bad.any():
        return []
    at = tuple(int(i) for i in np.argwhere(bad)[0])
    return [
        f"{name}{list(at)} is {got[at]!r}, not {want[at]!r} (allowed {allowed[at]:.3g}; "
        f"{int(bad.sum())} of {bad.size} differ)"
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the conformance cases of a directory, as ``python -m dazmodel.conformance``.

    Prints each failing case with its problems, then how many pass.

    Parameters
    ----------
    argv
        The command-line arguments, without the program name: an optional
        directory, ``conformance`` by default. None reads ``sys.argv``.

    Returns
    -------
    int
        0 when every case passes; 1 when a case fails or the directory has
        no cases.
    """
    parser = argparse.ArgumentParser(
        prog="python -m dazmodel.conformance",
        description="Score dazmodel's conformance cases (design §12).",
    )
    parser.add_argument(
        "directory",
        nargs="?",
        default="conformance",
        help="the directory of files/ and cases/ (default: ./conformance)",
    )
    args = parser.parse_args(argv)
    try:
        results = run(args.directory)
    except FileNotFoundError as exc:
        print(f"python -m dazmodel.conformance: error: {exc}", file=sys.stderr)
        return 1
    failed = [r for r in results if not r.passed]
    for r in failed:
        print(f"FAIL {r.case}")
        for problem in r.problems:
            print(f"  {problem}")
    print(f"{len(results) - len(failed)} of {len(results)} conformance cases pass")
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover - run as python -m dazmodel.conformance
    sys.exit(main())
