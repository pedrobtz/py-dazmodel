"""`Model`, `ModelSet` and `load`: the file of design §5 as frozen objects (design §9).

Loading is validating. Every way into a `Model` or a `ModelSet` (`load`,
`from_dict`, the constructors) applies the same rules: plain JSON values
(`_json.plain`), the published schema (`_schema.problems`) and the checks a
schema cannot state (`_semantic_problems`). All problems found are raised
together in one `ValidationError`.

`Model.predict` scores a model (`_predict`), and every way in rescores a
model's `checks` with it (`_check_problems`, design §8.6) once the model has
no other problem. A `ModelSet` gives a model by position, name or id prefix,
its `default` model, and a new set from `select` and `add` (design §9, D15).
A segmented set (`segmented`, design §5.6, D17) routes each row to its
model instead (`_segmented`).
"""

import codecs
import datetime
import io
import math
import operator
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Self, SupportsIndex, overload

from dazmodel import (
    _corrections,
    _equation,
    _estimates,
    _inputs,
    _json,
    _periods,
    _predict,
    _schema,
    _segmented,
    _state,
)
from dazmodel._errors import AmbiguousModelError, InputError, UnsupportedError, ValidationError
from dazmodel._ids import canonical, identity, set_identity
from dazmodel._limits import CHECK, MAX_BYTES, MAX_MODELS, MAX_RESCORED, SYMMETRY
from dazmodel._prediction import Prediction
from dazmodel._transforms import Chain

__all__ = ["Model", "ModelSet", "load", "segmented"]

_FORMAT = "dazmodel/1"
_VERSION = re.compile(r"dazmodel/([0-9]+)")

# The parts of an entry that are not annotations (design §5.2).
_PARTS = ("name", "id", "spec", "state")

# What starts an id, and so a key that `ModelSet` reads as an id prefix (design §9).
_ID_PREFIX = "sha256:"

# Where a model entry and the set block sit in a file, the root counting as 1: the constructors
# count nesting from there, as `load` does (design §7.3, #63).
_ENTRY_DEPTH = 3
_SET_DEPTH = 2

# The name of the one scenario a time-series check holds, in messages (design §8.6).
_CHECK_SCENARIO = "check"


Problem = tuple[str, str]


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _freeze(x: Any) -> Any:
    if isinstance(x, dict):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    return x


def _thaw(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: _thaw(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return [_thaw(v) for v in x]
    return x


def _count(n: int, word: str, plural: str | None = None) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {plural or word + 's'}"


# --- what a schema cannot state ---------------------------------------------------------------


def _period_problems(value: Any, frequency: str, pointer: str) -> list[Problem]:
    if isinstance(value, str) and _periods.ordinal(value, frequency) is None:
        example = _periods.EXAMPLES[frequency]
        return [
            (pointer, f"{value!r} is not a period of frequency {frequency!r}, such as {example}")
        ]
    return []


def _symmetry_problems(matrix: list, where: str) -> list[Problem]:
    """Each pair of entries across the diagonal that differ by more than `SYMMETRY` (§5.3).

    The difference is measured against sqrt(|Σii Σjj|), so in correlation units,
    whatever the scale of each coefficient. Positive semi-definiteness is not
    checked (§5.3 says why); `predict` refuses a negative variance.
    """
    out: list[Problem] = []
    n = len(matrix)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = matrix[i][j], matrix[j][i]
            scale = math.sqrt(abs(matrix[i][i]) * abs(matrix[j][j]))
            if abs(a - b) > SYMMETRY * scale:
                out.append(
                    (
                        f"{where}/{i}/{j}",
                        f"is {a!r}, but {where}/{j}/{i} is {b!r}: the covariance matrix is "
                        f"not symmetric (to {SYMMETRY:g} of sqrt(|Σii Σjj|), §5.3)",
                    )
                )
    return out


def _correction_problems(spec: Mapping[str, Any], base: str) -> list[Problem]:
    """The stated ``time.correction`` is the one §8.4 assigns to the target chain."""
    chain = spec["target"].get("chain", [])
    time = spec["time"]
    text = str(Chain(chain)) or "(empty)"
    expected = _corrections.assigned(chain)
    if expected is None:
        return [
            (
                f"{base}/target/chain",
                f"§8.4 assigns no correction to the target chain {text!r}: "
                + _corrections.described(),
            )
        ]
    stated = time["correction"]
    if stated != expected:
        return [
            (
                f"{base}/time/correction",
                f"is {stated!r}, but §8.4 assigns {expected!r} to the target chain {text!r}",
            )
        ]
    kind = _corrections.smearing_kind(chain)
    if kind is not None and kind not in time["smearing"]:
        reason = (
            "a log target smears by one stored factor, {'factor': f} (§8.4, §14)"
            if kind == "factor"
            else "a boxcox target smears over the stored residuals, {'residuals': [...]}: "
            "a factor applies to a log only (§8.4)"
        )
        return [(f"{base}/time/smearing", reason)]
    if stated in ("closed_form", "quadrature", "simulation") and not isinstance(
        spec.get("uncertainty"), Mapping
    ):
        return [
            (
                f"{base}/time/correction",
                f"{stated!r} integrates over the model-scale standard error, so "
                "spec.uncertainty must be an object, not null or absent (§8.4)",
            )
        ]
    return []


# The card's date form, matched whole: the schema's `$` lets "2026-12-18\n" through (#110).
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _card_problems(card: Any, base: str, found: _schema.Found) -> list[Problem]:
    """The card's dates name days of the calendar: the schema's pattern allows 2026-02-30.

    A day is one of the proleptic Gregorian calendar from year 1, so 0000-01-01,
    which RFC 3339 allows, is refused (D23, #110).
    """
    approval = card.get("approval") if isinstance(card, Mapping) else None
    dates = (
        ("review_date", card.get("review_date") if isinstance(card, Mapping) else None),
        ("approval/date", approval.get("date") if isinstance(approval, Mapping) else None),
    )
    out: list[Problem] = []
    for key, value in dates:
        where = f"{base}/card/{key}"
        if not isinstance(value, str) or where in found:
            continue
        if not _DATE.fullmatch(value):
            out.append((where, f"{value!r} is not a date of the form YYYY-MM-DD (§5.5)"))
        else:
            try:
                datetime.date.fromisoformat(value)
            except ValueError:
                out.append((where, f"{value!r} is not a day of the calendar (§5.5)"))
    return out


def _model_problems(entry: Any, base: str, found: _schema.Found) -> list[Problem]:
    """The checks of one model entry that its schema cannot state (design §7.3).

    `found` indexes the schema's problems: the id is compared only when the spec
    and the id passed the schema, since the hash of a broken spec says nothing.
    """
    if not isinstance(entry, Mapping):
        return []
    out = _card_problems(entry.get("card"), base, found)
    if not isinstance(entry.get("spec"), Mapping):
        return out
    spec = entry["spec"]
    checkable = f"{base}/spec" not in found and f"{base}/id" not in found
    if checkable and isinstance(entry.get("id"), str):
        expected = identity(spec)
        if entry["id"] != expected:
            out.append((f"{base}/id", f"does not match the spec, whose id is {expected}"))

    terms = spec.get("terms")
    terms = terms if isinstance(terms, list) else []
    seen: dict[str, int] = {}
    for k, term in enumerate(terms):
        name = term.get("name") if isinstance(term, Mapping) else None
        if not isinstance(name, str):
            continue
        if name in seen:
            out.append(
                (
                    f"{base}/spec/terms/{k}/name",
                    f"the term name {name!r} is already used by {base}/spec/terms/{seen[name]}",
                )
            )
        else:
            seen[name] = k

    # With time, the target is projected: a term on it would read the caller's path of the
    # target, not the projection, so it is refused until a lagged target is scored (§5.3).
    target = spec.get("target")
    own = target.get("series") if isinstance(target, Mapping) else None
    if isinstance(spec.get("time"), Mapping) and isinstance(own, str):
        for k, term in enumerate(terms):
            if isinstance(term, Mapping) and term.get("series") == own:
                out.append(
                    (
                        f"{base}/spec/terms/{k}/series",
                        f"{own!r} is the target's series: a model with spec.time projects it, "
                        "and no term reads it, lagged or not (§5.3)",
                    )
                )

    uncertainty = spec.get("uncertainty")
    covariance = uncertainty.get("covariance") if isinstance(uncertainty, Mapping) else None
    matrix = covariance.get("matrix") if isinstance(covariance, Mapping) else None
    if isinstance(matrix, list) and terms:
        where = f"{base}/spec/uncertainty/covariance/matrix"
        n = len(terms)
        if len(matrix) != n:
            out.append(
                (where, f"has {_count(len(matrix), 'row')}; the spec has {_count(n, 'term')}")
            )
        for r, row in enumerate(matrix):
            if isinstance(row, list) and len(row) != n:
                out.append(
                    (
                        f"{where}/{r}",
                        f"has {_count(len(row), 'entry', 'entries')}; the spec has {_count(n, 'term')}",
                    )
                )
        if where not in found and where not in _schema.Found(out):
            out += _symmetry_problems(matrix, where)

    time = spec.get("time")
    if isinstance(time, Mapping) and not (
        f"{base}/spec/time" in found or f"{base}/spec/target" in found
    ):
        out += _correction_problems(spec, f"{base}/spec")
    frequency = time.get("frequency") if isinstance(time, Mapping) else None
    # A string first: the schema refuses an array or object here, which a lookup cannot hash.
    if isinstance(frequency, str) and frequency in _periods.PATTERNS:
        for k, term in enumerate(terms):
            if isinstance(term, Mapping) and term.get("type") == "trend":
                out += _period_problems(
                    term.get("start"), frequency, f"{base}/spec/terms/{k}/start"
                )
        state = entry.get("state")
        if isinstance(state, Mapping):
            out += _period_problems(state.get("origin"), frequency, f"{base}/state/origin")
        origin = state.get("origin") if isinstance(state, Mapping) else None
        checks = entry.get("checks")
        for k, check in enumerate(checks if isinstance(checks, list) else []):
            if not isinstance(check, Mapping):
                continue
            where = f"{base}/checks/{k}/origin"
            wrong = _period_problems(check.get("origin"), frequency, where)
            out += wrong
            assumed = check.get("origin")
            if (
                not wrong
                and isinstance(assumed, str)
                and isinstance(origin, str)
                and _periods.ordinal(assumed, frequency) != _periods.ordinal(origin, frequency)
            ):
                out.append(
                    (
                        where,
                        f"is {assumed!r}, but the state's origin is {origin!r}: a check is "
                        "rescored from the file's state, so it assumes that origin (§8.6)",
                    )
                )
    return out


def _term_problems(
    spec: Mapping[str, Any],
    state: Any,
    base: str,
    find: Callable[[str], tuple[Any, Any] | None],
    missing: str,
) -> list[Problem]:
    """The rules of a spec's ``model`` terms, which name other models by id (design §5.3, D26).

    `find` gives the spec and state of the model of an id, or None when there is
    none (`missing` says so); a spec of None is one with problems of its own.
    """
    terms = [(k, t["model"]) for k, t in enumerate(spec["terms"]) if t["type"] == "model"]
    if not terms:
        return []
    out: list[Problem] = []
    if isinstance(spec.get("uncertainty"), Mapping):
        out.append(
            (
                f"{base}/spec/uncertainty",
                "a model with model terms has no uncertainty: its intervals would need the "
                "covariance between those models' errors, which the file does not hold (§5.3)",
            )
        )
    frequency = (spec.get("time") or {}).get("frequency")
    for k, model_id in terms:
        where = f"{base}/spec/terms/{k}/model"
        found = find(model_id)
        if found is None:
            out.append((where, missing))
            continue
        read, read_state = found
        if read is None:
            continue
        if any(t["type"] == "model" for t in read["terms"]):
            out.append(
                (where, "that model has model terms itself: a model term reads one that has none")
            )
        its = (read.get("time") or {}).get("frequency")
        if its != frequency:
            has = [f"frequency {f!r}" if f else "no time layer" for f in (its, frequency)]
            out.append(
                (where, f"that model has {has[0]} and this one {has[1]}: both have the same (§5.3)")
            )
        elif frequency is not None:
            origins = [s["origin"] for s in (read_state, state)]
            if len({_periods.ordinal(o, frequency) for o in origins}) > 1:
                out.append(
                    (
                        where,
                        f"that model's origin is {origins[0]!r} and this one's {origins[1]!r}: "
                        "both project from the same origin (§5.3)",
                    )
                )
            own = spec["target"]["series"]
            if any(t.get("series") == own for t in read["terms"]):
                out.append(
                    (
                        where,
                        f"that model reads {own!r}, this model's target: a model with spec.time "
                        "projects its target, and no term reads it (§5.3)",
                    )
                )
    return out


def _read_ids(spec: Any) -> list[str]:
    """The ids a valid spec's ``model`` terms name, each once, in `terms` order."""
    return list(dict.fromkeys(t["model"] for t in spec["terms"] if t["type"] == "model"))


def _name_problems(names: Sequence[Any]) -> list[Problem]:
    out: list[Problem] = []
    seen: dict[str, int] = {}
    for i, name in enumerate(names):
        if not isinstance(name, str):
            continue
        if name in seen:
            out.append(
                (f"/models/{i}/name", f"the name {name!r} is already used by /models/{seen[name]}")
            )
        else:
            seen[name] = i
    return out


def _id_problems(ids: Sequence[Any], names: Sequence[Any]) -> list[Problem]:
    """One model per id in a file (design §5.6): `set.entries` and lookup are keyed by id."""
    out: list[Problem] = []
    seen: dict[str, int] = {}
    for i, model_id in enumerate(ids):
        if not isinstance(model_id, str):
            continue
        if model_id in seen:
            j = seen[model_id]
            out.append(
                (
                    f"/models/{i}/id",
                    f"the id {model_id} is already that of /models/{j} ({names[j]!r}): two "
                    "models of one spec are one model, and a file holds each once (§5.6)",
                )
            )
        else:
            seen[model_id] = i
    return out


def _number(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def _rescored(model: "Model", data: Mapping[str, Any]) -> tuple[int, str]:
    """The most values rescoring a check allocates at once, and what they are (§7.3, #66).

    A model with members scores each on the check's input, so theirs are summed.

    The rows (or periods) are the check's, as `_inputs.columns` counts them: the
    series the terms read, or every column when they read none. Each product is
    one array `predict` builds: the term matrix, rows by terms; a simulation's
    draws by periods; a Box-Cox smearing's residuals by periods; the quadrature's
    40 nodes by periods; and the linear part of a tail of two or more differences,
    periods by periods, which an integrating correction needs (#65).
    """
    spec = model.spec
    terms = spec["terms"]
    read = set(_inputs.series_of(model))
    columns = [v for k, v in data.items() if k in read] if read else list(data.values())
    rows = max((len(v) if isinstance(v, list | tuple) else 1 for v in columns), default=1)
    time = spec.get("time")
    unit = "periods" if time is not None else "rows"
    products = [(rows * len(terms), f"the check's {rows} {unit} of {len(terms)} terms are")]
    if time is not None:
        correction = time["correction"]
        if correction == "simulation":
            draws = int(time["draws"])
            products.append((draws * rows, f"the check simulates {draws} draws of {rows} periods,"))
        elif correction == "smearing" and "residuals" in time["smearing"]:
            e = len(time["smearing"]["residuals"])
            products.append((e * rows, f"the check smears {e} residuals over {rows} periods,"))
        elif correction == "quadrature":
            n = len(_corrections.NODES)
            products.append(
                (n * rows, f"the check integrates {n} nodes at each of {rows} periods,")
            )
        if correction in ("closed_form", "quadrature"):
            differences = len(_corrections.split(Chain(spec["target"].get("chain", ())))[1])
            if differences > 1:
                products.append(
                    (
                        rows * rows,
                        f"the check integrates {rows} periods through {differences} differences, "
                        f"{rows} by {rows},",
                    )
                )
    if model.members:
        # The rows are this model's: a member that reads no series is scored on all of them.
        on = {k: v for k, v in data.items() if k in read} or data
        total = sum(_rescored(m, on)[0] for m in model.members)
        products.append((total, f"the check's {_count(len(model.members), 'member model')} take"))
    return max(products, key=lambda p: p[0])


def _check_problems(model: "Model", base: str) -> list[Problem]:
    """Each of `model`'s checks rescored with `predict` (design §8.6).

    Without a time layer a check's ``input`` is `predict`'s data; with one it
    is a single scenario, scored from the model's own ``state`` (whose
    origin the check names, as `_model_problems` has made sure). The mean is
    compared with the stored one value by value, to `CHECK` times
    max(1, |stored|).
    """
    checks = model.checks
    if not checks:
        return []
    name = model.name
    ar = [m.name for m in (model, *model.members) if m.spec.get("errors") is not None]
    if ar:
        name = ar[0]
        return [
            (
                f"{base}/checks",
                f"model {name!r} has AR errors (spec.errors), which this "
                "dazmodel does not score yet: this model needs a newer dazmodel to rescore its checks (§8.6)",
            )
        ]
    out: list[Problem] = []
    for k, check in enumerate(checks):
        where = f"{base}/checks/{k}"
        data = _thaw(check["input"])
        values, what = _rescored(model, data)
        if values > MAX_RESCORED:
            out.append(
                (
                    f"{where}/input",
                    f"model {name!r}: {what} {values} values; a reader rescores at most "
                    f"{MAX_RESCORED} (§7.3)",
                )
            )
            continue  # refused before anything is built: memory grows with the product
        if model.state is not None:
            data = {_CHECK_SCENARIO: data}
        try:
            got = model.predict(data, levels=()).mean
        except InputError as exc:  # the schema makes input a mapping: no TypeError (#49)
            at = f"{where}/input" if exc.series else where
            out.append((at, f"model {name!r}: the check cannot be rescored: {exc}"))
            continue
        stored = check["mean"]
        values = list(stored) if isinstance(stored, tuple) else [stored]
        if len(values) != len(got):
            out.append(
                (
                    f"{where}/mean",
                    f"model {name!r}: has {_count(len(values), 'value')}, but the input gives "
                    f"{_count(len(got), 'row')}",
                )
            )
            continue
        bad = [
            j
            for j, (g, v) in enumerate(zip(got.tolist(), values, strict=True))
            if not abs(g - v) <= CHECK * max(1.0, abs(v))
        ]
        if not bad:
            continue
        j = bad[0]
        at = f"{where}/mean/{j}" if isinstance(stored, tuple) else f"{where}/mean"
        more = f"; {len(bad)} of {len(values)} values differ" if len(bad) > 1 else ""
        out.append(
            (
                at,
                f"model {name!r}: rescores to {got[j].item()!r}, not {values[j]!r}: they "
                f"differ by {abs(got[j].item() - values[j]):.3g}, more than {CHECK:g} times "
                f"max(1, |mean|) (§8.6){more}",
            )
        )
    return out


def _set_problems(the_set: Any, ids: set[str]) -> list[Problem]:
    """`set.entries` and `set.selected` name models of the file (design §5.6)."""
    out: list[Problem] = []
    if not isinstance(the_set, Mapping):
        return out
    entries = the_set.get("entries")
    if isinstance(entries, Mapping):
        for key in entries:
            if key not in ids:
                out.append((f"/set/entries/{_escape(key)}", "no model of the file has this id"))
    selected = the_set.get("selected")
    chosen = selected.get("id") if isinstance(selected, Mapping) else None
    if isinstance(chosen, str) and chosen not in ids:
        out.append(("/set/selected/id", "no model of the file has this id"))
    return out


def _entry_problems(entry: Any, base: str) -> list[Problem]:
    found = _schema.problems(entry, "#/$defs/model", base)
    return found + _model_problems(entry, base, _schema.Found(found))


def _document_problems(doc: Any) -> list[Problem]:
    found = _schema.problems(doc)
    if not isinstance(doc, Mapping):
        return found
    models = doc.get("models")
    models = models if isinstance(models, list) else []
    out = list(found)
    index = _schema.Found(found)  # once: asked once per model (#67)
    for i, entry in enumerate(models):
        out += _model_problems(entry, f"/models/{i}", index)
    names = [m.get("name") if isinstance(m, Mapping) else None for m in models]
    out += _name_problems(names)
    # Only ids that are right for their spec: a wrong one has its own problem.
    wrong = _schema.Found(out)
    ids = [
        m.get("id") if isinstance(m, Mapping) and f"/models/{i}/id" not in wrong else None
        for i, m in enumerate(models)
    ]
    out += _id_problems(ids, names)
    ids = {m["id"] for m in models if isinstance(m, Mapping) and isinstance(m.get("id"), str)}
    out += _set_problems(doc.get("set"), ids)
    in_order = [m.get("id") if isinstance(m, Mapping) else None for m in models]
    # The model terms, once each spec and state is known to be right by itself (§5.3).
    wrong = _schema.Found(out)
    by_id: dict[str, tuple[Any, Any]] = {}
    sound = []
    for i, m in enumerate(models):
        here = f"/models/{i}"
        ok = not any(f"{here}/{part}" in wrong for part in ("spec", "state"))
        ok = ok and isinstance(m, Mapping)
        if ok:
            sound.append((i, m))
        if isinstance(m, Mapping) and isinstance(m.get("id"), str):
            by_id.setdefault(m["id"], (m["spec"], m.get("state")) if ok else (None, None))
    read: set[str] = set()
    for i, m in sound:
        read.update(_read_ids(m["spec"]))
        out += _term_problems(m["spec"], m.get("state"), f"/models/{i}", by_id.get, _NOT_IN_FILE)
    out += _segmented.problems(doc.get("set"), in_order, found, read)
    return list(dict.fromkeys(out))


_NOT_IN_FILE = "no model of the file has this id"


def _today() -> str:
    """The date `ModelSet.select` records when it is given none, as ISO 8601."""
    return datetime.date.today().isoformat()


def _refuse_newer(doc: Any) -> None:
    """A file of a later major version is not read at all (design §7.2)."""
    if not isinstance(doc, Mapping) or not isinstance(doc.get("schema"), str):
        return
    match = _VERSION.fullmatch(doc["schema"])
    if match and int(match.group(1)) > 1:
        raise UnsupportedError(
            f"this file is {doc['schema']}; this dazmodel reads {_FORMAT}, "
            "so the file needs a newer dazmodel"
        )


# --- Model ------------------------------------------------------------------------------------


class Model:
    """One fitted model: frozen, valid, and identified by the hash of its `spec`.

    Built from its parts, which are validated and copied; the id is
    computed (design §7.1). A model read from a file comes from
    `Model.from_dict`, `ModelSet.from_dict` or `load` instead.

    Parameters
    ----------
    name
        The model's name, unique within a file (design §5.2).
    spec
        Everything that changes a prediction (design §5.3): ``kind``,
        ``target``, ``terms`` and the optional ``link``, ``errors``,
        ``uncertainty`` and ``time``.
    state
        The time-series jump-off (design §5.4): ``origin``, ``gap`` and
        ``anchor``. Required when `spec` has ``time``, refused otherwise.
    inputs, fit, provenance, card, checks
        The annotations of design §5.5. None leaves one out.
    members
        The models whose predictions the spec's ``model`` terms read (design
        §5.3, §8.8), found by id; a `ModelSet` will do. Others are ignored.

    Attributes
    ----------
    name : str
    id : str
        ``"sha256:"`` and 64 hex digits, ``identity(spec)``.
    spec : Mapping
        Read-only: nested mappings, and tuples for JSON arrays.
    state : Mapping or None
    inputs, fit, provenance, card, checks : Mapping, tuple or None
        Each annotation, or None when the model has none.
    members : tuple of Model
        The models the ``model`` terms read, in term order.
    annotations : Mapping
        Every key of the entry other than ``name``, ``id``, ``spec`` and
        ``state``, unknown ones included (they are kept and saved).

    Raises
    ------
    ValidationError
        Listing every problem, by JSON pointer into the model entry
        (``/spec/terms/0/estimate``): values that are not finite JSON, the
        schema's rules and the checks of design §7.3. A model with no
        other problem then has each of its `checks` rescored with
        `predict` (design §8.6); one that does not reproduce its mean to
        1e-10 is a problem at ``/checks/<k>/mean``.

    Examples
    --------
    >>> import dazmodel as dm
    >>> m = dm.Model("churn", {"kind": "linear", "target": {"series": "churned"},
    ...                        "link": "logit",
    ...                        "terms": [{"name": "const", "type": "const", "estimate": -1.12},
    ...                                  {"name": "tenure", "type": "series",
    ...                                   "series": "tenure", "estimate": -0.034}],
    ...                        "uncertainty": None})
    >>> m.id
    'sha256:a93c5d9a51dd8e338d94b84f02205263454d796671c277149c67657624dc1d04'
    >>> m.spec["terms"][1]["estimate"]
    -0.034
    """

    __slots__ = ("_annotations", "_id", "_key", "_members", "_name", "_set_id", "_spec", "_state")

    def __init__(
        self,
        name: str,
        spec: Mapping[str, Any],
        state: Mapping[str, Any] | None = None,
        *,
        inputs: Mapping[str, Any] | None = None,
        fit: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        card: Mapping[str, Any] | None = None,
        checks: Sequence[Mapping[str, Any]] | None = None,
        members: Iterable["Model"] = (),
    ) -> None:
        entry: dict[str, Any] = {"name": name, "spec": spec}
        annotations = {
            "state": state,
            "inputs": inputs,
            "fit": fit,
            "provenance": provenance,
            "card": card,
            "checks": checks,
        }
        entry.update({k: v for k, v in annotations.items() if v is not None})
        entry = _json.plain(entry, depth=_ENTRY_DEPTH)
        if isinstance(entry["spec"], Mapping):
            entry["id"] = identity(entry["spec"])
        problems = _entry_problems(entry, "")
        if "id" not in entry:  # not computable: the spec's own problem says why
            problems = [(p, m) for p, m in problems if p != "/id"]
        if problems:
            raise ValidationError(problems)
        self._set(_schema.shaped(entry, "#/$defs/model"))
        self._read(members)

    def _set(self, entry: dict[str, Any]) -> None:
        put = object.__setattr__
        put(self, "_name", entry["name"])
        put(self, "_id", entry["id"])
        put(self, "_spec", _freeze(entry["spec"]))
        put(self, "_state", _freeze(entry["state"]) if "state" in entry else None)
        put(self, "_annotations", _freeze({k: v for k, v in entry.items() if k not in _PARTS}))
        put(self, "_key", None)
        put(self, "_set_id", None)
        put(self, "_members", ())

    def _read(self, given: Iterable["Model"]) -> None:
        """Take the models this one's terms read from `given`, then check the terms and `checks`."""
        by_id: dict[str, Model] = {}
        problems: list[Problem] = []
        for i, model in enumerate(given):
            if not isinstance(model, Model):
                raise TypeError(f"members[{i}] is a {type(model).__name__}, not a Model")
            if by_id.setdefault(model.id, model) != model:
                problems.append(("", f"members has two different models of the id {model.id}"))
        problems += self._term_problems(
            by_id, "", "no model of this id is given: pass it in members, or read the whole file"
        )
        if not problems:
            self._bind(by_id)
            problems = _check_problems(self, "")
        if problems:
            raise ValidationError(problems)

    def _term_problems(
        self, by_id: Mapping[str, "Model"], base: str, missing: str
    ) -> list[Problem]:
        def find(model_id: str) -> tuple[Any, Any] | None:
            model = by_id.get(model_id)
            return None if model is None else (model.spec, model.state)

        return _term_problems(self.spec, self.state, base, find, missing)

    def _bind(self, by_id: Mapping[str, "Model"]) -> None:
        """Hold the models the terms read, each from `by_id`; only on a model being built."""
        members = tuple(by_id[i] for i in _read_ids(self._spec))
        object.__setattr__(self, "_members", members)
        object.__setattr__(self, "_key", None)

    def _copy(self) -> Self:
        model = object.__new__(type(self))
        for slot in Model.__slots__:
            object.__setattr__(model, slot, getattr(self, slot))
        return model

    def _in_set(self, set_id: str | None) -> Self:
        """This model as a member of the set whose id is `set_id`, which `save` cites (§5.6)."""
        if set_id == self._set_id:
            return self
        model = self._copy()
        object.__setattr__(model, "_set_id", set_id)
        object.__setattr__(model, "_members", tuple(m._in_set(set_id) for m in self._members))
        return model

    @classmethod
    def _shaped(cls, entry: dict[str, Any]) -> Self:
        """A model from an entry already validated and laid out by `_schema.shaped`."""
        model = object.__new__(cls)
        model._set(entry)
        return model

    @classmethod
    def from_dict(cls, entry: Mapping[str, Any], *, members: Iterable["Model"] = ()) -> Self:
        """A model from its entry in a file: ``name``, ``id``, ``spec``, ``state`` and annotations.

        Parameters
        ----------
        entry
            One element of a file's ``models``. Its ``id`` must be
            ``identity(spec)``.
        members
            The models its ``model`` terms read, as for the constructor.

        Returns
        -------
        Model

        Raises
        ------
        ValidationError
            Listing every problem, by JSON pointer into `entry`, a check
            that does not rescore included.
        """
        entry = _json.plain(entry, depth=_ENTRY_DEPTH)
        problems = _entry_problems(entry, "")
        if problems:
            raise ValidationError(problems)
        model = cls._shaped(_schema.shaped(entry, "#/$defs/model"))
        model._read(members)
        return model

    @property
    def name(self) -> str:
        """The model's name, unique within a file (design §5.2)."""
        return self._name

    @property
    def id(self) -> str:
        """``"sha256:"`` and 64 hex digits: ``identity(spec)``, the hash of `spec` alone (design §7.1)."""
        return self._id

    @property
    def spec(self) -> Mapping[str, Any]:
        """Everything that changes a prediction (design §5.3), read-only: nested mappings, tuples for arrays."""
        return self._spec

    @property
    def state(self) -> Mapping[str, Any] | None:
        """The time-series jump-off (design §5.4): ``origin``, ``gap`` and ``anchor``; None without a time layer."""
        return self._state

    @property
    def annotations(self) -> Mapping[str, Any]:
        """Every key of the entry other than ``name``, ``id``, ``spec`` and ``state``, unknown ones included."""
        return self._annotations

    @property
    def inputs(self) -> Mapping[str, Any] | None:
        """Each series' unit, fitted range and expected sign (design §5.5), or None."""
        return self._annotations.get("inputs")

    @property
    def fit(self) -> Mapping[str, Any] | None:
        """The estimator, sample and fit statistics (design §5.5), or None."""
        return self._annotations.get("fit")

    @property
    def provenance(self) -> Mapping[str, Any] | None:
        """Where the model came from: its producer, data and set (design §5.5), or None."""
        return self._annotations.get("provenance")

    @property
    def card(self) -> Mapping[str, Any] | None:
        """The model card (design §5.5, D23), or None.

        ``purpose`` and ``owner`` are strings, ``limitations`` a tuple of
        strings, ``approval`` a mapping of ``reviewer`` and ``date``, and
        ``review_date`` an ISO date (``"2027-06-30"``); every key is
        optional, and any other key is kept, unread. The card is an
        annotation: it is outside the id, so editing it keeps the model's id.
        """
        return self._annotations.get("card")

    @property
    def checks(self) -> tuple | None:
        """Stored predictions the model must reproduce, rescored on loading (design §8.6), or None."""
        return self._annotations.get("checks")

    @property
    def members(self) -> tuple["Model", ...]:
        """The models whose predictions this one's ``model`` terms read, in term order (design §8.8).

        Empty for a model without such terms.
        """
        return self._members

    @property
    def coefficients(self) -> Mapping[str, float]:
        """Each term's estimate by the term's name, in ``spec.terms`` order (design §9).

        A read-only mapping of floats, on the scale of the inputs the caller
        passes (design §5.3): ``m.coefficients["d_unemp"]``.
        """
        return MappingProxyType({t["name"]: float(t["estimate"]) for t in self._spec["terms"]})

    def estimates(self, level: float = 0.95) -> list[dict[str, Any]]:
        """The coefficient table, from the file alone: one row per term (design §9).

        Each row has ``term``, ``estimate``, ``std_error`` (the square root of
        the stored covariance's diagonal, on the input scale), ``statistic``
        (estimate / std_error), ``p_value`` (two-sided, under
        ``uncertainty.dist``: Student t with ``df``, or the normal) and
        ``conf_low`` and ``conf_high`` (estimate ± q · std_error, q as the
        intervals of `predict` take it at `level`), in ``spec.terms`` order.
        For a statsmodels fit these are its ``params``, ``bse``,
        ``tvalues``, ``pvalues`` and ``conf_int(1 - level)``. Plain values,
        so ``pandas.DataFrame(m.estimates())`` is the frame.

        A term whose variance is 0 has a std_error of 0.0, no statistic or
        p-value (None) and an interval that is its estimate; one whose
        variance is negative (the file's covariance is not checked to be
        positive semi-definite) has None for all five. Without
        ``uncertainty`` (a scikit-learn model) every column but the estimate
        is None.

        Parameters
        ----------
        level
            The confidence intervals' level, a binary64 number strictly
            between 0 and 1, as `predict` takes one.

        Returns
        -------
        list of dict

        Raises
        ------
        InputError
            When `level` is not such a level, as `predict` refuses it.

        Examples
        --------
        >>> import dazmodel as dm
        >>> unc = {"covariance": {"type": "nonrobust", "matrix": [[0.04]]}, "dist": "normal"}
        >>> m = dm.Model("y", {"kind": "linear", "target": {"series": "y"},
        ...                    "terms": [{"name": "const", "type": "const", "estimate": 0.5}],
        ...                    "uncertainty": unc})
        >>> row = m.estimates()[0]
        >>> row["std_error"], row["statistic"], round(row["p_value"], 6)
        (0.2, 2.5, 0.012419)
        """
        return _estimates.estimates(self._spec, level)

    def equation(self, *, latex: bool = False) -> str:
        """The model's linear predictor written as an equation (design §8.2, §9).

        The target on the model's scale (through its chain, or the link of its
        mean) equals the sum of each estimate times its term, in ``spec``
        order. The error, the anchoring and the correction back to the
        target's levels are not written: the file holds them.

        Parameters
        ----------
        latex
            False for text, whose numbers are the file's in shortest
            round-trip form and whose operations are written as functions
            named and parametrised as their text form (design §6), each
            series read at ``[t]`` or ``[t-<lag>]`` with a time layer. True
            for the same equation in LaTeX math, without delimiters.

        Returns
        -------
        str

        Examples
        --------
        >>> import dazmodel as dm
        >>> m = dm.Model("churn", {"kind": "linear", "target": {"series": "churned"},
        ...                        "link": "logit",
        ...                        "terms": [{"name": "const", "type": "const", "estimate": -1.12},
        ...                                  {"name": "tenure", "type": "series",
        ...                                   "series": "tenure", "estimate": -0.034}],
        ...                        "uncertainty": None})
        >>> m.equation()
        'logit(E[churned]) = -1.12 - 0.034*tenure'
        >>> m.equation(latex=True)
        '\\\\operatorname{logit}(\\\\mathrm{E}[\\\\text{churned}]) = -1.12 - 0.034\\\\,\\\\text{tenure}'
        """
        return _equation.equation(self._spec, latex=latex)

    def predict(
        self, data: Any, *, levels: Any = None, history: Any = None, what: str = "mean"
    ) -> Prediction:
        """Score the model on `data` (design §8).

        Without a time layer each row is scored on its own: every ``series``
        term reads its column, through its chain; the linear predictor η is
        the sum of estimate times term value (``const`` is 1), and the mean
        is g⁻¹(η), a probability under a ``logit`` link and a rate under a
        ``log`` link (§8.2).

        With a time layer each scenario is a path of the drivers in levels
        for the periods after ``state.origin``. A ``series`` term reads its
        levels before the origin (``state.anchor``, or `history`) and on
        the path, through its chain, shifted by its lag; a ``trend`` counts
        periods from its start. Horizon h adds the anchoring of the gap
        (§8.3), and the path goes back to the target's levels by the
        correction §8.4 assigns to the target chain: the linear inverse,
        smearing, the lognormal mean, Gauss-Hermite quadrature, or, for a
        ``growth`` target, simulation with the stored ``draws`` and ``seed``
        (whose draws follow the scenario's length, so a horizon's mean moves
        by its Monte Carlo error with the number of periods asked for).
        Values outside ``inputs.<series>.range`` are scored and listed in
        ``notes``.

        Intervals come from ``spec.uncertainty`` (§8.5): on the link scale,
        η ± q · sqrt(x'Σx + s²), with Σ the stored covariance, q the
        two-sided quantile of ``dist`` (Student t with ``df``, or the
        normal) and s the stored ``residual_sd`` under an identity link (0
        when it is not stored, and under a ``logit`` or ``log`` link); the
        bounds are then mapped through g⁻¹. This is statsmodels'
        ``get_prediction``: the interval for a new observation of OLS, and
        the interval of the mean of a GLM. The mean never depends on
        `levels`.

        Parameters
        ----------
        data
            Without a time layer, a pandas DataFrame or a mapping of column
            names to arrays (a scalar is one row): one row per observation,
            one column per series the terms read, in levels. Other columns
            are not read; a boolean column is a 0/1 indicator. With a time
            layer, a mapping of scenario names to scenarios, each a
            DataFrame indexed by the periods after the origin (a
            ``PeriodIndex`` or periods as text, ``2026Q1``), or a mapping
            of series names to arrays whose values are those periods in
            order.
        levels
            Interval levels in (0, 1): one binary64 number (a 0-d array
            included) or a sequence of them. None gives 0.8 and 0.95 for a
            model with uncertainty and no intervals for one without; ``()``
            gives none. Since a bound that is not finite is refused, the
            default levels can refuse a row whose mean is finite (a large
            η under a ``log`` link); ``levels=()`` scores it.
        history
            A time-series model's levels up to the origin, adding the
            levels before the anchor's: a DataFrame indexed by consecutive
            periods ending at the origin, or a mapping of series names to
            arrays, oldest first, each ending at the origin. It must agree
            with the anchor where both give a level, and the anchor's is
            used there.
        what
            ``"mean"`` for the mean response, ``"link"`` for η (with a time
            layer, the model-scale path with its anchoring), with intervals
            on the link scale.

        Returns
        -------
        Prediction
            ``mean``, and ``lower`` and ``upper`` of shape
            ``(len(levels), rows)``, or None without levels. With a time
            layer the rows are each scenario's periods, scenario after
            scenario, labelled by ``scenario`` and ``period``, and
            ``origin`` is ``state.origin``.

        Raises
        ------
        InputError
            A missing column, a value that is not a finite number or lies
            outside a chain's domain, columns of different lengths (naming
            the series and the row's position); `levels` given to a model
            without uncertainty, or a level outside (0, 1), repeated, not a
            binary64 number (``float32``) or so close to 1 that its quantile
            rounds to 1; a result that is not finite; a prediction variance
            negative past rounding (a covariance that is not positive
            semi-definite); MultiIndex columns. With a time layer also a scenario
            without periods, a frame whose periods are not the consecutive
            periods after the origin, levels before the origin too few for
            a chain and lag, and `history` that disagrees with the anchor,
            naming the scenario, series and period (`InputError.series`,
            `InputError.period`).
        UnsupportedError
            A model with AR errors, which are not scored yet.
        TypeError
            When `data` is neither a DataFrame nor a mapping (with a time
            layer, a mapping of scenario names to either).
        ValueError
            When `what` is neither ``"mean"`` nor ``"link"``.

        Examples
        --------
        >>> import dazmodel as dm
        >>> m = dm.Model("churn", {"kind": "linear", "target": {"series": "churned"},
        ...                        "link": "logit",
        ...                        "terms": [{"name": "const", "type": "const", "estimate": -1.12},
        ...                                  {"name": "tenure", "type": "series",
        ...                                   "series": "tenure", "estimate": -0.034}],
        ...                        "uncertainty": None})
        >>> m.predict({"tenure": [12, 24]}).mean.round(4)
        array([0.1783, 0.1261])
        """
        return _predict.predict(self, data, levels=levels, history=history, what=what)

    def reanchor(self, history: Any, *, origin: Any = None) -> "Model":
        """The same model with a new `state`, at a later (or another) origin (design §5.4, D25).

        The new ``state`` is what an adapter's export takes from the fit's
        data (§10.1), here from `history`: ``origin``; ``gap``, the observed
        target at the origin on the model's scale (through its chain, or the
        link) minus the linear predictor η there, which the anchoring adds
        to the forecast (§8.3); and ``anchor``, each series' levels up to the
        origin that its chains and lags read. ``spec`` is unchanged, so the
        id is too (§5.2, D11). The stored ``checks`` are dropped: they were
        computed from the old state (§8.6), and rewriting them with this
        package's own `predict` would certify itself. Every other
        annotation is kept as it is, and a model taken from a `ModelSet`
        with a ``set`` block still cites that set when saved, as the set id
        does not hash ``state`` (§5.6). The model itself is not changed: a
        new `Model` is returned, validated as `Model.from_dict` validates.

        Parameters
        ----------
        history
            The levels, oldest first, of the target and of every series the
            terms read: a pandas DataFrame indexed by consecutive periods (a
            ``PeriodIndex`` or periods as text), or a mapping of series names
            to arrays of levels, each ending at `origin`. Each series needs
            the levels its chains and lags read before the origin, and its
            level there. Other columns are not read.
        origin
            The new origin, a period of ``spec.time.frequency`` (``"2026Q2"``,
            or a pandas ``Period``). With a frame, None takes the last period
            at which every series has a value, and a period given must be one
            of the frame's; with a mapping it is required.

        Returns
        -------
        Model

        Raises
        ------
        InputError
            A model without ``spec.time``; `history` without a series the
            model reads, too short for its chains and lags, not ending at
            `origin` (or not containing it), whose periods are not
            consecutive, holding a value that is not a finite number or lies
            outside a chain's domain where it is read; an `origin` that is not
            a period, or missing with a mapping; a gap that is not finite (a
            0 or 1 target under a ``logit`` link), naming the series and
            period (`InputError.series`, `InputError.period`).
        UnsupportedError
            A model with AR errors (``spec.errors``).
        TypeError
            When `history` is neither a DataFrame nor a mapping.

        Examples
        --------
        >>> import dazmodel as dm
        >>> m = dm.Model("y", {"kind": "linear", "target": {"series": "y"},
        ...                    "terms": [{"name": "const", "type": "const", "estimate": 1.0},
        ...                              {"name": "x", "type": "series", "series": "x",
        ...                               "estimate": 0.5}],
        ...                    "uncertainty": None,
        ...                    "time": {"frequency": "Q", "anchoring": {"rule": "carry"},
        ...                             "correction": "none"}},
        ...              {"origin": "2025Q4", "gap": 0.0, "anchor": {}})
        >>> later = m.reanchor({"x": [2.0, 4.0], "y": [2.1, 3.25]}, origin="2026Q2")
        >>> later.state["origin"], later.state["gap"], later.id == m.id
        ('2026Q2', 0.25, True)
        """
        entry = self.to_dict()
        entry["state"] = _state.reanchor(self, history, origin)
        entry.pop("checks", None)
        return type(self).from_dict(entry)._in_set(self._set_id)

    def to_dict(self) -> dict[str, Any]:
        """The model's entry as plain JSON values, in the order `save` writes it.

        Returns
        -------
        dict
            ``name``, ``id``, ``spec``, ``state`` when there is one, then
            the annotations; ``Model.from_dict`` reads it back.
        """
        out: dict[str, Any] = {"name": self._name, "id": self._id, "spec": _thaw(self._spec)}
        if self._state is not None:
            out["state"] = _thaw(self._state)
        out.update(_thaw(self._annotations))
        return out

    def save(self, path_or_file: Any) -> None:
        """Write a file holding this model alone, with the same id: extraction (design §5.6, §9).

        A model with ``model`` terms is written first, followed by its
        `members`, which it cannot be scored without; it is the file's
        `ModelSet.default`.

        A model taken from a `ModelSet` that has a ``set`` block is written
        with ``provenance.set`` set to that set's id (`ModelSet.id`), which
        does not change when a choice is recorded, so the file says which
        search or review it came from. The model itself is not changed:
        ``provenance`` is not part of the id.

        Parameters
        ----------
        path_or_file
            A path, or a file object open for writing (binary or text). A
            text file gets the same UTF-8 bytes, written to its buffer.

        Raises
        ------
        ValidationError
            When the file would be larger than `load` reads (64 MiB, design
            §7.3), before anything is written.
        UnsupportedError
            As `ModelSet.save` raises it for a text stream.
        """
        if self._set_id is None:
            ModelSet([self, *self._members]).save(path_or_file)
            return
        cited = []
        for model in (self, *self._members):
            entry = model.to_dict()
            entry["provenance"] = {**entry.get("provenance", {}), "set": self._set_id}
            cited.append(Model._shaped(_schema.shaped(entry, "#/$defs/model")))
        ModelSet._unchecked(tuple(cited), None).save(path_or_file)

    def _canonical(self) -> bytes:
        if self._key is None:
            own = canonical(self.to_dict())  # the members' too: another state predicts otherwise
            put = b"\n".join([own, *(m._canonical() for m in self._members)])
            object.__setattr__(self, "_key", put)
        return self._key

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Model):
            return NotImplemented
        return self._canonical() == other._canonical()

    def __hash__(self) -> int:
        return hash(self._canonical())

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"a Model is immutable; {name!r} cannot be set")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"a Model is immutable; {name!r} cannot be deleted")

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict) -> Self:
        return self

    def __reduce__(self) -> tuple:
        if self._set_id is None and not self._members:
            return (type(self).from_dict, (self.to_dict(),))
        return (_member, (type(self), self.to_dict(), self._set_id, self._members))

    def __repr__(self) -> str:
        return f"Model(name={self._name!r}, id={self._id[:19] + '...'!r})"


def _member(
    cls: type[Model], entry: dict[str, Any], set_id: str | None, members: tuple[Model, ...] = ()
) -> Model:
    """A pickled member of a set, or a model with members: read as `from_dict` reads it."""
    return cls.from_dict(entry, members=members)._in_set(set_id)


def _bound(models: Sequence[Model]) -> tuple[Model, ...]:
    """`models`, each holding the others its ``model`` terms name: this set's, not copies."""
    by_id = {m.id: m for m in models}
    out = []
    for model in models:
        if _read_ids(model.spec) and any(by_id[m] is not h for m, h in _held(model)):
            model = model._copy()
            model._bind(by_id)
        out.append(model)
    return tuple(out)


def _held(model: Model) -> list[tuple[str, Model | None]]:
    """The ids `model`'s terms name, each with the model it holds for it (None while being read)."""
    held = {m.id: m for m in model.members}
    return [(i, held.get(i)) for i in _read_ids(model.spec)]


# --- ModelSet ---------------------------------------------------------------------------------


class ModelSet(Sequence[Model]):
    """The models of one file, in file order, with the file's optional `set` (design §5.1, §5.6).

    A read-only sequence of `Model`: ``len``, iteration, and indexing by
    position, by name and by id, where a unique prefix of an id is enough
    (``ms["sha256:28a8"]``). ``in`` takes a `Model`, a name or an id
    prefix. `load` returns one; `save` writes one. `select` and `add`
    return a new set.

    Parameters
    ----------
    models
        `Model` objects, at most 1,000, with distinct names and distinct
        ids (one spec is one model, design §5.6).
    set
        The ``set`` block of design §5.6 (``kind``, ``entries``,
        ``selected``, ...), or None. Its ``entries`` and ``selected`` must
        name models of `models` by id, as a segmented set's ``routes`` and
        ``fallback`` must (`segmented` writes such a block).

    Attributes
    ----------
    set : Mapping or None
        The ``set`` block, read-only.
    id : str or None
        The set id (design §5.6), or None without a ``set`` block.
    names : tuple of str
        The models' names, in file order.

    Raises
    ------
    TypeError
        When an element of `models` is not a `Model`.
    ValidationError
        Listing every problem by JSON pointer into the file the set would
        save (``/models/1/name``, ``/set/kind``).
    UnsupportedError
        When a segmented set holds a model with a time layer.

    Examples
    --------
    >>> import dazmodel as dm
    >>> def const(name, estimate):
    ...     return dm.Model(name, {"kind": "linear", "target": {"series": "y"},
    ...                            "terms": [{"name": "const", "type": "const",
    ...                                       "estimate": estimate}]})
    >>> ms = dm.ModelSet([const("a", 1.0), const("b", 2.0)])
    >>> ms.names
    ('a', 'b')
    >>> ms["b"].predict({"x": [0, 0]}).mean
    array([2., 2.])
    >>> ms.select("b", date="2026-12-17").predict({"x": [0]}).mean
    array([2.])
    """

    __slots__ = ("_id", "_key", "_models", "_set")

    def __init__(
        self, models: Iterable[Model] = (), *, set: Mapping[str, Any] | None = None
    ) -> None:
        models = tuple(models)
        for i, model in enumerate(models):
            if not isinstance(model, Model):
                raise TypeError(
                    f"models[{i}] is a {type(model).__name__}, not a Model; "
                    "read a model entry with Model.from_dict"
                )
        problems: list[Problem] = []
        if len(models) > MAX_MODELS:
            problems.append(("/models", f"has {len(models)} models; at most {MAX_MODELS} allowed"))
        names = [m.name for m in models]
        problems += _name_problems(names)
        problems += _id_problems([m.id for m in models], names)
        by_id = {m.id: m for m in models}
        for i, model in enumerate(models):
            # The set's models replace the ones held; another state moves the predictions.
            if any(by_id.get(m) != held for m, held in _held(model)):
                terms = model._term_problems(by_id, f"/models/{i}", _NOT_IN_FILE)
                if not terms:
                    (model,) = _bound([model, *(by_id[m] for m, _ in _held(model))])[:1]
                    terms = _check_problems(model, f"/models/{i}")
                problems += terms
        the_set = None
        if set is not None:
            try:
                the_set = _json.plain(set, "/set", depth=_SET_DEPTH)
            except ValidationError as exc:
                problems += exc.problems
            else:
                found = _schema.problems(the_set, "#/$defs/set", "/set")
                problems += found
                problems += _set_problems(the_set, {m.id for m in models})
                read = {m for model in models for m, _ in _held(model)}
                problems += _segmented.problems(the_set, [m.id for m in models], found, read)
        if problems:
            raise ValidationError(problems)
        _segmented.refuse_time(the_set, models)
        self._init(models, None if the_set is None else _schema.shaped(the_set, "#/$defs/set"))

    def _init(self, models: tuple[Model, ...], the_set: dict | None) -> None:
        put = object.__setattr__
        set_id = None if the_set is None else set_identity(the_set, [m.id for m in models])
        put(self, "_models", _bound([m._in_set(set_id) for m in models]))
        put(self, "_set", None if the_set is None else _freeze(the_set))
        put(self, "_id", set_id)
        put(self, "_key", None)

    @classmethod
    def _unchecked(cls, models: tuple[Model, ...], the_set: dict | None) -> Self:
        """A set of models already checked, with a `set` already validated and shaped."""
        out = object.__new__(cls)
        out._init(models, the_set)
        return out

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> Self:
        """A model set from a whole file's document: ``schema``, ``models`` and ``set``.

        Parameters
        ----------
        doc
            The parsed file. Keys at its root other than ``schema``,
            ``models`` and ``set`` are ignored.

        Returns
        -------
        ModelSet

        Raises
        ------
        UnsupportedError
            When ``schema`` names a later major version than ``dazmodel/1``.
        ValidationError
            Listing every problem, by JSON pointer into `doc`, a check
            that does not rescore included.
        """
        _refuse_newer(doc)
        return cls._from_plain(_json.plain(doc))

    @classmethod
    def _from_plain(cls, doc: Any) -> Self:
        _refuse_newer(doc)
        problems = _document_problems(doc)
        entries = doc.get("models") if isinstance(doc, Mapping) else None
        built: dict[int, Model] = {}
        refused = _schema.Found(problems)  # the checks below add problems under model i only
        for i, entry in enumerate(entries if isinstance(entries, list) else []):
            if f"/models/{i}" in refused:
                continue  # a model with a problem cannot be scored: its own problem says why
            built[i] = Model._shaped(_schema.shaped(entry, "#/$defs/model"))
        by_id = {m.id: m for m in built.values()}
        for i, model in built.items():  # a model may read one that comes later in the file
            if any(m not in by_id for m, _ in _held(model)):
                continue  # it reads a model with a problem
            model._bind(by_id)
            problems += _check_problems(model, f"/models/{i}")
        if problems:
            raise ValidationError(problems)
        models = list(built.values())
        _segmented.refuse_time(doc.get("set"), models)
        the_set = _schema.shaped(doc["set"], "#/$defs/set") if "set" in doc else None
        return cls._unchecked(tuple(models), the_set)

    @property
    def set(self) -> Mapping[str, Any] | None:
        """The ``set`` block (design §5.6): the search, its entries and the selection; None without one."""
        return self._set

    @property
    def id(self) -> str | None:
        """The set id (design §5.6), or None for a set without a ``set`` block.

        ``"sha256:"`` and the hex SHA-256 of the canonical form of
        ``{"dazmodel": 1, "models": [<model ids in file order>],
        "set": {"kind": ..., "entries": ..., "search": ..., "incumbent": ...}}``,
        keys the ``set`` block lacks left out. A segmented set adds its
        ``by``, ``routes`` and ``fallback``, and hashes its model ids and
        ``by`` sorted, so no order that routes no row differently changes
        it. ``selected``, ``full_results`` and unknown keys are not in it,
        so `select` keeps it; it is what a model extracted with
        `Model.save` cites in ``provenance.set``.
        """
        return self._id

    @property
    def names(self) -> tuple[str, ...]:
        """The models' names, in file order."""
        return tuple(m.name for m in self._models)

    @property
    def default(self) -> Model:
        """The only model, else the selected one (design §9, D15).

        Without a selected one, a file of one model with ``model`` terms
        and the models it reads, as `Model.save` writes it, has that model
        as its default.

        A segmented set has none: each row's key chooses its model, so
        `predict` routes (design §8.7).

        Raises
        ------
        AmbiguousModelError
            When the set has several models and none is selected, and for
            a segmented set.
        LookupError
            When the set has no model.
        """
        if _segmented.is_segmented(self._set):
            raise AmbiguousModelError(
                f"a segmented set routes each row to its model by {', '.join(self._set['by'])} "
                "(set.by), so it has no default model: score the rows with ms.predict(data), "
                f"or take one model by name, ms[{self._models[0].name!r}]"
            )
        if len(self._models) == 1:
            return self._models[0]
        selected = self._set.get("selected") if self._set is not None else None
        if selected is not None:
            return self[selected["id"]]
        if not self._models:
            raise LookupError("the set has no model")
        read = {i for m in self._models for i in _read_ids(m.spec)}
        top = [m for m in self._models if m.id not in read]
        if len(top) == 1:
            return top[0]
        raise AmbiguousModelError(
            f"the set has {len(self._models)} models and none is selected: take one by name, "
            f"ms[{self._models[0].name!r}], or record a choice with ms.select(...) (D15)"
        )

    def predict(
        self, data: Any, *, levels: Any = None, history: Any = None, what: str = "mean"
    ) -> Prediction:
        """``self.default.predict(...)``: the only or the selected model's prediction (D15).

        Never a list: with several models and none selected this is an
        `AmbiguousModelError`, whatever `data` holds.

        A segmented set (`segmented`) routes instead: each row of `data`
        goes to the model its key in the ``set.by`` columns names in
        ``set.routes``, or to ``set.fallback`` when no route takes it; each
        model scores its rows alone, and the results come back as one
        `Prediction` in `data`'s order, indexed like a frame (design
        §8.7). Without a fallback, a row with no route, a missing key
        included, is an `InputError` naming the keys. The levels are the
        set's: None gives 0.8 and 0.95 when every model has uncertainty
        and none otherwise. Errors and notes name the model, its key and
        the row's position in `data`.

        Parameters
        ----------
        data, levels, history, what
            As `Model.predict` takes them; for a segmented set, `data` is
            a frame or a mapping of columns holding the key columns, and
            `history` is refused.

        Returns
        -------
        Prediction

        Raises
        ------
        AmbiguousModelError
            When the set has several models and none is selected.
        InputError
            For a segmented set, also a missing key column, a row whose key
            has no route and no fallback, columns of other lengths than the
            key columns, and levels asked of a set with a model without
            uncertainty. When rows of two routes are refused, the error is
            the first route's in ``set.routes`` order.
        """
        if _segmented.is_segmented(self._set):
            return _segmented.predict(self, data, levels=levels, history=history, what=what)
        return self.default.predict(data, levels=levels, history=history, what=what)

    def select(
        self,
        key: Any,
        *,
        reviewer: str | None = None,
        date: str | None = None,
        reason: str | None = None,
    ) -> "ModelSet":
        """A new set that records `key`'s model as the chosen one (design §5.6, §10.2).

        ``set.selected`` becomes ``{"id", "reviewer", "date", "reason"}``,
        the keys given; everything else is kept, so the set id and every
        model id stay as they are. A set without a ``set`` block gets
        ``{"kind": "collection"}``.

        Parameters
        ----------
        key
            Anything indexing takes: a position, a name or an id prefix.
        reviewer, reason
            Who chose, and why; left out when None.
        date
            When, as text; None records today's date, ``YYYY-MM-DD``.

        Returns
        -------
        ModelSet

        Raises
        ------
        KeyError, IndexError, AmbiguousModelError, TypeError
            As indexing raises them for `key`.
        ValidationError
            When `reviewer`, `date` or `reason` is not a string, and for a
            segmented set, which selects no model (at ``/set/selected``).
        """
        model = self[key]
        chosen: dict[str, Any] = {"id": model.id}
        if reviewer is not None:
            chosen["reviewer"] = reviewer
        chosen["date"] = _today() if date is None else date
        if reason is not None:
            chosen["reason"] = reason
        the_set = {"kind": "collection"} if self._set is None else _thaw(self._set)
        the_set["selected"] = chosen
        return ModelSet(self._models, set=the_set)

    def add(self, model: Model) -> "ModelSet":
        """A new set with `model` after the others, and the same ``set`` block.

        Parameters
        ----------
        model : Model
            The model to add; its name and id must be new to the set.

        Returns
        -------
        ModelSet

        Raises
        ------
        TypeError
            When `model` is not a `Model`.
        ValidationError
            When the set already has a model of its name or of its id, and
            for a segmented set, where no route would take the model (at
            ``/models/<n>``): build such a set again with `segmented`.
        """
        the_set = None if self._set is None else _thaw(self._set)
        return ModelSet((*self._models, model), set=the_set)

    def table(self) -> list[dict[str, Any]]:
        """One row per model, in file order: what ``dazmodel show`` prints (design §9).

        Each row has ``name``, ``id``, ``estimator`` (``fit.estimator``, or
        None), ``terms`` (the term names, a tuple) and then every numeric
        value at the top of any model's ``fit`` (``r2``, ``aic``,
        ``deviance``), in the order first seen, None where a model has
        none. Plain values only, so ``pandas.DataFrame(ms.table())`` is the
        table as a frame and no pandas is needed here.

        Returns
        -------
        list of dict
        """
        base = ("name", "id", "estimator", "terms")
        statistics: dict[str, None] = {}
        for m in self._models:
            for key, value in (m.fit or {}).items():
                if key not in base and _number(value):
                    statistics.setdefault(key)
        rows = []
        for m in self._models:
            fit = m.fit or {}
            row: dict[str, Any] = {
                "name": m.name,
                "id": m.id,
                "estimator": fit.get("estimator"),
                "terms": tuple(t["name"] for t in m.spec["terms"]),
            }
            for key in statistics:
                row[key] = fit[key] if _number(fit.get(key)) else None
            rows.append(row)
        return rows

    def estimates(self, level: float = 0.95) -> list[dict[str, Any]]:
        """Every model's coefficient table, one long table in file order (design §9).

        Each row is a row of `Model.estimates`, with ``model`` (the model's
        name) and ``id`` first, so challengers compare term by term:
        ``pandas.DataFrame(ms.estimates())`` is the frame.

        Parameters
        ----------
        level
            The confidence intervals' level, a binary64 number strictly
            between 0 and 1, as `Model.predict` takes one.

        Returns
        -------
        list of dict

        Raises
        ------
        InputError
            When `level` is not such a level, even for an empty set.
        """
        _estimates.estimates({"terms": []}, level)  # the level is checked once, before any model
        return [
            {"model": m.name, "id": m.id, **row} for m in self._models for row in m.estimates(level)
        ]

    def __len__(self) -> int:
        return len(self._models)

    @overload
    def __getitem__(self, key: SupportsIndex | str) -> Model: ...
    @overload
    def __getitem__(self, key: slice) -> Sequence[Model]: ...
    def __getitem__(self, key):
        """A model by position, name or id (a unique prefix is enough); a slice gives a tuple.

        A string that starts with ``sha256:`` is an id prefix (no name
        does, design §9); any other string is a name.

        Raises
        ------
        IndexError
            A position past the end.
        KeyError
            No model of that name, or whose id starts with that prefix.
        AmbiguousModelError
            An id prefix that matches several models, which it names.
        TypeError
            A key that is not a position, a slice or a string.
        """
        if isinstance(key, slice):
            return self._models[key]
        if isinstance(key, str):
            return self._find(key)
        try:
            position = operator.index(key)
        except TypeError:
            raise TypeError(
                "a ModelSet is indexed by position, name or id prefix, "
                f"not by a {type(key).__name__}"
            ) from None
        return self._models[position]

    def _find(self, key: str) -> Model:
        if key.startswith(_ID_PREFIX):
            found = [m for m in self._models if m.id.startswith(key)]
            if len(found) > 1:
                listed = ", ".join(repr(m.name) for m in found)
                raise AmbiguousModelError(
                    f"the id prefix {key!r} matches {len(found)} models, {listed}: "
                    "give more of the id"
                )
            if not found:
                raise KeyError(f"no model's id starts with {key!r}")
            return found[0]
        for m in self._models:
            if m.name == key:
                return m
        raise KeyError(f"no model is named {key!r}; the names are {list(self.names)!r}")

    def __contains__(self, value: object) -> bool:
        if isinstance(value, str):
            if value.startswith(_ID_PREFIX):
                return any(m.id.startswith(value) for m in self._models)
            return any(m.name == value for m in self._models)
        return isinstance(value, Model) and any(m == value for m in self._models)

    def __iter__(self) -> Iterator[Model]:
        return iter(self._models)

    def to_dict(self) -> dict[str, Any]:
        """The file's document as plain JSON values, in the order `save` writes it.

        Returns
        -------
        dict
            ``schema``, ``models`` (each `Model.to_dict`) and ``set`` when
            the set has one; ``ModelSet.from_dict`` reads it back.
        """
        out: dict[str, Any] = {"schema": _FORMAT, "models": [m.to_dict() for m in self._models]}
        if self._set is not None:
            out["set"] = _thaw(self._set)
        return out

    def save(self, path_or_file: Any) -> None:
        """Write the file (design §9): the same models and set give the same bytes.

        Keys the schema names come first, in the schema's order, then any
        other key in code point order; numbers in their shortest round-trip
        form; UTF-8, indented by two spaces, with a final newline.

        Parameters
        ----------
        path_or_file
            A path, or a file object open for writing (binary or text). A
            text file with a binary buffer (any ``open(path, "w")``) gets the
            same UTF-8 bytes, with LF, written to that buffer whatever its
            encoding and newlines (design §9).

        Raises
        ------
        ValidationError
            When the set has no model: a file holds at least one; or when the
            file would be larger than `load` reads (64 MiB, design §7.3), before
            anything is written.
        UnsupportedError
            For a text stream with no binary buffer whose encoding is not
            UTF-8, or a `io.StringIO` that translates newlines, before
            anything is written.
        """
        if not self._models:
            raise ValidationError([("/models", "a file needs at least one model")])
        data = _json.dumps(self.to_dict())
        if len(data) > MAX_BYTES:
            raise ValidationError(
                [
                    (
                        "",
                        f"the file would be {len(data)} bytes, larger than {MAX_BYTES} bytes "
                        "(64 MiB), the reader's limit: load would refuse it (§7.3)",
                    )
                ]
            )
        if isinstance(path_or_file, str) or hasattr(path_or_file, "__fspath__"):
            with open(path_or_file, "wb") as f:
                f.write(data)
            return
        if not _is_text(path_or_file):
            path_or_file.write(data)
            return
        buffer = getattr(path_or_file, "buffer", None)
        if buffer is not None:  # a text file: the bytes go under its encoding and newlines
            path_or_file.flush()
            buffer.write(data)
            return
        _refuse_changing(path_or_file)
        path_or_file.write(data.decode("utf-8"))

    def _canonical(self) -> bytes:
        if self._key is None:
            object.__setattr__(self, "_key", canonical(self.to_dict()))
        return self._key

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelSet):
            return NotImplemented
        return self._canonical() == other._canonical()

    def __hash__(self) -> int:
        return hash(self._canonical())

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"a ModelSet is immutable; {name!r} cannot be set")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"a ModelSet is immutable; {name!r} cannot be deleted")

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict) -> Self:
        return self

    def __reduce__(self) -> tuple:
        return (type(self).from_dict, (self.to_dict(),))

    def __repr__(self) -> str:
        return f"ModelSet({[m.name for m in self._models]!r})"


def _is_text(stream: Any) -> bool:
    """Whether `stream` takes characters, not bytes, before anything is written to it."""
    if isinstance(stream, io.TextIOBase):
        return True
    if isinstance(stream, io.RawIOBase | io.BufferedIOBase):
        return False
    try:
        stream.write(b"")
    except TypeError:
        return True
    return False


def _refuse_changing(stream: Any) -> None:
    """Refuse a text stream with no binary buffer that would not write `save`'s bytes (§9, #62).

    Its characters are the file only when it is in UTF-8 (or holds characters, as a
    `io.StringIO`, with no encoding) and does not translate "\n".
    """
    why = None
    encoding = getattr(stream, "encoding", None)
    if isinstance(encoding, str) and codecs.lookup(encoding).name != "utf-8":
        why = f"is in {encoding!r}"
    elif isinstance(stream, io.StringIO):
        newline = stream.__getstate__()[1]  # the newline the buffer was opened with
        if newline in ("\r", "\r\n"):
            why = f"translates newlines to {newline!r}"
    if why is not None:
        raise UnsupportedError(
            f"save writes UTF-8 with LF line endings, and this text stream, which has no binary "
            f"buffer, {why}: open the file in binary mode ('wb'), or as text with "
            "encoding='utf-8' and newline='\\n' (§9)"
        )


def load(path_or_file: Any) -> ModelSet:
    """Read and validate a ``dazmodel/1`` file (design §7.3, §9).

    A file that loads has passed strict parsing (no duplicate keys, no
    ``NaN`` or ``Infinity``, no number beyond binary64, no integer of 2^53
    or more), the reader's limits, the published schema and the checks it
    cannot state, its ids included.

    Parameters
    ----------
    path_or_file
        A path (``str`` or ``os.PathLike``), or a file object open for
        reading, binary or text. A text file is read as its bytes, through
        its binary buffer, whatever its encoding, so the size limit counts
        bytes as for a path. Bytes go in ``io.BytesIO``.

    Returns
    -------
    ModelSet

    Raises
    ------
    ValidationError
        Listing every problem by JSON pointer into the file (``""`` for the
        file as a whole: too large, not UTF-8, not JSON).
    UnsupportedError
        When the file is of a later major version (``dazmodel/2``).
    TypeError
        When `path_or_file` is neither a path nor a file.
    OSError
        When the file cannot be opened.

    Examples
    --------
    >>> import io
    >>> import dazmodel as dm
    >>> text = '''{"schema": "dazmodel/1", "models": [{"name": "y",
    ...   "id": "sha256:7f408b7bb032151a652b288cc0d8d577588affc173dce8b3c4c4dbc1f4a93cfe",
    ...   "spec": {"kind": "linear", "target": {"series": "y"},
    ...            "terms": [{"name": "const", "type": "const", "estimate": 1}]}}]}'''
    >>> ms = dm.load(io.StringIO(text))
    >>> ms[0].name, len(ms)
    ('y', 1)
    >>> dm.load(io.StringIO(text.replace('"estimate": 1', '"estimate": 2')))
    Traceback (most recent call last):
    ...
    dazmodel._errors.ValidationError: /models/0/id: does not match the spec, whose id is sha256:767525b6da670a5e987a76fb9454bea5083bbc8d28549ba362d4d47ea340c431
    """
    return ModelSet._from_plain(_json.parse(_json.read(path_or_file)))


def segmented(models: Mapping[Any, Model], *, by: Any, fallback: Model | None = None) -> ModelSet:
    """A set that scores each row with the model of its key: one model per segment (D17).

    The set's ``set`` block (design §5.6) names the key columns (``by``),
    routes each key to its model's id and names the fallback model. Its
    `ModelSet.predict` takes a frame or a mapping of columns, scores each
    row with the model its key in the `by` columns routes to, and returns
    one `Prediction` in the rows' order (design §8.7). Keys match as JSON
    values do: a string only the same string, an integer the same number
    (so 3.0 matches 3); a missing value (None, NaN, pandas' NA) matches no
    key.

    Parameters
    ----------
    models
        Each key to its `Model`, in the order the routes are written. With
        one key column a key is a string or an integer (or a 1-tuple);
        with several, a tuple of one value per column, in `by`'s order. A
        model may serve several keys; the file holds it once.
    by
        The key column, or a sequence of them.
    fallback
        The model that scores the rows whose key no route takes. None (the
        default) refuses such rows: `predict` raises an `InputError`
        naming their keys.

    Returns
    -------
    ModelSet
        Its models in the order they first appear, then `fallback` if it
        is new.

    Raises
    ------
    TypeError
        When `models` is not a mapping, one of its values or `fallback` is
        not a `Model`, or `by` is neither a string nor a sequence of them.
    ValidationError
        Listing every problem by JSON pointer into the file the set would
        save: a key of the wrong number of values or of another type
        than a string or an integer (``/set/routes/<k>/key``), two keys
        that are one, key columns with strings and integers, models of one
        name or of one id.
    UnsupportedError
        When a model has a time layer: routing scenarios needs a newer
        dazmodel.

    Examples
    --------
    >>> import dazmodel as dm
    >>> def const(name, estimate):
    ...     return dm.Model(name, {"kind": "linear", "target": {"series": "pd"},
    ...                            "terms": [{"name": "const", "type": "const",
    ...                                       "estimate": estimate}]})
    >>> seg = dm.segmented({"retail": const("retail", 0.02), "sme": const("sme", 0.05)},
    ...                    by="segment")
    >>> seg.predict({"segment": ["sme", "retail", "sme"]}).mean
    array([0.05, 0.02, 0.05])
    >>> seg.predict({"segment": ["corporate"]})
    Traceback (most recent call last):
    ...
    dazmodel._errors.InputError: set.routes has no route for the key of 1 row: segment = 'corporate' (1 row, at position 0); the set has no fallback model (set.fallback) to score them
    """
    if not isinstance(models, Mapping):
        raise TypeError(
            f"models maps each key to its Model, as {{'retail': m}}, not a {type(models).__name__}"
        )
    columns = _segmented.columns_of(by)
    members: list[Model] = []
    for key, model in models.items():
        if not isinstance(model, Model):
            raise TypeError(f"the model of key {key!r} is a {type(model).__name__}, not a Model")
        if not any(m == model for m in members):
            members.append(model)
    if fallback is not None:
        if not isinstance(fallback, Model):
            raise TypeError(f"fallback is a Model or None, not a {type(fallback).__name__}")
        if not any(m == fallback for m in members):
            members.append(fallback)
    for model in tuple(members):  # the models a route's model reads, which the file holds too
        members += [m for m in model.members if not any(m == other for other in members)]
    the_set = _segmented.block(
        list(models), [m.id for m in models.values()], columns, fallback and fallback.id
    )
    return ModelSet(members, set=the_set)
