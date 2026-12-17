"""`Model`, `ModelSet` and `load`: the file of design §5 as frozen objects (design §9).

Loading is validating. Every way into a `Model` or a `ModelSet` (`load`,
`from_dict`, the constructors) applies the same rules: plain JSON values
(`_json.plain`), the published schema (`_schema.problems`) and the checks a
schema cannot state (`_semantic_problems`). All problems found are raised
together in one `ValidationError`.

`Model.predict` scores a model (`_predict`); indexing by name or id,
`default`, `select` and `checks` rescoring come in later stages (roadmap
Stages 5 and 6).
"""

import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Self, SupportsIndex, overload

from dazmodel import _corrections, _json, _periods, _predict, _schema
from dazmodel._errors import UnsupportedError, ValidationError
from dazmodel._ids import canonical, identity
from dazmodel._limits import MAX_MODELS, SYMMETRY
from dazmodel._prediction import Prediction
from dazmodel._transforms import Chain

__all__ = ["Model", "ModelSet", "load"]

_FORMAT = "dazmodel/1"
_VERSION = re.compile(r"dazmodel/([0-9]+)")

# The parts of an entry that are not annotations (design §5.2).
_PARTS = ("name", "id", "spec", "state")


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


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _under(pointer: str, problems: Iterable[Problem]) -> bool:
    return any(p == pointer or p.startswith(pointer + "/") for p, _ in problems)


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


def _model_problems(entry: Any, base: str, found: list[Problem]) -> list[Problem]:
    """The checks of one model entry that its schema cannot state (design §7.3).

    `found` are the schema's problems: the id is compared only when the spec
    and the id passed the schema, since the hash of a broken spec says nothing.
    """
    out: list[Problem] = []
    if not isinstance(entry, Mapping) or not isinstance(entry.get("spec"), Mapping):
        return out
    spec = entry["spec"]
    checkable = not _under(f"{base}/spec", found) and not _under(f"{base}/id", found)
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
                        f"has {_count(len(row), 'entry')}; the spec has {_count(n, 'term')}",
                    )
                )
        if not _under(where, found) and not _under(where, out):
            out += _symmetry_problems(matrix, where)

    time = spec.get("time")
    if isinstance(time, Mapping) and not (
        _under(f"{base}/spec/time", found) or _under(f"{base}/spec/target", found)
    ):
        out += _correction_problems(spec, f"{base}/spec")
    frequency = time.get("frequency") if isinstance(time, Mapping) else None
    if frequency in _periods.PATTERNS:
        for k, term in enumerate(terms):
            if isinstance(term, Mapping) and term.get("type") == "trend":
                out += _period_problems(
                    term.get("start"), frequency, f"{base}/spec/terms/{k}/start"
                )
        state = entry.get("state")
        if isinstance(state, Mapping):
            out += _period_problems(state.get("origin"), frequency, f"{base}/state/origin")
        checks = entry.get("checks")
        for k, check in enumerate(checks if isinstance(checks, list) else []):
            if isinstance(check, Mapping):
                out += _period_problems(check.get("origin"), frequency, f"{base}/checks/{k}/origin")
    return out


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
    return found + _model_problems(entry, base, found)


def _document_problems(doc: Any) -> list[Problem]:
    found = _schema.problems(doc)
    if not isinstance(doc, Mapping):
        return found
    models = doc.get("models")
    models = models if isinstance(models, list) else []
    out = list(found)
    for i, entry in enumerate(models):
        out += _model_problems(entry, f"/models/{i}", found)
    out += _name_problems([m.get("name") if isinstance(m, Mapping) else None for m in models])
    ids = {m["id"] for m in models if isinstance(m, Mapping) and isinstance(m.get("id"), str)}
    out += _set_problems(doc.get("set"), ids)
    return list(dict.fromkeys(out))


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
    annotations : Mapping
        Every key of the entry other than ``name``, ``id``, ``spec`` and
        ``state``, unknown ones included (they are kept and saved).

    Raises
    ------
    ValidationError
        Listing every problem, by JSON pointer into the model entry
        (``/spec/terms/0/estimate``): values that are not finite JSON, the
        schema's rules and the checks of design §7.3.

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

    __slots__ = ("_annotations", "_id", "_key", "_name", "_spec", "_state")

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
        entry = _json.plain(entry)
        if isinstance(entry["spec"], Mapping):
            entry["id"] = identity(entry["spec"])
        problems = _entry_problems(entry, "")
        if "id" not in entry:  # not computable: the spec's own problem says why
            problems = [(p, m) for p, m in problems if p != "/id"]
        if problems:
            raise ValidationError(problems)
        self._set(_schema.shaped(entry, "#/$defs/model"))

    def _set(self, entry: dict[str, Any]) -> None:
        put = object.__setattr__
        put(self, "_name", entry["name"])
        put(self, "_id", entry["id"])
        put(self, "_spec", _freeze(entry["spec"]))
        put(self, "_state", _freeze(entry["state"]) if "state" in entry else None)
        put(self, "_annotations", _freeze({k: v for k, v in entry.items() if k not in _PARTS}))
        put(self, "_key", None)

    @classmethod
    def _shaped(cls, entry: dict[str, Any]) -> Self:
        """A model from an entry already validated and laid out by `_schema.shaped`."""
        model = object.__new__(cls)
        model._set(entry)
        return model

    @classmethod
    def from_dict(cls, entry: Mapping[str, Any]) -> Self:
        """A model from its entry in a file: ``name``, ``id``, ``spec``, ``state`` and annotations.

        Parameters
        ----------
        entry
            One element of a file's ``models``. Its ``id`` must be
            ``identity(spec)``.

        Returns
        -------
        Model

        Raises
        ------
        ValidationError
            Listing every problem, by JSON pointer into `entry`.
        """
        entry = _json.plain(entry)
        problems = _entry_problems(entry, "")
        if problems:
            raise ValidationError(problems)
        return cls._shaped(_schema.shaped(entry, "#/$defs/model"))

    @property
    def name(self) -> str:
        return self._name

    @property
    def id(self) -> str:
        return self._id

    @property
    def spec(self) -> Mapping[str, Any]:
        return self._spec

    @property
    def state(self) -> Mapping[str, Any] | None:
        return self._state

    @property
    def annotations(self) -> Mapping[str, Any]:
        return self._annotations

    @property
    def inputs(self) -> Mapping[str, Any] | None:
        return self._annotations.get("inputs")

    @property
    def fit(self) -> Mapping[str, Any] | None:
        return self._annotations.get("fit")

    @property
    def provenance(self) -> Mapping[str, Any] | None:
        return self._annotations.get("provenance")

    @property
    def card(self) -> Mapping[str, Any] | None:
        return self._annotations.get("card")

    @property
    def checks(self) -> tuple | None:
        return self._annotations.get("checks")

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
        ``growth`` target, simulation with the stored ``draws`` and ``seed``.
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
            are not read. With a time layer, a mapping of scenario names to
            scenarios, each a DataFrame indexed by the periods after the
            origin (a ``PeriodIndex`` or periods as text, ``2026Q1``), or a
            mapping of series names to arrays whose values are those
            periods in order.
        levels
            Interval levels in (0, 1): one number or a sequence. None gives
            0.8 and 0.95 for a model with uncertainty and no intervals for
            one without; ``()`` gives none.
        history
            A time-series model's levels up to the origin, used instead of
            ``state.anchor`` where they are longer: a DataFrame indexed by
            consecutive periods ending at the origin, or a mapping of series
            names to arrays, oldest first, each ending at the origin. It
            must agree with the anchor where both give a level.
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
            without uncertainty, or a level outside (0, 1) or repeated; a
            result that is not finite. With a time layer also a scenario
            without periods, a frame whose periods are not the consecutive
            periods after the origin, levels before the origin too few for
            a chain and lag, and `history` that disagrees with the anchor,
            naming the scenario, series and period (`InputError.series`,
            `InputError.period`).
        UnsupportedError
            A model with AR errors (0.2).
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

    def to_dict(self) -> dict[str, Any]:
        """The model's entry as plain JSON values, in the order `save` writes it."""
        out: dict[str, Any] = {"name": self._name, "id": self._id, "spec": _thaw(self._spec)}
        if self._state is not None:
            out["state"] = _thaw(self._state)
        out.update(_thaw(self._annotations))
        return out

    def save(self, path_or_file: Any) -> None:
        """Write a file holding this model alone, with the same id (design §9).

        Parameters
        ----------
        path_or_file
            A path, or a file object open for writing (binary or text).
        """
        ModelSet([self]).save(path_or_file)

    def _canonical(self) -> bytes:
        if self._key is None:
            object.__setattr__(self, "_key", canonical(self.to_dict()))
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
        return (type(self).from_dict, (self.to_dict(),))

    def __repr__(self) -> str:
        return f"Model(name={self._name!r}, id={self._id[:19] + '...'!r})"


# --- ModelSet ---------------------------------------------------------------------------------


class ModelSet(Sequence[Model]):
    """The models of one file, in file order, with the file's optional `set` (design §5.1, §5.6).

    A read-only sequence of `Model`: ``len``, iteration, ``in`` and
    indexing by position. `load` returns one; `save` writes one.

    Parameters
    ----------
    models
        `Model` objects, at most 1,000, with distinct names.
    set
        The ``set`` block of design §5.6 (``kind``, ``entries``,
        ``selected``, ...), or None. Its ``entries`` and ``selected`` must
        name models of `models` by id.

    Attributes
    ----------
    set : Mapping or None
        The ``set`` block, read-only.

    Raises
    ------
    TypeError
        When an element of `models` is not a `Model`.
    ValidationError
        Listing every problem by JSON pointer into the file the set would
        save (``/models/1/name``, ``/set/kind``).
    """

    __slots__ = ("_key", "_models", "_set")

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
        problems += _name_problems([m.name for m in models])
        the_set = None
        if set is not None:
            try:
                the_set = _json.plain(set, "/set")
            except ValidationError as exc:
                problems += exc.problems
            else:
                problems += _schema.problems(the_set, "#/$defs/set", "/set")
                problems += _set_problems(the_set, {m.id for m in models})
        if problems:
            raise ValidationError(problems)
        self._init(models, None if the_set is None else _schema.shaped(the_set, "#/$defs/set"))

    def _init(self, models: tuple[Model, ...], the_set: dict | None) -> None:
        put = object.__setattr__
        put(self, "_models", models)
        put(self, "_set", None if the_set is None else _freeze(the_set))
        put(self, "_key", None)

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
            Listing every problem, by JSON pointer into `doc`.
        """
        _refuse_newer(doc)
        return cls._from_plain(_json.plain(doc))

    @classmethod
    def _from_plain(cls, doc: Any) -> Self:
        _refuse_newer(doc)
        problems = _document_problems(doc)
        if problems:
            raise ValidationError(problems)
        models = tuple(Model._shaped(_schema.shaped(m, "#/$defs/model")) for m in doc["models"])
        the_set = _schema.shaped(doc["set"], "#/$defs/set") if "set" in doc else None
        out = object.__new__(cls)
        out._init(models, the_set)
        return out

    @property
    def set(self) -> Mapping[str, Any] | None:
        return self._set

    def __len__(self) -> int:
        return len(self._models)

    @overload
    def __getitem__(self, index: SupportsIndex) -> Model: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[Model]: ...
    def __getitem__(self, index):
        if isinstance(index, slice):
            return self._models[index]
        return self._models[index]

    def __iter__(self) -> Iterator[Model]:
        return iter(self._models)

    def to_dict(self) -> dict[str, Any]:
        """The file's document as plain JSON values, in the order `save` writes it."""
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
            A path, or a file object open for writing (binary or text).

        Raises
        ------
        ValidationError
            When the set has no model: a file holds at least one.
        """
        if not self._models:
            raise ValidationError([("/models", "a file needs at least one model")])
        data = _json.dumps(self.to_dict())
        if isinstance(path_or_file, str) or hasattr(path_or_file, "__fspath__"):
            with open(path_or_file, "wb") as f:
                f.write(data)
            return
        try:
            path_or_file.write(data)
        except TypeError:  # a text file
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
        reading, binary or text. Bytes go in ``io.BytesIO``.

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
