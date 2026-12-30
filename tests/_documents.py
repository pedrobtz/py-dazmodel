"""Documents for the container tests: the example files, their mutations, and generated files.

`EXAMPLES` are the files in `tests/files/`: design §11's example as it is
printed there, and four more that between them use every field of design
§5 (`segmented.json` a segmented set's). Their ids were computed once with `identity()` and are stored in the
files (Stage 1's tests own the id oracle).

`mutations()` lists deterministic edits of a document: every value replaced
by values of every JSON type, every key deleted, an unknown key added to
every object. `documents()` (hypothesis) generates valid files; it is defined
only when hypothesis is installed, so the NumPy-only job can import this
module.
"""

import copy
import datetime
import json
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import dazmodel as dm

FILES = Path(__file__).resolve().parent / "files"
EXAMPLES = {
    path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(FILES.glob("*.json"))
}

# One value of every JSON type, a few at the edges of the schema's bounds.
REPLACEMENTS: tuple[Any, ...] = (None, True, -1, 0, 0.5, "", "x", [], [1.0], {}, {"x": 1})


def example(name: str) -> dict:
    """A fresh copy of the example file `tests/files/<name>.json`."""
    return copy.deepcopy(EXAMPLES[name])


def paths(value: Any, path: tuple = (), *, ends_only: bool = False) -> Iterator[tuple]:
    """Every location in `value`, the root first, as a tuple of keys and indices.

    With `ends_only`, only the first and last element of each array: the
    schema's arrays are uniform, so the elements between add only time.
    """
    yield path
    if isinstance(value, dict):
        for key, item in value.items():
            yield from paths(item, (*path, key), ends_only=ends_only)
    elif isinstance(value, list):
        indices = sorted({0, len(value) - 1}) if ends_only and value else range(len(value))
        for i in indices:
            yield from paths(value[i], (*path, i), ends_only=ends_only)


def get(doc: Any, path: tuple) -> Any:
    for step in path:
        doc = doc[step]
    return doc


def replaced(doc: Any, path: tuple, value: Any) -> Any:
    """A copy of `doc` with the value at `path` replaced."""
    if not path:
        return copy.deepcopy(value)
    out = copy.deepcopy(doc)
    get(out, path[:-1])[path[-1]] = copy.deepcopy(value)
    return out


def deleted(doc: Any, path: tuple) -> Any:
    """A copy of `doc` without the value at `path` (a key, or an array element)."""
    out = copy.deepcopy(doc)
    del get(out, path[:-1])[path[-1]]
    return out


def pointer(path: tuple) -> str:
    return "".join("/" + str(step).replace("~", "~0").replace("/", "~1") for step in path)


def mutations(doc: Any) -> Iterator[tuple[str, Any]]:
    """Deterministic edits of `doc`, each as (description, edited copy)."""
    for path in paths(doc, ends_only=True):
        for value in REPLACEMENTS:
            yield f"{pointer(path) or '(root)'} = {json.dumps(value)}", replaced(doc, path, value)
        if path:
            yield f"delete {pointer(path)}", deleted(doc, path)
        node = get(doc, path)
        if isinstance(node, dict):
            yield f"add {pointer(path)}/x_new", replaced(doc, (*path, "x_new"), 1)


try:  # absent from the NumPy-only job
    import hypothesis  # noqa: F401
except ImportError:  # pragma: no cover - only in the core-only environment
    pass
else:
    from hypothesis import assume
    from hypothesis import strategies as st

    from dazmodel._corrections import assigned, smearing_kind
    from dazmodel._limits import MAX_DRAWS

    names = st.text(alphabet="abcxyz_0123", min_size=1, max_size=6)
    floats = st.floats(allow_nan=False, allow_infinity=False)
    small = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False)
    positive = st.floats(min_value=1e-6, max_value=1e6)
    json_values = st.recursive(
        st.none()
        | st.booleans()
        | floats
        | st.integers(min_value=-(2**53) + 1, max_value=2**53 - 1)
        | st.text(max_size=5),
        lambda inner: (
            st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=4), inner, max_size=3)
        ),
        max_leaves=8,
    )
    # Unknown keys: never one the schema names (the "x_" prefix is not used by the format).
    unknown_keys = st.text(alphabet="abc", min_size=1, max_size=3).map(lambda s: "x_" + s)
    # Days of the calendar with four-digit years, as the card writes them (§5.5).
    dates = st.dates(min_value=datetime.date(1000, 1, 1)).map(datetime.date.isoformat)
    # Strings the schema's date pattern accepts, days the calendar has not among them: the 29th
    # to 31st of every month, Feb 29 of centuries, year 0000, and a trailing newline the
    # pattern's `$` lets through. jsonschema accepts every one; the reader refuses those that
    # are not days (D23, #110). `documents()` draws `dates`, since its files must load.
    pattern_dates = (
        st.tuples(
            st.sampled_from([0, 1, 1900, 2000, 2024, 2027, 2100, 9999])
            | st.integers(min_value=0, max_value=9999),
            st.integers(min_value=1, max_value=12),
            st.sampled_from([28, 29, 30, 31]) | st.integers(min_value=1, max_value=31),
            st.sampled_from(["", "", "", "\n"]),
        ).map(lambda t: f"{t[0]:04d}-{t[1]:02d}-{t[2]:02d}{t[3]}")
        | st.sampled_from(
            [
                "2027-02-29",
                "1900-02-29",
                "2100-02-29",
                "2000-02-29",
                "2024-02-29",
                "2026-04-31",
                "2026-06-31",
                "2026-09-31",
                "2026-11-31",
                "2026-02-30",
                "0000-01-01",
                "0001-01-01",
                "9999-12-31",
                "2024-01-01\n",
            ]
        )
        | dates
    )

    @st.composite
    def periods(draw, frequency: str) -> str:
        year = draw(st.integers(min_value=1900, max_value=2100))
        if frequency == "Y":
            return f"{year}"
        if frequency == "Q":
            return f"{year}Q{draw(st.integers(min_value=1, max_value=4))}"
        return f"{year}-{draw(st.integers(min_value=1, max_value=12)):02d}"

    ALL_OPERATIONS = ["diff", "seasonal_diff", "log", "logdiff", "growth", "logit", "boxcox"]
    # Without spec.time a term's chain has only these, and no lag (design §5.3, 2026-12-17).
    STATELESS_OPERATIONS = ["log", "logit", "boxcox"]

    @st.composite
    def operations(draw, ops=tuple(ALL_OPERATIONS)) -> dict:
        op = draw(st.sampled_from(ops))
        if op in ("diff", "logdiff", "growth"):
            return {"op": op, "lag": draw(st.integers(min_value=1, max_value=12))}
        if op == "seasonal_diff":
            return {"op": op, "period": draw(st.integers(min_value=1, max_value=12))}
        if op == "boxcox":
            return {"op": op, "lmbda": draw(st.floats(min_value=-2, max_value=2))}
        return {"op": op}

    chains = st.lists(operations(), max_size=3)
    stateless_chains = st.lists(operations(tuple(STATELESS_OPERATIONS)), max_size=3)

    @st.composite
    def terms(draw, name: str, frequency: str | None, target: str) -> dict:
        kinds = ["const", "series"] + (["trend"] if frequency else [])
        kind = draw(st.sampled_from(kinds))
        term: dict[str, Any] = {"name": name, "type": kind}
        if kind == "series":
            # With time, no term reads the target's series (design §5.3, 2026-12-17).
            term["series"] = draw(names.filter(lambda s: s != target) if frequency else names)
            if draw(st.booleans()):
                term["chain"] = draw(chains if frequency else stateless_chains)
            if draw(st.booleans()):
                term["lag"] = draw(st.integers(min_value=0, max_value=8 if frequency else 0))
        elif kind == "trend":
            term["start"] = draw(periods(frequency))
        term["estimate"] = draw(floats)
        return term

    @st.composite
    def uncertainties(draw, n: int) -> dict:
        kind = draw(st.sampled_from(["nonrobust", "HC0", "HC1", "HC2", "HC3", "HAC"]))
        covariance: dict[str, Any] = {"type": kind}
        if kind == "HAC":
            covariance["maxlags"] = draw(st.integers(min_value=0, max_value=12))
        # Symmetric, as the reader requires (design §5.3): the lower triangle, mirrored.
        lower = draw(st.lists(small, min_size=n * (n + 1) // 2, max_size=n * (n + 1) // 2))
        values = iter(lower)
        matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                matrix[i][j] = matrix[j][i] = next(values)
        covariance["matrix"] = matrix
        out: dict[str, Any] = {"covariance": covariance}
        if draw(st.booleans()):
            out["residual_sd"] = draw(st.floats(min_value=0, max_value=1e3))
        dist = draw(st.sampled_from(["t", "normal"]))
        if dist == "t" or draw(st.booleans()):
            out["df"] = draw(st.floats(min_value=0.5, max_value=1e6))
        out["dist"] = dist
        if draw(st.booleans()):
            out["family"] = draw(st.sampled_from(["gaussian", "binomial", "poisson"]))
        return out

    @st.composite
    def target_chains(draw) -> list:
        """Target chains that §8.4 assigns a correction (design §8.4, 2026-12-17)."""
        kind = draw(st.sampled_from(["linear", "head", "growth"]))
        tail = draw(st.lists(operations(("diff", "seasonal_diff")), max_size=2))
        if kind == "linear":
            return tail
        if kind == "head":
            return [draw(operations(("log", "logit", "boxcox", "logdiff"))), *tail]
        chain = draw(chains)
        at = draw(st.integers(min_value=0, max_value=len(chain)))
        return [*chain[:at], draw(operations(("growth",))), *chain[at:]]

    @st.composite
    def times(draw, frequency: str, chain: list) -> dict:
        rule = draw(st.sampled_from(["carry", "decay", "none"]))
        anchoring: dict[str, Any] = {"rule": rule}
        if rule == "decay":
            anchoring["decay"] = draw(st.floats(min_value=0, max_value=1))
        correction = assigned(chain)  # the reader refuses any other (design §8.4)
        out: dict[str, Any] = {
            "frequency": frequency,
            "anchoring": anchoring,
            "correction": correction,
        }
        if correction == "smearing":
            if smearing_kind(chain) == "factor":
                out["smearing"] = {"factor": draw(positive)}
            else:
                out["smearing"] = {"residuals": draw(st.lists(small, min_size=1, max_size=4))}
        if correction == "simulation":
            out["draws"] = draw(st.integers(min_value=1, max_value=MAX_DRAWS))
            out["seed"] = draw(st.integers(min_value=0, max_value=2**53 - 1))
        return out

    @st.composite
    def specs(draw) -> tuple[dict, str | None]:
        frequency = draw(st.sampled_from([None, "M", "Q", "Y"]))
        link = draw(st.sampled_from([None, "identity", "logit", "log"]))
        target: dict[str, Any] = {"series": draw(names)}
        if link in (None, "identity") and draw(st.booleans()):
            target["chain"] = draw(target_chains()) if frequency else []
        term_names = draw(st.lists(names, min_size=1, max_size=4, unique=True))
        spec: dict[str, Any] = {
            "kind": "linear",
            "target": target,
            "terms": [draw(terms(name, frequency, target["series"])) for name in term_names],
        }
        if link is not None:
            spec["link"] = link
        # AR errors rarely, since no check rescores them (0.2), and a check mostly: hypothesis
        # leans to a list's first element. 433 of 1,000 models carry one (#49 item 10: 98 of 911).
        if draw(st.sampled_from([False, False, False, True])):
            spec["errors"] = {
                "ar": draw(
                    st.lists(st.floats(min_value=-0.99, max_value=0.99), min_size=1, max_size=3)
                )
            }
        if frequency:
            spec["time"] = draw(times(frequency, target.get("chain", [])))
        # Closed forms, quadrature and simulation integrate over the standard error (§8.4).
        integrates = frequency and spec["time"]["correction"] not in ("none", "smearing")
        choice = "object" if integrates else draw(st.sampled_from(["absent", "null", "object"]))
        if choice == "null":
            spec["uncertainty"] = None
        elif choice == "object":
            spec["uncertainty"] = draw(uncertainties(len(term_names)))
        return spec, frequency

    @st.composite
    def checks(draw, entry: dict, frequency: str | None) -> dict | None:
        """A check that rescores (design §8.6): `predict`'s mean on drawn input, or None.

        The input gives every series the terms read, one value per row or
        period; a model that cannot score it (an anchor too short, a value
        outside a chain's domain, AR errors) gets no check.
        """
        series = sorted({t["series"] for t in entry["spec"]["terms"] if t["type"] == "series"})
        rows = draw(st.integers(min_value=1, max_value=3))
        values = st.lists(st.floats(min_value=0.01, max_value=0.99), min_size=rows, max_size=rows)
        data = {s: draw(values) for s in series}
        if not frequency and rows == 1 and draw(st.booleans()):
            data = {s: v[0] for s, v in data.items()}  # a scalar is one row
        check: dict[str, Any] = {"input": data}
        try:
            model = dm.Model.from_dict({k: v for k, v in entry.items() if k != "checks"})
            with warnings.catch_warnings():  # an overflow on the way is no check either
                warnings.simplefilter("error", RuntimeWarning)
                mean = model.predict({"check": data} if frequency else data, levels=()).mean
        # Only the package's refusals and an overflow: a TypeError would hide a crash on a
        # valid generated model (#49 item 10), which must fail the test that drew it.
        except (dm.DazmodelError, RuntimeWarning):
            return None
        check["mean"] = mean.tolist() if frequency or rows > 1 else mean.item()
        if frequency:
            check["origin"] = entry["state"]["origin"]
        return check

    @st.composite
    def model_entries(draw, name: str) -> dict:
        spec, frequency = draw(specs())
        entry: dict[str, Any] = {"name": name, "id": dm.identity(spec), "spec": spec}
        if frequency:
            anchor = draw(
                st.dictionaries(names, st.lists(small, min_size=1, max_size=4), max_size=3)
            )
            if draw(st.booleans()):  # levels for every series the model reads, so a check can
                read = {t["series"] for t in spec["terms"] if t["type"] == "series"}  # rescore
                for s in sorted(read | {spec["target"]["series"]}):  # (#49 item 10)
                    anchor[s] = draw(st.lists(st.floats(0.5, 2.0), min_size=20, max_size=24))
            entry["state"] = {
                "origin": draw(periods(frequency)),
                "gap": draw(floats),
                "anchor": anchor,
            }
        if draw(st.booleans()):
            entry["inputs"] = draw(
                st.dictionaries(
                    names,
                    st.fixed_dictionaries(
                        {},
                        optional={
                            "unit": st.text(max_size=4),
                            "range": st.lists(small, min_size=2, max_size=2),
                            "expected_sign": st.sampled_from([-1, 0, 1]),
                        },
                    ),
                    max_size=2,
                )
            )
        if draw(st.booleans()):
            entry["fit"] = draw(
                st.fixed_dictionaries(
                    {},
                    optional={
                        "estimator": st.none() | st.text(max_size=8),
                        "library": st.none() | st.text(max_size=8),
                        "sample": st.fixed_dictionaries(
                            {},
                            optional={"n": st.none() | st.integers(min_value=0, max_value=10**6)},
                        ),
                        "r2": floats,
                    },
                )
            )
        if draw(st.booleans()):
            entry["provenance"] = draw(
                st.fixed_dictionaries(
                    {},
                    optional={
                        "producer": st.text(max_size=8),
                        "supersedes": st.none() | st.just("sha256:" + "ab" * 32),
                        "inference": st.sampled_from(["naive", "post_selection_naive"]),
                    },
                )
            )
        if draw(st.booleans()):  # #93: the card's fields, and keys it does not read
            card = draw(
                st.fixed_dictionaries(
                    {},
                    optional={
                        "purpose": st.text(max_size=8),
                        "owner": st.text(max_size=8),
                        "limitations": st.lists(st.text(max_size=5), max_size=2),
                        "approval": st.fixed_dictionaries(
                            {"reviewer": st.text(max_size=5), "date": dates}
                        ),
                        "review_date": dates,
                    },
                )
            )
            for key in draw(st.lists(unknown_keys, max_size=1)):
                card[key] = draw(json_values)
            entry["card"] = card
        if draw(st.sampled_from([True, True, True, False])):  # mostly, as AR errors above
            check = draw(checks(entry, frequency))
            if check is not None:
                entry["checks"] = [check]
        for key in draw(st.lists(unknown_keys, max_size=2, unique=True)):
            entry[key] = draw(json_values)
        return entry

    key_values = {
        "string": st.text(alphabet="abc é", min_size=1, max_size=3),
        "integer": st.integers(min_value=-(2**53) + 1, max_value=2**53 - 1) | st.integers(-3, 3),
    }

    @st.composite
    def segmented_sets(draw, ids: list[str]) -> dict:
        """A valid segmented set of these models: each reached, one route per key (§5.6)."""
        by = draw(st.lists(names, min_size=1, max_size=2, unique=True))
        types = {column: draw(st.sampled_from(sorted(key_values))) for column in by}
        keys = st.tuples(*(key_values[types[c]] for c in by))
        extra = draw(st.integers(min_value=0, max_value=2))
        routed = draw(
            st.lists(keys, min_size=len(ids) + extra, max_size=len(ids) + extra, unique=True)
        )
        targets = ids + [draw(st.sampled_from(ids)) for _ in range(extra)]
        routes = []
        for key, model_id in zip(routed, draw(st.permutations(targets)), strict=True):
            route: dict[str, Any] = {"key": dict(zip(by, key, strict=True)), "id": model_id}
            if draw(st.booleans()):
                route[draw(unknown_keys)] = draw(json_values)  # an annotation, kept
            routes.append(route)
        the_set: dict[str, Any] = {"kind": "segmented", "by": by, "routes": routes}
        fallback = draw(st.sampled_from(["absent", "null", "model"]))
        if fallback != "absent":
            the_set["fallback"] = draw(st.sampled_from(ids)) if fallback == "model" else None
        if draw(st.booleans()):
            the_set["selected"] = None
        return the_set

    @st.composite
    def readers(draw, models: list[dict]) -> dict | None:
        """A model with a `model` term on each of `models` it can share its rows with."""
        first = draw(st.sampled_from(models))
        time, state = first["spec"].get("time"), first.get("state")

        def rows(m):
            timed = "time" in m["spec"]
            return (m["spec"]["time"]["frequency"], m["state"]["origin"]) if timed else None

        read = [m for m in models if rows(m) == rows(first)]
        spec: dict[str, Any] = {
            "kind": "linear",
            "target": {"series": "the readers target"},  # no drawn name has it
            "terms": [
                {"name": m["name"], "type": "model", "model": m["id"], "estimate": draw(small)}
                for m in read
            ],
        }
        if time is not None:
            spec["time"] = {
                "frequency": time["frequency"],
                "anchoring": {"rule": "none"},
                "correction": "none",
            }
        name = "a reader of models"
        entry: dict[str, Any] = {"name": name, "id": dm.identity(spec), "spec": spec}
        if time is not None:
            entry["state"] = {"origin": state["origin"], "gap": 0.0, "anchor": {}}
        return entry

    @st.composite
    def documents(draw) -> dict:
        model_names = draw(st.lists(names, min_size=1, max_size=4, unique=True))
        models = [draw(model_entries(name)) for name in model_names]
        # One spec is one model in a file (design §5.6).
        assume(len({m["id"] for m in models}) == len(models))
        # Sometimes a model of some of them (design §5.3), which may come before them.
        reader = draw(st.none() | readers(models))
        if reader is not None:
            models.insert(draw(st.integers(min_value=0, max_value=len(models))), reader)
        doc: dict[str, Any] = {"schema": "dazmodel/1", "models": models}
        # A segmented set routes rows, so its models have no time layer (design §5.6).
        if all("time" not in m["spec"] for m in models) and draw(st.booleans()):
            doc["set"] = draw(segmented_sets([m["id"] for m in models]))
        elif draw(st.booleans()):
            ids = [m["id"] for m in models]
            entry_ids = draw(st.lists(st.sampled_from(ids), unique=True, max_size=len(ids)))
            the_set: dict[str, Any] = {
                "kind": draw(st.sampled_from(["search", "challenge", "collection"]))
            }
            if entry_ids:
                the_set["entries"] = {
                    i: {
                        "rank": rank,
                        "tie_group": draw(st.integers(min_value=1, max_value=3)),
                        "changes": [],
                    }
                    for rank, i in enumerate(entry_ids, start=1)
                }
            if draw(st.booleans()):
                the_set["selected"] = draw(
                    st.none()
                    | st.sampled_from(ids).map(lambda i: {"id": i, "reviewer": "pb", "reason": "r"})
                )
            doc["set"] = the_set
        return doc
