"""A time-series model's `state` (design §5.4): what an export and `Model.reanchor` share.

Both take the state from the levels up to an origin, the same way:

- `windows` is how many levels up to the origin each series' anchor holds:
  a driver's largest chain and lag, the target's chain;
- `anchor` is those levels, oldest first, ending at the origin;
- `gap` is the observed target at the origin on the link's scale (through
  the target chain) minus the linear predictor η there (§8.3).

An export (`adapters._export`) reads them from the fit's data and the
library's design; `reanchor` from a caller's history and the design it
rebuilds from ``spec`` at the new origin (D25).
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from dazmodel import _inputs, _periods, _predict
from dazmodel._errors import InputError, UnsupportedError
from dazmodel._transforms import Chain

__all__ = ["anchor", "gap", "link_scale", "reanchor", "windows"]


def windows(need: Mapping[str, int], target: str, consumed: int) -> dict[str, int]:
    """The levels up to the origin each series' anchor holds, for the series that need any.

    `need` maps each driver to the most levels before a period its terms
    read (chain and lag); the target's chain reads `consumed`.
    """
    out = {s: n for s, n in need.items() if n}
    if consumed:
        out[target] = consumed
    return out


def anchor(levels: Mapping[str, np.ndarray], window: Mapping[str, int]) -> dict[str, list[float]]:
    """``state.anchor``: each series' last `window` levels of `levels`, which end at the origin."""
    return {s: levels[s][levels[s].shape[0] - n :].tolist() for s, n in window.items()}


def link_scale(link: str, y: float) -> float:
    """An observed value of the target's mean on the scale of `link` (inf where it has none)."""
    y = np.float64(y)  # a Python float's y / (1 - y) raises at y = 1 (#94)
    with np.errstate(all="ignore"):
        if link == "logit":
            return float(np.log(y / (1.0 - y)))
        if link == "log":
            return float(np.log(y))
    return float(y)


def gap(link: str, observed: float, eta: float) -> float:
    """``state.gap``: the observed target at the origin minus η there, on the link's scale."""
    return link_scale(link, observed) - eta


# --- reanchor ---------------------------------------------------------------------------------


def _origin(origin: Any, frequency: str) -> int | None:
    if origin is None:
        return None
    period = isinstance(origin, str) or type(origin).__name__ == "Period"
    text = _inputs._text(origin) if period else None
    at = _periods.ordinal(text, frequency)
    if at is None:
        raise InputError(
            f"origin is {origin!r}, not a period of frequency {frequency!r} (such as "
            f"{_periods.EXAMPLES[frequency]})",
            period=text,
        )
    return at


def _levels(
    history: Any, names: list[str], frequency: str, origin: int | None
) -> tuple[dict[str, np.ndarray], int]:
    """Each series' levels in `history` up to the new origin, and the origin as an ordinal.

    A frame gives its periods, and the origin defaults to the last at which
    every series has a value; a mapping's arrays end at the origin, which is
    then named.
    """
    if _inputs.is_frame(history):
        n = len(history)
        if n == 0:
            raise InputError("history has no periods: give the levels up to the new origin")
        index = history.index
        first = _periods.ordinal(_inputs._text(index[0]), frequency)
        labels = _inputs.frame_periods(index, frequency, 0 if first is None else first, "history")
        last = first + n - 1
        found = _inputs.history(history, names, frequency, last)
    elif isinstance(history, Mapping):
        if origin is None:
            raise InputError(
                "history is a mapping of arrays, which have no periods: name the period they "
                f"end at, the new origin, such as origin={_periods.EXAMPLES[frequency]!r}"
            )
        found = _inputs.history(history, names, frequency, origin)
    else:
        raise TypeError(
            "history is a pandas DataFrame indexed by period or a mapping of series names to "
            f"levels ending at the new origin, not a {type(history).__name__}"
        )
    for s in names:
        if s not in found:
            raise InputError(
                f"history has no series {s!r}, which the model reads (its target and every "
                "series its terms read, in levels)",
                series=s,
            )
    if not _inputs.is_frame(history):
        return found, origin
    if origin is not None:
        if not first <= origin <= last:
            at = _periods.label(origin, frequency)
            raise InputError(
                f"origin {at} is not in the history, which runs from {labels[0]} to {labels[-1]}",
                period=at,
            )
    else:
        shared = np.flatnonzero(np.all([np.isfinite(found[s]) for s in names], axis=0))
        if not shared.size:
            raise InputError(
                "history has no period at which every series the model reads has a value: "
                f"{', '.join(repr(s) for s in names)}"
            )
        origin = first + int(shared[-1])
    return {s: a[: origin - first + 1] for s, a in found.items()}, origin


def reanchor(model: Any, history: Any, origin: Any) -> dict[str, Any]:
    """The `state` of `model` at `origin` (by default the last period of `history`'s levels).

    See `Model.reanchor`.
    """
    spec = model.spec
    if spec.get("time") is None:
        raise InputError(
            "re-anchoring moves a time-series model's origin; this model has no time layer "
            "(spec.time), so it has no state"
        )
    if model.members:
        raise UnsupportedError(
            "this model reads other models' predictions (its model terms): re-anchor each of "
            "those, then build it again at their origin with Model(..., members=...) (design §5.4)"
        )
    if spec.get("errors") is not None:
        raise UnsupportedError(
            "this model has AR errors (spec.errors), whose state dazmodel does not compute yet "
            "(design §4, §5.4)"
        )
    frequency = spec["time"]["frequency"]
    terms = spec["terms"]
    link = spec.get("link", "identity")
    target = spec["target"]["series"]
    chain = Chain(spec["target"].get("chain", ()))
    need: dict[str, int] = {}
    for t in terms:
        if t["type"] == "series":
            n = Chain(t.get("chain", ())).consumed + int(t.get("lag", 0))
            need[t["series"]] = max(need.get(t["series"], 0), n)
    reads = {**need, target: chain.consumed}  # a term never reads the target (D18)
    levels, at = _levels(history, list(reads), frequency, _origin(origin, frequency))
    label = _periods.label(at, frequency)
    for s, n in reads.items():
        if levels[s].shape[0] <= n:
            why = "its chain" if s == target else "its terms' chains and lags"
            raise InputError(
                f"series {s!r} needs {n + 1} levels up to the origin {label}, from "
                f"{_periods.label(at - n, frequency)} ({why} read {n} before a period), and "
                f"history gives {levels[s].shape[0]}",
                series=s,
                period=_periods.label(at - n, frequency),
            )

    # The design at the origin: the period "after" the one before it, as `predict` builds it.
    past = {s: a[:-1] for s, a in levels.items()}
    scenario = _inputs.Scenario("history", {s: a[-1:] for s, a in levels.items()}, [label])
    x = _predict._time_design(terms, past, scenario, frequency, at - 1, {})
    eta = float(x[0] @ np.array([t["estimate"] for t in terms], dtype=np.float64))
    k = chain.consumed + 1
    observed = levels[target][-k:]
    y = float(
        chain.forward(observed, series=target, periods=_periods.labels(at - k + 1, k, frequency))[0]
    )
    value = gap(link, y, eta)
    if not math.isfinite(value):
        raise InputError(
            f"the gap at the origin {label} is the observed target minus η on the {link} "
            f"link's scale, and {target!r} there is {float(observed[-1])!r}, which gives "
            f"{value!r}: choose an origin where it is finite",
            series=target,
            period=label,
        )
    return {
        "origin": label,
        "gap": value,
        "anchor": anchor(levels, windows(need, target, chain.consumed)),
    }
