"""Back to the target's levels (design §8.4): which correction a chain takes, and computing it.

`assigned` is §8.4's table as a rule on the target chain, which the reader
applies at load (a file whose ``time.correction`` is not the one its chain
takes is refused). Write ``logdiff(lag=k)`` as ``log`` then ``diff(lag=k)``;
then a chain is either

- a **head** of at most one stateless operation (``log``, ``logit``,
  ``boxcox``) followed by a **tail** of differences (``diff``,
  ``seasonal_diff``), whose level at each horizon is a monotone function of
  one normal variable, or
- a chain with a ``growth``, whose levels are simulated.

| Head | Tail | Correction |
| --- | --- | --- |
| none | any | ``none`` (linear) |
| ``log`` | none | ``smearing``, one stored factor |
| ``log`` | differences | ``closed_form`` |
| ``boxcox`` | none | ``smearing``, stored residuals |
| ``boxcox`` | differences | ``quadrature`` |
| ``logit`` | any | ``quadrature`` |
| a chain with ``growth`` | | ``simulation`` |

Any other chain (two stateless operations, or one after a difference) has no
correction in §8.4 and is refused.
"""

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["SMEARING", "assigned", "described", "smearing_kind"]

_STATELESS = frozenset({"log", "logit", "boxcox"})
_LINEAR = frozenset({"diff", "seasonal_diff"})

#: The smearing value each lag-free head stores (§8.4, §14).
SMEARING = {"log": "factor", "boxcox": "residuals"}


def _names(chain: Iterable[Mapping[str, Any]]) -> list[str]:
    """The operations' names, ``logdiff`` written as ``log`` then ``diff``."""
    out: list[str] = []
    for o in chain:
        out += ["log", "diff"] if o["op"] == "logdiff" else [o["op"]]
    return out


def _head_and_tail(chain: Iterable[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    names = _names(chain)
    k = 0
    while k < len(names) and names[k] in _STATELESS:
        k += 1
    return names[:k], names[k:]


def assigned(chain: Iterable[Mapping[str, Any]]) -> str | None:
    """The correction §8.4 assigns to a target chain, or None when it assigns none.

    Parameters
    ----------
    chain
        The target's operations, as a file or a `Chain` holds them.

    Returns
    -------
    str or None
        ``none``, ``smearing``, ``closed_form``, ``quadrature`` or
        ``simulation``.
    """
    chain = list(chain)
    if any(o["op"] == "growth" for o in chain):
        return "simulation"
    head, tail = _head_and_tail(chain)
    if any(name not in _LINEAR for name in tail) or len(head) > 1:
        return None
    if not head:
        return "none"
    if head[0] == "logit" or tail:
        return "closed_form" if head[0] == "log" else "quadrature"
    return "smearing"


def smearing_kind(chain: Iterable[Mapping[str, Any]]) -> str | None:
    """``factor`` for a lag-free log, ``residuals`` for a lag-free boxcox, else None."""
    chain = list(chain)
    if assigned(chain) != "smearing":
        return None
    return SMEARING[_head_and_tail(chain)[0][0]]


def described() -> str:
    """The rule in one sentence, for the reader's message about a chain it refuses."""
    return (
        "a target chain is at most one of log, logit and boxcox followed by differences "
        "(diff, seasonal_diff; logdiff counts as log then diff), or a chain with a growth"
    )
