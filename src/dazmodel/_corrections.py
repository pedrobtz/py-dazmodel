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

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from dazmodel._errors import InputError
from dazmodel._transforms import Chain

__all__ = [
    "NODES",
    "SMEARING",
    "WEIGHTS",
    "assigned",
    "back_transform",
    "described",
    "linear_part",
    "smearing_kind",
    "split",
    "spread",
]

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


# --- the back-transformation ----------------------------------------------------------------

# 40-node Gauss-Hermite quadrature for E f(Z), Z standard normal: E f(Z) ≈ Σ v_i f(t_i). The
# nodes t_i = √2 x_i and weights v_i = w_i / √π of the physicists' rule (x_i, w_i), computed
# to 80 digits by Newton's method on H_40 and correctly rounded to binary64, so every platform
# and NumPy version uses the same numbers (design §8.4). The positive half; the rule is
# symmetric. tests/test_corrections.py checks them against NumPy's hermgauss and scipy.
_HALF_NODES = (
    0.24683289602272435,
    0.7408707252859305,
    1.2360320047991582,
    1.7330905906317213,
    2.232859218634872,
    2.736208340465431,
    3.24408873299987,
    3.757559776168986,
    4.2778261563627495,
    4.8062871920938735,
    5.344605445720086,
    5.894805675372019,
    6.459423377583768,
    7.041738406453829,
    7.646163764541462,
    8.278940623659476,
    8.949504543855554,
    9.673556366934031,
    10.481560534674268,
    11.45337784154873,
)
_HALF_WEIGHTS = (
    0.1910590096619905,
    0.14992111176357065,
    0.09217657917006081,
    0.044274555202276814,
    0.016537844142569404,
    0.004773544881823361,
    0.0010558790169018153,
    0.00017707292879924017,
    2.2211771432475836e-05,
    2.048897436081461e-06,
    1.3603424215748758e-07,
    6.325897188548863e-09,
    1.9891185260277628e-10,
    4.037638581695186e-12,
    4.968088529197783e-14,
    3.389853443248325e-16,
    1.1222752068271138e-18,
    1.4486094315515919e-21,
    4.820467940200813e-25,
    1.4618398738694167e-29,
)
#: The quadrature's nodes and weights, ascending: the outermost (smallest weights) first.
NODES = np.array([-t for t in reversed(_HALF_NODES)] + list(_HALF_NODES))
WEIGHTS = np.array(list(reversed(_HALF_WEIGHTS)) + list(_HALF_WEIGHTS))


def split(chain: Chain) -> tuple[Chain, Chain]:
    """The stateless head and the linear tail of a chain without growth (``logdiff`` split)."""
    ops: list[Any] = []
    for o in chain:
        ops += [{"op": "log"}, {"op": "diff", "lag": o["lag"]}] if o["op"] == "logdiff" else [o]
    k = 0
    while k < len(ops) and ops[k]["op"] in _STATELESS:
        k += 1
    return Chain(ops[:k]), Chain(ops[k:])


def linear_part(tail: Chain, h: int) -> np.ndarray:
    """L, with L[t, j] the change in the level at horizon t for a unit change at horizon j.

    The inverse of differences is affine given the anchor: column j is the
    inverse of the j-th unit vector from a zero anchor, as `dazflow`'s
    ``_linear_matrix`` builds it.
    """
    return tail.inverse(np.eye(h), np.zeros(tail.consumed)).T


def spread(tail: Chain, sigma: np.ndarray) -> np.ndarray:
    """S_h = sqrt(Σ_j L_hj² sigma_j²), the spread of the level at each horizon (design §8.4).

    One difference of lag k (``diff``, ``seasonal_diff``, a split ``logdiff``) has
    L_hj = 1 where h - j is a multiple of k and 0 elsewhere, so S_h² = sigma_h² + S_{h-k}²:
    a cumulative sum over each class of horizons, O(H) and exact to the rounding of
    the sums (#65). Two or more differences go through the H by H linear part,
    which the reader bounds at load (`_limits.MAX_RESCORED`).
    """
    h = sigma.shape[0]
    if len(tail) != 1:
        return np.sqrt(linear_part(tail, h) ** 2 @ sigma**2)
    k = tail[0].consumed
    m = -(-h // k)  # the rows of k horizons, the last one padded
    squares = np.zeros(m * k)
    squares[:h] = sigma**2
    return np.sqrt(np.cumsum(squares.reshape(m, k), axis=0).reshape(-1)[:h])


def back_transform(
    z: np.ndarray,
    sigma: np.ndarray | None,
    chain: Chain,
    anchor: np.ndarray,
    time: Mapping[str, Any],
    levels: Sequence[float],
    quantiles: Sequence[float],
    *,
    series: str | None = None,
    periods: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, list[str]]:
    """The target's levels from the model-scale path `z`, by the correction §8.4 assigns.

    Parameters
    ----------
    z
        The model-scale mean at horizons 1..H, anchoring included.
    sigma
        Its standard error at each horizon (sqrt of x'Σx plus the residual
        variance, §8.5), errors independent across horizons; None without
        uncertainty (only for ``none`` and ``smearing``).
    chain
        The target's chain.
    anchor
        The target's levels up to the origin, oldest first; the last
        ``chain.consumed`` are read.
    time
        ``spec.time``: the correction, and its smearing values or draws
        and seed.
    levels, quantiles
        The interval levels and, for each, the two-sided quantile
        ``ppf(1 - (1 - level) / 2)`` of the model's distribution.
    series, periods
        The target's name, and one label per anchor level read, then one
        per horizon, for errors.

    Returns
    -------
    mean, lower, upper, notes
        The mean (H,), the bounds (len(levels), H) or None without levels,
        and remarks on the computation.
    """
    z = np.asarray(z, dtype=np.float64)
    h = z.shape[0]
    need = chain.consumed
    anchor = np.asarray(anchor, dtype=np.float64)
    anchor = anchor[anchor.shape[0] - need :] if need else anchor[:0]
    labels = list(periods) if periods is not None else None
    ahead = labels[-h:] if labels is not None else None
    correction = time["correction"]
    if correction == "simulation":
        mean, lower, upper = _simulated(z, sigma, chain, anchor, time, levels, series, labels)
        return mean, lower, upper, []

    head, tail = split(chain)
    notes: list[str] = []
    if tail:
        base = head.forward(anchor, series=series, periods=labels[:need] if labels else None)
        centre = tail.inverse(z, base, series=series, periods=labels)
        spread_ = None if sigma is None else spread(tail, sigma)
    else:
        centre, spread_ = z, sigma

    def inverse(values: np.ndarray) -> np.ndarray:
        return head.inverse(values, series=series, periods=ahead) if head else values

    if correction == "none":
        mean = centre
    elif correction == "smearing":
        stored = time["smearing"]
        if "factor" in stored:  # Duan's factor, the mean of exp(residual), for a log
            mean = inverse(centre) * float(stored["factor"])
        else:
            e = np.asarray(stored["residuals"], dtype=np.float64)
            mean = inverse(centre[None, :] + e[:, None]).mean(axis=0)
    elif correction == "closed_form":  # a log head: the lognormal mean
        mean = np.exp(centre + spread_**2 / 2)
    else:  # "quadrature"
        mean = _quadrature(head, centre, spread_, series, ahead, notes)

    lower = upper = None
    if levels:
        lower, upper = np.empty((len(levels), h)), np.empty((len(levels), h))
        for i, q in enumerate(quantiles):
            lower[i] = inverse(centre - q * spread_)
            upper[i] = inverse(centre + q * spread_)
    return mean, lower, upper, notes


def _quadrature(
    head: Chain,
    centre: np.ndarray,
    spread: np.ndarray,
    series: str | None,
    periods: list[str] | None,
    notes: list[str],
) -> np.ndarray:
    """E g(centre + spread Z) by 40-node Gauss-Hermite quadrature, g the head's inverse.

    A Box-Cox inverse is undefined where lmbda u + 1 <= 0. With lmbda > 0 the
    level tends to 0 there, and the nodes past that edge count as 0; with
    lmbda < 0 the level grows without bound towards the edge, so the mean is
    not defined (design §8.4).
    """
    u = centre[None, :] + spread[None, :] * NODES[:, None]
    (o,) = head
    if o["op"] == "boxcox" and o["lmbda"] != 0:
        outside = o["lmbda"] * u + 1 <= 0
        if outside.any():
            t = int(np.flatnonzero(outside.any(axis=0))[0])
            at = periods[t] if periods is not None else f"horizon {t + 1}"
            if o["lmbda"] < 0:
                raise InputError(
                    f"the mean of series {series!r} at {at} is not defined: its normal spread "
                    f"on the model's scale reaches the pole of {o} at {-1 / o['lmbda']!r}",
                    series=series,
                    period=periods[t] if periods is not None else None,
                )
            # 0 is inside the domain whatever lmbda and the centre (which may be past the edge,
            # #70): the placeholder is evaluated, then counted as 0.
            g = head.inverse(np.where(outside, 0.0, u), series=series, periods=periods)
            g[outside] = 0.0
            notes.append(
                f"{series} at {at}: the quadrature reaches below the domain of {o}, "
                "where the level is counted as 0"
            )
            return (WEIGHTS[:, None] * g).sum(axis=0)
    g = head.inverse(u, series=series, periods=periods)
    return (WEIGHTS[:, None] * g).sum(axis=0)


def _simulated(
    z: np.ndarray,
    sigma: np.ndarray,
    chain: Chain,
    anchor: np.ndarray,
    time: Mapping[str, Any],
    levels: Sequence[float],
    series: str | None,
    periods: list[str] | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Mean and quantiles of simulated level paths, in `dazflow`'s draw order (design §8.4).

    ``numpy.random.default_rng(seed).standard_normal((draws, H))``, one new
    generator per scenario, so every scenario of a horizon gets the same draws;
    row d is path d, the model-scale path ``z + sigma * eps[d]``, taken
    through the whole chain's inverse with the anchor.
    """
    eps = np.random.default_rng(int(time["seed"])).standard_normal((int(time["draws"]), z.shape[0]))
    paths = z + sigma * eps
    sims = chain.inverse(paths, anchor, series=series, periods=periods)
    mean = sims.mean(axis=0)
    if not levels:
        return mean, None, None
    lower, upper = np.empty((len(levels), z.shape[0])), np.empty((len(levels), z.shape[0]))
    for i, level in enumerate(levels):
        lower[i], upper[i] = np.quantile(sims, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return mean, lower, upper
