"""Back to the target's levels (design §8.4): the corrections, against their oracles.

- Closed forms and quadrature: the mean equals `scipy.integrate.quad` of the
  inverse (scipy's own `exp`, `expit`, `inv_boxcox`) over the normal density,
  to a relative 1e-12, and the bounds are the inverses of scipy's normal
  quantiles. The centre and spread of the normal variable are worked out by
  hand here (a difference cumulates the mean and adds the variances).
- Against `dazflow`'s simulated means: within four Monte Carlo standard errors
  at 100,000 draws. `dazflow` reads its standard deviation from the widest
  interval (`_sigma`), so the forecast it is given has intervals that encode
  exactly the sigma given to `dazmodel` (D12).
- Linear chains, smearing and simulated `growth` against `dazflow`'s
  `back_transform` to 1e-10, the same forecast and history.
- The quadrature rule's nodes and weights against NumPy's `hermgauss` and
  scipy's `roots_hermitenorm`, and the normal moments they must integrate.

The `core` tests work the same numbers by hand with NumPy.
"""

import math
import re
from statistics import NormalDist

import numpy as np
import pytest

import dazmodel as dm
from dazmodel import Chain, InputError, parse_chain
from dazmodel._corrections import NODES, WEIGHTS, back_transform, linear_part, split, spread

try:  # absent from the NumPy-only job
    import hypothesis
except ImportError:  # pragma: no cover - only in the core-only environment
    hypothesis = None

H = 4
QUARTERS = ["2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3", "2026Q4", "2027Q1", "2027Q2"]


def _time(correction, **extra):
    return {"frequency": "Q", "anchoring": {"rule": "none"}, "correction": correction, **extra}


def _ours(chain_text, z, sigma, anchor, correction, levels=(), quantiles=(), **extra):
    c = parse_chain(chain_text)
    return back_transform(
        np.asarray(z, dtype=float),
        None if sigma is None else np.asarray(sigma, dtype=float),
        c,
        np.asarray(anchor, dtype=float),
        _time(correction, **extra),
        levels,
        quantiles,
        series="y",
    )


# --- the quadrature rule (core) ---------------------------------------------------------------


@pytest.mark.core
def test_the_rule_has_40_symmetric_nodes_and_weights_that_sum_to_one():
    assert NODES.shape == WEIGHTS.shape == (40,)
    np.testing.assert_array_equal(NODES, -NODES[::-1])
    np.testing.assert_array_equal(WEIGHTS, WEIGHTS[::-1])
    assert np.all(np.diff(NODES) > 0) and np.all(WEIGHTS > 0)
    assert abs(WEIGHTS.sum() - 1.0) < 1e-15


@pytest.mark.core
@pytest.mark.parametrize("k", range(0, 40))
def test_the_rule_integrates_the_normal_moments_up_to_degree_79(k):
    expected = math.prod(range(1, 2 * k, 2))  # E Z^2k = (2k - 1)!!
    assert math.isclose((WEIGHTS * NODES ** (2 * k)).sum(), expected, rel_tol=1e-12)
    assert abs((WEIGHTS * NODES ** (2 * k + 1)).sum()) <= 1e-12 * expected * 10


@pytest.mark.core
def test_the_nodes_and_weights_equal_numpys_hermgauss():
    x, w = np.polynomial.hermite.hermgauss(40)

    np.testing.assert_allclose(NODES, np.sqrt(2) * x, rtol=1e-15, atol=0)
    np.testing.assert_allclose(WEIGHTS, w / np.sqrt(np.pi), rtol=1e-13, atol=0)


@pytest.mark.oracle("scipy")
def test_the_nodes_and_weights_equal_scipys_probabilists_rule():
    from scipy.special import roots_hermitenorm

    t, w = roots_hermitenorm(40)

    np.testing.assert_allclose(NODES, t, rtol=1e-14, atol=0)
    # scipy's outermost weights (below 1e-20) are off by about 1.5e-13 of themselves; ours
    # are correctly rounded from 80 digits and integrate the moments (above).
    np.testing.assert_allclose(WEIGHTS, w / math.sqrt(2 * math.pi), rtol=1e-12, atol=0)


# --- by hand (core) ---------------------------------------------------------------------------

Z = np.array([0.01, -0.02, 0.03, 0.005])
SIGMA = np.array([0.02, 0.025, 0.03, 0.04])


@pytest.mark.core
def test_a_linear_chain_inverts_the_mean_and_adds_the_variances():
    q = 1.959963984540054
    mean, lower, upper, notes = _ours("diff(lag=1)", Z, SIGMA, [7.0, 5.0], "none", (0.95,), (q,))

    np.testing.assert_allclose(mean, 5.0 + np.cumsum(Z), rtol=1e-15)
    np.testing.assert_allclose(upper[0] - mean, q * np.sqrt(np.cumsum(SIGMA**2)), rtol=1e-14)
    np.testing.assert_allclose(mean - lower[0], q * np.sqrt(np.cumsum(SIGMA**2)), rtol=1e-14)
    assert notes == []


@pytest.mark.core
def test_the_linear_part_of_differences_is_their_impulse_response():
    np.testing.assert_array_equal(linear_part(parse_chain("diff(lag=1)"), 3), np.tril(np.ones(3)))
    np.testing.assert_array_equal(
        linear_part(parse_chain("seasonal_diff(period=2)"), 4),
        [[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]],
    )
    np.testing.assert_array_equal(
        linear_part(parse_chain("diff(lag=1), diff(lag=1)"), 3), [[1, 0, 0], [2, 1, 0], [3, 2, 1]]
    )


ONE_DIFFERENCE = [
    "diff(lag=1)",
    "diff(lag=2)",
    "seasonal_diff(period=4)",
    "seasonal_diff(period=12)",
]


@pytest.mark.core
@pytest.mark.parametrize("text", ONE_DIFFERENCE)
def test_the_spread_through_one_difference_is_the_linear_parts_issue_65(text):
    """S_h by cumulative sums equals sqrt(L² σ²) to 1e-15, and the exactly rounded sum."""
    tail = parse_chain(text)
    k = tail.consumed
    rng = np.random.default_rng(65)
    for h in [*range(1, 30), 64, 200]:
        sigma = rng.uniform(0.01, 3.0, h)
        got = spread(tail, sigma)
        matrix = np.sqrt(linear_part(tail, h) ** 2 @ sigma**2)
        exact = np.sqrt([math.fsum(sigma[t::-k] ** 2) for t in range(h)])
        np.testing.assert_allclose(got, matrix, rtol=1e-15, atol=0)
        np.testing.assert_allclose(got, exact, rtol=1e-15, atol=0)


@pytest.mark.core
def test_the_spread_through_two_differences_is_the_linear_parts():
    tail = parse_chain("diff(lag=1), seasonal_diff(period=4)")
    sigma = np.linspace(0.1, 1.0, 9)

    np.testing.assert_array_equal(
        spread(tail, sigma), np.sqrt(linear_part(tail, 9) ** 2 @ sigma**2)
    )


@pytest.mark.core
def test_an_empty_chain_returns_the_model_scale_path_and_bounds():
    mean, lower, upper, _ = _ours("", Z, SIGMA, [], "none", (0.8,), (1.25,))

    np.testing.assert_array_equal(mean, Z)
    np.testing.assert_array_equal(lower[0], Z - 1.25 * SIGMA)
    np.testing.assert_array_equal(upper[0], Z + 1.25 * SIGMA)


@pytest.mark.core
def test_a_log_target_smears_by_its_factor_and_inverts_its_bounds():
    mean, lower, upper, _ = _ours(
        "log", Z, SIGMA, [], "smearing", (0.9,), (1.6,), smearing={"factor": 1.003}
    )

    np.testing.assert_allclose(mean, np.exp(Z) * 1.003, rtol=1e-15)
    np.testing.assert_allclose(lower[0], np.exp(Z - 1.6 * SIGMA), rtol=1e-15)
    np.testing.assert_allclose(upper[0], np.exp(Z + 1.6 * SIGMA), rtol=1e-15)


@pytest.mark.core
def test_a_boxcox_target_smears_over_its_residuals():
    e = np.array([-0.1, 0.05, 0.08])
    mean, *_ = _ours(
        "boxcox(lmbda=0.5)", Z, None, [], "smearing", smearing={"residuals": e.tolist()}
    )

    expected = np.mean((1 + 0.5 * (Z[None, :] + e[:, None])) ** 2, axis=0)
    np.testing.assert_allclose(mean, expected, rtol=1e-14)


@pytest.mark.core
@pytest.mark.parametrize("chain", ["log, diff(lag=1)", "logdiff(lag=1)"])
def test_the_closed_form_is_the_lognormal_mean_of_the_cumulated_path(chain):
    mean, lower, upper, _ = _ours(chain, Z, SIGMA, [4.0, 100.0], "closed_form", (0.5,), (0.67,))

    centre = math.log(100.0) + np.cumsum(Z)
    spread = np.sqrt(np.cumsum(SIGMA**2))
    np.testing.assert_allclose(mean, np.exp(centre + spread**2 / 2), rtol=1e-14)
    np.testing.assert_allclose(lower[0], np.exp(centre - 0.67 * spread), rtol=1e-14)
    np.testing.assert_allclose(upper[0], np.exp(centre + 0.67 * spread), rtol=1e-14)


@pytest.mark.core
def test_logdiff_is_split_as_log_then_diff():
    head, tail = split(parse_chain("logdiff(lag=4), seasonal_diff(period=2)"))

    assert str(head) == "log" and str(tail) == "diff(lag=4), seasonal_diff(period=2)"
    assert split(parse_chain("logit, diff(lag=1)")) == (parse_chain("logit"), parse_chain("diff"))
    assert split(Chain()) == (Chain(), Chain())


@pytest.mark.core
def test_growth_paths_are_simulated_in_dazflows_draw_order():
    """numpy.random.default_rng(seed).standard_normal((draws, H)): row d is path d."""
    mean, lower, upper, _ = _ours(
        "growth(lag=1)", Z, SIGMA, [9.0, 2.0], "simulation", (0.9,), (1.0,), draws=50, seed=11
    )

    eps = np.random.default_rng(11).standard_normal((50, H))
    paths = 2.0 * np.cumprod(1.0 + (Z + SIGMA * eps), axis=1)
    np.testing.assert_allclose(mean, paths.mean(axis=0), rtol=1e-14)
    np.testing.assert_allclose(lower[0], np.quantile(paths, 0.05, axis=0), rtol=1e-14)
    np.testing.assert_allclose(upper[0], np.quantile(paths, 0.95, axis=0), rtol=1e-14)


@pytest.mark.core
def test_a_simulated_path_with_no_level_names_the_series_and_period():
    # Mutation testing (Stage 11): nothing checked that a simulated path's error names them.
    # exp(800) overflows, so the inverse of log has no finite level at the first horizon.
    with pytest.raises(InputError, match="the inverse of log gives a level") as caught:
        back_transform(
            np.array([800.0]),
            np.array([0.1]),
            parse_chain("growth(lag=1), log"),
            np.array([9.0, 2.0]),
            _time("simulation", draws=10, seed=1),
            (),
            (),
            series="y",
            periods=["2025Q4", "2026Q1"],
        )

    assert (caught.value.series, caught.value.period) == ("y", "2026Q1")


@pytest.mark.core
def test_a_boxcox_quadrature_past_its_domain_counts_the_level_as_zero_and_says_so():
    # lmbda 0.5: no level below u = -2. The centre is 10 spreads above it, so the two
    # outermost nodes fall outside (they lie 10.48 and 11.45 spreads out).
    mean, _, _, notes = _ours("boxcox(lmbda=0.5), diff(lag=1)", [0.5], [0.25], [1.0], "quadrature")

    u = 0.5 + 0.25 * NODES
    expected = (WEIGHTS * np.where(u > -2, (1 + 0.5 * u) ** 2, 0.0)).sum()
    assert mean[0] == pytest.approx(expected, rel=1e-15)
    assert mean[0] == pytest.approx((1 + 0.25) ** 2 + 0.25**2 * 0.25, rel=1e-12)
    assert len(notes) == 1 and "counted as 0" in notes[0]
    # Near the edge (2.8 spreads) the nodes past it carry weight: each counts as 0.
    near, *_ = _ours("boxcox(lmbda=0.5), diff(lag=1)", [0.5], [0.9], [1.0], "quadrature")
    u = 0.5 + 0.9 * NODES
    assert near[0] == pytest.approx(
        (WEIGHTS * np.where(u > -2, (1 + 0.5 * u) ** 2, 0)).sum(), rel=1e-14
    )
    assert near[0] != pytest.approx((WEIGHTS * (1 + 0.5 * u) ** 2).sum(), rel=1e-6)


@pytest.mark.core
def test_a_boxcox_quadrature_past_its_pole_is_refused():
    # lmbda -0.5: the level is unbounded towards u = 2, so the mean does not exist.
    with pytest.raises(InputError, match="not defined") as caught:
        back_transform(
            np.array([0.5, 1.5]),
            np.array([0.1, 0.1]),
            parse_chain("boxcox(lmbda=-0.5)"),
            np.array([]),
            _time("quadrature"),
            (),
            (),
            series="y",
            periods=["2026Q1", "2026Q2"],
        )
    assert caught.value.series == "y" and caught.value.period == "2026Q2"


# --- against scipy: quad over the normal density ----------------------------------------------


def _scipy_inverse(head_text):
    from scipy import special

    if head_text == "log":
        return np.exp
    if head_text == "logit":
        return special.expit
    lmbda = float(head_text.split("=")[1].rstrip(")"))

    def inverse(u):  # 0 below the domain, where the level tends to 0 (design §8.4)
        u = np.asarray(u, dtype=float)
        with np.errstate(all="ignore"):
            return np.where(lmbda * u + 1 > 0, special.inv_boxcox(u, lmbda), 0.0)

    return inverse


def _quad_mean(g, c, s):
    """E g(U), U ~ N(c, s²), by adaptive quadrature over ±40 standard deviations."""
    from scipy import integrate, stats

    value, _ = integrate.quad(
        lambda u: g(u) * stats.norm.pdf(u, c, s),
        c - 40 * s,
        c + 40 * s,
        points=[c],
        epsabs=0.0,
        epsrel=1e-13,
        limit=500,
    )
    return value


# (chain, head, the correction, anchor): the anchor's last level, through the head, is where
# the differences start.
NORMAL_CASES = [
    ("log, diff(lag=1)", "log", "closed_form", [1.0, 50.0]),
    ("logdiff(lag=1)", "log", "closed_form", [1.0, 50.0]),
    ("log, seasonal_diff(period=2)", "log", "closed_form", [40.0, 50.0]),
    ("logit", "logit", "quadrature", []),
    ("logit, diff(lag=1)", "logit", "quadrature", [0.2, 0.05]),
    ("boxcox(lmbda=0.5), diff(lag=1)", "boxcox(lmbda=0.5)", "quadrature", [3.0]),
    ("boxcox(lmbda=0.3), diff(lag=1)", "boxcox(lmbda=0.3)", "quadrature", [8.0]),
    ("boxcox(lmbda=-0.2), diff(lag=1)", "boxcox(lmbda=-0.2)", "quadrature", [2.0]),
    ("boxcox(lmbda=1.5), seasonal_diff(period=2)", "boxcox(lmbda=1.5)", "quadrature", [9, 9]),
]


def _centre_and_spread(chain_text, z, sigma, anchor):
    """By hand: the anchor through the head, then the differences cumulate the mean and the
    variances (diff(lag=1): a running sum; seasonal_diff(period=2): every other horizon)."""
    from scipy import special, stats

    head = chain_text.split(",")[0]
    if head.startswith("logdiff"):
        head = "log"
    forward = {
        "log": np.log,
        "logit": special.logit,
    }.get(head, lambda x: stats.boxcox(np.asarray(x, dtype=float), float(head.split("=")[1][:-1])))
    if "seasonal_diff(period=2)" in chain_text:
        base = forward(np.asarray(anchor, dtype=float))
        c, v = np.empty(H), np.empty(H)
        for t in range(H):
            c[t] = (base[t] if t < 2 else c[t - 2]) + z[t]
            v[t] = (0.0 if t < 2 else v[t - 2]) + sigma[t] ** 2
        return c, np.sqrt(v)
    if "diff" in chain_text:
        start = forward(np.asarray(anchor[-1:], dtype=float))[0]
        return start + np.cumsum(z), np.sqrt(np.cumsum(sigma**2))
    return np.asarray(z, dtype=float), np.asarray(sigma, dtype=float)


@pytest.mark.oracle("scipy")
@pytest.mark.parametrize(("chain", "head", "correction", "anchor"), NORMAL_CASES)
def test_closed_form_and_quadrature_means_equal_scipys_integral(chain, head, correction, anchor):
    z = (
        np.array([0.05, -0.1, 0.08, 0.02])
        if "logit" not in chain
        else np.array([-2.0, -1.5, 0.3, 1.2])
    )
    sigma = (
        np.array([0.05, 0.1, 0.15, 0.2]) if "logit" in chain else np.array([0.01, 0.02, 0.03, 0.05])
    )

    mean, *_ = _ours(chain, z, sigma, anchor, correction)

    g = _scipy_inverse(head)
    c, s = _centre_and_spread(chain, z, sigma, anchor)
    expected = [_quad_mean(g, c[t], s[t]) for t in range(H)]
    np.testing.assert_allclose(mean, expected, rtol=1e-12, atol=0)


@pytest.mark.oracle("scipy")
@pytest.mark.parametrize(("chain", "head", "correction", "anchor"), NORMAL_CASES)
@pytest.mark.parametrize("dist", ["normal", "t"])
def test_closed_form_and_quadrature_bounds_are_the_inverses_of_the_normal_bounds(
    chain, head, correction, anchor, dist
):
    from scipy import stats

    levels = (0.5, 0.8, 0.95, 0.99)
    law = stats.norm if dist == "normal" else stats.t(7.5)
    quantiles = tuple(float(law.ppf(1 - (1 - lv) / 2)) for lv in levels)
    z, sigma = np.array([0.05, -0.1, 0.08, 0.02]), np.array([0.01, 0.02, 0.03, 0.05])

    _, lower, upper, _ = _ours(chain, z, sigma, anchor, correction, levels, quantiles)

    g = _scipy_inverse(head)
    c, s = _centre_and_spread(chain, z, sigma, anchor)
    for i, lv in enumerate(levels):
        np.testing.assert_allclose(lower[i], g(c + s * law.ppf((1 - lv) / 2)), rtol=1e-12)
        np.testing.assert_allclose(upper[i], g(c + s * law.ppf((1 + lv) / 2)), rtol=1e-12)


@pytest.mark.oracle("scipy")
def test_a_boxcox_quadrature_past_its_domain_equals_the_integral_over_the_domain():

    # The edge -1/0.3 lies 11.0 spreads below the centre 0.2: past the outermost node only.
    mean, _, _, notes = _ours("boxcox(lmbda=0.3), diff(lag=1)", [0.2], [0.32], [1.0], "quadrature")

    expected = _quad_mean(_scipy_inverse("boxcox(lmbda=0.3)"), 0.2, 0.32)
    assert mean[0] == pytest.approx(expected, rel=1e-12)
    assert len(notes) == 1


def _truncated_quad(lmbda, c, s):
    """E g(U) over the Box-Cox domain alone, U ~ N(c, s²): 0 past the edge (design §8.4)."""
    from scipy import integrate, special, stats

    edge = -1 / lmbda
    value, _ = integrate.quad(
        lambda u: special.inv_boxcox(u, lmbda) * stats.norm.pdf(u, c, s),
        edge,
        max(c, edge) + 40 * s,
        points=[max(c, edge)],
        epsabs=0.0,
        epsrel=1e-13,
        limit=500,
    )
    return value


# Centres on both sides of the edge -1/0.5 = -2 at a spread of 1 and 0.5. The rule is not exact
# for an integrand with a kink: within 1 spread of the edge it is within 0.6% of the integral,
# 2 spreads inside within 3e-5 (design §8.4).
EDGE_CENTRES = [(-3.0, 1.0, 1e-3), (-3.0, 0.5, 6e-3), (-2.5, 1.0, 1e-3), (-2.1, 0.5, 2e-3),
                (-1.9, 1.0, 2e-3), (-1.5, 1.0, 1e-4), (0.0, 0.5, 1e-7)]  # fmt: skip


@pytest.mark.oracle("scipy")
@pytest.mark.parametrize(("centre", "spread", "rel"), EDGE_CENTRES)
def test_a_boxcox_quadrature_whose_centre_is_past_the_edge_counts_zero_there_issue_70(
    centre, spread, rel
):
    # boxcox(0.5) of the anchor 1 is 0, so the centre is the model-scale mean z.
    mean, _, _, notes = _ours(
        "boxcox(lmbda=0.5), diff(lag=1)", [centre], [spread], [1.0], "quadrature"
    )

    assert mean[0] == pytest.approx(_truncated_quad(0.5, centre, spread), rel=rel)
    assert notes == [
        "y at horizon 1: the quadrature reaches below the domain of boxcox(lmbda=0.5), where "
        "the level is counted as 0"
    ]


@pytest.mark.core
def test_a_boxcox_model_whose_mean_is_past_the_edge_scores_issue_70():
    spec = {
        "kind": "linear",
        "target": {
            "series": "y",
            "chain": [{"op": "boxcox", "lmbda": 0.5}, {"op": "diff", "lag": 1}],
        },
        "terms": [{"name": "const", "type": "const", "estimate": -3.0}],
        "uncertainty": {
            "covariance": {"type": "nonrobust", "matrix": [[0.0]]},
            "dist": "normal",
            "residual_sd": 1.0,
        },
        "time": {"frequency": "Y", "anchoring": {"rule": "none"}, "correction": "quadrature"},
    }
    model = dm.Model("m", spec, {"origin": "2025", "gap": 0.0, "anchor": {"y": [1.0]}})

    got = model.predict({"s": {"z": [0.0]}}, levels=())

    assert got.mean[0] == pytest.approx(0.018847569666039753, rel=1e-14)
    assert got.notes == (
        "scenario 's': y at 2026: the quadrature reaches below the domain of "
        "boxcox(lmbda=0.5), where the level is counted as 0",
    )
    # A producer can store it as a check, which then rescores at load.
    checked = dm.Model(
        "m",
        spec,
        model.state,
        checks=[{"origin": "2025", "input": {"z": [0.0]}, "mean": got.mean.tolist()}],
    )
    assert checked.checks[0]["mean"] == (got.mean[0],)


# --- against dazflow --------------------------------------------------------------------------


def _forecast(z, sigma, levels=(0.8, 0.95), quantiles=None):
    """A dazflow forecast with mean `z` and bounds z ± q sigma, q the normal quantile.

    `dazflow`'s `_sigma` then reads sigma back from the widest interval, so both sides
    use the same standard deviation.
    """
    from statistics import NormalDist

    from dazflow.models import Forecast

    qs = quantiles or [NormalDist().inv_cdf((1 + lv) / 2) for lv in levels]
    periods = tuple(QUARTERS[2 : 2 + len(z)])
    return Forecast(
        form="ols",
        frequency="Q",
        periods=periods,
        mean=tuple(float(v) for v in z),
        levels=tuple(levels),
        lower=tuple(tuple(float(v) for v in z - q * sigma) for q in qs),
        upper=tuple(tuple(float(v) for v in z + q * sigma) for q in qs),
    ), qs


def _history(anchor):
    import pandas as pd

    index = pd.period_range(end="2025Q4", periods=max(len(anchor), 1), freq="Q")
    return pd.Series(np.asarray(anchor if anchor else [1.0], dtype=float), index=index, name="y")


def _theirs(chain_text, z, sigma, anchor, levels=(0.8, 0.95), **kwargs):
    from dazflow.steps.forecast import back_transform as theirs

    fc, qs = _forecast(np.asarray(z), np.asarray(sigma), levels)
    chain = [str(o) for o in parse_chain(chain_text)]
    bt = theirs(fc, chain, _history(anchor), **kwargs)
    return bt, qs


# The chains dazflow inverts without simulating, with the correction both apply.
DETERMINISTIC_CASES = [
    ("", "none", [], {}),
    ("diff(lag=1)", "none", [3.0, 4.0], {}),
    ("seasonal_diff(period=4)", "none", [1.0, 2.0, 3.0, 4.0], {}),
    ("diff(lag=1), diff(lag=1)", "none", [3.0, 4.0], {}),
    ("diff(lag=2), seasonal_diff(period=4)", "none", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], {}),
    ("log", "smearing", [], {"residuals": [-0.03, 0.01, 0.02, 0.005]}),
    ("boxcox(lmbda=0.5)", "smearing", [], {"residuals": [-0.03, 0.01, 0.02, 0.005]}),
    ("boxcox(lmbda=-0.4)", "smearing", [], {"residuals": [-0.2, 0.1, 0.15]}),
]


@pytest.mark.oracle("dazflow", "pandas")
@pytest.mark.parametrize(("chain", "correction", "anchor", "smearing"), DETERMINISTIC_CASES)
def test_linear_chains_and_smearing_equal_dazflows_back_transform(
    chain, correction, anchor, smearing
):
    z, sigma = np.array([0.3, 0.25, 0.4, 0.2]), np.array([0.05, 0.06, 0.08, 0.1])
    bt, qs = _theirs(
        chain, z, sigma, anchor, residuals=smearing.get("residuals"), correction="auto"
    )
    extra = {}
    if correction == "smearing":
        residuals = np.asarray(smearing["residuals"])
        # A log target stores Duan's factor, the mean of exp(residual) (design §8.4).
        extra["smearing"] = (
            {"factor": float(np.mean(np.exp(residuals)))} if chain == "log" else smearing
        )

    mean, lower, upper, _ = _ours(chain, z, sigma, anchor, correction, (0.8, 0.95), qs, **extra)

    assert bt.correction == ("smearing" if correction == "smearing" else "none")
    np.testing.assert_allclose(mean, bt.forecast.mean, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(lower, bt.forecast.lower, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(upper, bt.forecast.upper, rtol=1e-10, atol=1e-12)


@pytest.mark.oracle("dazflow", "pandas")
@pytest.mark.parametrize(
    ("chain", "anchor"),
    [
        ("growth(lag=1)", [100.0]),
        ("growth(lag=4)", [100.0, 101.0, 99.0, 102.0]),
        ("log, growth(lag=1)", [2.0]),
        ("diff(lag=1), growth(lag=1)", [5.0, 7.0]),
    ],
)
def test_simulated_growth_equals_dazflows_with_the_same_draws_and_seed(chain, anchor):
    from dazflow import transforms
    from dazflow.steps.forecast import _simulate

    z, sigma = np.array([0.01, 0.02, -0.01, 0.015]), np.array([0.01, 0.012, 0.015, 0.02])
    levels = (0.5, 0.8, 0.95)
    bt, qs = _theirs(chain, z, sigma, anchor, levels, correction="simulation", draws=500, seed=3)
    fc, _ = _forecast(z, sigma, levels)
    specs = [transforms.parse(str(o)) for o in parse_chain(chain)]
    paths = _simulate(fc, specs, _history(anchor), 500, 3)

    mean, lower, upper, _ = _ours(
        chain, z, sigma, anchor, "simulation", levels, qs, draws=500, seed=3
    )

    eps = np.random.default_rng(3).standard_normal((500, H))
    ours = parse_chain(chain).inverse(z + sigma * eps, anchor)
    np.testing.assert_allclose(ours, paths, rtol=1e-10, atol=0)
    np.testing.assert_allclose(mean, bt.forecast.mean, rtol=1e-10, atol=0)
    np.testing.assert_allclose(lower, bt.forecast.lower, rtol=1e-10, atol=0)
    np.testing.assert_allclose(upper, bt.forecast.upper, rtol=1e-10, atol=0)


# (chain, dazmodel's correction, anchor, z, sigma). dazflow simulates them all; logdiff it
# inverts path by path (0.6 ms a path), so at 100,000 draws it is compared through its
# affine form, log then diff, and alone at 2,000 draws.
MONTE_CARLO_CASES = [
    ("logit", "quadrature", [], [-2.0, -1.0, 0.5, 1.5], [0.3, 0.5, 0.8, 1.0], 100_000),
    ("logit, diff(lag=1)", "quadrature", [0.3, 0.2], [0.1, -0.2, 0.15, 0.05], [0.2, 0.3, 0.25, 0.4], 100_000),
    ("boxcox(lmbda=0.5), diff(lag=1)", "quadrature", [4.0], [0.1, -0.05, 0.2, 0.1], [0.1, 0.15, 0.2, 0.2], 100_000),
    ("log, diff(lag=1)", "closed_form", [50.0], [0.01, 0.03, -0.02, 0.0], [0.05, 0.1, 0.1, 0.2], 100_000),
    ("log, seasonal_diff(period=2)", "closed_form", [40.0, 50.0], [0.01, 0.03, -0.02, 0.0], [0.05, 0.1, 0.1, 0.2], 100_000),
    ("logdiff(lag=1)", "closed_form", [50.0], [0.01, 0.03, -0.02, 0.0], [0.05, 0.1, 0.1, 0.2], 2_000),
]  # fmt: skip


@pytest.mark.oracle("dazflow", "pandas", "scipy")
@pytest.mark.parametrize(
    ("chain", "correction", "anchor", "z", "sigma", "draws"), MONTE_CARLO_CASES
)
def test_quadrature_and_closed_form_means_agree_with_dazflows_simulated_means(
    chain, correction, anchor, z, sigma, draws
):
    z, sigma = np.asarray(z), np.asarray(sigma)
    bt, _ = _theirs(chain, z, sigma, anchor, correction="simulation", draws=draws, seed=20261217)

    mean, *_ = _ours(chain, z, sigma, anchor, correction)

    head = "log" if chain.startswith("logdiff") else chain.split(",")[0]
    g = _scipy_inverse(head)
    c, s = _centre_and_spread(chain, z, sigma, anchor)
    sd = np.sqrt([_quad_mean(lambda u: g(u) ** 2, c[t], s[t]) - mean[t] ** 2 for t in range(H)])
    error = np.abs(mean - np.asarray(bt.forecast.mean))
    assert np.all(error <= 4 * sd / math.sqrt(draws)), (error, 4 * sd / math.sqrt(draws))


if hypothesis is not None:
    from hypothesis import given
    from hypothesis import strategies as st

    # One case per correction: (chain, correction, anchor, extra time keys).
    _CASES = [
        ("diff(lag=1)", "none", [3.0], {}),
        ("log", "smearing", [], {"smearing": {"factor": 1.02}}),
        ("boxcox(lmbda=0.5)", "smearing", [], {"smearing": {"residuals": [-0.1, 0.05, 0.1]}}),
        ("log, diff(lag=1)", "closed_form", [4.0], {}),
        ("logit, diff(lag=1)", "quadrature", [0.2], {}),
        ("growth(lag=1)", "simulation", [2.0], {"draws": 40, "seed": 3}),
    ]
    _levels = st.lists(st.sampled_from([0.5, 0.8, 0.9, 0.95, 0.99]), max_size=3, unique=True)

    @given(
        case=st.sampled_from(_CASES),
        z=st.lists(st.floats(-0.3, 0.3), min_size=H, max_size=H),
        sigma=st.lists(st.floats(0.01, 0.3), min_size=H, max_size=H),
        levels=_levels,
        global_seed=st.integers(0, 2**32 - 1),
    )
    def test_the_mean_depends_on_neither_the_levels_nor_the_global_random_state(
        case, z, sigma, levels, global_seed
    ):
        chain, correction, anchor, extra = case
        quantiles = [NormalDist().inv_cdf((1 + lv) / 2) for lv in levels]
        alone, *_ = _ours(chain, z, sigma, anchor, correction, **extra)

        np.random.seed(global_seed)  # the legacy global state, which nothing may read
        mean, lower, upper, _ = _ours(
            chain, z, sigma, anchor, correction, levels, quantiles, **extra
        )

        np.testing.assert_array_equal(mean, alone)
        assert levels or (lower is None and upper is None)
        if correction == "simulation":
            other = dict(extra, seed=extra["seed"] + 1)
            reseeded, *_ = _ours(chain, z, sigma, anchor, correction, **other)
            assert not np.array_equal(reseeded, alone)


# --- what mutation testing found unasserted (Stage 11) ----------------------------------------

P = ["2025Q4", "2026Q1", "2026Q2"]


def _refused(chain_text, z, sigma, anchor, correction, periods, **extra):
    with pytest.raises(InputError) as caught:
        back_transform(
            np.asarray(z, dtype=float),
            None if sigma is None else np.asarray(sigma, dtype=float),
            parse_chain(chain_text),
            np.asarray(anchor, dtype=float),
            _time(correction, **extra),
            (),
            (),
            series="y",
            periods=periods,
        )
    return caught.value


@pytest.mark.core
@pytest.mark.parametrize(
    ("chain_text", "z", "sigma", "anchor", "correction", "extra", "periods", "message"),
    [
        ("log, diff", [0.1], [0.1], [-1.0], "closed_form", {}, P[:2],
         "log is not defined for -1.0 in series 'y' at 2025Q4: values must be greater than 0"),
        ("diff", [1e308, 1e308], [0.1, 0.1], [1e308], "none", {}, P,
         "the inverse of diff gives a level that is not finite (inf) in series 'y' at 2026Q1"),
        ("log", [800.0], None, [], "smearing", {"smearing": {"factor": 1.0}}, P[1:2],
         "the inverse of log gives a level that is not finite (inf) in series 'y' at 2026Q1"),
        ("boxcox(lmbda=0.01)", [3e5], [1.0], [], "quadrature", {}, P[1:2],
         "the inverse of boxcox gives a level that is not finite (inf) in series 'y' at 2026Q1"),
        # Some nodes past the domain's edge and some past overflow: the edge's branch.
        ("boxcox(lmbda=0.01)", [1.5e5], [2e4], [], "quadrature", {}, P[1:2],
         "the inverse of boxcox gives a level that is not finite (inf) in series 'y' at 2026Q1"),
    ],
    ids=["the anchor through the head", "the tail's inverse", "the head's inverse",
         "the quadrature", "the quadrature past the edge"],
)  # fmt: skip
def test_a_level_that_cannot_be_computed_names_the_series_and_period(
    chain_text, z, sigma, anchor, correction, extra, periods, message
):
    err = _refused(chain_text, z, sigma, anchor, correction, periods, **extra)

    assert str(err) == message
    assert (err.series, err.period) == ("y", re.search(r"at (\d{4}Q\d)", message)[1])


@pytest.mark.core
@pytest.mark.parametrize(
    ("periods", "at", "period"), [(P[1:3], "2026Q2", "2026Q2"), (None, "horizon 2", None)]
)
def test_the_pole_of_a_boxcox_quadrature_is_named_with_its_place(periods, at, period):
    err = _refused("boxcox(lmbda=-0.5)", [0.5, 1.5], [0.1, 0.1], [], "quadrature", periods)

    assert str(err) == (
        f"the mean of series 'y' at {at} is not defined: its normal spread on the model's scale "
        "reaches the pole of boxcox(lmbda=-0.5) at 2.0"
    )
    assert (err.series, err.period) == ("y", period)


@pytest.mark.core
@pytest.mark.parametrize(
    ("chain_text", "z", "anchor", "periods", "at"),
    [
        ("boxcox(lmbda=1.0), diff(lag=1)", [0.5], [1.0], P[:2], "2026Q1"),
        ("boxcox(lmbda=0.5)", [-1.5], [], None, "horizon 1"),
    ],
)
def test_a_boxcox_quadrature_past_its_edge_counts_zero_for_any_positive_lmbda(
    chain_text, z, anchor, periods, at
):
    # lmbda 1 too: its level 1 + u ends at u = -1 (6 and 5 spreads below the centres here).
    lmbda = parse_chain(chain_text)[0]["lmbda"]
    mean, _, _, notes = back_transform(
        np.asarray(z),
        np.array([0.25 if periods else 0.1]),
        parse_chain(chain_text),
        np.asarray(anchor, dtype=float),
        _time("quadrature"),
        (),
        (),
        series="y",
        periods=periods,
    )

    centre = z[0] + (anchor[0] ** lmbda - 1) / lmbda if anchor else z[0]
    u = centre + (0.25 if periods else 0.1) * NODES
    level = np.where(lmbda * u + 1 > 0, np.abs(lmbda * u + 1) ** (1 / lmbda), 0.0)
    assert mean[0] == pytest.approx((WEIGHTS * level).sum(), rel=1e-15)
    assert notes == [
        f"y at {at}: the quadrature reaches below the domain of boxcox(lmbda={lmbda!r}), "
        "where the level is counted as 0"
    ]


@pytest.mark.core
def test_a_closed_form_mean_is_the_lognormal_mean_to_the_last_bit():
    # The quadrature of exp agrees to 2e-15 at a spread of 5; the closed form is exact.
    mean, _, _, _ = _ours("log, diff(lag=1)", [0.1], [5.0], [1.0], "closed_form")

    assert mean[0] == np.exp(0.1 + 5.0**2 / 2)
