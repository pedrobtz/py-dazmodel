"""The pure-Python Student t quantile (design D13, §8.5) and upper tail (§9, #84) against scipy.

The oracle is scipy, a test dependency only: over interval levels 0.5 to
0.999 (two-sided, so probabilities 0.75 to 0.9995) and degrees of freedom 1
to 10^6, integers and not, the quantiles agree to a relative 1e-12. The
`core` tests check the closed forms (df 1 and 2), symmetry, the normal limit
and the refusals without scipy.
"""

import math
from statistics import NormalDist

import pytest

from dazmodel._quantile import normal_quantile, normal_sf, t_quantile, t_sf

try:  # absent from the NumPy-only job
    import hypothesis
except ImportError:  # pragma: no cover - only in the core-only environment
    hypothesis = None

LEVELS = [0.5, 0.6, 0.68, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.98, 0.99, 0.995, 0.998, 0.999]
# Both sides of 2,000, where the quantile changes method (`dazmodel._quantile`).
DFS = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 7.3, 10, 15, 29.5, 30, 50, 81, 100, 498, 1e3, 1996, 1999.5,
       2000, 2000.5, 1e4, 3.3e4, 1e5, 4.7e5, 1e6]  # fmt: skip


# --- against scipy ------------------------------------------------------------------------------


@pytest.mark.oracle("scipy")
@pytest.mark.parametrize("df", DFS)
def test_the_t_quantile_equals_scipys_over_the_levels(df):
    from scipy import stats

    for level in LEVELS:
        p = (1 + level) / 2

        assert t_quantile(p, df) == pytest.approx(stats.t.ppf(p, df), rel=1e-12, abs=0), level


@pytest.mark.oracle("scipy")
@pytest.mark.parametrize("df", [2000, 2000.5, 3000, 1e4, 3.3e4, 1e5, 4.7e5, 1e6])
def test_from_2000_degrees_of_freedom_the_expansion_equals_scipys_to_rounding(df):
    # The expansion's error is of order df^-5 (`dazmodel._quantile`): below 1e-15 here, where
    # scipy agrees to 9.2e-16. A coefficient of the third or fourth term moved by one moves
    # the 0.999 quantile at df 2,000 by 3e-13 or 9e-15 (mutation testing, Stage 11).
    from scipy import stats

    for level in LEVELS:
        p = (1 + level) / 2

        assert t_quantile(p, df) == pytest.approx(stats.t.ppf(p, df), rel=4e-15, abs=0), level


@pytest.mark.oracle("scipy")
@pytest.mark.parametrize("df", [1, 3, 30, 1e6])
def test_the_lower_tail_equals_scipys(df):
    from scipy import stats

    for level in LEVELS:
        p = (1 - level) / 2

        assert t_quantile(p, df) == pytest.approx(stats.t.ppf(p, df), rel=1e-12, abs=0), level


@pytest.mark.oracle("scipy")
def test_the_normal_quantile_equals_scipys():
    from scipy import stats

    for level in LEVELS:
        p = (1 + level) / 2

        assert normal_quantile(p) == pytest.approx(stats.norm.ppf(p), rel=1e-14, abs=0)


if hypothesis is not None:
    from hypothesis import given
    from hypothesis import strategies as st

    @pytest.mark.oracle("scipy")
    @given(
        st.floats(min_value=0.5, max_value=0.999),
        st.floats(min_value=0.0, max_value=6.0).map(lambda e: 10.0**e),
    )
    def test_the_t_quantile_equals_scipys_on_generated_levels_and_df(level, df):
        from scipy import stats

        p = (1 + level) / 2

        assert t_quantile(p, df) == pytest.approx(stats.t.ppf(p, df), rel=1e-12, abs=0)


# --- closed forms and properties (core) ---------------------------------------------------------


@pytest.mark.core
@pytest.mark.parametrize("level", LEVELS)
def test_one_degree_of_freedom_is_the_cauchy_quantile(level):
    p = (1 + level) / 2

    assert t_quantile(p, 1) == pytest.approx(math.tan(math.pi * (p - 0.5)), rel=1e-12)


@pytest.mark.core
@pytest.mark.parametrize("level", LEVELS)
def test_two_degrees_of_freedom_has_its_closed_form(level):
    p = (1 + level) / 2
    alpha = 4 * p * (1 - p)

    assert t_quantile(p, 2) == pytest.approx(2 * (p - 0.5) * math.sqrt(2 / alpha), rel=1e-12)


@pytest.mark.core
@pytest.mark.parametrize("df", [1, 2.5, 30, 1e6])
def test_the_quantile_is_odd_about_one_half(df):
    assert t_quantile(0.5, df) == 0.0
    for level in LEVELS:
        p = (1 + level) / 2

        assert t_quantile(1 - p, df) == -t_quantile(p, df)


@pytest.mark.core
@pytest.mark.parametrize("df", DFS)
def test_the_quantile_increases_with_the_level_and_falls_with_df(df):
    qs = [t_quantile((1 + level) / 2, df) for level in LEVELS]

    assert qs == sorted(qs) and len(set(qs)) == len(qs)
    assert all(q >= normal_quantile((1 + lv) / 2) for q, lv in zip(qs, LEVELS, strict=True))


@pytest.mark.core
def test_a_very_large_df_tends_to_the_normal():
    z = NormalDist().inv_cdf(0.975)

    assert t_quantile(0.975, 1e16) == pytest.approx(z, rel=1e-15)
    assert t_quantile(0.975, math.inf) == z


@pytest.mark.core
@pytest.mark.parametrize("df", [0.5, 0.1])
def test_fewer_than_one_degree_of_freedom_still_inverts_the_cdf(df):
    # Below df 1 the tails are heavier than Cauchy's; the quantile is still finite and ordered.
    qs = [t_quantile((1 + level) / 2, df) for level in LEVELS]

    assert all(math.isfinite(q) for q in qs)
    assert qs == sorted(qs)
    assert qs[-1] > t_quantile(0.9995, 1)


@pytest.mark.core
@pytest.mark.parametrize("p", [0.0, 1.0, -0.1, 1.5, math.nan, math.inf])
def test_a_probability_outside_zero_and_one_is_refused(p):
    with pytest.raises(ValueError, match="probability"):
        t_quantile(p, 10)
    with pytest.raises(ValueError, match="probability"):
        normal_quantile(p)


@pytest.mark.core
@pytest.mark.parametrize("df", [0, -1, math.nan])
def test_degrees_of_freedom_must_be_positive(df):
    with pytest.raises(ValueError, match="degrees of freedom"):
        t_quantile(0.975, df)


# --- below one degree of freedom and past the level 0.999 (#49) -------------------------------

# The quantile at the double p, computed with mpmath at 60 digits (findroot on the log of
# I_x(df/2, 1/2) / 2 against 1 - p): below about 0.05 degrees of freedom t² / df overflows a
# double, and scipy's ppf is wrong there too (6.7e152 at p 0.995, df 0.01, whose tail is
# 0.0144, not 0.005). Each quantile's relative error is the tail's over df.
MPMATH = [
    (0.995, 0.01, 5.020454317028821e198),
    (0.75, 0.001, 1.6949002133401277e299),
    (0.9, 0.003, 2.6795797959070878e231),
    (0.999999, 0.05, 1.087604466974684e113),
    (0.6, 0.02, 4994.662945125437),
    (0.975, 0.3, 6582.035699400758),
    (0.99, 0.7, 135.57150574187764),
    (0.99999, 0.9, 98978.31908532525),
    (0.9999999, 1.0, 3183098.863513245),
    (0.99999999, 4.0, 131.59473677528376),
    (0.999999999, 30.0, 8.445862807441596),
    (0.9999999999, 1000.0, 6.427876270033028),
]


@pytest.mark.core
@pytest.mark.parametrize(("p", "df", "expected"), MPMATH)
def test_the_t_quantile_below_one_degree_of_freedom_equals_mpmaths_issue_49_item_4(p, df, expected):
    assert t_quantile(p, df) == pytest.approx(expected, rel=max(1e-13, 4e-15 / df), abs=0)
    assert t_quantile(1 - p, df) == -t_quantile(p, df)


@pytest.mark.core
@pytest.mark.parametrize(("p", "df"), [(0.995, 0.002), (0.6, 0.0001), (0.9999, 1e-6)])
def test_a_t_quantile_past_the_largest_double_is_infinite_issue_49_item_4(p, df):
    # The tail is C · t^-df for large t, so at these df the quantile is past 1.8e308.
    assert t_quantile(p, df) == math.inf
    assert t_quantile(1 - p, df) == -math.inf


@pytest.mark.core
def test_a_model_whose_quantile_is_infinite_refuses_its_bounds_issue_49_item_4():
    import dazmodel as dm

    unc = {"covariance": {"type": "nonrobust", "matrix": [[1.0]]}, "dist": "t", "df": 0.001}
    terms = [{"name": "const", "type": "const", "estimate": 1.0}]
    model = dm.Model("tiny", {"kind": "linear", "target": {"series": "y"}, "terms": terms,
                              "uncertainty": unc})  # fmt: skip

    finite = model.predict({}, levels=0.5)
    assert finite.upper[0][0] == pytest.approx(1 + 1.6949002133401277e299, rel=1e-11)
    with pytest.raises(dm.InputError) as caught:
        model.predict({}, levels=0.99)
    assert str(caught.value) == "the lower bound at level 0.99 is not finite (-inf) at position 0"


@pytest.mark.oracle("scipy")
@pytest.mark.parametrize("df", [0.1, 0.25, 0.5, 0.75, 1, 3, 30, 1e3, 1e6])
@pytest.mark.parametrize("p", [0.9999, 0.99999, 0.999999, 0.9999999])
def test_the_t_quantile_past_the_level_0_999_equals_scipys_issue_49_item_11(df, p):
    from scipy import stats

    assert t_quantile(p, df) == pytest.approx(stats.t.ppf(p, df), rel=max(1e-12, 1e-14 / df))


# --- the upper tail, for p-values (#84) -------------------------------------------------------

# Both sides of 1,000, where the tail changes method (`dazmodel._quantile`), and fractional df
# below 1, where scipy is right as long as t² / df does not overflow.
SF_DFS = [*DFS, 0.1, 0.25, 0.5, 0.75, 998, 999, 999.5, 1000, 1000.5, 1001, 1e7]
SF_TS = [1e-8, 0.01, 0.3, 1, 1.5, 1.7, 1.75, 1.8, 2, 2.5, 3, 4, 6, 10, 20, 37, 60, 150, 1e3,
         1e5, 1e10, 1e50, 1e150]  # fmt: skip


def _scipys_tail(t, df):
    """scipy's P(T > t), and its tolerance: relative 1e-12, absolute near underflow.

    The far tail carries a few units of z = (df/2 - 1/4) ln(1 + t²/df) times the rounding (both
    implementations do, up to 4e-13 between them at z near 700); where scipy's tail is below the
    smallest normal double (2.2e-308) it is 0 or subnormal, so only an absolute 2.3e-308 holds.
    At df 1 the oracle is the Cauchy tail, atan2(1, t) / π: scipy's (1.18.1) loses digits near
    t = 0 there (a relative 1e-9 at t = 1e-8), and at no other df.
    """
    from scipy import stats

    expected = math.atan2(1, t) / math.pi if df == 1 else stats.t.sf(t, df)
    return pytest.approx(expected, rel=1e-12, abs=2.3e-308)


@pytest.mark.oracle("scipy")
@pytest.mark.parametrize("df", SF_DFS)
def test_the_t_tail_equals_scipys_issue_84(df):
    for t in SF_TS:
        assert t_sf(t, df) == _scipys_tail(t, df), t
        assert t_sf(-t, df) == _scipys_tail(-t, df), -t


@pytest.mark.oracle("scipy")
@pytest.mark.parametrize("df", [1000, 1000.5, 1001, 2000, 1e4, 1e5, 1e6, 1e7])
def test_from_1000_degrees_of_freedom_the_tails_expansion_equals_scipys_issue_84(df):
    # The continued fraction stops at a step of 1e-16 and, converging slowly near
    # t² = 3, leaves 1e-11 at 10^6 degrees of freedom: these t straddle that.
    from scipy import stats

    for t in [1.7, 1.733, 1.75, 1.8, 1.9, 2, 2.2, 2.6, 3, 3.5, 4.5]:
        assert t_sf(t, df) == pytest.approx(stats.t.sf(t, df), rel=5e-15, abs=0), t


@pytest.mark.oracle("scipy")
def test_the_normal_tail_equals_scipys_issue_84():
    from scipy import stats

    for x in [-40, -8, -2, -0.5, 0, 1e-9, 0.5, 1, 1.96, 3, 8, 20, 37.5]:
        assert normal_sf(x) == pytest.approx(stats.norm.sf(x), rel=1e-13, abs=2.3e-308), x
        assert t_sf(x, math.inf) == normal_sf(x)


@pytest.mark.core
def test_the_normal_tail_is_symmetric_to_the_last_bit_issue_84():
    # glibc's erfc(-a) is not 2 - erfc(a) to the last bit (CI on Linux, #84): reflect, never evaluate at -x.
    for x in [1e-300, 1e-9, 0.25, 0.5, 1, 1.5, 1.96, 2.5, 3, 5, 8, 20, 37.5, 40]:
        assert normal_sf(-x) == 1.0 - normal_sf(x), x
    assert normal_sf(0.0) == normal_sf(-0.0) == 0.5


if hypothesis is not None:

    @pytest.mark.oracle("scipy")
    @given(
        st.floats(min_value=-4.0, max_value=4.0).map(lambda e: 10.0**e),
        st.floats(min_value=-1.0, max_value=6.0).map(lambda e: 10.0**e),
        st.booleans(),
    )
    def test_the_t_tail_equals_scipys_on_generated_t_and_df_issue_84(t, df, negative):
        t = -t if negative else t

        assert t_sf(t, df) == _scipys_tail(t, df)

    @pytest.mark.oracle("scipy")
    @given(st.floats(min_value=-38.0, max_value=38.0))
    def test_the_normal_tail_equals_scipys_on_generated_x_issue_84(x):
        from scipy import stats

        assert normal_sf(x) == pytest.approx(stats.norm.sf(x), rel=1e-12, abs=2.3e-308)


# P(T > t) at the double t and df, computed with mpmath at 50 digits (the regularized incomplete
# beta function, I_x(df/2, 1/2) / 2 at x = df / (df + t²)). The first three are past where t²
# overflows a double, where scipy's tail is 1 - its true value; the next straddle 1,000 degrees
# of freedom; the last six are in the far tail, at z = (df/2 - 1/4) ln(1 + t²/df) from 641 to
# 703, two of them at z = 675.9 and 676.1, either side of s = √z = 26, from where
# exp(z) erfc(√z) is its asymptotic series (`_ERFCX_SERIES_FROM`, #107).
SF_MPMATH = [
    (1e300, 0.01, 0.00048526328575586997),
    (1e300, 0.5, 3.207009754142229e-151),
    (1e150, 0.9, 3.133185201714229e-136),
    (1e8, 0.003, 0.46804132493855133),
    (30.0, 0.1, 0.29704248667997646),
    (2.0, 7.5, 0.041448497649083156),
    (12.0, 100.0, 2.197543857802189e-21),
    (1.8, 999.5, 0.03608104510499137),
    (1.8, 1000.0, 0.036080969735194666),
    (3.0, 999.5, 0.0013833713676108213),
    (3.0, 1000.0, 0.0013833545221190963),
    (1.8, 1e5, 0.03593182548333067),
    (3.0, 1e6, 0.0013499312707108985),
    (8.0, 1e8, 6.22102625411477e-16),
    (37.0, 1e4, 2.811315617639758e-281),
    (40.16882878609544, 3284.69799552275, 1.1580167821785751e-287),
    (38.04609799241696, 1e4, 3.1284342387143795e-296),  # z = 675.9: exp(z) erfc(√z) directly
    (38.05211564061439, 1e4, 2.5609664315503733e-296),  # z = 676.1: its series
    (38.77, 1e4, 9.23870751888591e-307),  # z near 700: exp(z) erfc(√z) is its series
    (37.5, 1e6, 7.552234466797271e-308),
]


@pytest.mark.core
@pytest.mark.parametrize(("t", "df", "expected"), SF_MPMATH)
def test_the_t_tail_equals_mpmaths_issue_84(t, df, expected):
    # Relative 1e-13, or 5e-16 · |ln p| in the far tail: there the tail is about exp(-z), and z
    # carries the rounding of t² / df.
    rel = max(1e-13, 5e-16 * abs(math.log(expected)))

    assert t_sf(t, df) == pytest.approx(expected, rel=rel, abs=0)
    assert t_sf(-t, df) == pytest.approx(1 - expected, rel=1e-14, abs=0)


@pytest.mark.core
@pytest.mark.parametrize("t", SF_TS)
def test_one_and_two_degrees_of_freedom_have_their_closed_tails_issue_84(t):
    # Cauchy: atan2(1, t) / π; df 2: 1 / (s (s + t)) / 1 with s = sqrt(t² + 2), as 1/2 - t / (2s).
    s = math.sqrt(t * t + 2) if t < 1e150 else t

    assert t_sf(t, 1) == pytest.approx(math.atan2(1, t) / math.pi, rel=1e-13)
    assert t_sf(t, 2) == pytest.approx(1 / (s * (s + t)), rel=1e-13)


@pytest.mark.core
@pytest.mark.parametrize("df", [0.5, 1, 7.3, 999.5, 1000, 3e4, 1e6])
def test_the_tail_inverts_the_quantile_issue_84(df):
    for level in LEVELS:
        p = (1 + level) / 2

        assert t_sf(t_quantile(p, df), df) == pytest.approx(1 - p, rel=1e-11)


@pytest.mark.core
@pytest.mark.parametrize("df", [0.5, 3, 1e3, 1e6, math.inf])
def test_the_tail_is_a_half_at_zero_and_symmetric_and_falls_issue_84(df):
    assert t_sf(0.0, df) == t_sf(-0.0, df) == 0.5
    assert t_sf(math.inf, df) == 0.0 and t_sf(-math.inf, df) == 1.0
    tails = [t_sf(t, df) for t in SF_TS]
    assert tails == sorted(tails, reverse=True)
    for t, tail in zip(SF_TS, tails, strict=True):
        assert t_sf(-t, df) == 1.0 - tail


def _t_at(z, df):
    """The t whose z = (df/2 - 1/4) ln(1 + t²/df), as `_t_tail_expansion` computes it, is `z`."""
    return math.sqrt(df * math.expm1(z / (df / 2 - 0.25)))


# Past z = 709.78, exp(z) overflows a double, so only the series of exp(z) erfc(√z) gives the
# tail; mpmath's (50 digits, the incomplete beta function at the double t, as SF_MPMATH) is
# subnormal at 712 and 730 and below the smallest double at 745 (2.9e-326) and 749.9 (2.2e-328).
FAR_TAIL = [(712, 6.397282594523e-312), (730, 9.622e-320), (745, 0.0), (749.9, 0.0)]


@pytest.mark.core
@pytest.mark.parametrize(("z", "expected"), FAR_TAIL)
def test_the_tail_where_exp_z_overflows_is_its_series_issue_107(z, expected):
    t = _t_at(z, 1e4)

    tail = t_sf(t, 1e4)  # math.exp(s * s) raised OverflowError without the series

    assert 0.0 <= tail <= 2.3e-308
    assert tail == pytest.approx(expected, rel=5e-16 * z, abs=5e-324)
    assert t_sf(-t, 1e4) == 1.0 - tail
    assert t_sf(_t_at(750.1, 1e4), 1e4) == 0.0  # past z = 750 the tail is no double


@pytest.mark.core
def test_a_tail_below_the_smallest_double_is_zero_issue_84():
    assert t_sf(1e4, 1e4) == 0.0  # the expansion: z past 750
    assert t_sf(1e200, 3) == 0.0  # the continued fraction's factor underflows
    assert normal_sf(40) == 0.0 and normal_sf(-40) == 1.0


# Both sides of 1,000 degrees of freedom, and 1,264, from where the expansion's factor rounded
# above 1/2 for a statistic near 0 (#106).
TINY_DFS = [0.5, 3, 30, 999, 1000, 1264, 1e6, 1e9]


@pytest.mark.core
@pytest.mark.parametrize("df", TINY_DFS)
@pytest.mark.parametrize("t", [1e-200, 5e-324])
def test_a_statistic_too_small_to_move_the_tail_gives_one_half_issue_106(t, df):
    # The tail is 1/2 - t · density(0) to far below an ulp of 1/2: u = t / sqrt(df) squared
    # underflowed to 0 below 1,000 df (a ValueError from log(0)), and from 1,264 df the
    # expansion's factor rounded to 1/2 · (1 + 2ε).
    assert t_sf(t, df) == 0.5
    assert t_sf(-t, df) == 0.5


@pytest.mark.core
@pytest.mark.parametrize("df", [3, 10, 1e4])
@pytest.mark.parametrize("c", [0.9, 1.1, 1.5, 1.9])
def test_t_sf_returns_one_half_exactly_where_t_times_the_density_at_0_is_half_an_ulp(c, df):
    # Mutation testing (v0.2.0, #86): the early return's test straddled. The tail is
    # 1/2 - t · f(0) + O(t³), with f(0) computed apart; c · 2^-55 is that difference, and half
    # an ulp of 1/2 (2^-54 below it) is 2^-55, so 1/2 - c · 2^-55 rounds to 1/2 for c < 1 and
    # to the double below it for 1 < c < 3.
    f0 = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    t = c * 2.0**-55 / f0

    expected = 0.5 if c < 1 else math.nextafter(0.5, 0.0)
    assert t_sf(t, df) == expected
    assert t_sf(-t, df) == 1.0 - expected


# From the smallest subnormal past where t² overflows, through where u² underflows (1e-162),
# where t · density(0) is an ulp of 1/2 (1e-16) and the far tail.
SWEEP_TS = [0.0, 5e-324, 1e-320, 1e-310, 1e-300, 1e-200, 1e-162, 1e-150, 1e-100, 1e-50, 1e-20,
            1e-17, 1e-16, 3e-16, 1e-15, 1e-12, 1e-8, 1e-4, 0.01, 0.3, 1, 3, 10, 40, 1e3, 1e10,
            1e100, 1e300]  # fmt: skip
SWEEP_DFS = [0.5, 1, 3, 10, 30, 100, 999, 999.5, 1000, 1264, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9]


@pytest.mark.core
@pytest.mark.parametrize("df", SWEEP_DFS)
def test_the_tail_stays_within_zero_and_one_half_and_falls_issue_106(df):
    tails = [t_sf(t, df) for t in SWEEP_TS]

    assert all(0.0 <= tail <= 0.5 for tail in tails), tails
    assert tails == sorted(tails, reverse=True)
    lower = [t_sf(-t, df) for t in SWEEP_TS]
    assert lower == [1.0 - tail for tail in tails]
    assert all(0.5 <= p <= 1.0 for p in lower)
    assert all(0.0 <= 2.0 * tail <= 1.0 for tail in tails)  # the two-sided p-value


@pytest.mark.core
def test_a_tail_of_nan_or_without_positive_df_is_refused_issue_84():
    with pytest.raises(ValueError, match=r"^the t tail of NaN is not defined$"):
        t_sf(math.nan, 3)
    with pytest.raises(ValueError, match=r"^the normal tail of NaN is not defined$"):
        normal_sf(math.nan)
    for df in (0, -1, math.nan):
        with pytest.raises(ValueError, match="degrees of freedom"):
            t_sf(1.0, df)
