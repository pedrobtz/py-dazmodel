"""The pure-Python Student t quantile (design D13, §8.5) against `scipy.stats.t.ppf`.

The oracle is scipy, a test dependency only: over interval levels 0.5 to
0.999 (two-sided, so probabilities 0.75 to 0.9995) and degrees of freedom 1
to 10^6, integers and not, the quantiles agree to a relative 1e-12. The
`core` tests check the closed forms (df 1 and 2), symmetry, the normal limit
and the refusals without scipy.
"""

import math
from statistics import NormalDist

import pytest

from dazmodel._quantile import normal_quantile, t_quantile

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
