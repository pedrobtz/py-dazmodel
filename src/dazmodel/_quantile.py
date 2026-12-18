"""Quantiles of the normal and Student t distributions, in pure Python (design D13, §8.5).

NumPy is the only required dependency, so the t quantile is not scipy's:
it inverts the t distribution's upper tail by safeguarded Newton steps,
with the tail written as a regularized incomplete beta function,

    P(T > t) = I_x(df/2, 1/2) / 2,    x = df / (df + t^2),

evaluated by its continued fraction (modified Lentz). The two places that
lose digits when df is large are written so that they do not: the beta
function's logarithm uses the asymptotic series of ln Γ(a + 1/2) - ln Γ(a),
and x^(df/2) is exp(-df/2 · log1p(t²/df)). The continued fraction still
converges slowly, and loses digits, as df grows; from df 2,000 on the
quantile is instead the expansion in 1/df around the normal quantile
(Abramowitz and Stegun 26.7.5, four terms), whose error, of order df^-5,
is below 1e-15 there. `tests/test_tquantile.py`
compares the result with `scipy.stats.t.ppf` to a relative 1e-12 over
levels 0.5 to 0.999 and df 1 to 10^6, and with mpmath's below one degree
of freedom. There, t² / df overflows a double before the quantile does
(below about 0.05 degrees of freedom), so past 1e100 the tail is written
in ln(t² / df); a quantile past the largest double is infinite, below
about 0.003 degrees of freedom (#49). The normal quantile is the
standard library's (Wichura's AS 241).
"""

import math
from statistics import NormalDist

__all__ = ["normal_quantile", "t_quantile"]

_NORMAL = NormalDist()
_EPS = 1e-16
_TINY = 1e-300
_MAX_TERMS = 1_000_000
# Past this t / sqrt(df), 1 + t² / df is t² / df to rounding, and t² / df may overflow.
_HUGE = 1e100

# B_2k / (2k (2k - 1)), k = 1..7: the Stirling series of ln Γ.
_STIRLING = (
    1 / 12,
    -1 / 360,
    1 / 1260,
    -1 / 1680,
    1 / 1188,
    -691 / 360360,
    1 / 156,
)
_SERIES_FROM = 20.0
# From here on the expansion in 1/df is exact to rounding; below, Newton on the tail.
_EXPANSION_FROM = 2000.0


def _check_probability(p: float) -> float:
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError(f"a probability strictly between 0 and 1 is needed, not {p!r}")
    return p


def normal_quantile(p: float) -> float:
    """The standard normal distribution's `p` quantile.

    Parameters
    ----------
    p
        A probability, strictly between 0 and 1.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        When `p` is not strictly between 0 and 1.
    """
    return _NORMAL.inv_cdf(_check_probability(p))


def _stirling(w: float) -> float:
    w2 = w * w
    out = 0.0
    power = w
    for c in _STIRLING:
        out += c / power
        power *= w2
    return out


def _log_gamma_ratio(a: float) -> float:
    """ln Γ(a + 1/2) - ln Γ(a), accurate in absolute terms for every a > 0.

    Below `_SERIES_FROM` the ratio is carried up by Γ(a + 1) = a Γ(a); from there
    the Stirling series of the two log-gammas is subtracted term by term, so the
    large and nearly equal ln Γ values never meet.
    """
    shift = 0.0
    while a < _SERIES_FROM:
        shift += math.log1p(0.5 / a)  # ln(a + 1/2) - ln(a)
        a += 1.0
    head = a * math.log1p(0.5 / a) - 0.5 + 0.5 * math.log(a)
    return head + _stirling(a + 0.5) - _stirling(a) - shift


def _continued_fraction(a: float, b: float, x: float) -> float:
    """The continued fraction of I_x(a, b) (Numerical Recipes' betacf, modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, _MAX_TERMS):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        step = d * c
        h *= step
        if abs(step - 1.0) < _EPS:
            return h
    msg = "the incomplete beta continued fraction did not converge"  # pragma: no cover
    raise ArithmeticError(msg)  # pragma: no cover


def _t_tail(t: float, df: float, log_beta: float) -> float:
    """P(T > t) for t > 0, with `log_beta` = ln B(df/2, 1/2)."""
    a = 0.5 * df
    u = t / math.sqrt(df)
    if u > _HUGE:  # t² / df would overflow (df below about 0.05): x = df / t², y = 1 to rounding
        log_x, log_y = -_log_r(t, df), 0.0
        x, y = math.exp(log_x), 1.0
    else:
        r = u * u
        y = r / (1.0 + r)  # 1 - x, computed without cancellation
        x = 1.0 / (1.0 + r)
        log_x = -math.log1p(r)
        log_y = math.log(y)
    front = math.exp(a * log_x + 0.5 * log_y - log_beta)
    if x < (a + 1.0) / (a + 2.5):
        return 0.5 * front * _continued_fraction(a, 0.5, x) / a
    return 0.5 - front * _continued_fraction(0.5, a, y)  # 0.5 (1 - I_y(1/2, a)), b = 1/2


def _log_r(t: float, df: float) -> float:
    """ln(t² / df), which does not overflow where t² / df would."""
    return 2.0 * math.log(t) - math.log(df)


def _t_density(t: float, df: float, log_beta: float) -> float:
    u = t / math.sqrt(df)
    log1p_r = _log_r(t, df) if u > _HUGE else math.log1p(u * u)
    return math.exp(-log_beta - 0.5 * math.log(df) - 0.5 * (df + 1.0) * log1p_r)


def _cornish_fisher(z: float, df: float) -> float:
    """The t quantile's expansion in 1/df around the normal one (A&S 26.7.5).

    Exact to rounding from `_EXPANSION_FROM` degrees of freedom; below, Newton's start.
    """
    z2 = z * z
    g1 = (z2 + 1) * z / 4
    g2 = ((5 * z2 + 16) * z2 + 3) * z / 96
    g3 = (((3 * z2 + 19) * z2 + 17) * z2 - 15) * z / 384
    g4 = ((((79 * z2 + 776) * z2 + 1482) * z2 - 1920) * z2 - 945) * z / 92160
    return z + (g1 + (g2 + (g3 + g4 / df) / df) / df) / df


def _t_upper(tail: float, df: float) -> float:
    """The t > 0 with P(T > t) = tail, for 0 < tail < 1/2."""
    log_beta = 0.5 * math.log(math.pi) - _log_gamma_ratio(0.5 * df)
    z = _NORMAL.inv_cdf(1.0 - tail)
    t = _cornish_fisher(z, df) if df >= 1.0 else z
    lo, hi = 0.0, math.inf
    for _ in range(400):
        excess = _t_tail(t, df, log_beta) - tail
        if excess > 0:  # t is too small
            lo = t
        elif excess < 0:
            hi = t
        else:
            return t
        density = _t_density(t, df, log_beta)
        new = t + excess / density if density > 0.0 else math.nan
        if not lo < new < hi:  # leave Newton for a safe step inside the bracket
            new = 2.0 * t + 1.0 if hi == math.inf else 0.5 * (lo + hi)
        if new == math.inf:  # the quantile is past the largest double (df below about 0.003)
            return new
        if abs(new - t) <= 2e-16 * new:
            return new
        t = new
    return t  # pragma: no cover - Newton converges in a handful of steps


def t_quantile(p: float, df: float) -> float:
    """Student's t distribution's `p` quantile with `df` degrees of freedom.

    Parameters
    ----------
    p
        A probability, strictly between 0 and 1.
    df
        Degrees of freedom, positive; need not be an integer. Infinity
        gives the normal quantile.

    Returns
    -------
    float
        Odd about 1/2: ``t_quantile(1 - p, df) == -t_quantile(p, df)``.
        Infinite when the quantile is past the largest double, which
        happens only below about 0.003 degrees of freedom.

    Raises
    ------
    ValueError
        When `p` is not strictly between 0 and 1, or `df` is not positive.

    Examples
    --------
    >>> round(t_quantile(0.975, 10), 12)
    2.228138851986
    """
    p = _check_probability(p)
    df = float(df)
    if not df > 0.0:
        raise ValueError(f"the degrees of freedom must be positive, not {df!r}")
    if p == 0.5:
        return 0.0
    tail = 1.0 - p if p > 0.5 else p  # exact for p ≥ 1/2 (Sterbenz)
    if df == math.inf:
        q = _NORMAL.inv_cdf(1.0 - tail)
    elif df >= _EXPANSION_FROM:
        q = _cornish_fisher(_NORMAL.inv_cdf(1.0 - tail), df)
    else:
        q = _t_upper(tail, df)
    return q if p > 0.5 else -q
