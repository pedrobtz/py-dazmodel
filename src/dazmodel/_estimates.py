"""A model's coefficient table from its file alone (design §9): what ``Model.estimates`` returns.

One row per term, in ``spec.terms`` order: the estimate, its standard error
(the square root of the stored covariance's diagonal, on the caller's input
scale, design §5.3), the test statistic estimate / std_error, its two-sided
p-value under ``uncertainty.dist`` (Student t with ``df``, or the normal) and
the confidence interval estimate ± q · std_error, with q the quantile §8.5's
intervals use (`dazmodel._predict._quantile`, D13). The tails are
`dazmodel._quantile.t_sf` and `normal_sf`, pure Python, so no scipy is
needed. These are the numbers statsmodels' ``bse``, ``tvalues``,
``pvalues`` and ``conf_int`` give for the fit the file was written from.

Settled 2026-12-18 (#84): a variance of 0 gives a standard error of 0.0, no
statistic or p-value and an interval that is the estimate; a negative one
(the reader does not check semi-definiteness, §5.3) gives no standard error,
statistic, p-value or interval; a model without ``uncertainty`` gives the
estimate alone. A file that loads and scores always describes itself.
"""

import math
from collections.abc import Mapping
from typing import Any

from dazmodel._predict import _quantile as interval_quantile
from dazmodel._prediction import checked_levels
from dazmodel._quantile import normal_sf, t_sf

__all__ = ["COLUMNS", "estimates"]

#: The columns of each row, in order.
COLUMNS = ("term", "estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high")


def _p_value(statistic: float, uncertainty: Mapping[str, Any]) -> float:
    """The two-sided p-value of `statistic` under ``uncertainty.dist``."""
    if uncertainty["dist"] == "t":
        return 2.0 * t_sf(abs(statistic), float(uncertainty["df"]))
    return 2.0 * normal_sf(abs(statistic))


def estimates(spec: Mapping[str, Any], level: Any) -> list[dict[str, Any]]:
    """The rows of `spec`'s coefficient table, the intervals at `level` (design §9)."""
    (level,) = checked_levels((level,))
    uncertainty = spec.get("uncertainty")
    has = isinstance(uncertainty, Mapping)
    q = interval_quantile(level, uncertainty) if has else None
    rows = []
    for k, term in enumerate(spec["terms"]):
        estimate = float(term["estimate"])
        row: dict[str, Any] = dict.fromkeys(COLUMNS)
        row["term"] = term["name"]
        row["estimate"] = estimate
        variance = float(uncertainty["covariance"]["matrix"][k][k]) if has else math.nan
        if variance == 0.0:
            row.update(std_error=0.0, conf_low=estimate, conf_high=estimate)
        elif variance > 0.0:
            se = math.sqrt(variance)
            statistic = estimate / se
            half = q * se
            row.update(
                std_error=se,
                statistic=statistic,
                p_value=_p_value(statistic, uncertainty),
                conf_low=estimate - half,
                conf_high=estimate + half,
            )
        rows.append(row)
    return rows
