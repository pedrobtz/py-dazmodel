"""Write examples/: the two models of design §11, and two fitted on US data.

`default_rate` is a statsmodels OLS fit, with a HAC covariance, on
synthetic quarterly series from 2003Q3 to 2025Q4 (its sample, 2005Q1 to
2025Q4, starts where hpi's growth(lag=4) at lag 2 can be read); `churn`
is a scikit-learn LogisticRegression of synthetic customers on tenure.
Both go through `from_statsmodels` and `from_sklearn` with their data, so
each export is checked against the library's fitted values, and the file
is written by `ModelSet.save`. The scenarios and customers the command
line scores in the guide and in CI are written next to it.

`macro.json` holds two statsmodels OLS fits on statsmodels' bundled
`macrodata` (US quarterly, 1959Q1 to 2009Q3, public domain): `okun`, the
change in unemployment on real GDP's log growth (Okun's law), and
`consumption`, real consumption's log growth on real disposable income's,
now and a quarter back. Both are exported with the levels, so they are
anchored at 2009Q3. `macro_scenarios.csv` holds two paths for real GDP
and income from 2009Q4 to 2010Q4, both series growing at the same log
rates from their 2009Q3 levels, rounded to a tenth.

Run from the repository root, with the dev group installed:

    uv run python tools/make_examples.py [DIRECTORY]

The draws are seeded and the US data are bundled, so a rerun with the
same library versions writes the same files; tests/test_examples.py
checks that it does to 1e-8.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression

import dazmodel as dm

ROOT = Path(__file__).resolve().parent.parent

SCENARIOS = {
    "baseline": {
        "unemployment": [4.2, 4.3, 4.3, 4.4],
        "hpi": [186.4, 187.1, 188.0, 188.9],
    },
    "adverse": {
        "unemployment": [4.8, 5.6, 6.3, 6.9],
        "hpi": [183.0, 179.2, 175.5, 172.4],
    },
}
PERIODS = ["2026Q1", "2026Q2", "2026Q3", "2026Q4"]
CUSTOMERS = {"c1": 3.0, "c2": 12.0, "c3": 24.0, "c4": 60.0}

# Quarterly log growth of real GDP and real disposable income, 2009Q4 to 2010Q4.
MACRO_GROWTH = {
    "baseline": [0.006] * 5,
    "recession": [-0.01, -0.015, -0.005, 0.0, 0.004],
}
MACRO_PERIODS = ["2009Q4", "2010Q1", "2010Q2", "2010Q3", "2010Q4"]
MACRO_UNITS = {
    "unemp": "%",
    "realgdp": "billions of chained 2005 dollars, annual rate",
    "realcons": "billions of chained 2005 dollars, annual rate",
    "realdpi": "billions of chained 2005 dollars, annual rate",
}

UNITS = {"default_rate": "rate", "unemployment": "%", "hpi": "index"}
SIGNS = {"unemployment": 1, "hpi": -1}
# The cycle the synthetic series follow: a 2008 recession, a 2020 spike.
UNEMPLOYMENT = {
    "2003Q3": 5.9,
    "2007Q1": 4.5,
    "2009Q4": 9.9,
    "2015Q1": 5.6,
    "2019Q4": 3.6,
    "2020Q2": 10.1,
    "2021Q4": 4.0,
    "2023Q2": 3.5,
    "2025Q4": 4.1,
}
HPI = {
    "2003Q3": 118.0,
    "2006Q4": 150.0,
    "2011Q4": 127.0,
    "2016Q1": 140.0,
    "2019Q4": 158.0,
    "2022Q2": 180.0,
    "2023Q3": 176.0,
    "2025Q4": 185.6,
}


def _logit(p):
    return np.log(p / (1.0 - p))


def quarterly(seed: int = 20251231) -> pd.DataFrame:
    """Levels of default_rate, unemployment and hpi, 2003Q3 to 2025Q4.

    Unemployment and hpi follow a cycle through knots, with noise; the
    default rate follows the model's own equation, its drift set so that
    it ends at 2.14%, where §11's anchor has it.
    """
    rng = np.random.default_rng(seed)
    index = pd.period_range("2003Q3", "2025Q4", freq="Q")
    n = len(index)
    t = np.arange(n)
    at = [pd.Period(p, freq="Q").ordinal - index[0].ordinal for p in UNEMPLOYMENT]
    unemployment = np.interp(t, at, list(UNEMPLOYMENT.values())) + rng.normal(0.0, 0.08, n)
    unemployment[-1] = 4.1
    at = [pd.Period(p, freq="Q").ordinal - index[0].ordinal for p in HPI]
    hpi = np.exp(np.interp(t, at, np.log(list(HPI.values()))) + rng.normal(0.0, 0.004, n))
    hpi[-6:] = [181.2, 182.0, 183.5, 184.1, 184.9, 185.6]
    growth = np.zeros(n)
    growth[4:] = hpi[4:] / hpi[:-4] - 1.0
    steps = np.zeros(n)
    steps[6:] = 0.23 * np.diff(unemployment)[5:] - 1.9 * growth[4:-2] + rng.normal(0.0, 0.06, n - 6)
    start = _logit(0.03)
    drift = (_logit(0.0214) - start - steps.sum()) / (n - 6)
    z = start + np.cumsum(steps + np.where(t >= 6, drift, 0.0))
    rate = 1.0 / (1.0 + np.exp(-z))
    return pd.DataFrame(
        {"default_rate": rate, "unemployment": unemployment, "hpi": hpi}, index=index
    )


def default_rate(levels: pd.DataFrame) -> dm.Model:
    """OLS of Δ logit(default_rate) on Δ unemployment and hpi's growth(4) two quarters back."""
    frame = pd.DataFrame(
        {
            "const": 1.0,
            "d_unemp": levels["unemployment"].diff(1),
            "hpi_g4_l2": (levels["hpi"] / levels["hpi"].shift(4) - 1.0).shift(2),
        }
    )
    y = _logit(levels["default_rate"]).diff(1)
    rows = levels.index >= pd.Period("2005Q1", freq="Q")
    res = sm.OLS(y[rows], frame[rows]).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return dm.from_statsmodels(
        res,
        name="default_rate",
        data=levels,
        target={"series": "default_rate", "chain": "logit, diff(lag=1)"},
        terms={
            "d_unemp": {"series": "unemployment", "chain": "diff(lag=1)"},
            "hpi_g4_l2": {"series": "hpi", "chain": "growth(lag=4)", "lag": 2},
        },
    )


def customers(seed: int = 7, n: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = np.round(rng.uniform(1.0, 72.0, n))
    p = 1.0 / (1.0 + np.exp(1.12 + 0.034 * tenure))
    return pd.DataFrame({"tenure": tenure, "churned": (rng.uniform(size=n) < p).astype(int)})


def churn(people: pd.DataFrame) -> dm.Model:
    """Logistic regression of churned on tenure, solved to the optimum, not to the default tol."""
    clf = LogisticRegression(tol=1e-12, max_iter=10_000)
    clf.fit(people[["tenure"]], people["churned"])
    return dm.from_sklearn(clf, name="churn", target="churned", data=people[["tenure"]])


def macro() -> pd.DataFrame:
    """statsmodels' macrodata in levels, indexed by quarter, 1959Q1 to 2009Q3."""
    data = sm.datasets.macrodata.load_pandas().data
    data.index = pd.period_range("1959Q1", periods=len(data), freq="Q")
    return data[["realgdp", "realcons", "realdpi", "unemp"]]


def _growth(series: pd.Series) -> pd.Series:
    return np.log(series).diff(1)


def okun(levels: pd.DataFrame) -> dm.Model:
    """Okun's law in differences: OLS of Δ unemp on Δ log realgdp."""
    frame = pd.DataFrame({"const": 1.0, "g_gdp": _growth(levels["realgdp"])})
    y = levels["unemp"].diff(1)
    rows = frame.notna().all(axis=1) & y.notna()
    res = sm.OLS(y[rows], frame[rows]).fit()
    return dm.from_statsmodels(
        res,
        name="okun",
        data=levels,
        target={"series": "unemp", "chain": "diff(lag=1)"},
        terms={"g_gdp": {"series": "realgdp", "chain": "log, diff(lag=1)"}},
    )


def consumption(levels: pd.DataFrame) -> dm.Model:
    """OLS of Δ log realcons on Δ log realdpi, now and a quarter back."""
    g = _growth(levels["realdpi"])
    frame = pd.DataFrame({"const": 1.0, "g_inc": g, "g_inc_l1": g.shift(1)})
    y = _growth(levels["realcons"])
    rows = frame.notna().all(axis=1) & y.notna()
    res = sm.OLS(y[rows], frame[rows]).fit()
    income = {"series": "realdpi", "chain": "log, diff(lag=1)"}
    return dm.from_statsmodels(
        res,
        name="consumption",
        data=levels,
        target={"series": "realcons", "chain": "log, diff(lag=1)"},
        terms={"g_inc": income, "g_inc_l1": {**income, "lag": 1}},
    )


def macro_scenarios(levels: pd.DataFrame) -> list[list]:
    """The rows of macro_scenarios.csv: realgdp and realdpi from their 2009Q3 levels."""
    last = levels.iloc[-1]
    rows = []
    for name, growth in MACRO_GROWTH.items():
        path = np.exp(np.cumsum(growth))
        for k, period in enumerate(MACRO_PERIODS):
            gdp = round(float(last["realgdp"] * path[k]), 1)
            income = round(float(last["realdpi"] * path[k]), 1)
            rows.append([name, period, gdp, income])
    return rows


def _series(model: dm.Model) -> list[str]:
    """The series a model reads, its target's first."""
    spec = model.spec
    return [spec["target"]["series"]] + [t["series"] for t in spec["terms"] if "series" in t]


def _annotated(model: dm.Model, units=UNITS, signs=SIGNS) -> dm.Model:
    """Units and expected signs, as §11 shows them; annotations, so the id stays."""
    entry = model.to_dict()
    inputs = entry.setdefault("inputs", {})
    for series, unit in units.items():
        inputs.setdefault(series, {})["unit"] = unit
    for series, sign in signs.items():
        inputs[series]["expected_sign"] = sign
    return dm.Model.from_dict(entry)


def write(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    ms = dm.ModelSet([_annotated(default_rate(quarterly())), churn(customers())])
    ms.save(directory / "models.json")
    with open(directory / "scenarios.csv", "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["scenario", "period", "unemployment", "hpi"])
        for name, paths in SCENARIOS.items():
            for k, period in enumerate(PERIODS):
                out.writerow([name, period, paths["unemployment"][k], paths["hpi"][k]])
    with open(directory / "customers.csv", "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["customer", "tenure"])
        for name, tenure in CUSTOMERS.items():
            out.writerow([name, tenure])
    levels = macro()
    us = [okun(levels), consumption(levels)]
    us = [_annotated(m, {s: MACRO_UNITS[s] for s in _series(m)}, {}) for m in us]
    dm.ModelSet(us).save(directory / "macro.json")
    with open(directory / "macro_scenarios.csv", "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["scenario", "period", "realgdp", "realdpi"])
        out.writerows(macro_scenarios(levels))


if __name__ == "__main__":
    write(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "examples")
