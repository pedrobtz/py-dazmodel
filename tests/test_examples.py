"""examples/: the two models of design §11, and two on US data, written by the adapters.

`tools/make_examples.py` fits them (statsmodels OLS with a HAC
covariance, scikit-learn LogisticRegression) and exports them through
`from_statsmodels` and `from_sklearn`, which refuse an export that does
not reproduce the library's fitted values. The `core` tests read the
committed file: it loads, has §11's structure, and the command line
scores its scenarios to `Model.predict`'s numbers. The oracle test reruns
the script and finds the committed files again, so the file is the
adapters' output and not edited by hand.

`macro.json` holds two OLS fits on statsmodels' `macrodata`, `okun` and
`consumption`, which the guide's Okun's law page scores on
`macro_scenarios.csv`. Their coefficients are those of a refit in the
test, and the command line scores the scenarios as `Model.predict` does.
"""

import csv
import importlib.util
import json
import math
from pathlib import Path

import pytest

import dazmodel as dm
from dazmodel._cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
MODELS = EXAMPLES / "models.json"
MACRO = EXAMPLES / "macro.json"
MACRO_SCENARIOS = EXAMPLES / "macro_scenarios.csv"
SCRIPT = EXAMPLES.parent / "tools" / "make_examples.py"


@pytest.mark.core
def test_the_example_holds_section_11s_two_models():
    ms = dm.load(MODELS)

    assert ms.names == ("default_rate", "churn")
    assert ms.set is None  # a plain collection, none selected, as §11's "set" says
    with pytest.raises(dm.AmbiguousModelError, match=r"^the set has 2 models and none is selected"):
        _ = ms.default
    for m in ms:
        assert m.id == dm.identity(m.spec)


@pytest.mark.core
def test_default_rate_has_section_11s_equation_and_time_layer():
    spec = dm.load(MODELS)["default_rate"].to_dict()
    entry = spec
    spec = entry["spec"]

    assert spec["target"] == {
        "series": "default_rate",
        "chain": [{"op": "logit"}, {"op": "diff", "lag": 1}],
    }
    assert [
        (t["name"], t["type"], t.get("series"), t.get("chain"), t.get("lag", 0))
        for t in spec["terms"]
    ] == [
        ("const", "const", None, None, 0),
        ("d_unemp", "series", "unemployment", [{"op": "diff", "lag": 1}], 0),
        ("hpi_g4_l2", "series", "hpi", [{"op": "growth", "lag": 4}], 2),
    ]
    u = spec["uncertainty"]
    assert (u["covariance"]["type"], u["covariance"]["maxlags"], u["dist"], u["df"]) == (
        "HAC",
        3,
        "normal",
        81,
    )
    assert spec["time"] == {
        "frequency": "Q",
        "anchoring": {"rule": "decay", "decay": 0.5},
        "correction": "quadrature",
    }
    assert entry["state"]["origin"] == "2025Q4"
    assert sorted(entry["state"]["anchor"]) == ["default_rate", "hpi", "unemployment"]
    assert [len(entry["state"]["anchor"][s]) for s in ("default_rate", "hpi", "unemployment")] == [
        1,
        6,
        1,
    ]
    assert entry["fit"]["sample"] == {"start": "2005Q1", "end": "2025Q4", "n": 84}
    assert entry["fit"]["estimator"] == "statsmodels.OLS"
    assert {s: v["unit"] for s, v in entry["inputs"].items()} == {
        "default_rate": "rate",
        "unemployment": "%",
        "hpi": "index",
    }


@pytest.mark.core
def test_churn_is_a_logistic_regression_without_intervals():
    entry = dm.load(MODELS)["churn"].to_dict()

    assert entry["spec"]["target"] == {"series": "churned"}
    assert entry["spec"]["link"] == "logit"
    assert [t["name"] for t in entry["spec"]["terms"]] == ["const", "tenure"]
    assert entry["spec"]["uncertainty"] is None
    assert entry["fit"]["estimator"] == "sklearn.LogisticRegression"
    assert len(entry["checks"]) == 1


def _written(capsys, *argv, notes=()) -> list[list[str]]:
    """The CSV `dazmodel` writes; its stderr holds the prediction's notes, one line each (#53)."""
    assert main([str(a) for a in argv]) == 0
    out, err = capsys.readouterr()
    assert err == "".join(f"dazmodel: note: {n}\n" for n in notes)
    return list(csv.reader(out.splitlines()))


@pytest.mark.core
def test_the_command_line_scores_the_example_scenarios_as_predict_does(capsys):
    with open(EXAMPLES / "scenarios.csv", newline="") as f:
        given = list(csv.DictReader(f))
    names = list(dict.fromkeys(r["scenario"] for r in given))
    paths = {
        n: {s: [float(r[s]) for r in given if r["scenario"] == n] for s in ("unemployment", "hpi")}
        for n in names
    }
    pred = dm.load(MODELS)["default_rate"].predict(paths)
    rows = _written(
        capsys, "predict", MODELS, EXAMPLES / "scenarios.csv", "--model", "default_rate",
        notes=pred.notes,
    )  # fmt: skip

    assert rows[0] == [
        "scenario",
        "period",
        "mean",
        "lower_0.8",
        "upper_0.8",
        "lower_0.95",
        "upper_0.95",
    ]
    assert [r[:2] for r in rows[1:]] == [[r["scenario"], r["period"]] for r in given]
    got = [[float(v) for v in r[2:]] for r in rows[1:]]
    want = [
        [float(pred.mean[i])]
        + [float(b[k, i]) for k in range(len(pred.levels)) for b in (pred.lower, pred.upper)]
        for i in range(pred.mean.shape[0])
    ]
    assert got == want


@pytest.mark.core
def test_the_command_line_scores_the_example_customers_as_predict_does(capsys):
    with open(EXAMPLES / "customers.csv", newline="") as f:
        tenure = [float(r["tenure"]) for r in csv.DictReader(f)]
    pred = dm.load(MODELS)["churn"].predict({"tenure": tenure})

    rows = _written(capsys, "predict", MODELS, EXAMPLES / "customers.csv", "--model", "churn",
                    notes=pred.notes)  # fmt: skip

    assert rows == [["mean"]] + [[repr(float(v))] for v in pred.mean]


def _numbers_close(ours, theirs, where="") -> list[str]:
    """Where two parsed JSON values differ: in structure or a string exactly, a number past 1e-8."""
    if isinstance(ours, dict) and isinstance(theirs, dict):
        if sorted(ours) != sorted(theirs):
            return [f"{where}: keys {sorted(ours)} != {sorted(theirs)}"]
        return [p for k in ours for p in _numbers_close(ours[k], theirs[k], f"{where}/{k}")]
    if isinstance(ours, list) and isinstance(theirs, list):
        if len(ours) != len(theirs):
            return [f"{where}: {len(ours)} items != {len(theirs)}"]
        return [
            p
            for k, (a, b) in enumerate(zip(ours, theirs, strict=True))
            for p in _numbers_close(a, b, f"{where}/{k}")
        ]
    numbers = (int, float)
    if (
        isinstance(ours, numbers)
        and isinstance(theirs, numbers)
        and not isinstance(ours, bool)
        and not isinstance(theirs, bool)
    ):
        ok = math.isclose(ours, theirs, rel_tol=1e-8, abs_tol=1e-12)
        return [] if ok else [f"{where}: {ours!r} != {theirs!r}"]
    return [] if ours == theirs else [f"{where}: {ours!r} != {theirs!r}"]


def _comparable(doc: dict) -> dict:
    """The document without what depends on the library versions: ids, versions, hyper-parameters."""
    for m in doc["models"]:
        del m["id"]
        m["fit"].pop("library")
        m["fit"].pop("params", None)
        m.pop("provenance", None)
    return doc


@pytest.mark.core
def test_the_committed_fit_params_hold_no_scikit_learn_sentinel_14():
    """`fit.params` holds what the estimator used, not 1.10's "deprecated" C (#14)."""
    churn = dm.load(MODELS)["churn"]

    assert churn.fit["params"]["alpha"] == 1.0
    assert not {"C", "dual", "intercept_scaling"} & set(churn.fit["params"])
    assert not {"deprecated", "warn"} & {
        v for v in churn.fit["params"].values() if isinstance(v, str)
    }


# scikit-learn 1.4 to 1.7 passes `iprint` to scipy's L-BFGS-B, which scipy 1.17 deprecates: a
# warning raised inside the oracle's fit, ignored as tests/adapters/test_sklearn.py does.
@pytest.mark.filterwarnings(
    "ignore:.*`disp` and `iprint` options of the L-BFGS-B:DeprecationWarning"
)
@pytest.mark.oracle("statsmodels", "scikit-learn", "pandas")
def test_rerunning_the_script_writes_the_committed_examples(tmp_path):
    spec = importlib.util.spec_from_file_location("make_examples", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.write(tmp_path)

    for name in ("scenarios.csv", "customers.csv", "macro_scenarios.csv"):
        assert (tmp_path / name).read_bytes() == (EXAMPLES / name).read_bytes(), name
    for name in ("models.json", "macro.json"):
        ours = _comparable(json.loads((tmp_path / name).read_text()))
        committed = _comparable(json.loads((EXAMPLES / name).read_text()))
        assert _numbers_close(ours, committed) == [], name


def _macro_paths() -> tuple[list[dict], dict]:
    """macro_scenarios.csv's rows, and each scenario's realgdp and realdpi paths."""
    with open(MACRO_SCENARIOS, newline="") as f:
        given = list(csv.DictReader(f))
    names = list(dict.fromkeys(r["scenario"] for r in given))
    paths = {
        n: {s: [float(r[s]) for r in given if r["scenario"] == n] for s in ("realgdp", "realdpi")}
        for n in names
    }
    return given, paths


@pytest.mark.core
def test_the_macro_example_holds_okun_and_consumption_at_2009q3():
    ms = dm.load(MACRO)

    assert ms.names == ("okun", "consumption")
    assert ms.set is None
    for m in ms:
        assert m.id == dm.identity(m.spec)
        assert m.state["origin"] == "2009Q3"
        assert m.fit["estimator"] == "statsmodels.OLS"
        assert m.spec["time"]["frequency"] == "Q"
    okun, cons = (m.to_dict() for m in ms)
    assert okun["spec"]["target"] == {"series": "unemp", "chain": [{"op": "diff", "lag": 1}]}
    log_diff = [{"op": "log"}, {"op": "diff", "lag": 1}]
    assert cons["spec"]["target"] == {"series": "realcons", "chain": log_diff}
    assert [
        (t["name"], t.get("series"), t.get("chain"), t.get("lag", 0)) for t in cons["spec"]["terms"]
    ] == [
        ("const", None, None, 0),
        ("g_inc", "realdpi", log_diff, 0),
        ("g_inc_l1", "realdpi", log_diff, 1),
    ]
    assert okun["fit"]["sample"] == {"start": "1959Q2", "end": "2009Q3", "n": 202}
    assert cons["fit"]["sample"] == {"start": "1959Q3", "end": "2009Q3", "n": 201}
    assert okun["state"]["anchor"] == {"realgdp": [12990.341], "unemp": [9.6]}


@pytest.mark.core
def test_the_macro_scenarios_grow_from_2009q3_at_the_stated_rates():
    given, paths = _macro_paths()
    growth = {
        "baseline": [0.006] * 5,
        "recession": [-0.01, -0.015, -0.005, 0.0, 0.004],
    }

    assert list(paths) == list(growth)
    assert [r["period"] for r in given] == ["2009Q4", "2010Q1", "2010Q2", "2010Q3", "2010Q4"] * 2
    for name, rates in growth.items():
        for series, start in (("realgdp", 12990.341), ("realdpi", 10040.6)):
            level = start
            for k, rate in enumerate(rates):
                level *= math.exp(rate)
                assert paths[name][series][k] == round(level, 1), (name, series, k)


@pytest.mark.oracle("statsmodels", "pandas")
def test_the_macro_coefficients_are_a_statsmodels_refit():
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm

    d = sm.datasets.macrodata.load_pandas().data
    gdp, inc = np.log(d["realgdp"]).diff(), np.log(d["realdpi"]).diff()
    fits = {
        "okun": (d["unemp"].diff(), pd.DataFrame({"const": 1.0, "g_gdp": gdp})),
        "consumption": (
            np.log(d["realcons"]).diff(),
            pd.DataFrame({"const": 1.0, "g_inc": inc, "g_inc_l1": inc.shift(1)}),
        ),
    }
    ms = dm.load(MACRO)
    for name, (y, X) in fits.items():
        rows = X.notna().all(axis=1) & y.notna()
        res = sm.OLS(y[rows], X[rows]).fit()
        got = ms[name].coefficients
        assert list(got) == list(res.params.index), name
        for term, b in res.params.items():
            assert math.isclose(got[term], b, rel_tol=1e-10), (name, term)


@pytest.mark.core
def test_both_macro_models_score_both_scenarios():
    _, paths = _macro_paths()
    okun, cons = dm.load(MACRO)

    for m in (okun, cons):
        pred = m.predict(paths, levels=[0.9])
        assert pred.scenario == ("baseline",) * 5 + ("recession",) * 5
        assert pred.origin == "2009Q3"
        assert (pred.lower[0] < pred.mean).all() and (pred.mean < pred.upper[0]).all()
    unemp = okun.predict(paths).mean
    assert (unemp[:5] > 9.6).all() and (unemp[5:] > unemp[:5]).all()  # a recession raises it more
    spending = cons.predict(paths).mean
    assert (spending[:5] > spending[5:]).all()


@pytest.mark.core
@pytest.mark.parametrize("name", ["okun", "consumption"])
def test_the_command_line_scores_the_macro_scenarios_as_predict_does(capsys, name):
    given, paths = _macro_paths()
    pred = dm.load(MACRO)[name].predict(paths)
    rows = _written(capsys, "predict", MACRO, MACRO_SCENARIOS, "--model", name, notes=pred.notes)

    assert rows[0] == [
        "scenario",
        "period",
        "mean",
        "lower_0.8",
        "upper_0.8",
        "lower_0.95",
        "upper_0.95",
    ]
    assert [r[:2] for r in rows[1:]] == [[r["scenario"], r["period"]] for r in given]
    got = [[float(v) for v in r[2:]] for r in rows[1:]]
    want = [
        [float(pred.mean[i])]
        + [float(b[k, i]) for k in range(len(pred.levels)) for b in (pred.lower, pred.upper)]
        for i in range(pred.mean.shape[0])
    ]
    assert got == want


@pytest.mark.core
def test_the_command_line_asks_which_macro_model_to_score(capsys):
    assert main(["predict", str(MACRO), str(MACRO_SCENARIOS)]) == 1
    _, err = capsys.readouterr()
    assert "has 2 models and none is selected: pass --model" in err
