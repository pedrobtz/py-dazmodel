"""examples/: the two models of design §11, written by the adapters.

`tools/make_examples.py` fits them (statsmodels OLS with a HAC
covariance, scikit-learn LogisticRegression) and exports them through
`from_statsmodels` and `from_sklearn`, which refuse an export that does
not reproduce the library's fitted values. The `core` tests read the
committed file: it loads, has §11's structure, and the command line
scores its scenarios to `Model.predict`'s numbers. The oracle test reruns
the script and finds the committed files again, so the file is the
adapters' output and not edited by hand.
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
SCRIPT = EXAMPLES.parent / "tools" / "make_examples.py"


@pytest.mark.core
def test_the_example_holds_section_11s_two_models():
    ms = dm.load(MODELS)

    assert ms.names == ("default_rate", "churn")
    assert ms.set is None  # a plain collection, none selected, as §11's "set" says
    with pytest.raises(dm.AmbiguousModelError):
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

    for name in ("scenarios.csv", "customers.csv"):
        assert (tmp_path / name).read_bytes() == (EXAMPLES / name).read_bytes(), name
    ours = _comparable(json.loads((tmp_path / "models.json").read_text()))
    committed = _comparable(json.loads(MODELS.read_text()))
    assert _numbers_close(ours, committed) == []
