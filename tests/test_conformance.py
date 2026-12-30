"""The conformance corpus (design §12): conformance/, written by tools/make_conformance.py.

The `core` tests run dazmodel's runner on the committed corpus, case by case
and as ``python -m dazmodel.conformance``, show that it reports a case that
is tampered with past its tolerance (and not within it), and check that the
corpus covers every operation, lag, link, anchoring rule, correction and
refusal of design §7. The oracle tests rerun the generator, with dazmodel's
import blocked, and find the committed corpus again: the same files and
cases, every number within a relative 1e-13 (the oracles' last bits, which
may move between their versions), the oracles' versions aside; and every
file that loads is valid under the published JSON Schema by `jsonschema`.
"""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dazmodel import conformance

REPOSITORY = Path(__file__).resolve().parent.parent
CORPUS = REPOSITORY / "conformance"
CASES = sorted((CORPUS / "cases").glob("*.json"))
SCRIPT = REPOSITORY / "tools" / "make_conformance.py"


def _case(name: str) -> dict:
    return json.loads((CORPUS / "cases" / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.core
@pytest.mark.parametrize("path", CASES, ids=[p.stem for p in CASES])
def test_each_conformance_case_passes(path):
    result = conformance.run_case(CORPUS, path)

    assert result.problems == ()
    assert result.passed and result.case == path.stem


@pytest.mark.core
def test_the_runner_as_a_module_passes_the_corpus():
    done = subprocess.run(
        [sys.executable, "-m", "dazmodel.conformance", str(CORPUS)],
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout == f"{len(CASES)} of {len(CASES)} conformance cases pass\n"
    assert done.stderr == ""


@pytest.mark.core
def test_the_runner_reads_conformance_in_the_current_directory_by_default(monkeypatch, capsys):
    monkeypatch.chdir(REPOSITORY)

    assert conformance.main([]) == 0
    assert capsys.readouterr().out.endswith("conformance cases pass\n")


@pytest.mark.core
def test_a_directory_without_cases_is_refused(tmp_path, capsys):
    with pytest.raises(FileNotFoundError, match="no cases/ directory"):
        conformance.run(tmp_path)

    assert conformance.main([str(tmp_path)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    message = f"{tmp_path} has no cases/ directory of conformance cases"
    assert err == f"python -m dazmodel.conformance: error: {message}\n"


def _tampered(tmp_path: Path, edits: dict) -> Path:
    root = tmp_path / "corpus"
    shutil.copytree(CORPUS, root)
    for name, edit in edits.items():
        path = root / "cases" / f"{name}.json"
        case = json.loads(path.read_text(encoding="utf-8"))
        edit(case)
        path.write_text(json.dumps(case), encoding="utf-8")
    return root


def _scaled(key, i, j, factor):
    def edit(case):
        values = case["expect"]["prediction"][key]
        if j is None:
            values[i] *= factor
        else:
            values[i][j] *= factor

    return edit


def _shifted_by_se(k):
    def edit(case):
        se = case["tolerance"]["monte_carlo"]["mean"][2]
        case["expect"]["prediction"]["mean"][2] += k * se

    return edit


@pytest.mark.core
def test_a_case_tampered_past_its_tolerance_fails_and_within_it_passes(tmp_path, capsys):
    edits = {
        "ts-logit-diff": _scaled("mean", 3, None, 1 + 3e-12),  # past a relative 1e-12
        "xs-glm-binomial": _scaled("upper", 1, 0, 1 + 3e-12),
        "ts-boxcox-diff": _scaled("lower", 0, 4, 1 + 5e-13),  # within it
        "ts-growth": _shifted_by_se(6),  # past 5 Monte Carlo standard errors
        "ts-growth-4": _shifted_by_se(4),  # within them
        "refuse-duplicate-term": lambda c: c["expect"].update(
            pointers=["/models/0/spec/terms/1/name"]
        ),
        "ts-not-finite": lambda c: c["expect"].update(period="2026Q3"),
        "xs-missing-column": lambda c: c["expect"].update(series="x"),
        "refuse-newer-major": lambda c: c["expect"].update(error="ValidationError"),
        "design-example": lambda c: c["expect"]["models"][0].__setitem__(1, "sha256:" + "0" * 64),
        "ts-monthly": lambda c: c["expect"]["prediction"]["period"].__setitem__(0, "2026-02"),
        "xs-ols-t-mean-only": lambda c: c["expect"]["prediction"].update(levels=[0.95]),
        "load-depth-limit": lambda c: c.update(expect={"error": "ValidationError"}),
        "refuse-wrong-id": lambda c: c.update(expect={"models": [["m", "sha256:" + "0" * 64]]}),
        "xs-domain": lambda c: (
            c["expect"].pop("error")
            and c["expect"].update(prediction={"mean": [0.0], "levels": []})
        ),
        "ts-none": lambda c: (
            c["expect"].pop("prediction") and c["expect"].update(error="InputError")
        ),
        "ts-diff-history-disagrees": lambda c: c.update(expect={"models": c["expect"]["models"]}),
        "ts-diff": lambda c: [c["expect"]["prediction"].pop(k) for k in ("lower", "upper")],
        "xs-sklearn-linear": lambda c: c["expect"]["prediction"].update(lower=[[0.0]]),
        "xs-ols-hc3": lambda c: c["expect"]["prediction"]["mean"].pop(),
        "load-set-id-search": lambda c: c["expect"].update(set_id="sha256:" + "0" * 64),
        "design-example-churn": lambda c: c["expect"].update(set_id=None),
        "seg-fallback": lambda c: c["expect"]["model"].__setitem__(1, "sme"),  # #87
        "seg-one-column-model": lambda c: c["expect"].update(model=["sme"] * 6),
    }
    root = _tampered(tmp_path, edits)

    assert conformance.main([str(root)]) == 1

    out = capsys.readouterr().out
    failed = sorted(line.split()[1] for line in out.splitlines() if line.startswith("FAIL "))
    passing = {"ts-boxcox-diff", "ts-growth-4"}
    assert failed == sorted(set(edits) - passing)
    assert out.endswith(f"{len(CASES) - len(failed)} of {len(CASES)} conformance cases pass\n")
    assert "mean[3] is " in out and "upper[1, 0] is " in out
    assert "the period is '2026Q2', not '2026Q3'" in out
    assert "the series is 'share', not 'x'" in out
    assert "UnsupportedError (" in out and "where ValidationError was expected" in out
    assert "the file loads, where ValidationError was expected" in out
    assert "the file is refused: ValidationError" in out
    assert "predict refuses: InputError" in out
    assert "predict succeeds, where InputError was expected" in out
    assert "refused: InputError: " in out
    assert "lower is given, where no levels were expected" in out
    assert "lower is missing" in out
    assert "mean has shape (3,), not (3,)" not in out and "mean has shape (4,), not (3,)" in out
    assert "the set id is 'sha256:685e004f" in out and f"not 'sha256:{'0' * 64}'" in out
    assert "the set id is 'sha256:b7027399" in out and "not None" in out
    assert "the model of each row is ['sme', 'pooled', 'retail'" in out
    assert "the model of each row is None, not ['sme'" in out


@pytest.mark.core
def test_inputs_are_arrays_with_null_as_nan_and_scalars_as_they_are():
    got = conformance._arrays({"s": {"x": [1, None, 2.5]}, "y": 3.0})

    assert list(got) == ["s", "y"]
    assert got["s"]["x"].dtype == float and got["s"]["x"][0] == 1.0 and got["s"]["x"][2] == 2.5
    assert math.isnan(got["s"]["x"][1])
    assert got["y"] == 3.0


@pytest.mark.core
def test_a_column_holding_a_string_is_a_key_column_with_null_as_missing():
    got = conformance._arrays({"segment": ["sme", None, "retail"], "band": [1, None]})

    assert got["segment"] == ["sme", None, "retail"]
    assert got["band"].dtype == float and math.isnan(got["band"][1])


@pytest.mark.core
def test_a_typed_column_is_a_list_of_its_values_or_a_float_array_of_numbers():
    got = conformance._arrays({
        "flag": {"type": "boolean", "values": [True, None, False]},
        "band": {"type": "integer", "values": [1, None, 2]},
        "segment": {"type": "string", "values": [None, None]},
        "x": {"type": "number", "values": [1, None]},
        "s": {"type": {"x": [1.0]}, "values": {"x": [2.0]}},  # scenarios named type and values
    })  # fmt: skip

    assert got["flag"] == [True, None, False] and type(got["flag"][0]) is bool
    assert got["band"] == [1, None, 2] and type(got["band"][0]) is int
    assert got["segment"] == [None, None]
    assert got["x"].dtype == float and got["x"][0] == 1.0 and math.isnan(got["x"][1])
    assert got["s"]["type"]["x"].dtype == float and got["s"]["values"]["x"][0] == 2.0
    columns = conformance._arrays({"type": ["a"], "values": [1.0]})  # columns so named
    assert columns["type"] == ["a"] and columns["values"].dtype == float
    with pytest.raises(ValueError, match="a typed column of an unknown type: 'date'"):
        conformance._arrays({"d": {"type": "date", "values": ["2026-01-01"]}})


# --- what the corpus covers -------------------------------------------------------------------


def _scored_specs():
    """The spec of every model a case predicts with, and the case."""
    for path in CASES:
        case = json.loads(path.read_text(encoding="utf-8"))
        if "prediction" not in case["expect"]:
            continue
        doc = json.loads((CORPUS / case["file"]).read_text(encoding="utf-8"))
        models = doc["models"]
        if "model" in case:
            models = [m for m in models if m["name"] == case["model"]]
        elif doc.get("set", {}).get("kind") == "segmented":
            pass  # every model scores some rows
        elif len(models) > 1:
            selected = doc["set"]["selected"]["id"]
            models = [m for m in models if m["id"] == selected]
        else:
            (_,) = models
        for model in models:
            yield model["spec"], case


@pytest.mark.core
def test_the_scored_cases_cover_every_operation_lag_link_rule_and_correction():
    seen: dict[str, set] = {k: set() for k in (
        "term ops", "target ops", "lags", "links", "rules", "corrections", "dists",
        "covariances", "frequencies", "what", "terms",
    )}  # fmt: skip
    for spec, case in _scored_specs():
        seen["target ops"] |= {op["op"] for op in spec["target"].get("chain", [])}
        for term in spec["terms"]:
            seen["terms"].add(term["type"])
            seen["term ops"] |= {op["op"] for op in term.get("chain", [])}
            seen["lags"].add(term.get("lag", 0))
        seen["links"].add(spec.get("link", "identity"))
        seen["what"].add(case["predict"].get("what", "mean"))
        if spec.get("uncertainty"):
            seen["dists"].add(spec["uncertainty"]["dist"])
            seen["covariances"].add(spec["uncertainty"]["covariance"]["type"])
        if "time" in spec:
            seen["rules"].add(spec["time"]["anchoring"]["rule"])
            seen["corrections"].add(spec["time"]["correction"])
            seen["frequencies"].add(spec["time"]["frequency"])
    ops = {"diff", "seasonal_diff", "log", "logdiff", "growth", "logit", "boxcox"}

    assert seen == {
        "term ops": ops,
        "target ops": ops,
        "lags": {0, 1, 2},
        "links": {"identity", "logit", "log"},
        "rules": {"decay", "carry", "none"},
        "corrections": {"none", "smearing", "closed_form", "quadrature", "simulation"},
        "dists": {"t", "normal"},
        "covariances": {"nonrobust", "HC3", "HAC"},
        "frequencies": {"M", "Q", "Y"},
        "what": {"mean", "link"},
        "terms": {"const", "series", "trend", "model"},
    }


# Design §7's refusals and limits, and the checks of §7.3 a schema cannot state.
REFUSALS = {
    "refuse-wrong-id", "refuse-edited-spec", "refuse-newer-major", "refuse-minor-version",
    "refuse-unknown-key-spec", "refuse-unknown-key-term", "refuse-unknown-key-time",
    "refuse-unknown-key-covariance", "refuse-unknown-key-state", "refuse-unknown-operation",
    "refuse-duplicate-key", "refuse-nan", "refuse-infinity", "refuse-infinity-negative",
    "refuse-overflow", "refuse-integer-2-53-spec", "refuse-integer-2-53-annotation",
    "refuse-not-utf8", "refuse-byte-order-mark", "refuse-unpaired-surrogate", "refuse-not-json",
    "refuse-depth", "refuse-size", "refuse-draws", "refuse-models", "refuse-duplicate-name",
    "refuse-duplicate-id", "refuse-duplicate-term", "refuse-covariance-size",
    "refuse-asymmetric-covariance", "refuse-period-frequency", "refuse-set-not-in-file",
    "refuse-check-fails", "refuse-wrong-correction", "refuse-target-term",
    "refuse-simulated-check",
    # Segmented sets (§5.6), and a set kind the reader does not know (§7.2).
    "refuse-segmented-route-not-in-file", "refuse-segmented-fallback-not-in-file",
    "refuse-segmented-key-missing-column", "refuse-segmented-key-extra-column",
    "refuse-segmented-duplicate-key", "refuse-segmented-mixed-types",
    "refuse-segmented-unreached-model", "refuse-segmented-boolean-key",
    "refuse-segmented-by-repeated", "refuse-segmented-selected", "refuse-segmented-entries",
    "refuse-routes-outside-segmented", "refuse-unknown-set-kind", "refuse-segmented-time-series",
    "refuse-segmented-by-length",
    # Model terms (§5.3).
    "refuse-model-term-not-in-file", "refuse-model-term-nested", "refuse-model-term-uncertainty",
    "refuse-model-term-no-time", "refuse-model-term-origin", "refuse-model-term-target",
    "refuse-model-term-lag",
}  # fmt: skip
LIMITS = {"load-depth-limit", "load-size-limit", "load-draws-limit", "load-models-limit",
          "load-segmented-by-limit", "load-simulated-check-limit"}  # fmt: skip


@pytest.mark.core
def test_the_corpus_has_every_refusal_of_section_7_and_each_limit_reached():
    names = {p.stem for p in CASES}

    assert names >= REFUSALS
    assert names >= LIMITS
    for name in REFUSALS:
        assert "models" not in _case(name)["expect"], name
    errors = {_case(p.stem)["expect"].get("error") for p in CASES}
    assert errors == {None, "ValidationError", "UnsupportedError", "InputError",
                      "AmbiguousModelError"}  # fmt: skip


@pytest.mark.core
def test_the_segmented_cases_route_by_one_and_two_columns_with_and_without_a_fallback():
    seen = set()
    for path in CASES:
        case = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(case["file"], str) or "predict" not in case:
            continue
        doc = json.loads((CORPUS / case["file"]).read_text(encoding="utf-8"))
        the_set = doc.get("set") or {}
        if the_set.get("kind") != "segmented" or "model" in case:
            continue
        expect = case["expect"]
        outcome = expect.get("error") or ("levels" if expect["prediction"]["levels"] else "mean")
        if "prediction" in expect:  # each row's model, one name per row (#87)
            assert len(expect["model"]) == len(expect["prediction"]["mean"]), path.stem
            seen.add("model")
        fallback = the_set.get("fallback") is not None
        seen.add((len(the_set["by"]), fallback, case["predict"].get("what", "mean"), outcome))
        data = case["predict"]["data"]
        columns = {c: data[c] for c in the_set["by"] if isinstance(data[c], list)}
        if any(None in v for v in columns.values() if isinstance(v[0], str)):
            seen.add("missing key")
        # A missing integer key too (#55 item 12): a column of integers with a null.
        if any(None in v for v in columns.values() if isinstance(v[0], int)):
            seen.add("missing integer key")
        # A boolean key column, typed, which matches no integer key (#89).
        for c in the_set["by"]:
            if isinstance(data[c], dict) and data[c]["type"] == "boolean":
                seen.add(("boolean key", fallback, outcome))

    assert seen >= {
        (1, False, "mean", "levels"),
        (1, False, "mean", "mean"),
        (1, False, "mean", "InputError"),
        (1, True, "mean", "levels"),
        (2, False, "mean", "levels"),
        (2, False, "link", "levels"),
        (2, False, "mean", "InputError"),
        "missing key",
        "missing integer key",
        ("boolean key", True, "levels"),
        ("boolean key", False, "InputError"),
        "model",
    }
    # A model named scores every row and names none (#87).
    assert _case("seg-one-column-model")["expect"]["model"] is None


# Cases that state one set id twice: what does not reach the id (design §5.6, #89).
SAME_SET_ID = [
    ("load-set-id-search", "load-set-id-search-selected"),
    ("load-set-id-segmented", "load-set-id-segmented-reordered"),
    ("seg-one-column", "load-segmented-annotations"),  # a null fallback, annotations
]
# And what does.
OTHER_SET_ID = [
    ("load-set-id-search", "load-set-id-search-reordered"),
    ("load-set-id-segmented", "load-set-id-segmented-swapped"),
    ("load-set-id-segmented-fallback", "load-set-id-segmented-no-fallback"),
]


@pytest.mark.core
def test_every_file_that_loads_states_its_set_id_and_the_cases_cover_what_reaches_it():
    kinds = set()
    for path in CASES:
        case = json.loads(path.read_text(encoding="utf-8"))
        if "models" not in case["expect"]:
            continue
        assert "set_id" in case["expect"], path.stem
        file = case["file"] if isinstance(case["file"], str) else case["file"]["path"]
        doc = json.loads((CORPUS / file).read_text(encoding="utf-8"))
        kinds.add(doc["set"]["kind"] if "set" in doc else None)
        assert (case["expect"]["set_id"] is None) == ("set" not in doc), path.stem

    assert kinds == {None, "collection", "search", "segmented"}
    for a, b in SAME_SET_ID:
        assert _case(a)["expect"]["set_id"] == _case(b)["expect"]["set_id"], (a, b)
        assert _case(a)["file"] != _case(b)["file"], (a, b)
    for a, b in OTHER_SET_ID:
        assert _case(a)["expect"]["set_id"] != _case(b)["expect"]["set_id"], (a, b)


@pytest.mark.core
def test_each_case_records_the_versions_of_its_oracles():
    for path in CASES:
        case = json.loads(path.read_text(encoding="utf-8"))
        assert "numpy" in case["oracles"], path.stem
        if "prediction" in case["expect"]:
            assert set(case["oracles"]) & {"statsmodels", "scikit-learn", "dazflow"}, path.stem


# --- against the oracles ----------------------------------------------------------------------


def _differences(ours, theirs, where="") -> list[str]:
    """Where two parsed JSON values differ: structure and strings exactly, numbers past a
    relative 1e-13 (and 1e-15 absolute)."""
    if isinstance(ours, dict) and isinstance(theirs, dict):
        if list(ours) != list(theirs):
            return [f"{where}: keys {list(ours)} != {list(theirs)}"]
        return [d for k in ours for d in _differences(ours[k], theirs[k], f"{where}/{k}")]
    if isinstance(ours, list) and isinstance(theirs, list):
        if len(ours) != len(theirs):
            return [f"{where}: {len(ours)} items != {len(theirs)}"]
        pairs = enumerate(zip(ours, theirs, strict=True))
        return [d for i, (a, b) in pairs for d in _differences(a, b, f"{where}/{i}")]
    if type(ours) is float and type(theirs) is float:
        if math.isnan(ours) and math.isnan(theirs):
            return []
        close = math.isclose(ours, theirs, rel_tol=1e-13, abs_tol=1e-15)
        return [] if close else [f"{where}: {ours!r} != {theirs!r}"]
    if type(ours) is not type(theirs) or ours != theirs:
        return [f"{where}: {ours!r} != {theirs!r}"]
    return []


@pytest.mark.oracle("statsmodels", "scikit-learn", "dazflow", "scipy", "pandas", "jsonschema")
def test_regenerating_the_corpus_without_dazmodel_writes_it_again(tmp_path):
    code = (
        "import runpy, sys; sys.modules['dazmodel'] = None; "
        f"sys.argv = ['make_conformance.py', {str(tmp_path)!r}]; "
        f"runpy.run_path({str(SCRIPT)!r}, run_name='__main__')"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr

    for sub in ("files", "cases"):
        ours = sorted(p.name for p in (tmp_path / sub).iterdir())
        assert ours == sorted(p.name for p in (CORPUS / sub).iterdir()), sub
    differences = []
    for path in sorted((tmp_path / "files").iterdir()):
        new, old = path.read_bytes(), (CORPUS / "files" / path.name).read_bytes()
        if new == old:
            continue
        try:
            differences += _differences(json.loads(new), json.loads(old), path.name)
        except ValueError:
            differences.append(f"{path.name}: the bytes differ")
    for path in sorted((tmp_path / "cases").iterdir()):
        new = json.loads(path.read_text(encoding="utf-8"))
        old = json.loads((CORPUS / "cases" / path.name).read_text(encoding="utf-8"))
        assert list(new["oracles"]) == list(old["oracles"]), path.name
        del new["oracles"], old["oracles"]
        differences += _differences(new, old, path.name)
    assert differences == []


@pytest.mark.oracle("jsonschema")
def test_every_file_that_loads_is_valid_under_the_published_schema():
    from jsonschema import Draft202012Validator

    schema = json.loads(
        (REPOSITORY / "src" / "dazmodel" / "schema" / "dazmodel-1.json").read_text("utf-8")
    )
    validator = Draft202012Validator(schema)
    checked = set()
    for path in CASES:
        case = json.loads(path.read_text(encoding="utf-8"))
        file = case["file"] if isinstance(case["file"], str) else case["file"]["path"]
        if "models" in case["expect"] and file not in checked:
            errors = list(validator.iter_errors(json.loads((CORPUS / file).read_bytes())))
            assert errors == [], (file, errors[0].message)
            checked.add(file)

    assert len(checked) == 67
