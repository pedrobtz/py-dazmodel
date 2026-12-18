"""The command line (design §9): ``dazmodel show``, ``validate`` and ``predict``.

The oracle of ``predict`` is the library through pandas: the same CSV read
by ``pandas.read_csv`` into the frames (or arrays) `Model.predict` takes,
and ``Prediction.frame()`` written by ``to_csv(index=False)``, which the
command's output equals character for character. Without pandas (`core`)
the numbers it writes, read back with ``float``, are the library's
prediction bit for bit, and a subprocess that cannot import pandas writes
the same output.

Every refusal exits with 1 and writes ``dazmodel: error: <message>`` on
stderr, the message being the library's own for the same input (`load`,
`predict`, indexing, `open`), or written out here for the command's own
refusals (a CSV that is not a table of numbers, no scenario column, no
model chosen).
"""

import importlib.metadata
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from _documents import FILES, example

import dazmodel as dm
from dazmodel._cli import _emit, main
from dazmodel._estimates import COLUMNS

DESIGN = str(FILES / "design-example.json")
SCENARIOS = """scenario,period,unemployment,hpi
baseline,2026Q1,4.2,186.4
baseline,2026Q2,4.3,187.1
baseline,2026Q3,4.3,188.0
adverse,2026Q1,4.8,183.0
adverse,2026Q2,5.6,179.2
adverse,2026Q3,6.3,175.5
"""
CUSTOMERS = "customer,tenure\nc1,12\nc2,24\nc3,3.5\n"


def _run(capsys, *argv) -> tuple[int, str, str]:
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def _csv(tmp_path: Path, text: str, name: str = "inputs.csv") -> str:
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return str(path)


def _refused(capsys, message: str, *argv) -> None:
    code, out, err = _run(capsys, *argv)
    assert (code, out, err) == (1, "", f"dazmodel: error: {message}\n")


def _rows(text: str) -> list[list[str]]:
    return [line.split(",") for line in text.splitlines()]


# --- predict against the library through pandas ------------------------------------------------


def _frame_csv(prediction) -> str:
    return prediction.frame().to_csv(index=False, lineterminator="\n")


def _read_csv(path, numeric):
    """The CSV as pandas reads it, its numbers converted by Python's float as the command's."""
    import pandas as pd

    return pd.read_csv(path, converters={c: float for c in numeric})


@pytest.mark.oracle("pandas")
def test_predict_writes_the_frame_of_a_time_series_prediction_as_csv(capsys, tmp_path):
    path = _csv(tmp_path, SCENARIOS)
    df = _read_csv(path, ("unemployment", "hpi"))
    scenarios = {
        name: g.drop(columns="scenario").set_index("period")
        for name, g in df.groupby("scenario", sort=False)
    }

    code, out, err = _run(capsys, "predict", DESIGN, path, "--model", "default_rate")

    assert (code, err) == (0, "")
    assert out == _frame_csv(dm.load(DESIGN)["default_rate"].predict(scenarios))


@pytest.mark.oracle("pandas")
def test_predict_without_a_period_column_reads_each_scenarios_rows_in_order(capsys, tmp_path):
    text = "\n".join(",".join(r[:1] + r[2:]) for r in _rows(SCENARIOS)) + "\n"
    path = _csv(tmp_path, text)
    df = _read_csv(path, ("unemployment", "hpi"))
    scenarios = {
        name: {c: g[c].to_numpy() for c in ("unemployment", "hpi")}
        for name, g in df.groupby("scenario", sort=False)
    }

    code, out, _ = _run(capsys, "predict", DESIGN, path, "--model", "default_rate")

    assert code == 0
    assert out == _frame_csv(dm.load(DESIGN)["default_rate"].predict(scenarios))
    assert out == _run(capsys, "predict", DESIGN, _csv(tmp_path, SCENARIOS, "p.csv"),
                       "--model", "default_rate")[1]  # fmt: skip


@pytest.mark.oracle("pandas")
def test_predict_writes_the_frame_of_a_prediction_without_a_time_layer_as_csv(capsys, tmp_path):
    path = _csv(tmp_path, CUSTOMERS)
    expected = dm.load(DESIGN)["churn"].predict(_read_csv(path, ("tenure",)))

    code, out, _ = _run(capsys, "predict", DESIGN, path, "--model", "churn")

    assert code == 0
    assert out == _frame_csv(expected)


@pytest.mark.oracle("pandas")
@pytest.mark.parametrize(
    ("file", "name"), [(DESIGN, "default_rate"), (str(FILES / "time-series.json"), "sales")]
)
def test_predict_writes_quoted_scenario_names_and_every_level_as_pandas_does(
    capsys, tmp_path, file, name
):
    model = dm.load(file)[name]
    drivers = sorted({t["series"] for t in model.spec["terms"] if t["type"] == "series"})
    lines = ["scenario," + ",".join(drivers)]
    # Mutation testing (v0.2.0, #86): a quoted CR LF stays in the name, as pandas reads it.
    for scenario in ('base, "q"', "adverse \u00e9t\u00e9", "two\r\nlines"):
        for h in range(3):
            values = ",".join(f"{4.5 + 0.25 * h + 50 * k}" for k in range(len(drivers)))
            lines.append('"' + scenario.replace('"', '""') + '",' + values)
    path = _csv(tmp_path, "\n".join(lines) + "\n")
    df = _read_csv(path, drivers)
    scenarios = {
        s: {c: g[c].to_numpy() for c in drivers} for s, g in df.groupby("scenario", sort=False)
    }

    code, out, err = _run(capsys, "predict", file, path, "--model", name)

    expected = model.predict(scenarios)
    assert (code, err) == (0, "".join(f"dazmodel: note: {n}\n" for n in expected.notes))
    assert out == _frame_csv(expected)
    assert '"base, ""q"""' in out


# --- predict without pandas ---------------------------------------------------------------------


@pytest.mark.core
def test_predict_writes_the_librarys_numbers_bit_for_bit(capsys, tmp_path):
    path = _csv(tmp_path, SCENARIOS)
    model = dm.load(DESIGN)["default_rate"]
    rows = _rows(SCENARIOS)[1:]
    data: dict = {}
    for scenario, _, u, h in rows:
        data.setdefault(scenario, {"unemployment": [], "hpi": []})
        data[scenario]["unemployment"].append(float(u))
        data[scenario]["hpi"].append(float(h))
    fc = model.predict(data)

    code, out, _ = _run(capsys, "predict", DESIGN, path, "--model", "default_rate")

    header, *lines = _rows(out)
    assert code == 0
    assert header == ["scenario", "period", "mean", "lower_0.8", "upper_0.8",
                      "lower_0.95", "upper_0.95"]  # fmt: skip
    assert [line[:2] for line in lines] == [
        list(p) for p in zip(fc.scenario, fc.period, strict=True)
    ]
    got = [[float(v) for v in line[2:]] for line in lines]
    columns = [fc.mean, fc.lower[0], fc.upper[0], fc.lower[1], fc.upper[1]]
    expected = [[float(c[i]) for c in columns] for i in range(len(lines))]
    assert [[v.hex() for v in r] for r in got] == [[v.hex() for v in r] for r in expected]


@pytest.mark.core
def test_predict_ends_its_lines_with_lf_on_a_stdout_that_translates_newlines_14(
    capsys, tmp_path, monkeypatch
):
    """Windows' stdout writes "\n" as "\r\n"; predict's CSV still ends lines in "\n" (#14)."""
    path = _csv(tmp_path, SCENARIOS)
    expected = _run(capsys, "predict", DESIGN, path, "--model", "default_rate")[1]
    raw = io.BytesIO()
    windows = io.TextIOWrapper(raw, encoding="utf-8", newline="\r\n")  # as sys.stdout there
    monkeypatch.setattr(sys, "stdout", windows)

    assert main(["predict", DESIGN, path, "--model", "default_rate"]) == 0
    windows.write("after\n")  # stdout is still usable, and still translates
    windows.flush()

    assert raw.getvalue() == expected.encode("utf-8") + b"after\r\n"


@pytest.mark.core
def test_predict_writes_lf_line_endings_to_the_processs_stdout_14(tmp_path):
    """The bytes a subprocess's stdout receives: "\n" on every platform, Windows too (#14)."""
    path = _csv(tmp_path, SCENARIOS)
    code = (
        "import sys; from dazmodel._cli import main; "
        f"sys.exit(main(['predict', {DESIGN!r}, {path!r}, '--model', 'default_rate']))"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=120)

    assert (run.returncode, run.stderr) == (0, b"")
    assert run.stdout.count(b"\n") == 7 and b"\r" not in run.stdout


@pytest.mark.core
def test_predict_works_where_pandas_cannot_be_imported(capsys, tmp_path):
    path = _csv(tmp_path, SCENARIOS)
    code = (
        "import sys; sys.modules['pandas'] = None; from dazmodel._cli import main; "
        f"sys.exit(main(['predict', {DESIGN!r}, {path!r}, '--model', 'default_rate']))"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)

    assert (run.returncode, run.stderr) == (0, "")
    assert run.stdout == _run(capsys, "predict", DESIGN, path, "--model", "default_rate")[1]


@pytest.mark.core
def test_predict_scores_the_only_or_the_selected_model_by_default(capsys, tmp_path):
    path = _csv(tmp_path, CUSTOMERS)
    one = tmp_path / "one.json"
    dm.load(DESIGN)["churn"].save(one)
    chosen = tmp_path / "chosen.json"
    dm.load(DESIGN).select("churn", date="2026-12-17").save(chosen)
    by_name = _run(capsys, "predict", DESIGN, path, "--model", "churn")

    assert _run(capsys, "predict", one, path) == by_name
    assert _run(capsys, "predict", chosen, path) == by_name
    assert _run(capsys, "predict", DESIGN, path, "--model", "sha256:a93c") == by_name


@pytest.mark.core
def test_model_takes_a_name_then_a_position_then_an_id_prefix_issue_72(capsys, tmp_path):
    # Design §9: --model takes a name, position or id prefix, as `ms[key]` does; a name is
    # tried first, then a whole number as a 0-based position, then an id prefix.
    path = _csv(tmp_path, CUSTOMERS)
    churn = _run(capsys, "predict", DESIGN, path, "--model", "churn")
    assert churn[0] == 0

    assert _run(capsys, "predict", DESIGN, path, "--model", "1") == churn
    doc = example("design-example")
    doc["models"][1]["name"] = "0"  # churn, at position 1, is named "0"
    named = tmp_path / "named.json"
    dm.ModelSet.from_dict(doc).save(named)

    assert _run(capsys, "predict", named, path, "--model", "0") == churn  # the name, not ms[0]
    assert _run(capsys, "predict", named, path, "--model", "1") == churn  # no "1": ms[1]
    _refused(
        capsys,
        f"{named} has 2 models, so no model at position 2 (positions start at 0) and none is "
        "named '2'",
        "predict",
        named,
        path,
        "--model",
        "2",
    )
    for text in ("-1", "+1", "1.0", " 1"):  # not a whole number: a name, then not found
        message = _library_error(lambda text=text: dm.load(named)[text])
        _refused(capsys, message, "predict", named, path, "--model", text)


@pytest.mark.core
def test_the_help_says_model_takes_a_name_a_position_or_an_id_prefix_issue_72(capsys):
    with pytest.raises(SystemExit):
        main(["predict", "--help"])
    out = " ".join(capsys.readouterr().out.split())

    assert "a name, else a position (0 for the first model), else an id prefix" in out


def _help(capsys, *argv) -> str:
    with pytest.raises(SystemExit):
        main([*argv, "--help"])
    return " ".join(capsys.readouterr().out.split())


@pytest.mark.core
def test_parser_gives_every_command_and_argument_its_help(capsys, monkeypatch):
    # Mutation testing (v0.2.0, #86): each help text written out, as argparse prints it (its
    # lines joined); no colour, which Python 3.14's argparse adds only for a terminal.
    monkeypatch.setenv("NO_COLOR", "1")
    top = _help(capsys)
    assert "Show, validate and score dazmodel files of fitted linear models." in top
    assert "dazmodel [-h] [--version] command ..." in top
    for text in ("show print a file's models and their equations",
                 "validate check a file as load does",
                 "predict score a model on the rows of a CSV"):  # fmt: skip
        assert text in top
    for command in ("show", "validate", "predict"):
        assert "file a dazmodel/1 file" in _help(capsys, command)
    assert (
        "--estimates print each model's coefficient table under its equation: estimate, "
        "standard error, statistic, two-sided p-value and 95% confidence interval"
    ) in _help(capsys, "show")
    predict = _help(capsys, "predict")
    assert (
        "csv the inputs, in levels: one row per observation, or for a time-series model one "
        "row per scenario and period, with a 'scenario' column (and an optional 'period' column)"
    ) in predict
    assert (
        "--model MODEL the model to score: a name, else a position (0 for the first model), "
        "else an id prefix (sha256:...); by default the file's only or selected model, and for "
        "a segmented file each row's model by its key"
    ) in predict


@pytest.mark.core
def test_a_model_that_reads_no_series_scores_one_row_per_line(capsys, tmp_path):
    file = tmp_path / "const.json"
    dm.ModelSet([dm.Model("c", {"kind": "linear", "target": {"series": "y"},
                                "terms": [{"name": "const", "type": "const", "estimate": 2.5}]})]
                ).save(file)  # fmt: skip

    code, out, _ = _run(capsys, "predict", file, _csv(tmp_path, "id\na\nb\nc\n"))

    assert (code, out) == (0, "mean\n2.5\n2.5\n2.5\n")


# --- segmented files (design §8.7, §9) -----------------------------------------------------------

SEGMENTED = str(FILES / "segmented.json")
ROWS = (
    "region,band,ltv,note\nsouth,2,0.3,a\nnorth,1,0.6,b\neast,1,0.9,\n,2,0.2,d\nnorth,1.0,0.5,e\n"
)


def _flat(name: str, b: float, series: str | None = "ltv") -> dm.Model:
    terms = [{"name": "const", "type": "const", "estimate": b}]
    if series is not None:
        terms.append({"name": series, "type": "series", "series": series, "estimate": 0.5})
    return dm.Model(name, {"kind": "linear", "target": {"series": "pd"}, "terms": terms})


@pytest.mark.oracle("pandas")
def test_predict_routes_a_segmented_files_rows_as_the_library_routes_a_frame(capsys, tmp_path):
    path = _csv(tmp_path, ROWS)
    expected = dm.load(SEGMENTED).predict(_read_csv(path, ("ltv",)))

    code, out, err = _run(capsys, "predict", SEGMENTED, path)

    # The library's notes, the fallback's last, each on a line of stderr (design §9, #53).
    assert expected.notes[-1].startswith("2 rows have no route")
    assert (code, err) == (0, "".join(f"dazmodel: note: {n}\n" for n in expected.notes))
    assert out == _frame_csv(expected)


@pytest.mark.core
def test_predict_on_a_segmented_file_writes_the_librarys_numbers_bit_for_bit(capsys, tmp_path):
    path = _csv(tmp_path, ROWS)
    rows = _rows(ROWS)[1:]
    data = {
        "region": [r[0] or None for r in rows],
        "band": [float(r[1]) for r in rows],
        "ltv": [float(r[2]) for r in rows],
    }
    p = dm.load(SEGMENTED).predict(data)

    code, out, _ = _run(capsys, "predict", SEGMENTED, path)

    header, *lines = _rows(out)
    # A segmented file's output names each row's model first (#87), as `frame()` does.
    assert (code, header) == (0, ["model", "mean"])
    assert [line[0] for line in lines] == list(p.model)
    assert [float(line[1]).hex() for line in lines] == [v.hex() for v in p.mean.tolist()]


@pytest.mark.oracle("pandas")
def test_a_segmented_files_model_column_is_written_as_pandas_writes_it_issue_87(capsys, tmp_path):
    # Names that need quoting (a comma, a quote, a line break) or are not ASCII, against
    # `frame()` written by pandas' to_csv, character for character.
    file = tmp_path / "names.json"
    dm.segmented({"a": _flat("one, two", 1.0), "b": _flat('say "hi"', 2.0),
                  "c": _flat("línea\nnueva", 3.0)}, by="segment",
                 fallback=_flat("rest", 4.0)).save(file)  # fmt: skip
    path = _csv(tmp_path, "segment,ltv\nc,0.1\na,0.2\nz,0.3\nb,0.4\na,0.5\n")
    expected = dm.load(file).predict(_read_csv(path, ("ltv",)).astype({"segment": object}))

    code, out, _ = _run(capsys, "predict", file, path)

    assert expected.model == ("línea\nnueva", "one, two", "rest", 'say "hi"', "one, two")
    assert (code, out) == (0, _frame_csv(expected))


@pytest.mark.core
def test_a_segmented_files_output_needs_no_pandas_issue_87(capsys, tmp_path):
    path = _csv(tmp_path, ROWS)
    code = (
        "import sys; sys.modules['pandas'] = None; from dazmodel._cli import main; "
        f"sys.exit(main(['predict', {SEGMENTED!r}, {path!r}]))"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)

    assert run.returncode == 0
    assert run.stdout == _run(capsys, "predict", SEGMENTED, path)[1]
    assert run.stdout.startswith("model,mean\n")


def _fallback_file(tmp_path) -> Path:
    file = tmp_path / "fallback.json"
    dm.segmented({"retail": _flat("retail", 1.0, None), "sme": _flat("sme", 2.0, None)},
                 by="segment", fallback=_flat("pooled", 9.0, None)).save(file)  # fmt: skip
    return file


@pytest.mark.core
def test_predict_writes_the_fallbacks_note_to_stderr_and_exits_0_issue_53(capsys, tmp_path):
    file = _fallback_file(tmp_path)
    path = _csv(tmp_path, "segment,x\nretail,0\nSME,0\ncorporate,0\n")

    code, out, err = _run(capsys, "predict", file, path)

    assert (code, out) == (0, "model,mean\nretail,1.0\npooled,9.0\npooled,9.0\n")
    assert err == (
        "dazmodel: note: 2 rows have no route and are scored by the fallback model 'pooled': "
        "segment = 'SME' (1 row, at position 1), segment = 'corporate' (1 row, at position 2)\n"
    )
    library = dm.load(file).predict({"segment": ["retail", "SME", "corporate"]})
    assert err == "".join(f"dazmodel: note: {n}\n" for n in library.notes)


@pytest.mark.core
def test_predict_writes_nothing_to_stderr_when_every_key_is_routed_issue_53(capsys, tmp_path):
    file = _fallback_file(tmp_path)
    path = _csv(tmp_path, "segment,x\nretail,0\nsme,0\n")

    assert _run(capsys, "predict", file, path) == (0, "model,mean\nretail,1.0\nsme,2.0\n", "")


@pytest.mark.core
def test_predict_writes_one_models_out_of_range_notes_to_stderr_issue_53(capsys, tmp_path):
    file = tmp_path / "ranged.json"
    dm.Model("m", _flat("m", 1.0).spec, inputs={"ltv": {"range": [0.0, 1.0]}}).save(file)
    path = _csv(tmp_path, "ltv\n0.5\n3.0\n")
    library = dm.load(file).predict({"ltv": [0.5, 3.0]})

    code, out, err = _run(capsys, "predict", file, path)

    assert library.notes, "a value outside the fitted range is noted (design §8.1)"
    assert (code, out) == (0, "mean\n1.25\n2.5\n")
    assert err == "".join(f"dazmodel: note: {n}\n" for n in library.notes)


@pytest.mark.core
def test_predict_with_a_model_scores_every_row_of_a_segmented_file_with_it(capsys, tmp_path):
    path = _csv(tmp_path, ROWS)
    sme = dm.load(SEGMENTED)["sme"]

    code, out, _ = _run(capsys, "predict", SEGMENTED, path, "--model", "sme")

    expected = sme.predict({"ltv": [float(r[2]) for r in _rows(ROWS)[1:]]})
    assert code == 0
    assert out == "mean\n" + "".join(f"{v!r}\n" for v in expected.mean.tolist())


@pytest.mark.core
def test_key_cells_are_read_as_the_routes_values_are_written(capsys, tmp_path):
    file = tmp_path / "seg.json"
    dm.segmented({("a", 1): _flat("one", 1.0), ("b", 2): _flat("two", 2.0, None)},
                 by=["segment", "band"]).save(file)  # fmt: skip
    path = _csv(tmp_path, "segment,band,ltv\na, 1 ,0.5\nb,2.0,\na,1e0,1\n1,2,3\n,x,0\n")

    message = _library_error(lambda: dm.load(file).predict(
        {"segment": ["a", "b", "a", "1", None], "band": [1.0, 2.0, 1.0, 2.0, "x"],
         "ltv": [0.5, float("nan"), 1.0, 3.0, 0.0]}))  # fmt: skip

    assert message.startswith(
        "set.routes has no route for the key of 2 rows: segment = '1', band = 2 (1 row, at "
        "position 3), segment missing, band = 'x' (1 row, at position 4);"
    )
    _refused(capsys, message, "predict", file, path)
    ok = _csv(tmp_path, "segment,band,ltv\na, 1 ,0.5\nb,2.0,\na,1e0,1\n", "ok.csv")
    assert _run(capsys, "predict", file, ok) == (0, "model,mean\none,1.25\ntwo,2.0\none,1.5\n", "")


@pytest.mark.core
def test_a_cell_of_spaces_is_text_in_every_key_column_issue_75_item_10(capsys, tmp_path):
    # Design §9: only an empty cell is a missing key; a cell of spaces is the text it holds,
    # in an integer key column as in a string one, and matches no route.
    file = tmp_path / "seg.json"
    dm.segmented({("a", 1): _flat("one", 1.0)}, by=["segment", "band"]).save(file)
    path = _csv(tmp_path, "segment,band,ltv\na,1,0.5\n  ,1,0.5\na,  ,0.5\n,,0.5\n")

    message = _library_error(lambda: dm.load(file).predict(
        {"segment": ["a", "  ", "a", None], "band": [1.0, 1.0, "  ", None],
         "ltv": [0.5] * 4}))  # fmt: skip

    assert message.startswith(
        "set.routes has no route for the key of 3 rows: segment = '  ', band = 1 (1 row, at "
        "position 1), segment = 'a', band = '  ' (1 row, at position 2), segment missing, "
        "band missing (1 row, at position 3);"
    )
    _refused(capsys, message, "predict", file, path)


@pytest.mark.oracle("pandas")
@pytest.mark.parametrize(
    "text",
    [
        "customer,tenure\nc1,12\n\nc2,24\nc3,3.5\n",  # a blank line in the middle
        "customer,tenure\nc1,12\nc2,24\nc3,3.5\n\n\n",  # blank lines at the end
        "customer,tenure\n\nc1,12\r\n\r\nc2,24\nc3,3.5",  # after the header, CRLF, no LF
    ],
)
def test_a_blank_line_after_the_header_is_skipped_as_pandas_skips_it_issue_75_item_1(
    capsys, tmp_path, text
):
    path = _csv(tmp_path, text)
    expected = dm.load(DESIGN)["churn"].predict(_read_csv(path, ("tenure",)))

    code, out, err = _run(capsys, "predict", DESIGN, path, "--model", "churn")

    assert expected.mean.shape == (3,)
    assert (code, out, err) == (0, _frame_csv(expected), "")


@pytest.mark.core
def test_a_refusal_after_a_blank_line_names_the_line_in_the_file_issue_75_item_1(capsys, tmp_path):
    path = _csv(tmp_path, "customer,tenure\nc1,12\n\n\nc2,x\n")
    _refused(capsys, f"{path}: line 5: column 'tenure' holds 'x', which is not a number",
             "predict", DESIGN, path, "--model", "churn")  # fmt: skip
    short = _csv(tmp_path, "customer,tenure\n\nc1\n", "short.csv")
    _refused(capsys, f"{short}: line 3 has 1 fields, but the header names 2",
             "predict", DESIGN, short, "--model", "churn")  # fmt: skip
    seg = tmp_path / "seg.json"
    dm.segmented({"a": _flat("one", 1.0)}, by="segment").save(seg)
    routed = _csv(tmp_path, "segment,ltv\na,0.5\n\na,y\n", "routed.csv")
    _refused(capsys, f"{routed}: line 4: column 'ltv' holds 'y', which is not a number",
             "predict", seg, routed)  # fmt: skip
    ts = _csv(tmp_path, SCENARIOS.replace("baseline,2026Q2,4.3", "\nbaseline,2026Q2,x"), "ts.csv")
    _refused(capsys, f"{ts}: line 4: column 'unemployment' holds 'x', which is not a number",
             "predict", DESIGN, ts, "--model", "default_rate")  # fmt: skip


@pytest.mark.core
def test_in_a_column_a_model_reads_text_is_refused_and_an_empty_cell_by_its_model(capsys, tmp_path):
    file = tmp_path / "seg.json"
    dm.segmented({"a": _flat("one", 1.0), "b": _flat("two", 2.0, None)}, by="segment").save(file)
    text = _csv(tmp_path, "segment,ltv\nb,0.5\nb,x\n", "text.csv")
    empty = _csv(tmp_path, "segment,ltv\nb,\na,0.5\na,\n", "empty.csv")

    _refused(capsys, f"{text}: line 3: column 'ltv' holds 'x', which is not a number",
             "predict", file, text)  # fmt: skip
    _refused(capsys, "model 'one' (segment = 'a'): a value is not finite (nan) in series 'ltv' "
             "at position 2", "predict", file, empty)  # fmt: skip


@pytest.mark.core
def test_show_prints_a_segmented_files_routes(capsys, tmp_path):
    code, out, _ = _run(capsys, "show", SEGMENTED)

    lines = out.splitlines()
    assert code == 0
    assert lines[0] == f"{SEGMENTED}: 4 models, segmented by region, band"
    assert lines[7:13] == [
        "",
        "region = 'north', band = 1 -> retail_north",
        "region = 'south', band = 1 -> retail_south",
        "region = 'north', band = 2 -> sme",
        "region = 'south', band = 2 -> sme",
        "otherwise -> pooled",
    ]
    file = tmp_path / "seg.json"
    dm.segmented({"a": _flat("one", 1.0)}, by="segment").save(file)
    assert "segment = 'a' -> one\notherwise: refused\n" in _run(capsys, "show", file)[1]


# --- show and validate ------------------------------------------------------------------------


@pytest.mark.core
def test_show_prints_the_table_and_each_models_equation(capsys):
    ms = dm.load(DESIGN)

    code, out, err = _run(capsys, "show", DESIGN)

    assert (code, err) == (0, "")
    assert out == (
        f"{DESIGN}: 2 models\n"
        "\n"
        "name          id                   estimator                   terms  r2\n"
        "default_rate  sha256:28a8672dbc62  statsmodels.OLS             3      0.62\n"
        "churn         sha256:a93c5d9a51dd  sklearn.LogisticRegression  2\n"
        "\n"
        f"default_rate  {ms[0].id}\n"
        f"  {ms[0].equation()}\n"
        "\n"
        f"churn  {ms[1].id}\n"
        f"  {ms[1].equation()}\n"
    )
    for row in ms.table():
        assert row["id"][:19] in out and row["estimator"] in out


@pytest.mark.core
def test_show_prints_a_models_card_under_its_equation_issue_93(capsys, tmp_path):
    cross = str(FILES / "cross-section.json")
    ms = dm.load(cross)

    code, out, err = _run(capsys, "show", cross)

    assert (code, err) == (0, "")
    price = f"price  {ms['price'].id}\n  {ms['price'].equation()}\n"
    assert (
        price
        + (
            "\n"
            "  purpose      Price a flat from its area\n"
            "  owner        pricing\n"
            "  limitations  Flats of 20 to 300 square metres\n"
            "               Not for new builds\n"
            "  approval     A. Reviewer, 2026-12-01\n"
            "  review_date  2027-06-30\n"
            "\n"
            "churn  "
        )
        in out
    )
    assert "x_tier" not in out and "MRM-12" not in out  # keys the card does not name

    # A card with none of its fields, or an empty list of limitations, prints nothing.
    for card in ({"x_tier": 2}, {"limitations": []}):
        file = tmp_path / "m.json"
        dm.Model("m", ms["price"].spec, card=card).save(file)
        bare = tmp_path / "bare.json"
        dm.Model("m", ms["price"].spec).save(bare)
        shown = _run(capsys, "show", file)[1]
        assert shown == _run(capsys, "show", bare)[1].replace(str(bare), str(file))

    # One field alone, and the card before the estimates.
    file = tmp_path / "owner.json"
    dm.Model("m", ms["price"].spec, card={"owner": "pricing"}).save(file)
    text = _run(capsys, "show", file, "--estimates")[1]
    assert f"  {ms['price'].equation()}\n\n  owner  pricing\n\n  term " in text


def _estimates_tables(text: str) -> tuple[str, list[list[dict[str, str]]]]:
    """`show --estimates`' output without its tables, and each table's cells by column name.

    Each table follows a blank line after an equation: a header line indented by two spaces,
    then a row per term; a cell is read from where its column's name starts in the header.
    """
    lines = text.split("\n")
    rest, tables, k = [], [], 0
    while k < len(lines):
        if lines[k] == "" and lines[k + 1 : k + 2] and lines[k + 1].startswith("  term "):
            header = lines[k + 1]
            starts = [header.index(name) for name in COLUMNS]
            k += 2
            table = []
            while k < len(lines) and lines[k].startswith("  ") and not lines[k].startswith("   "):
                line = lines[k]
                bounds = zip(starts, [*starts[1:], len(line) + 1], strict=True)
                table.append(
                    {c: line[a:b].strip() for c, (a, b) in zip(COLUMNS, bounds, strict=True)}
                )
                k += 1
            tables.append(table)
        else:
            rest.append(lines[k])
            k += 1
    return "\n".join(rest), tables


@pytest.mark.core
@pytest.mark.parametrize("name", ["design-example", "cross-section", "search"])
def test_show_estimates_prints_each_models_table_under_its_equation_issue_84(capsys, name):
    file = str(FILES / f"{name}.json")
    ms = dm.load(file)
    _, plain, _ = _run(capsys, "show", file)

    code, out, err = _run(capsys, "show", file, "--estimates")

    assert (code, err) == (0, "")
    rest, tables = _estimates_tables(out)
    assert rest == plain
    assert len(tables) == len(ms)
    for m, table in zip(ms, tables, strict=True):
        expected = [
            {
                c: "" if row[c] is None else row[c] if c == "term" else f"{row[c]:.6g}"
                for c in COLUMNS
            }
            for row in m.estimates(0.95)
        ]
        assert table == expected


@pytest.mark.core
def test_show_estimates_writes_the_design_examples_table_issue_84(capsys):
    code, out, _ = _run(capsys, "show", DESIGN, "--estimates")

    assert code == 0
    assert (
        "  diff(logit(default_rate), lag=1)[t] = 0.0021 + 0.231*diff(unemployment, lag=1)[t] "
        "- 1.874*growth(hpi, lag=4)[t-2]\n"
        "\n"
        "  term       estimate  std_error  statistic  p_value      conf_low     conf_high\n"
        "  const      0.0021    0.004      0.525      0.599583     -0.00573986  0.00993986\n"
        "  d_unemp    0.231     0.0409878  5.63582    1.74224e-08  0.150665     0.311335\n"
        "  hpi_g4_l2  -1.874    0.511859   -3.66116   0.000251074  -2.87723     -0.870774\n"
        "\n"
    ) in out
    assert out.endswith(
        "  term    estimate  std_error  statistic  p_value  conf_low  conf_high\n"
        "  const   -1.12\n"
        "  tenure  -0.034\n"
    )


@pytest.mark.core
def test_show_estimates_of_a_statistic_near_zero_gives_a_p_value_of_one_issue_106(capsys, tmp_path):
    # The tail's log(0) was a traceback here, below 1,000 degrees of freedom.
    spec = {
        "kind": "linear",
        "target": {"series": "y"},
        "terms": [{"name": "const", "type": "const", "estimate": 1e-200}],
        "uncertainty": {"covariance": {"type": "nonrobust", "matrix": [[1.0]]}, "dist": "t",
                        "df": 30},
    }  # fmt: skip
    file = tmp_path / "tiny.json"
    dm.Model("tiny", spec).save(file)

    code, out, err = _run(capsys, "show", file, "--estimates")

    assert (code, err) == (0, "")
    (table,) = _estimates_tables(out)[1]
    assert table == [
        {"term": "const", "estimate": "1e-200", "std_error": "1", "statistic": "1e-200",
         "p_value": "1", "conf_low": "-2.04227", "conf_high": "2.04227"}
    ]  # fmt: skip


@pytest.mark.core
def test_the_help_offers_show_estimates_issue_84(capsys):
    with pytest.raises(SystemExit):
        main(["show", "--help"])

    assert "--estimates" in capsys.readouterr().out


@pytest.mark.core
def test_show_says_which_model_is_selected(capsys, tmp_path):
    file = tmp_path / "chosen.json"
    dm.load(DESIGN).select("churn", date="2026-12-17").save(file)

    code, out, _ = _run(capsys, "show", file)

    assert code == 0
    assert out.splitlines()[0] == f"{file}: 2 models, selected: churn"


@pytest.mark.core
def test_validate_says_the_file_is_valid(capsys):
    assert _run(capsys, "validate", DESIGN) == (
        0,
        f"{DESIGN}: valid, 2 models (default_rate, churn)\n",
        "",
    )


# --- refusals ---------------------------------------------------------------------------------


def _library_error(call):
    with pytest.raises((dm.DazmodelError, OSError, KeyError)) as caught:
        call()
    exc = caught.value
    return exc.args[0] if isinstance(exc, KeyError) else str(exc)


@pytest.mark.core
@pytest.mark.parametrize("command", ["show", "validate"])
def test_a_file_that_does_not_load_is_refused_with_every_problem(capsys, tmp_path, command):
    doc = example("design-example")
    doc["models"][1]["checks"][0]["mean"] = 0.5
    doc["models"][0]["spec"]["terms"][0]["estimate"] = 1.0
    file = tmp_path / "bad.json"
    file.write_text(json.dumps(doc), encoding="utf-8")

    message = _library_error(lambda: dm.load(file))

    assert "2 problems" in message
    _refused(capsys, message, command, file)


@pytest.mark.core
def test_a_newer_file_is_refused_as_unsupported(capsys, tmp_path):
    doc = example("design-example")
    doc["schema"] = "dazmodel/2"
    file = tmp_path / "newer.json"
    file.write_text(json.dumps(doc), encoding="utf-8")

    _refused(capsys, _library_error(lambda: dm.load(file)), "validate", file)


@pytest.mark.core
def test_a_missing_file_is_refused_with_the_os_error(capsys, tmp_path):
    missing = tmp_path / "missing.json"

    _refused(capsys, _library_error(lambda: dm.load(str(missing))), "show", missing)
    path = _csv(tmp_path, CUSTOMERS)
    _refused(capsys, _library_error(lambda: dm.load(str(missing))), "predict", missing, path)
    gone = tmp_path / "gone.csv"
    _refused(capsys, _library_error(lambda: gone.read_text(encoding="utf-8")),
             "predict", DESIGN, gone, "--model", "churn")  # fmt: skip


@pytest.mark.core
def test_a_model_the_file_does_not_have_is_refused_naming_the_names(capsys, tmp_path):
    message = _library_error(lambda: dm.load(DESIGN)["nope"])

    assert "default_rate" in message
    _refused(capsys, message, "predict", DESIGN, _csv(tmp_path, CUSTOMERS), "--model", "nope")


@pytest.mark.core
def test_several_models_none_selected_need_a_model(capsys, tmp_path):
    _refused(
        capsys,
        f"{DESIGN} has 2 models and none is selected: pass --model with one of default_rate, churn",
        "predict",
        DESIGN,
        _csv(tmp_path, CUSTOMERS),
    )


@pytest.mark.core
def test_a_missing_driver_is_refused_with_the_librarys_message(capsys, tmp_path):
    text = "scenario,period,unemployment\nbase,2026Q1,4.2\n"
    model = dm.load(DESIGN)["default_rate"]
    message = _library_error(lambda: model.predict({"base": {"unemployment": [4.2]}}))

    assert "'hpi'" in message
    _refused(capsys, message, "predict", DESIGN, _csv(tmp_path, text), "--model", "default_rate")


@pytest.mark.core
def test_a_value_outside_a_chains_domain_is_refused_with_the_librarys_message(capsys, tmp_path):
    file = str(FILES / "time-series.json")
    model = dm.load(file)["sales"]
    message = _library_error(lambda: model.predict({"base": {"income": [33.5, 0.0]}}))

    assert "'income'" in message
    _refused(capsys, message, "predict", file, _csv(tmp_path, "scenario,income\nbase,33.5\nbase,0\n"),
             "--model", "sales")  # fmt: skip


@pytest.mark.core
def test_periods_that_are_not_those_after_the_origin_are_refused(capsys, tmp_path):
    lines = SCENARIOS.splitlines()
    gap = "\n".join([lines[0], lines[1], lines[3]]) + "\n"
    late = "\n".join([lines[0], lines[2]]) + "\n"
    word = "\n".join([lines[0], lines[1].replace("2026Q1", "soon")]) + "\n"
    args = ("--model", "default_rate")

    _refused(capsys, "scenario 'baseline' has 2026Q3 after 2026Q1, where 2026Q2 comes next: "
             "its periods are consecutive", "predict", DESIGN, _csv(tmp_path, gap), *args)  # fmt: skip
    _refused(capsys, "scenario 'baseline' starts at 2026Q2, not at 2026Q1: its periods are "
             "consecutive", "predict", DESIGN, _csv(tmp_path, late), *args)  # fmt: skip
    code, _, err = _run(capsys, "predict", DESIGN, _csv(tmp_path, word), *args)
    assert code == 1 and "'soon', which is not a period of frequency 'Q'" in err


@pytest.mark.core
def test_a_time_series_csv_without_a_scenario_column_is_refused(capsys, tmp_path):
    path = _csv(tmp_path, "unemployment,hpi\n4.2,186\n")

    _refused(
        capsys,
        f"{path} has no 'scenario' column: a time-series model's CSV has one row per "
        "scenario and period after the origin, each scenario named in that column",
        "predict",
        DESIGN,
        path,
        "--model",
        "default_rate",
    )


@pytest.mark.core
@pytest.mark.parametrize(
    ("value", "what"),
    [("abc", "'abc', which is not a number"), ("", "no value"), ("nan", "'nan', which is not a "
     "number"), ("1_0", "'1_0', which is not a number"), ("inf", "'inf', which is not a number")],
)  # fmt: skip
def test_a_value_that_is_not_a_number_is_refused_naming_its_line_and_column(
    capsys, tmp_path, value, what
):
    path = _csv(tmp_path, f"customer,tenure\nc1,12\nc2,{value}\n")

    _refused(capsys, f"{path}: line 3: column 'tenure' holds {what}", "predict", DESIGN, path,
             "--model", "churn")  # fmt: skip


@pytest.mark.core
def test_an_interleaved_scenarios_line_numbers_are_the_files(capsys, tmp_path):
    text = "scenario,unemployment,hpi\na,4.2,186\nb,4.0,185\na,4.3,x\n"
    path = _csv(tmp_path, text)

    _refused(capsys, f"{path}: line 4: column 'hpi' holds 'x', which is not a number",
             "predict", DESIGN, path, "--model", "default_rate")  # fmt: skip


@pytest.mark.core
def test_numbers_with_spaces_and_signs_are_read(capsys, tmp_path):
    spaced = _csv(tmp_path, "tenure\n 12 \n+2.5e1\n-.5\n", "spaced.csv")
    plain = _csv(tmp_path, "tenure\n12\n25\n-0.5\n", "plain.csv")

    assert _run(capsys, "predict", DESIGN, spaced, "--model", "churn") == _run(
        capsys, "predict", DESIGN, plain, "--model", "churn"
    )


@pytest.mark.core
@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("", "has no header row naming its columns"),
        ("\n1,2\n", "has no header row naming its columns"),
        ("tenure,tenure\n1,2\n", "has two columns named 'tenure'"),
        ("customer,tenure\nc1,12\nc2\n", ": line 3 has 1 fields, but the header names 2"),
        ("tenure\n" + "1" * 131_073 + "\n", None),  # the csv module's own message
    ],
)
def test_a_csv_that_is_not_a_table_is_refused(capsys, tmp_path, text, problem):
    if problem is None:  # the csv module's words, whatever the Python (#49 item 14)
        import csv

        with pytest.raises(csv.Error) as caught:
            list(csv.reader(io.StringIO(text, newline="")))
        problem = f"is not a CSV file: {caught.value}"
    path = _csv(tmp_path, text)
    sep = "" if problem.startswith(":") else " "

    _refused(capsys, f"{path}{sep}{problem}", "predict", DESIGN, path, "--model", "churn")


@pytest.mark.core
def test_a_csv_that_is_not_utf8_is_refused(capsys, tmp_path):
    path = tmp_path / "latin1.csv"
    path.write_bytes(b"tenure\n\xe9\n")

    with pytest.raises(UnicodeDecodeError) as caught:  # the codec's words (#49 item 14)
        b"tenure\n\xe9\n".decode("utf-8")
    reason = caught.value.reason

    _refused(capsys, f"{path} is not UTF-8 text: {reason} at byte 7",
             "predict", DESIGN, path, "--model", "churn")  # fmt: skip


@pytest.mark.core
def test_a_row_longer_than_the_header_is_refused_not_cut_issue_48(capsys, tmp_path):
    path = _csv(tmp_path, "customer,tenure\nc1,12,99\n")

    _refused(capsys, f"{path}: line 2 has 3 fields, but the header names 2", "predict", DESIGN,
             path, "--model", "churn")  # fmt: skip


@pytest.mark.core
def test_a_byte_order_mark_before_a_column_the_model_reads_is_not_part_of_its_name_issue_48(
    capsys, tmp_path
):
    marked = tmp_path / "bom.csv"
    marked.write_bytes(b"\xef\xbb\xbf" + b"tenure\n12\n")

    assert _run(capsys, "predict", DESIGN, marked, "--model", "churn") == _run(
        capsys, "predict", DESIGN, _csv(tmp_path, "tenure\n12\n"), "--model", "churn"
    )


@pytest.mark.core
def test_a_byte_order_mark_is_read_as_excel_writes_it(capsys, tmp_path):
    marked = tmp_path / "bom.csv"
    marked.write_bytes(b"\xef\xbb\xbf" + CUSTOMERS.encode())

    assert _run(capsys, "predict", DESIGN, marked, "--model", "churn") == _run(
        capsys, "predict", DESIGN, _csv(tmp_path, CUSTOMERS), "--model", "churn"
    )


@pytest.mark.core
def test_levels_given_to_a_model_without_uncertainty_are_never_asked_for(capsys, tmp_path):
    """The command line asks for the default levels: none for a model without uncertainty."""
    code, out, _ = _run(capsys, "predict", DESIGN, _csv(tmp_path, CUSTOMERS), "--model", "churn")

    assert code == 0 and out.splitlines()[0] == "mean"


# --- the program ------------------------------------------------------------------------------


@pytest.mark.core
@pytest.mark.parametrize(
    "argv", [[], ["frobnicate"], ["show"], ["predict", DESIGN], ["validate", DESIGN, "--model"]]
)
def test_usage_errors_exit_with_2(capsys, argv):
    with pytest.raises(SystemExit) as caught:
        main(argv)

    assert caught.value.code == 2
    assert "usage: dazmodel" in capsys.readouterr().err


@pytest.mark.core
def test_version_prints_the_installed_version(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["--version"])

    assert caught.value.code == 0
    assert capsys.readouterr().out == f"dazmodel {importlib.metadata.version('dazmodel')}\n"


@pytest.mark.core
def test_the_dazmodel_script_is_registered():
    (script,) = importlib.metadata.entry_points(group="console_scripts", name="dazmodel")

    assert script.value == "dazmodel._cli:main"
    assert script.load() is main


@pytest.mark.core
def test_python_m_dazmodel_runs_the_command_line(capsys):
    run = subprocess.run(
        [sys.executable, "-m", "dazmodel", "show", DESIGN],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert (run.returncode, run.stdout, run.stderr) == (0, *_run(capsys, "show", DESIGN)[1:])


@pytest.mark.core
def test_python_m_dazmodel_exits_with_mains_code(monkeypatch, capsys):
    import runpy

    monkeypatch.setattr(sys, "argv", ["dazmodel", "validate", "/nonexistent/models.json"])
    with pytest.raises(SystemExit) as caught:
        runpy.run_module("dazmodel", run_name="__main__")

    assert caught.value.code == 1
    assert capsys.readouterr().err.startswith("dazmodel: error: ")


@pytest.mark.core
def test_the_command_line_needs_no_pandas_to_import():
    code = "import sys, dazmodel._cli; print('pandas' in sys.modules)"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)

    assert run.stdout.strip() == "False", run.stderr


@pytest.mark.core
def test_output_goes_to_the_given_stream(capsys):
    """`main` writes to sys.stdout as it is when called, so a caller can capture it."""
    saved = sys.stdout
    sys.stdout = buffer = io.StringIO()
    try:
        code = main(["validate", DESIGN])
    finally:
        sys.stdout = saved

    assert code == 0 and buffer.getvalue().startswith(DESIGN)


# --- UTF-8 bytes whatever the locale (design §9, #64) ------------------------------------------


def _accented(tmp_path: Path) -> tuple[str, str]:
    """A file whose model is named café, and a CSV with a scenario named basé."""
    spec = example("design-example")["models"][0]
    model = dm.Model(
        "café", spec["spec"], spec["state"], inputs={"unemployment": {"range": [3, 10]}}
    )
    file = tmp_path / "accented.json"
    model.save(file)
    path = _csv(tmp_path, SCENARIOS.replace("adverse", "basé"), "accented.csv")
    return str(file), path


def _in_a_process(encoding: str, *argv) -> subprocess.CompletedProcess:
    import os

    # The streams' encoding alone: a C locale would also make argv undecodable on Linux.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
    env.update(PYTHONIOENCODING=encoding, PYTHONUTF8="0")
    code = f"import sys; from dazmodel._cli import main; sys.exit(main({list(argv)!r}))"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, env=env, timeout=120)


@pytest.mark.core
@pytest.mark.parametrize("encoding", ["ascii", "cp1252", "latin-1", "utf-8"])
@pytest.mark.parametrize("command", ["show", "validate", "predict"])
def test_the_output_is_utf_8_whatever_the_streams_encoding_issue_64(
    capsys, tmp_path, command, encoding
):
    file, path = _accented(tmp_path)
    argv = [command, file, path] if command == "predict" else [command, file]
    code, expected, _ = _run(capsys, *argv)
    assert code == 0 and ("café" in expected or "basé" in expected)

    run = _in_a_process(encoding, *argv)

    assert (run.returncode, run.stderr) == (0, b"")
    assert run.stdout == expected.encode("utf-8")


@pytest.mark.core
@pytest.mark.parametrize("encoding", ["ascii", "cp1252"])
def test_an_error_and_a_note_are_utf_8_on_stderr_issue_64(tmp_path, encoding):
    file, _ = _accented(tmp_path)
    missing = str(tmp_path / "manqué.json")
    expected = f"dazmodel: error: [Errno 2] No such file or directory: {missing!r}\n"

    run = _in_a_process(encoding, "validate", missing)

    assert (run.returncode, run.stdout) == (1, b"")
    assert run.stderr == expected.encode("utf-8")

    outside = _csv(tmp_path, SCENARIOS.replace("adverse", "basé").replace("6.3", "16.3"), "o.csv")
    noted = _in_a_process(encoding, "predict", file, outside)
    assert noted.returncode == 0
    assert noted.stderr.decode("utf-8").startswith("dazmodel: note: scenario 'basé': ")


@pytest.mark.core
def test_a_path_that_cannot_be_encoded_is_an_error_not_a_traceback_issue_64(capsys):
    code, out, err = _run(capsys, "validate", "\ud800.json")

    assert (code, out) == (1, "")
    assert err.startswith("dazmodel: error: ") and err.endswith("\n")
    assert "Traceback" not in err


@pytest.mark.core
def test_emit_writes_a_paths_undecodable_bytes_back_and_escapes_them_in_an_error(capsysbinary):
    # Mutation testing (v0.2.0, #86): a lone surrogate, as os.fsdecode makes of the byte 0xe9
    # in a file name, is that byte on stdout and "\udce9" in an error on stderr.
    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    _emit(stream, "caf\udce9.json\n")
    assert stream.buffer.getvalue() == b"caf\xe9.json\n"

    code = main(["validate", "caf\udce9.json"])

    out, err = capsysbinary.readouterr()
    assert (code, out) == (1, b"")
    assert err.startswith(b"dazmodel: error: ") and b"caf\\udce9.json" in err
