"""The command line (design §9): ``dazmodel show``, ``validate`` and ``predict``.

``show`` prints a model's card, when it has one, under its equation (#93);
``show --estimates`` adds each model's coefficient table (`Model.estimates`,
at the level 0.95) after it, aligned as the models' table is.

NumPy only: the scenarios are read with the standard library's `csv` into
the mapping form `Model.predict` takes (design §8.1), and the prediction is
written with it, each number in shortest round-trip form, as pandas'
``to_csv`` writes ``Prediction.frame()``. pandas is never imported.

A segmented file's rows are routed as `ModelSet.predict` routes them
(design §8.7), each key column read as its routes' values are written, and
the output starts with a ``model`` column naming each row's model.

Every refusal of the library (a `DazmodelError`), a file that cannot be
opened, a model the file does not have and a CSV that is not a table of
numbers exit with status 1 and one message on stderr,
``dazmodel: error: <message>``. Usage errors exit with 2, as `argparse`
does. A prediction's notes (rows a fallback scored, values outside their
fitted range) go to stderr after the CSV, one ``dazmodel: note: <note>``
line each, and the exit status stays 0.
"""

import argparse
import csv
import io
import re
import sys
from collections.abc import Sequence
from typing import Any, TextIO

from dazmodel import _estimates, _inputs, _periods, _segmented
from dazmodel._container import Model, ModelSet, load
from dazmodel._errors import AmbiguousModelError, DazmodelError, InputError

__all__ = ["main"]

# A number in the CSV: a decimal literal (no `nan`, `inf` or `1_0`, which `float()` takes).
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)

# A position given to --model: a whole number, 0-based, as `ms[0]` takes it.
_POSITION = re.compile(r"[0-9]+", re.ASCII)

# The column that names a row's scenario, and the optional one that names its period.
SCENARIO = "scenario"
PERIOD = "period"

# The column of a segmented set's output that names each row's model (#87).
MODEL = "model"


class _Refusal(Exception):
    """A refusal of the command line itself, not of the library: exit 1 with its message."""


def _version() -> str:
    from dazmodel import __version__

    return __version__


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dazmodel",
        description="Show, validate and score dazmodel files of fitted linear models.",
    )
    parser.add_argument("--version", action="version", version=f"dazmodel {_version()}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    show = commands.add_parser("show", help="print a file's models and their equations")
    show.add_argument("file", help="a dazmodel/1 file")
    show.add_argument(
        "--estimates",
        action="store_true",
        help="print each model's coefficient table under its equation: estimate, standard "
        "error, statistic, two-sided p-value and 95%% confidence interval",
    )
    validate = commands.add_parser("validate", help="check a file as load does")
    validate.add_argument("file", help="a dazmodel/1 file")
    predict = commands.add_parser("predict", help="score a model on the rows of a CSV")
    predict.add_argument("file", help="a dazmodel/1 file")
    predict.add_argument(
        "csv",
        help="the inputs, in levels: one row per observation, or for a time-series model "
        "one row per scenario and period, with a 'scenario' column (and an optional "
        "'period' column)",
    )
    predict.add_argument(
        "--model",
        metavar="MODEL",
        help="the model to score: a name, else a position (0 for the first model), else an "
        "id prefix (sha256:...); by default the file's only or selected model, and for a "
        "segmented file each row's model by its key",
    )
    return parser


# --- show and validate ------------------------------------------------------------------------


def _count(n: int) -> str:
    return f"{n} model" if n == 1 else f"{n} models"


def _selected(ms: ModelSet) -> Model | None:
    chosen = ms.set.get("selected") if ms.set is not None else None
    return None if chosen is None else ms[chosen["id"]]


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _aligned(header: list[str], rows: list[dict[str, Any]], indent: str = "") -> list[str]:
    """`rows` under `header` as text columns, two spaces apart, each cell as `_cell` writes it."""
    cells = [header] + [[_cell(row[key]) for key in header] for row in rows]
    widths = [max(len(line[k]) for line in cells) for k in range(len(header))]
    return [
        indent + "  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)).rstrip()
        for line in cells
    ]


def _table(ms: ModelSet) -> list[str]:
    """``ms.table()`` as aligned text: the id cut to a prefix, the terms counted."""
    rows = ms.table()
    values = [dict(row, id=row["id"][:19], terms=len(row["terms"])) for row in rows]
    return _aligned(list(rows[0]), values)


def _show(path: str, estimates: bool = False) -> str:
    ms = load(path)
    chosen = _selected(ms)
    heading = f"{path}: {_count(len(ms))}"
    if chosen is not None:
        heading += f", selected: {chosen.name}"
    segmented = _segmented.is_segmented(ms.set)
    if segmented:
        heading += f", segmented by {', '.join(ms.set['by'])}"
    lines = [heading, "", *_table(ms)]
    if segmented:
        lines += ["", *_routes(ms)]
    for m in ms:
        lines += ["", f"{m.name}  {m.id}", f"  {m.equation()}", *_card(m.card)]
        if estimates:  # #84: the coefficient table, at the level 0.95
            lines += ["", *_aligned(list(_estimates.COLUMNS), m.estimates(), "  ")]
    return "\n".join(lines) + "\n"


# The card's fields `show` prints, in this order; other keys of a card are not read (§5.5).
_CARD = ("purpose", "owner", "limitations", "approval", "review_date")


def _card(card: Any) -> list[str]:
    """A blank line, then the card's fields as ``key  value`` lines; nothing without a card.

    Each limitation is a line of its own, under the first; the approval is
    ``reviewer, date``.
    """
    rows: list[tuple[str, str]] = []
    for key in _CARD:
        if card is None or key not in card:
            continue
        value = card[key]
        if key == "limitations":
            rows += [(key if i == 0 else "", text) for i, text in enumerate(value)]
        elif key == "approval":
            rows.append((key, f"{value['reviewer']}, {value['date']}"))
        else:
            rows.append((key, value))
    if not rows:
        return []
    width = max(len(key) for key, _ in rows)
    return ["", *(f"  {key.ljust(width)}  {value}".rstrip() for key, value in rows)]


def _routes(ms: ModelSet) -> list[str]:
    """A segmented set's routes, ``key -> model`` each, then what takes the other rows."""
    by = ms.set["by"]
    lines = []
    for route in ms.set["routes"]:
        key = _segmented.key_text(by, [_segmented.token(route["key"][c]) for c in by])
        lines.append(f"{key} -> {ms[route['id']].name}")
    fallback = ms.set.get("fallback")
    lines.append("otherwise: refused" if fallback is None else f"otherwise -> {ms[fallback].name}")
    return lines


def _validate(path: str) -> str:
    ms = load(path)
    return f"{path}: valid, {_count(len(ms))} ({', '.join(ms.names)})\n"


# --- predict ----------------------------------------------------------------------------------


def _read_csv(path: str) -> tuple[list[str], list[list[str]], list[int]]:
    """The header, the rows of `path`, each as long as the header, and each row's line.

    A blank line after the header is skipped, as `pandas.read_csv` skips it (#75): a row's
    position is then its place among the rows, as in the frame pandas reads, and its line
    number, which messages name, is where it starts in the file.
    """
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            lines, numbers = [], []
            for row in reader:
                if row or not lines:  # the first line is the header, even when blank
                    lines.append(row)
                    numbers.append(reader.line_num)
    except UnicodeDecodeError as exc:
        raise _Refusal(f"{path} is not UTF-8 text: {exc.reason} at byte {exc.start}") from None
    except csv.Error as exc:
        raise _Refusal(f"{path} is not a CSV file: {exc}") from None
    if not lines or not lines[0]:
        raise _Refusal(f"{path} has no header row naming its columns")
    header, rows, numbers = lines[0], lines[1:], numbers[1:]
    seen: set[str] = set()
    for name in header:
        if name in seen:
            raise _Refusal(f"{path} has two columns named {name!r}")
        seen.add(name)
    for k, row in zip(numbers, rows, strict=True):
        if len(row) != len(header):
            raise _Refusal(
                f"{path}: line {k} has {len(row)} fields, but the header names {len(header)}"
            )
    return header, rows, numbers


def _columns(path: str, header: list[str], rows: list[list[str]], lines: list[int], model: Model):
    """Every column of `rows`: the series the model reads as floats, the others as text.

    `lines` are the rows' line numbers in the file, for the message about a
    value that is not a number. Columns the terms do not read are passed
    as text, which `predict` does not look at (they still count the rows of
    a model that reads no series).
    """
    read = {t["series"] for t in model.spec["terms"] if t["type"] == "series"}
    out: dict[str, list[Any]] = {}
    for j, name in enumerate(header):
        if name not in read:
            out[name] = [row[j] for row in rows]
            continue
        values = []
        for line, row in zip(lines, rows, strict=True):
            text = row[j].strip()
            if not _NUMBER.fullmatch(text):
                what = "no value" if not text else f"{row[j]!r}, which is not a number"
                raise InputError(f"{path}: line {line}: column {name!r} holds {what}", series=name)
            values.append(float(text))
        out[name] = values
    return out


def _routed_columns(
    path: str, header: list[str], rows: list[list[str]], lines: list[int], ms: ModelSet
) -> dict:
    """Every column of `rows` for a segmented set: its keys as the routes write them.

    A column some model reads is numbers, an empty cell NaN, which the model
    that scores its row refuses at its position (line k + 2 without blank
    lines): a cell that is neither is refused naming its line. Another key
    column is read as its routes' values are written, numbers where they are
    integers and text where they are strings, an empty cell missing (None),
    and only an empty one (#75); other columns are text (design §9).
    """
    by = ms.set["by"]
    numbers = {c for c in by if any(isinstance(r["key"][c], int) for r in ms.set["routes"])}
    read = {t["series"] for m in ms for t in m.spec["terms"] if t["type"] == "series"}
    out: dict[str, list[Any]] = {}
    for j, name in enumerate(header):
        cells = [row[j] for row in rows]
        if name in read:
            values = []
            for line, cell in zip(lines, cells, strict=True):
                text = cell.strip()
                if not text:
                    values.append(float("nan"))
                elif _NUMBER.fullmatch(text):
                    values.append(float(text))
                else:
                    raise InputError(
                        f"{path}: line {line}: column {name!r} holds {cell!r}, which is not a "
                        "number",
                        series=name,
                    )
            out[name] = values
        elif name in numbers:
            out[name] = [
                None if not c else float(c) if _NUMBER.fullmatch(c.strip()) else c for c in cells
            ]
        elif name in by:
            out[name] = [c if c else None for c in cells]
        else:
            out[name] = cells
    return out


def _scenarios(
    path: str, header: list[str], rows: list[list[str]], lines: list[int], model: Model
) -> dict:
    """A time-series model's scenarios: the rows grouped by ``scenario``, in order of appearance.

    A ``period`` column, when there is one, must give each scenario's
    consecutive periods from the one after the origin, as a frame's index
    must (design §8.1); without it the rows are those periods in order.
    """
    if SCENARIO not in header:
        raise InputError(
            f"{path} has no {SCENARIO!r} column: a time-series model's CSV has one row per "
            "scenario and period after the origin, each scenario named in that column"
        )
    j = header.index(SCENARIO)
    groups: dict[str, list[int]] = {}
    for k, row in enumerate(rows):
        groups.setdefault(row[j], []).append(k)
    frequency = model.spec["time"]["frequency"]
    origin = _periods.ordinal(model.state["origin"], frequency)
    data = {}
    for name, positions in groups.items():
        chosen = [rows[k] for k in positions]
        if PERIOD in header:
            labels = [row[header.index(PERIOD)] for row in chosen]
            _inputs.frame_periods(labels, frequency, origin + 1, f"scenario {name!r}")
        data[name] = _columns(path, header, chosen, [lines[k] for k in positions], model)
    return data


def _write(prediction: Any, out: TextIO) -> None:
    """``prediction.frame()`` as pandas' ``to_csv(index=False)`` writes it, without pandas."""
    header: list[str] = []
    columns: list[list[Any]] = []
    if prediction.scenario is not None:
        header += [SCENARIO, PERIOD]
        columns += [list(prediction.scenario), list(prediction.period)]
    if prediction.model is not None:  # a segmented set's: each row's model (#87)
        header.append(MODEL)
        columns.append(list(prediction.model))
    header.append("mean")
    columns.append([repr(v) for v in prediction.mean.tolist()])
    for i, level in enumerate(prediction.levels):
        header += [f"lower_{level!r}", f"upper_{level!r}"]
        columns.append([repr(v) for v in prediction.lower[i].tolist()])
        columns.append([repr(v) for v in prediction.upper[i].tolist()])
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(zip(*columns, strict=True))


def _model(ms: ModelSet, path: str, key: str | None) -> Model:
    """The model `--model` names: a name first, then a position (0-based), then an id prefix.

    A model named ``"0"`` is found by its name before the first model by its position
    (design §9).
    """
    if key is not None:
        if key not in ms.names and _POSITION.fullmatch(key):
            position = int(key)
            if position >= len(ms):
                raise _Refusal(
                    f"{path} has {_count(len(ms))}, so no model at position {position} "
                    f"(positions start at 0) and none is named {key!r}"
                )
            return ms[position]
        try:
            return ms[key]
        except KeyError as exc:
            raise _Refusal(exc.args[0]) from None
    try:
        return ms.default
    except AmbiguousModelError:
        raise _Refusal(
            f"{path} has {len(ms)} models and none is selected: pass --model with one of "
            f"{', '.join(ms.names)}"
        ) from None


def _predict(path: str, csv_path: str, key: str | None) -> tuple[str, tuple[str, ...]]:
    """The prediction as CSV, and its notes, which `main` writes to stderr."""
    ms = load(path)
    if key is None and _segmented.is_segmented(ms.set):
        header, rows, lines = _read_csv(csv_path)
        prediction = ms.predict(_routed_columns(csv_path, header, rows, lines, ms))
    else:
        model = _model(ms, path, key)
        header, rows, lines = _read_csv(csv_path)
        if model.spec.get("time") is not None:
            data = _scenarios(csv_path, header, rows, lines, model)
        else:
            data = _columns(csv_path, header, rows, lines, model)
        prediction = model.predict(data)
    out = io.StringIO(newline="")
    _write(prediction, out)
    return out.getvalue(), tuple(prediction.notes)


def _emit(stream: TextIO, text: str, errors: str = "surrogateescape") -> None:
    """`text` on `stream` as UTF-8 bytes with LF line endings, whatever its locale (design §9).

    A text stream over a binary buffer (``sys.stdout``) would encode in the
    locale's encoding (ASCII, cp1252) and translate "\\n" to "\\r\\n" on Windows;
    the bytes go to its buffer instead, after what it holds. A stream with no
    buffer (a `StringIO`) takes the text. The whole text is encoded before the
    first byte is written, so an output cannot stop half-way. `surrogateescape`
    writes a path's undecodable bytes back as they were given.
    """
    data = text.encode("utf-8", errors)
    buffer = getattr(stream, "buffer", None)
    if buffer is None:
        stream.write(text)
        return
    stream.flush()
    buffer.write(data)
    buffer.flush()


# --- main -------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line on `argv` (``sys.argv[1:]`` by default); return the exit status.

    ``dazmodel show FILE [--estimates]`` prints the table of `ModelSet.table`
    and each model's equation (and its `Model.estimates`); ``dazmodel validate FILE`` loads the file as `load`
    does and says it is valid; ``dazmodel predict FILE CSV [--model MODEL]``
    writes the prediction as CSV on stdout, routing a segmented file's rows
    (design §9).
    """
    args = _parser().parse_args(argv)
    out, err = sys.stdout, sys.stderr
    notes: tuple[str, ...] = ()
    try:
        if args.command == "show":
            text = _show(args.file, args.estimates)
        elif args.command == "validate":
            text = _validate(args.file)
        else:
            text, notes = _predict(args.file, args.csv, args.model)
        _emit(out, text)
    except (DazmodelError, _Refusal, OSError, UnicodeError) as exc:
        _emit(err, f"dazmodel: error: {exc}\n", "backslashreplace")
        return 1
    # After the CSV: a fallback's rows, a value outside its range (§9).
    _emit(err, "".join(f"dazmodel: note: {note}\n" for note in notes), "backslashreplace")
    return 0


if __name__ == "__main__":  # pragma: no cover - run as `python -m dazmodel._cli`
    sys.exit(main())
