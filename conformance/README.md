# dazmodel/1 conformance cases

A reader of the `dazmodel/1` format, in any language, is conformant when it
passes these cases (design §12). They cover every operation, lag, link,
anchoring rule and correction, and every refusal of design §7.

`tools/make_conformance.py` writes them from the oracles of design §12.1
(statsmodels, scikit-learn, `dazflow`, scipy, `jsonschema`), never from
`dazmodel`. Regenerating them writes the same files and cases: numbers
may move in their last bits between oracle versions.

## Layout

- `files/`: `dazmodel/1` files, valid or not, some not JSON at all.
- `cases/`: one JSON object per case, which names a file in `files/`.

## A case

| Key | Meaning |
| --- | --- |
| `case` | Its name, the file name without `.json`. |
| `description` | What it checks. |
| `file` | The file, relative to this directory; or `{"path": ..., "pad_to": n}`, the file with spaces appended up to n bytes. |
| `model` | Optional: the model to predict with, by name. Without it, the file's single or selected model, or for a segmented file (design §5.6) each row's model by its key. |
| `predict` | Optional: `data`, and optionally `levels`, `what` and `history`, as `predict` takes them. Arrays are of numbers, `null` standing for NaN; an array holding a string is a segmented set's key column, read as it is, `null` in it a missing key. A column may also be typed (below). A time-series model's `data` maps scenario names, in order, to series. |
| `expect` | See below. |
| `tolerance` | `relative` and `absolute`: numbers agree when \|got − expected\| ≤ relative · \|expected\| + absolute. A simulated `growth` target adds `monte_carlo`: `k` and the standard errors `mean`, `lower` and `upper` of the difference between two estimates from independent draws. Each number may then also differ by k times its standard error. |
| `oracles` | The versions of the libraries the expected values came from. |

A typed column is an object of exactly two keys, `type` and `values`:
`{"type": "boolean", "values": [true, false, null]}`. Its `type` is
`number` (read as an untyped array of numbers, `null` as NaN), or
`integer`, `string` or `boolean` (a column of those values as they are,
`null` a missing value). A reader builds the column its language holds
for that type, so a case can state, for example, that a boolean key
column matches no integer key (design §5.6: `true` is not 1). A column
named `type` or `values` holds an array, and a scenario a mapping of
arrays, so neither is read as a typed column.

`expect` holds the fields below. A reader compares each field the case
has and passes over a field it lacks, so a field added later is
compared only by the cases that have it.

- `models`: the `[name, id]` of each model, in order, when the file loads.
- `set_id`: the file's set id (design §5.6), or `null` for a file without
  a `set` block, when the file loads.
- `error`: the error class when the file, or the prediction, is refused:
  `ValidationError`, `UnsupportedError`, `InputError` or
  `AmbiguousModelError`. A `ValidationError` lists `pointers`, the JSON
  pointer of every problem it reports, in any order. An `InputError` gives
  its `series` and `period`, `null` when it names none.
- `prediction`: `mean` (one number per row), `levels`, `lower` and `upper`
  (one array per level, absent without levels), and for a time-series model
  `origin`, `scenario` and `period` (one label per row, scenario after
  scenario). A prediction's notes are not compared.
- `model`: with `prediction`, the name of the model that scored each row,
  one per row (a segmented set's route, or its fallback for a row no
  route takes), or `null` when one model scored the prediction (a file
  of another kind, or a segmented file with `model` named).

A case with `predict` expects `models` and `set_id` and then either
`prediction` or `error`. A case without it expects either `models` and
`set_id`, or `error`.

## Running them

```sh
python -m dazmodel.conformance [DIRECTORY]   # default: ./conformance
uv run python tools/make_conformance.py      # rewrite files/ and cases/
```
