# dazmodel: design

Adopted from
[RFC 0090](https://github.com/pedrobtz/packages/blob/c56474e8e18e6d09e9a88c1a0b2f516832e0a1b4/rfcs/not-started/0090-dazmodel-portable-regression-models.md)
on 2026-12-16. This file is the single source of truth for the design;
the RFC is now a pointer here.

Revised 2026-12-16 after a critical review: one container format for one
or more models, statsmodels and scikit-learn as sources, a model split
into `spec` and `state`, deterministic corrections, and one loading class.
§15 records each decision and its reason.

- **Status:** Designed, not built.
- **Package:** `dazmodel` on PyPI (404 on 2026-12-16), repository
  <https://github.com/pedrobtz/py-dazmodel>. Pure Python, NumPy the only
  required dependency, pandas optional for frame input and output. No
  compiled code. MIT. Python 3.12 or later, as `dazflow`.
- **Producers:** fitted statsmodels results and scikit-learn estimators,
  through `dazmodel`'s adapters (§10); `dazsubset` (RFC 0089), which
  writes its search's finalists; `dazflow` (RFC 0079), which exports its
  chosen model (§10.3). None of them is a dependency of `dazmodel`.
- **Source:** the `dazflow` design and code on `main` at `d2ed727`:
  §5.1.1 (canonical form, D16), §5.3 (`ModelRecord`, D36), §6
  (transforms, D27), §7.7 (forecast, D41), `transforms/_builtin.py`,
  `models/_design.py`, `steps/forecast.py`. Claims about statsmodels
  were checked against 0.15.0; scikit-learn attribute names were checked
  against 1.10.0 and 1.4.2 when the adapter was built (2026-12-17, §10.1).

## 1. What dazmodel is

`dazmodel` stores fitted linear models as JSON and scores them. A file
holds one or more models; each is self-contained, so scoring needs
`dazmodel`, the file and the inputs, not the training data, the library
that fitted the model, or statsmodels. For time-series models it takes
scenario paths for the drivers in levels and returns the target's path
in levels, with intervals.

```python
import dazmodel as dm

ms = dm.load("models.json")     # checked on load: schema, ids, check cases
fc = ms.predict(scenarios)      # the file's only (or selected) model
fc.frame()                      # scenario, period, mean, lower, upper

ms["churn"].predict(customers)  # any model in the file, by name
```

Loading is the whole interface for most users: one function returns one
class, a `ModelSet`, that behaves like a read-only sequence and mapping
of models.

## 2. Motivation

A model is fitted in one place and used in another. The fitting side is
a notebook with statsmodels or scikit-learn, `dazflow` or `dazsubset`.
The using side is a scenario engine, a capital-planning tool, a
validation team's re-implementation, sometimes a spreadsheet. Today the
equation crosses that gap as a table of coefficients someone types back
in, or as a pickle that only the same library versions can open and that
can run arbitrary code.

Neither library has a format for this. statsmodels' `save` is a pickle
that ships the training data; scikit-learn recommends pickle or skops.
PMML and ONNX cover the point prediction of a linear model, but not
transformation chains with lags, anchoring at a forecast origin,
back-transformation or covariance (§14).

`dazflow`'s `ModelRecord` (design §5.3) stores what replay needs to
**refit**; it cannot be scored without `dazflow`, statsmodels and the
data. Its design §7.10 lists "scoring code: the chosen model as a
standalone function" as a later deliverable; `dazmodel` is that
deliverable, as a format rather than generated code. RFC 0089 needed the
same format for its search results; one package serves both.

## 3. Goals and non-goals

Goals:

1. One JSON format that fully determines a linear model's predictions:
   terms, transformations, lags, link, error process, uncertainty and,
   for time series, anchoring and back-transformation.
2. Sources: statsmodels and scikit-learn fitted objects, through adapters
   that refuse to export a model the document would not reproduce.
3. One file holds one or more models, with optional search and review
   context; any model can be extracted with its id unchanged.
4. A loading API that is nearly invisible: `load` returns one class that
   gives any model by name, position or id, and predicts directly when
   the file has one model.
5. Projections equal `dazflow`'s forecast step for the same model to
   1e-10 wherever the correction is deterministic in both (§8.5).
6. A published JSON Schema and conformance cases (§12), so the format
   can be implemented in R, SQL or a vendor engine and checked.
7. Content-addressed ids that survive re-anchoring and annotation.
8. No required dependency beyond NumPy.

Non-goals:

- Fitting. `dazmodel` never estimates anything.
- Models that are not a linear predictor (trees, kernels, networks,
  splines, ETS, VAR, mixed models; §4).
- Replacing `dazflow`'s `ModelRecord`, which keeps its job of refitting
  for replay.
- A registry or approval workflow. The files are designed to be stored
  in one.

## 4. Scope: the linear family

The document describes the **prediction function**, not the estimator.
OLS, WLS, GLS, Ridge, Lasso, ElasticNet and Huber predict the same way;
which one fitted the model, and with what hyper-parameters, is
provenance. There is one model kind, `"linear"`, with optional layers:

| Layer | Content | Absent means |
| --- | --- | --- |
| `terms` | Constant, trend, series with chain and lag, folded scalers, another model's prediction (D26) | Required |
| `link` | `identity`, `logit`, `log`; later `probit`, `cloglog`, `inverse` | Identity |
| `errors` | AR(p) coefficients of the error process | Independent errors |
| `uncertainty` | Covariance, residual sd, degrees of freedom, distribution | No intervals |
| `time` | Frequency, anchoring, correction, reversion | Rows independent |

| When | Covers |
| --- | --- |
| 0.1 | Identity, logit and log links: statsmodels OLS, WLS, GLS, GLM (Gaussian, Binomial with logit, Poisson with log), Logit, Poisson; scikit-learn LinearRegression, Ridge, Lasso, ElasticNet and their CV variants, binary LogisticRegression, PoissonRegressor; `StandardScaler` and other affine scalers in a `Pipeline`, folded into the coefficients; the time layer of §8 |
| 0.2 | AR(p) errors (SARIMAX(p,0,0) with exogenous regressors, GLSAR), with SARIMAX's intercept semantics; one-hot category levels; offset and exposure |
| Later | Multinomial logit, interactions, seasonal and MA errors, more links |
| Rejected | Trees, kernels and networks (ONNX and treelite cover them); splines, `FunctionTransformer` and formula functions (code, not data); ETS, VAR, mixed models (a different kind, if ever) |

A model with a non-identity link and a non-empty target chain is
refused: the link already is the transformation of the target.

## 5. The file

### 5.1 One container

Every file has one root shape:

```json
{"schema": "dazmodel/1", "models": [ ... ], "set": { ... }}
```

`models` holds one or more models; `set` is optional. A single model is
a file with one entry. There is no second document type and no second
loader. A search's full ranked list, possibly thousands of models, is
not a file of this kind: `dazsubset` writes it to Parquet or JSON Lines
next to the file, one row per model.

Settled 2026-12-16 (Stage 2): `models` holds 1 to 1,000 models (§7.3);
keys at the root other than `schema`, `models` and `set` are ignored and
not written back by `save`, as the root is the container, not a note on a
model. The published schema is `src/dazmodel/schema/dazmodel-1.json`
(JSON Schema 2020-12, `$id`
`https://raw.githubusercontent.com/pedrobtz/py-dazmodel/main/src/dazmodel/schema/dazmodel-1.json`),
shipped in the wheel.

### 5.2 A model: spec, state, annotations

Each entry of `models` has three parts, told apart by position:

| Part | Keys | Hashed into `id` | Unknown keys |
| --- | --- | --- | --- |
| Identity | `name`, `id` | `id` is the hash | Refused |
| `spec` | Everything that changes a prediction (§5.3) | Yes | Refused |
| `state` | The time-series jump-off: origin, gap, anchor window; later the AR state (§5.4) | No | Refused |
| Annotations | `inputs`, `fit`, `provenance`, `card`, `checks` (§5.5) | No | Ignored |

The rule "refuse unknown keys in `spec` and `state`, ignore them
elsewhere" is how the format evolves (§7.2): a reader never scores a
model whose prediction depends on something it does not understand, and
never refuses one because of a note it does not.

`state` is outside the id so that moving an approved equation to a new
origin each quarter keeps its id. The cost: two files with the same id
can project differently. `Prediction` therefore reports the origin it
used, and `checks` (§5.5) are tied to a `state`.

`name` is unique within the file, and is the key `ModelSet` uses.

Settled 2026-12-17 (Stage 6): **a name does not start with `sha256:`**,
which `ModelSet` reads as an id prefix (§9); the schema refuses it at
`/models/<i>/name`. **A file holds each id once**: a second model of one
spec is refused at its `id`, naming the first, by `load` and by the
`ModelSet` constructor (so by `add`), because `set.entries`,
`set.selected` and lookup by id are keyed by the id, and an id that named
two models would make all three ambiguous. Refusing is the reversible
choice: one pooled equation with a state per segment would need a key
other than the id, which can be added later without refusing any file
that loads now.

Settled 2026-12-16 (Stage 2): an entry key other than `name`, `id`,
`spec` and `state` is an annotation, known or not: unknown ones are not
validated, and are kept and written back, so a file saved by an older
`dazmodel` keeps a newer producer's notes. The Identity row's "refused"
reads as: `name` (a non-empty string) and `id` are required. A file
carries every `id`; the `Model` constructor computes it.

### 5.3 `spec`

| Field | Content | Required |
| --- | --- | --- |
| `kind` | `"linear"` | Yes |
| `target` | `series`; `chain` (§6) for time-series targets; `units` belongs in `inputs` | Yes |
| `terms` | List, in coefficient order; each `name` (unique), `type` (`const`, `trend`, `series`), `series`, `chain`, `lag`, `estimate`; `trend` terms carry their start period | Yes |
| `link` | §4 | No |
| `errors` | `{"ar": [φ1, …]}` (0.2) | No |
| `uncertainty` | `covariance` (`type`: `nonrobust`, `HC0`–`HC3`, `HAC` with `maxlags`; `matrix` with rows in `terms` order), `residual_sd` (sqrt of statsmodels' `mse_resid`), `df` (residual degrees of freedom), `dist` (`t` or `normal`), `family` for GLMs | No; `null` means no intervals |
| `time` | `frequency` (`M`, `Q`, `Y`), `anchoring` (`{"rule": "decay", "decay": 0.5}`, `carry` or `none`), `correction` (`none`, `smearing`, `closed_form`, `quadrature` or `simulation`, as §8.4 assigns by the chain), `smearing` (factor or residuals), `reversion` (later), and `draws` and `seed` only where §8.4 needs simulation | No; absent means rows are independent |

Coefficients are on the scale of the inputs the caller passes, never a
standardised scale used during fitting: adapters fold affine scalers
into the coefficients (D14). Every number in `spec` and `state` must be
finite. Standard errors are not stored apart; they are the covariance
diagonal. `expected_sign` and units change no prediction, so they live
in `inputs`.

Settled 2026-12-16 (Stage 2), as the schema states the table:

- **Terms.** `const` has `name`, `type` and `estimate` only; `trend` adds
  `start`, a period of the model's frequency, and needs `time`; `series`
  adds `series`, an optional `chain` (none) and an optional `lag`, an
  integer ≥ 0 (0). At least one term; names unique within the spec.
- **Operations** carry their parameters: `lag` ≥ 1 for `diff`, `logdiff`
  and `growth`; `period` ≥ 1 for `seasonal_diff`; `lmbda` for `boxcox`;
  none for `log` and `logit`; no other key.
- **`uncertainty`** is `null` or has `covariance` (`type`; `matrix`, one
  row and column per term, in `terms` order; `maxlags`, an integer ≥ 0,
  for `HAC` and only there) and `dist`; `df` (> 0) is required with `t`;
  `residual_sd` ≥ 0; `family` is `gaussian`, `binomial` or `poisson`.
- **`time`** has `frequency`, `anchoring` and `correction`. `anchoring`
  is always an object, `{"rule": "carry"}`, `{"rule": "none"}` or
  `{"rule": "decay", "decay": d}` with d in [0, 1]. `smearing` is
  `{"factor": f}` (f > 0) or `{"residuals": [...]}`, present exactly when
  `correction` is `smearing`; `draws` (1 to 1,000,000) and `seed` (0 to
  2^53 − 1) exactly when it is `simulation`. Which correction a chain
  needs (§8.4) is checked by the scoring stage, not by the schema.
- **`errors`** is `{"ar": [φ1, …]}`, described now so that 0.2 files
  validate. **`reversion`** is not in `dazmodel/1`'s schema: until a
  producer exports it, a file with it is refused as newer (§7.2).

Settled 2026-12-17 (Stage 4), by the coordinator on an expert's
recommendation: **without `time`, a `series` term's chain holds only the
stateless operations `log`, `logit` and `boxcox`, its `lag` is 0 or
absent, and the `target` has no chain** (an empty one is allowed); the
schema refuses the rest at load, in the `else` branch of its
`{"if": {"required": ["time"]}}` rule, next to the trend refusal, each
with a `$comment` the reader's message ends with. Rows are independent
and have no anchor, so a difference or a lag would read the row above
and make a prediction depend on row order, and a one-row `check` could
never be rescored (§8.1); the stateless operations cover an adapter's
`np.log(x)`. A target chain is a time-series feature whose
back-transformation (§8.4) needs a correction that lives in `time`;
refusing it now is the reversible choice, and a cross-sectional log
target is a GLM log link.

Settled 2026-12-17 (Stage 5): the reader, after the schema, checks what
the Stage 2 note left to scoring, so a file that loads scores.

- **The correction is the one §8.4 assigns to the target chain.** Any
  other `time.correction` is refused at `/spec/time/correction`, naming
  the one the chain takes; a target chain §8.4 has no correction for
  (two stateless operations, or one after a difference) is refused at
  `/spec/target/chain`. `smearing` stores `{"factor": f}` for a `log`
  target and `{"residuals": [...]}` for a `boxcox` one, refused otherwise
  at `/spec/time/smearing`. `closed_form`, `quadrature` and `simulation`
  integrate over the model-scale standard error, so they need
  `uncertainty` to be an object, not `null` or absent.
- **The covariance matrix is symmetric**, to
  |Σij − Σji| ≤ 1e-10 · sqrt(|Σii| · |Σjj|) (`_limits.SYMMETRY`); each
  pair that is not is one problem at `.../matrix/i/j`, i < j. The
  tolerance is in correlation units, so it does not depend on the terms'
  scales; JSON keeps a fitted matrix's numbers exactly, so a file that
  fails it was not written from one covariance. Its size, one row and
  column per term, was already checked (Stage 2).
- **Positive semi-definiteness is not checked.** A fitted covariance is
  semi-definite only up to rounding, and singular when terms are
  collinear, so a test needs a tolerance with no natural value; an
  eigenvalue test runs through LAPACK, whose last bits differ by
  platform, so a file at the edge would load on one machine and not on
  another. `predict` already refuses a row whose x′Σx + s² is negative
  (§8.5), naming it, which is the only place an indefinite matrix does
  harm.

Settled 2026-12-17 (Stage 15, review, #45), by the coordinator: **with
`time`, no `series` term reads the target's own series.** The reader
refuses one at `/spec/terms/<k>/series`, whatever its lag or chain, and
both adapters refuse such a fit at that pointer, since every export
passes the reader. A model with `time` projects its target, but `predict`
would read such a term from the scenario's column of the target: the
caller's path of the target, not the model's projection, so a forecast
from horizon 2 on would be conditional on the answer it gives. `dazflow`
refuses a driver that is the target, so no projection of its would
agree. Refusing is the reversible choice; scoring a lagged target
recursively from the projected levels belongs to #37 after 0.1.0 (D18).
Without `time` rows are independent and a column named as the target is
the caller's data, so the rule does not apply.

Settled 2026-12-30 (D26), by the owner: **model terms.** A term
`{"name", "type": "model", "model": <id>, "estimate"}` reads the
prediction of another model of the file (§8.8), so an average or any
fixed weighting of models is a model itself, with its own name and id.
The term names that model by id, so editing it changes the id of every
model that reads it. The schema refuses any other key on the term. The
reader checks the rest, at `.../terms/<k>/model` unless stated:

- the id is that of a model of the file, at any position;
- that model has no model terms itself: one level;
- both have a time layer of one frequency and `state.origin` is the same
  period in both, or neither has one: the rows of the two must be the
  same;
- with `time`, that model does not read this one's target, for the reason
  no `series` term does (#45, above);
- this model's `uncertainty` is `null` or absent (at
  `/spec/uncertainty`): its intervals would need the covariance between
  the models' errors, which no file holds.

Each refusal is the reversible choice. A median or a maximum of models is
no linear predictor, so it is not a model term.

### 5.4 `state`

| Field | Content |
| --- | --- |
| `origin` | The last observed period |
| `gap` | Observed minus fitted at the origin, on the model's scale |
| `anchor` | Per series, the levels up to the origin that the chains and lags consume, oldest first, ending at `origin` |

`state` is required when `spec.time` is present and refused otherwise.
A caller may pass a longer `history` instead (§8.1).

Periods are written as pandas prints them: `2025Q4`, `2025-03`, `2025`.

Settled 2026-12-16 (Stage 2): `origin`, `gap` and `anchor` are all
required (`anchor` may be `{}`); each anchor is a non-empty array of
numbers; `origin`, a trend's `start` and a check's `origin` must be
periods of `spec.time.frequency`.

Settled 2026-12-17 (Stage 5): a year has four digits, `0998Q1`, as
pandas prints it from 3.1. Earlier pandas prints `998Q1`, so a pandas
`Period` in a frame's index is read with its year padded to four digits,
and the labels of a prediction are the same on every pandas.

Settled 2026-12-18 (#94, D25): **re-anchoring.** `m.reanchor(history, *,
origin=None)` returns the model with a new `state` and the same `spec`,
so the same id (§5.2, D11). The state is the one an export takes from
the fit's data (§10.1), here from `history`, by the same code
(`_state.py`): `anchor` holds, per series, the levels up to the origin
its chains and lags read (a driver's largest `consumed + lag`, the
target chain's `consumed`), copied from the history; `gap` is the
observed target at the origin through its chain (or on its link's scale)
minus η there, with η rebuilt from `spec` at the origin as `predict`
builds a period's terms, trend included. An export's η is the library's
design times the coefficients instead, so a model re-anchored at its
export's origin has the export's anchor bit for bit and its gap to the
parity of §10.1.

- **History.** The target and every series the terms read, in levels,
  oldest first, each with the levels its chains and lags read before the
  origin and its level there: a frame indexed by consecutive periods, or
  a mapping of arrays, each ending at the origin, as `predict`'s
  `history` (§8.1) reads them, with its refusals. Other columns are not
  read. Too few levels is an `InputError` naming the series and the
  first period needed; a value that is not finite or outside a chain's
  domain where it is read, or a gap that is not finite (a target of 0 or
  1 under a `logit` link), one naming the series and period.
- **The origin.** With a frame, `origin=None` is the last period at which
  every series the model reads has a value (a target not yet observed at
  the frame's last period moves the origin back); a given origin must be
  one of the frame's periods. A mapping's arrays carry no periods, so
  with one the origin is required. A string or a pandas `Period` of the
  model's frequency; anything else is an `InputError`.
- **Annotations.** `checks` are dropped (§8.6): they were computed from
  the old state, and rewriting them with this package's own `predict`
  would certify itself. Every other annotation is kept as it was, unknown
  ones included: `fit.sample` and `inputs.<series>.range` still describe
  the fit. A model taken from a set with a `set` block still cites that
  set when saved (§5.6), since the set id does not hash `state`.
- **Model terms** (2026-12-30, D26). A model that reads others is an
  `UnsupportedError`: their states move with it. Re-anchor each of them,
  then build it again with its `spec`, the new origin and
  `members=`; its id is the same.
- **Refusals.** A model without `spec.time` is an `InputError`, as
  `history` given to one is (§9); one with AR errors an
  `UnsupportedError`, as `predict` refuses it, until the AR state (§4) is
  designed; `history` that is neither a frame nor a mapping a `TypeError`.
  The model is never changed: a new `Model` comes back, validated as
  `Model.from_dict` validates (loading is validating).

### 5.5 Annotations

| Field | Content |
| --- | --- |
| `inputs` | Per input series: `unit`, `range` seen in fitting, `expected_sign`; the target's `unit` |
| `fit` | `estimator` (`statsmodels.OLS`, `sklearn.Ridge`, …), `library` and version, hyper-parameters, `sample` (start, end, n), fit statistics and diagnostics; optional values may be `null` |
| `provenance` | Producer and version, data fingerprint, run or search id, commit, `supersedes` (the id of the production model this one replaced), `inference` (`naive` or `post_selection_naive`) |
| `card` | `purpose`, `owner`, `limitations`, `approval` (`reviewer`, `date`) and `review_date` (0.2, D23) |
| `checks` | Input and expected output pairs, with the `state` origin they assume (§8.6) |

Settled 2026-12-16 (Stage 2): annotations are open objects (unknown keys
ignored), with types for the keys above: `inputs.<series>.range` a pair of
numbers, `expected_sign` −1, 0 or 1; `fit` values strings, objects or
`null`, `sample.n` an integer ≥ 0; `provenance` values strings or `null`,
`set` and `supersedes` ids; each check an object with `input` (an object)
and `mean` (a number or an array of numbers), and an optional `origin`.
Annotation values are typed but not enumerated, so a new `inference`
value is not refused.

Settled 2026-12-18 (#93, D23): `card` is typed. `purpose` and `owner` are
strings, `limitations` an array of strings, `approval` an object with a
string `reviewer` and a `date`, both required (the names `selected` uses,
§5.6), and `review_date` a `date`: `YYYY-MM-DD` by the schema's pattern,
and a day of the calendar, which readers check (`2027-02-29` is refused at
its pointer, as are `1900-02-29` and year `0000`, and a trailing newline
as not of the form `YYYY-MM-DD`; #110). Every field is optional; any
other key, in the card or in `approval`, is ignored and kept, and `save`
writes it after the named fields in code point order, as for every
annotation (§7.2). `selected`'s `date` stays any string, since 0.1 files
wrote one. `dazmodel show` prints a card's fields under the model's
equation (§9). The card stays outside the id (§5.2).

### 5.6 `set`

| Field | Content | In the set id |
| --- | --- | --- |
| `kind` | `search`, `challenge`, `collection` or `segmented` | Yes |
| `entries` | Per model id: `rank`, `tie_group`, `changes` (§5.7) | Yes |
| `search` | Producer-owned and open: candidates, constraints, engine, counts, null check, inclusion shares | Yes |
| `incumbent` | §5.7 | Yes |
| `by` | `segmented` only: the key columns (Stage 14, below) | Yes |
| `routes` | `segmented` only: each key and the id of the model that scores its rows | Yes, in any order |
| `fallback` | `segmented` only: `null`, or the id of the model that scores rows no route takes | Yes |
| `selected` | `null`, or the chosen id with `reviewer`, `date`, `reason` | No |
| `full_results` | Relative path of the full ranked list | No |

The set id is the hash of `kind`, `entries`, `search`, `incumbent` and
the model ids in file order, so recording a choice does not change the
id that extracted models cite in `provenance.set`. Rank and `changes`
live here, not in the model, so the same equation reached by two
searches has one id.

A file with a selected model is deployable as it stands; extraction
(`m.save`) is for when production wants one model per file.

Settled 2026-12-16 (Stage 2): `kind` is required; `entries` is an object
keyed by model id, each with `rank` and `tie_group` (integers ≥ 1) and
`changes`; `selected` is `null` or an object with the chosen `id`. Every
`entries` key and the selected `id` must be the id of a model in the
file. `search` and `incumbent` are open objects until their stage (After
0.1.0); unknown keys of `set` are ignored and kept.

Settled 2026-12-17 (Stage 6):

- **The set id** is `"sha256:"` and the hex SHA-256 of the canonical
  form (§7.1) of `{"dazmodel": 1, "models": [<model ids in file order>],
  "set": {"kind", "entries", "search", "incumbent"}}`, each of the four
  as the file has it and left out when the file has none, as a `spec`
  leaves out its defaults (§7.1). `selected`, `full_results` and unknown
  keys of `set` are not hashed, nor are names, `state` and annotations,
  so recording a choice, re-anchoring or a note keeps it. A file without
  a `set` block has no set id (`ms.id` is `None`): it records no search
  or review for an extracted model to cite.
- **Extraction** (`m.save`) of a model taken from a `ModelSet` with a
  `set` block writes it with `provenance.set` set to the set id, over any
  value it had, and leaves everything else as it was; the id is
  unchanged, since `provenance` is not hashed. The model in memory is the
  model in the file: the set it belongs to is not one of its values, so
  it changes neither equality nor `to_dict()`, and it survives `copy` and
  `pickle`. A model built alone, or taken from a set without a `set`
  block, saves as it is.
- **`select`** writes `selected` as `{"id", "reviewer", "date",
  "reason"}`, `reviewer` and `reason` left out when not given and `date`
  today's ISO date when not given, and keeps every other key of `set`; a
  set without a `set` block gets `{"kind": "collection"}`.

Settled 2026-12-17 (Stage 14), segmented sets (D17). The owner decided
that they are in 0.1.0 and that a row whose key has no route is refused
unless the file names a fallback model; the rest is settled here, each
choice the reversible one where there was a doubt.

- **The block.** `{"kind": "segmented", "by": [<column>, ...], "routes":
  [{"key": {<column>: <value>, ...}, "id": <model id>}, ...], "fallback":
  null}`. `by` names one or more distinct key columns (non-empty
  strings), in the order a tuple key lists them (§9). Each route takes
  one key, an object with exactly the `by` columns, to the id of a model
  of the file. `fallback` is `null` (or absent) or the id of the model
  that scores the rows no route takes. `by` and `routes` (at least one)
  are required. A route's other keys are annotations, ignored and kept,
  as a set's are: how rows are routed changes only with the `kind`
  (§7.2). Reason: the rule is data in the file, so any reader routes as
  the producer did; models are named by id, as `entries` and `selected`
  name them.
- **Key values** are non-empty strings or integers (below 2^53, as
  everywhere, §7.3), and one key column's values are all strings or all
  integers. A row matches a route when its values equal the key's as
  JSON values: a string only the same string, case and spaces included;
  an integer the same number, so the integral float 3.0 (a pandas
  integer column with a missing value holds floats) matches 3, and 3.5
  matches nothing; a boolean matches nothing (`true` is not 1), nor does
  any other value: a number is a Python or NumPy integer or float, so a
  `Fraction` or a `Decimal`, which JSON does not hold, matches nothing
  either (settled 2026-12-17, Stage 15, review, #55). A value that is None, NaN or pandas' NA or NaT is
  missing and, as the owner decided, matches no route. Reason: JSON
  equality is what the id hashes (§7.1) and any language implements; one
  type per column lets a CSV cell be read without guessing (§9); floats,
  booleans and an empty string as keys can come later without refusing a
  file that loads now.
- **What loading refuses**, by every way in, each problem at its pointer.
  The schema states: `by` and `routes` required, `by`'s columns unique,
  key values non-empty strings or integers; in a segmented set no
  `entries`, `search` or `incumbent` (a search's or a review's context,
  After 0.1.0), and `selected` only `null`, since each row's key chooses
  its model; outside a segmented set no `by`, `routes` or `fallback`,
  which a reader would otherwise pass over to score the default model.
  The reader checks the rest (§7.3): a route's or the fallback's id that
  is no model of the file (`/set/routes/<k>/id`, `/set/fallback`); a key
  without a `by` column, or with one `by` does not name
  (`/set/routes/<k>/key/<column>`); a second route of one key
  (`/set/routes/<k>/key`, naming the first); a key column with strings
  in one route and integers in another (`/set/routes/<k>/key/<column>`);
  and a model no route reaches and that is not the fallback
  (`/models/<i>`), as such a model scores no row, which is more often a
  forgotten route than an intent.
- **No time layer.** A segmented set holding a model with `spec.time` is
  refused with `UnsupportedError` ("needs a newer dazmodel"), by every way
  in, once the file has no other problem: routing a frame's rows has no
  meaning for scenarios of periods, and how scenarios would be routed is
  not designed. A later version can allow it without refusing any file
  that loads now.
- **The set id** also hashes `by`, the routes, and the fallback when it
  is an id. The routes are hashed as their `key` and `id` alone, sorted
  by the bytes of their canonical form (§7.1), so neither the routes'
  order in the file nor a route's annotation changes the id, and `null`
  and an absent fallback give one id. Reason: the routing decides every
  prediction, so the id an extracted model cites names it; the order of
  the routes decides nothing.
  Settled 2026-12-17 (Stage 15, review, #55), by the coordinator: **no
  order that routes no row differently reaches a segmented set's id.**
  Its model ids are hashed sorted, not in file order, and `by` sorted by
  code point, not as written: `segmented()` writes the models in the
  order its mapping first names them, so two mappings of one routing in
  another order gave two ids, and `by=["region", "band"]` and
  `["band", "region"]` with the same keys did too. A key is an object by
  column, so `by`'s order carries no meaning in the file; it only orders
  the values of `segmented()`'s tuple keys and of messages, neither of
  which the id names. Other kinds keep the model ids in file order, which
  a search's ranking may follow.
- **Members are models.** Lookup, extraction (`m.save` writes
  `provenance.set`, the id unchanged) and the rescoring of each model's
  `checks` on its own input (§8.6) are as in any set; the set has no
  checks of its own in 0.1, and the conformance cases cover the routing.

Settled 2026-12-30 (D26): a model that only a `model` term reads is
reached, so a segmented set may hold it without a route;
`segmented()` adds the models its routes' models read. Extraction of a
model with model terms writes it first and the models it reads after it,
each citing the set, since it cannot be scored without them.

### 5.7 Challenger sets

A periodic review of a production model (RFC 0089 §9) is a file with
`set.kind: "challenge"` and an `incumbent` block:

```json
"incumbent": {
  "id": "sha256:3f9c…e21a",
  "model": {"name": "default_rate", "...": "the production model, unchanged"},
  "out_of_time": {"periods": ["2026Q1", "2026Q2", "2026Q3"],
                  "rmse": 0.071, "residual_sd": 0.061, "chow_p": 0.31},
  "refit": "sha256:5d02…9a7f",
  "stability": [{"term": "d_unemp", "old": 0.231, "new": 0.219,
                 "z": -0.29, "sign_flip": false}]
}
```

The refitted incumbent is the first entry of `models`, with
`"changes": []` in `entries`. Every challenger's entry carries its
`changes` from the incumbent, each `{"op": "add" | "drop" | "swap",
"out": term, "in": term}`, with terms by name. An adopted challenger
records the model it replaces in `provenance.supersedes`; following
`supersedes` gives a production model's lineage.

## 6. Transformations

A chain is a list of operations applied in order, each an object with
its parameters written out, as `dazflow` resolves them
(`SeriesMeta.transforms`):

| Object | Text form | Forward |
| --- | --- | --- |
| `{"op": "diff", "lag": k}` | `diff(lag=k)` | x[t] − x[t−k] |
| `{"op": "seasonal_diff", "period": s}` | `seasonal_diff(period=s)` | x[t] − x[t−s] |
| `{"op": "log"}` | `log` | log x[t], x > 0 |
| `{"op": "logdiff", "lag": k}` | `logdiff(lag=k)` | log x[t] − log x[t−k], x > 0 |
| `{"op": "growth", "lag": k}` | `growth(lag=k)` | x[t] / x[t−k] − 1, x[t−k] ≠ 0 |
| `{"op": "logit"}` | `logit` | log(x / (1 − x)), 0 < x < 1 |
| `{"op": "boxcox", "lmbda": λ}` | `boxcox(lmbda=λ)` | (x^λ − 1) / λ, log x at λ = 0, x > 0 |

The text form is `dazflow`'s and `dazsubset`'s grammar, used for display,
in `name`s and by `dm.parse_chain`; the file stores the objects, so no
reader needs a parser. A term's `lag` shifts the transformed series by
that many periods, as `dazflow.models.Design` does. A new operation is an
unknown value in `spec`, refused by older readers (§7.2); changing the
meaning of an existing one is a new major version.

Settled 2026-12-16 (Stage 3). `dazflow.transforms` and this table agree
on what every operation computes; the numbers follow its `_builtin.py`
(Box-Cox's second-order series below |λ| = 1e-12 included).

- **Objects.** An `Operation` is a read-only mapping equal to its object
  in the file, whose `str` is its text form; a `Chain` is a tuple of
  them, so a chain goes into a `spec` as it is and a `spec`'s chain
  (tuples of mappings) builds one: `Chain(m.spec["target"]["chain"])`.
  `consumed` is an operation's lag or period (0 for `log`, `logit`,
  `boxcox`) and a chain's sum; `linear` marks `diff` and `seasonal_diff`,
  whose inverse is affine given the anchor (§8.4 splits on it).
- **Series, names and periods** (so errors can name them with NumPy
  only): series are arrays, oldest first, time on the last axis.
  `forward(x, *, lag=0, series=None, periods=None)` and
  `inverse(y, anchor=(), *, series=None, periods=None)` take the series'
  name and one label per value (`str` of each, so a `PeriodIndex` works);
  for `inverse` the labels run over the anchor, then the values. A
  domain error is an `InputError` with `series` and `period` set, its
  message naming both, or the index position when no labels are given.
  Reason: the transform layer does no period arithmetic; the scoring
  stage, which knows the origin and frequency, labels the values.
- **Forward and lags.** `forward` returns n − consumed − lag values, for
  the last periods of the input: the transformed series at t − lag for
  each t that has one. A series term with lag ℓ reads consumed + ℓ
  levels before the first period it scores.
- **Inverse with an anchor.** `inverse(y, anchor)` returns the levels of
  the periods after the anchor, rebuilding each lag from the anchor, then
  from the levels already rebuilt, as `dazflow`'s `inverse(y, chain,
  history)` with the history ending before `y`. Each operation's anchor
  is the anchor taken through the operations before it. Leading axes of
  `y` are paths (draws, scenarios) sharing one anchor.
- **Text.** A chain's text is its operations' text forms joined by `", "`
  (`dazflow`'s display); the empty string is the empty chain.
  `parse_chain` reads `dazflow`'s grammar, with its `lag=1` default for
  `diff`, `logdiff` and `growth`, and prints the resolved form
  (`"diff"` gives `diff(lag=1)`). Problems are `ValidationError`s at the
  pointer of the operation in the chain (`/1/lag`), every one at once.
- **Differences from `dazflow`, on purpose:** a NaN input is refused
  (`dazflow` keeps it missing), as §8.1 refuses non-finite inputs; a
  non-finite result of an operation or its inverse is refused (`dazflow`
  passes an overflow on); only the last `consumed` anchor levels are read
  and a shorter anchor is refused (`dazflow` takes its whole history
  through the chain, so a bad old value raises, and gives NaN where it
  has too little); `seasonal_diff(period=1)` is accepted, as the schema
  allows (`dazflow` wants 2 or more; it equals `diff(lag=1)`);
  `seasonal_diff` without its period and `boxcox` without `lmbda` are
  refused, because `dazmodel` neither reads a frequency nor estimates;
  `boxcox`'s `bound`, which `dazflow` prints and which only bounds an
  estimate, is read and dropped, never printed; numbers in the text are
  decimal literals (`dazflow` also takes `1_0`, `nan` and `inf`, as
  Python's `float()` does); `logit` and its inverse are NumPy's
  `log(x / (1 − x))` and `1 / (1 + exp(−y))`, not scipy's (equal to
  1e-12 in the tests). An empty chain inverts to its input, where
  `dazflow`'s `inverse` raises. Settled 2026-12-18 (third review, #69):
  the anchor levels each operation's inverse continues from are checked
  against its domain, the last operation's included (`logdiff` refuses
  the anchors `log, diff` refuses; `growth` refuses a 0 it would divide
  by, so one that only a longer horizon would reach is accepted, as
  `forward` accepts it, 2026-12-30), where `dazflow` inverts them; and every refusal of `forward` and
  `inverse` carries the series it was given (#80).

## 7. Ids, versions and numbers

### 7.1 Ids

A model's `id` is `"sha256:"` plus the lowercase hex SHA-256 of

```json
{"dazmodel": 1, "spec": <spec>}
```

serialised by `dazflow`'s canonical rules (design §5.1.1, D16): sorted
keys, separators `,` and `:`, ASCII only, no NaN or infinity, and
**every** JSON number, integers included, written as the 16 hex digits
of its IEEE-754 binary64 value, with −0.0 as 0.0. Hashing integers as
floats means a writer that prints `2` and one that prints `2.0` agree;
integers in `spec` (lags, seeds, draws) stay below 2^53.

Settled 2026-12-16 (Stage 1), from the code of `dazflow` 0.1.0
(`Dataset.fingerprint`, `json.dumps(..., sort_keys=True,
separators=(",", ":"), ensure_ascii=True, allow_nan=False)` encoded as
ASCII, floats as `astype(">f8").tobytes().hex()`):

- **The hex is a JSON string**: `"3ff0000000000000"` for `1`, big-endian,
  lowercase, as `dazflow` writes a float value; bare hex digits are not
  JSON. `true`, `false`, `null` and strings are written as JSON writes
  them (`\uXXXX` escapes above ASCII), and booleans are never numbers.
- **Where it differs from `dazflow` on purpose**, so the differential test
  covers floats, strings, booleans and nulls but not these:
  integers are hex here and JSON integers in `dazflow` (whose columns
  carry a kind, so `2` and `2.0` cannot meet there; a `spec` has no kinds,
  so they must agree); NaN is refused here and `null` there (a missing
  value in a column; a `spec` number must be finite, §5.3).
- **Refusals** (2026-12-16): NaN and infinities; integers whose magnitude
  is 2^53 or more, of either sign (from 2^53 on, two integers share one
  binary64), while a float such as `9007199254740992.0` is accepted; keys
  that are not strings (Python's `json` would turn `1` into `"1"`); values
  that are not JSON (sets, bytes, `Decimal`). One `ValidationError` lists
  every problem, by JSON pointer into the argument.
- **`identity(spec_or_model)`** (2026-12-16) takes a `spec`, a model entry
  (a mapping with a `spec` key, which a `spec` never has) or an object
  with a `spec` attribute; pointers are into what was passed
  (`/terms/0/estimate`, or `/spec/terms/0/estimate`). NumPy scalars are
  read as the Python values they hold, so an adapter need not convert.

The file itself holds ordinary decimals, which round-trip exactly in
Python; hex appears only inside the hash, which spares R and SQL writers
a shortest-round-trip printer. `dazmodel.canonical()` and
`dazmodel.identity()` are public, so any producer computes the same id
without writing through `dazmodel`.

Settled 2026-12-17 (Stage 4): a default written out and the same default
left out are different specs, so `"lag": 0` or `"chain": []` and no
`lag` or `chain` give different ids; both are legal. A producer should
always omit defaults or always write them; the adapters omit them.

Settled 2026-12-17 (Stage 15, review, #54): **a string is its value.** A
`str` subclass that overrides `__str__`, such as a `(str, Enum)` member
(`str(Segment.SME)` is `'Segment.SME'` where `Segment.SME == "sme"`), is
read as the string it equals wherever a value becomes JSON or text: in
what `Model`, `ModelSet` and `segmented()` are given (keys too), in a
routing key, and in a prediction's scenario, period and note labels.
Reason: `json` writes it and `canonical()` hashes it so, and `identity(spec)`
must equal `Model(name, spec).id` for any producer.

The data fingerprint is not in the id (D5): an identical equation is the
same model whatever data produced it, and `provenance.data` records the
data.

### 7.2 Versions

`"schema": "dazmodel/1"`, major only. Additions are new optional keys or
new values: in annotations they are ignored by older readers; in `spec`
or `state` they are refused with "this model needs a newer dazmodel"
and the offending JSON pointer. A change in the meaning of an existing
field or operation is `dazmodel/2`. There are no minor versions to
negotiate.

Settled 2026-12-16 (Stage 2): a file whose `schema` is `dazmodel/<n>`
with n > 1 is not read at all and raises `UnsupportedError` ("needs a
newer dazmodel"). A newer key or value inside `spec` or `state` of a
`dazmodel/1` file is a problem of the file's `ValidationError`, at its
pointer, with the message "this model needs a newer dazmodel" for an
unknown key, so that it is listed with every other problem.

Settled 2026-12-17 (Stage 14): a `set.kind` the reader does not know is
refused at `/set/kind`, its message ending "a set kind this dazmodel does
not know needs a newer dazmodel" (the schema's `$comment`), so no reader
scores models combined by a rule it does not know; a reader from before
Stage 14 refuses `segmented` there. A change to how rows are routed is
therefore a new `kind`, never a new key of `set` or of a route, which an
older reader would ignore and score past.

### 7.3 Strict parsing

`load` refuses duplicate keys (Python's `json` keeps the last, so two
readers could score different terms under one id), `NaN` and
`Infinity`, and caps nesting depth, file size, `draws` and the number
of models. Validation reports every problem at once, each by JSON
pointer (the first hundred, and how many more: the limits below).

Settled 2026-12-16 (Stage 2). The limits (`dazmodel/_limits.py`), each
tested at limit − 1, limit and limit + 1:

| Limit | Value | Reason |
| --- | --- | --- |
| File size | 64 MiB (67,108,864 bytes) | A search's full list belongs in Parquet or JSON Lines (§5.1), not here. Only limit + 1 bytes are ever read. Settled 2026-12-17 (Stage 15, review, #46): `save` refuses, before writing anything, a file larger than the limit, naming its size, so the package never writes a file its reader refuses; by every way out (a path, a binary or text file, `Model.save`, a model extracted from a set). As `save` lays a file out, one number a line 16 spaces in, a 1,000-term covariance matrix of full-precision doubles is about 38 MiB (39.8 MB), not the 25 MB first estimated, and the ceiling is near 1,290 terms. Writing a matrix row a line would shrink it by some 40%, a change of `save`'s layout (§9) left for later. Settled 2026-12-18 (third review, #62): a text file gets the same bytes, written to its binary buffer, whatever its encoding and newlines (§9). |
| Nesting depth | 64 arrays and objects, the root counting as 1 | A valid model reaches about 10; open annotations (`search`, `fit.params`) get room. Deeper input is refused before anything recurses into it, so it is a `ValidationError`, never a `RecursionError`; `canonical()` and `identity()` apply the same cap to their argument. Settled 2026-12-18 (third review, #63): the constructors count from where their value sits in the file, a model entry (`Model(...)`, `Model.from_dict`) at 3 and the set block (`ModelSet(set=...)`) at 2, so they refuse what `save` would write into a file `load` refuses. |
| `draws` | 1,000,000 | Ten times the 100,000 draws that §12 compares quadrature with; memory grows with draws × horizons × scenarios. In the schema as `maximum`. |
| Values a check's rescoring allocates at once | 4,000,000 | Settled 2026-12-17 (Stage 15, review, #42) for simulation, and 2026-12-18 (third review, #65, #66) for every product, `_limits.MAX_RESCORED`. Rescoring a check (§8.6) builds arrays whose two sides both come from the file, which bounds only their sum: the term matrix, rows (or periods) × terms; a `simulation`'s draws × periods, `standard_normal((draws, H))` taken through the chain's inverse at about 36 bytes a value at the peak, 140 MiB here, where a 4 KB check of 1,000 periods at the most draws needed some 30 GiB; a Box-Cox smearing's residuals × periods; the quadrature's 40 nodes × periods; and periods × periods for a `closed_form` or `quadrature` target with two or more differences, whose spread goes through the H × H linear part (one difference is a cumulative sum, §8.4). The largest is compared with the limit. The adapters' check is 4 periods at 2,000 draws, and 4 periods at the most draws reach the limit. H is the check's periods as `predict` counts them: the series the terms read, or every column when they read none. A check past it is refused at `.../checks/<k>/input` before anything is built, by every way in, naming the product and the limit. A 104 KB smearing check of 8,000 residuals and periods took 7.4 s and 2.1 GiB, and 10,000 const terms by 10,000 rows 812 MiB. |
| Problems a `ValidationError` keeps | 100, then one closing problem | Settled 2026-12-18 (third review, #67), `_limits.MAX_PROBLEMS`. An invalid file can hold millions of problems (1,000,000 bad items made a 71-million-character message, 744 MiB, 29 s); the error keeps the first 100 in the order found, then `("", "and <k> more problems")`, whichever way in. The reader still visits every value, so the time is linear in the file; the bookkeeping that asks "has this part a problem?" indexes the problems by every prefix of their pointers once (`_schema.Found`), where it scanned them once per model and route (400 models took 126 s). |
| Models in a file | 1,000 | Finalists and segments (D7) are tens to hundreds. In the schema as `maxItems`; `ModelSet` applies it too. |
| Key columns of a segmented set, `set.by` | 64 | Settled 2026-12-17 (Stage 15, review, #52). A segment is named by a few columns (a region, a band), and every route's key holds all of them, so a longer `by` is not a routing but a file built to be slow. In the schema as `maxItems`, so every way in refuses it at `/set/by`. `uniqueItems` groups the items by their JSON value and the key checks look columns up in a set, so both are linear in the columns; they were quadratic (16,000 columns took 32 s). |

Strict parsing refuses, besides duplicate keys and `NaN`, `Infinity` and
`-Infinity`: a number that overflows binary64 (`1e400`, which Python
reads as infinity); an integer of magnitude 2^53 or more anywhere in the
file, as in `spec` (§7.1), so readers in other languages read the same
values; bytes that are not UTF-8, and a byte order mark; a string or key
with an unpaired surrogate (`"\ud800"`). A problem found while parsing
is reported alone with the other parsing problems, before the schema runs.

The checks a JSON Schema cannot state are made by `dazmodel` after it,
and by any conformant reader: each `id` equals `identity(spec)` (when the
spec and the id pass the schema); model names are unique, and term names
within a spec; the covariance matrix has one row and column per term;
periods are of the model's frequency (§5.4); `set.entries` and
`set.selected` name models of the file (§5.6); each model id appears
once (§5.2); a segmented set's routes and fallback name models of the
file, its keys have exactly the `by` columns, one route per key and one
type per column, every model is routed to, and an integer key is below
2^53 in magnitude, written as an integer or as an integral float (§5.6);
and, last, each check rescores (§8.6). `dazmodel`'s validator is
its own interpreter of the subset of JSON Schema 2020-12 the schema uses;
`jsonschema` is only its test oracle.

Settled 2026-12-18 (review's suggestions):

- **An integral float key of 2^53 or more** (`1e300`,
  `9007199254740992.0`) is refused at `/set/routes/<k>/key/<column>`
  (#55 item 2): the schema's `integer` takes integral floats, so the
  token rule above did not reach it, and a reader with 64-bit integer
  keys cannot hold it. 2^53 − 1 loads; conformance cases pin both sides.
- **A text file is read as its bytes** (#71): `load` of a file opened in
  text mode reads its binary buffer, so the size limit counts bytes and
  the parser decodes UTF-8 itself, whatever the file's encoding and
  newline settings; a `StringIO`, which has no buffer, is its text
  encoded as UTF-8.
- **`_limits.VARIANCE`**, 1e-12, is the relative rounding a prediction
  variance may carry below 0 (§8.5). It is a tolerance, not a limit, and
  is tested on both sides of it.
- **Every way in gives one verdict** (#81 item 1): `ModelSet.from_dict`,
  `load` of a path, of bytes and of a text file agree on every generated
  file and its byte edits.

## 8. Scoring semantics

`predict` follows `dazflow`'s forecast step (design §7.7, D41) for the
time-series forms, with the changes of §8.4 and §8.5.

### 8.1 Inputs

Without a time layer, `data` is a frame or mapping of columns, one row
per observation; each `series` term reads its column, transformed by its
chain.

With a time layer, `data` maps scenario names to frames (or mappings of
arrays) of each driver's path in levels for the periods after the
origin, indexed by period. Each driver is transformed by its chain and
shifted by its lag; values before the origin come from `state.anchor`,
or from `history` when the caller passes it, which must agree with the
anchor where they overlap. A missing input, a non-finite value or a
period gap is an `InputError` naming the series and period. Values
outside `inputs.range` are scored and listed in `Prediction.notes`.

Settled 2026-12-17 (Stage 4): without a time layer each row is scored on
its own, so a term's chain is stateless (`log`, `logit`, `boxcox`), its
lag is 0 and the target has no chain; the reader refuses anything else
(§5.3). A difference or a lag would read the row above, so the
prediction would depend on how the rows are ordered and a one-row
`check` could never be rescored.

Settled 2026-12-17 (Stage 5), with a time layer:

- **`data`** maps scenario names (strings) to a frame or a mapping of
  driver names to arrays, in levels. A mapping's arrays are positional:
  the first value is the period after the origin. A frame is read by its
  index, a `PeriodIndex` or labels that print as periods of
  `time.frequency`, which must be consecutive and start at the period
  after the origin; a label that is not such a period, a repeated or
  missing period and a wrong start are `InputError`s naming the period.
  The scenario's columns have one length; columns the terms do not read
  are not looked at. A frame or a flat mapping of columns passed as
  `data` is a `TypeError` that says to write `{"base": columns}`; no
  scenario, or a scenario with no period, is an `InputError`. Every error
  inside a scenario starts with `scenario '<name>': ` and keeps its
  series and period. A gap is in a frame's index, which its columns
  share, so that error names the period and the scenario, and its
  `series` is `None`.
- **`history`** is `None`, a mapping of series to levels up to the
  origin (oldest first, ending at the origin, of any length) or a frame
  whose consecutive periods end at the origin. Where it and
  `state.anchor` both give a level they agree to a relative 1e-12
  (`_inputs.AGREEMENT`: |a − h| ≤ 1e-12 · max(|a|, |h|)), else an
  `InputError` naming the series and the earliest period that differs; a
  level recomputed or read back from text differs in its last bits, a
  larger difference is another series. The longer of the two is used.
  A series with fewer levels than its chain and lag read is an
  `InputError` naming it, the origin and what reads them. `history`
  given to a model without a time layer is an `InputError`.
- **Out of range.** A value outside `inputs.<series>.range` is scored
  and gives one note per series (and scenario): `scenario 'adverse':
  unemployment is outside its fitted range [3.4, 7.0] at 2 periods,
  first at 2026Q4 (7.6)`. Without a time layer the note counts rows and
  names the first one's position.

Settled 2026-12-17 (Stage 15, review):

- **A masked entry is missing** (#43). A NumPy masked array, in `data`,
  a scenario, `history` or a chain's own input (§6), is read with each
  masked entry as NaN, so it is refused as any missing value is, naming
  its series and row or period; `np.asarray` would drop the mask and
  score the data under it, often a sentinel such as −999. Reason: masked
  arrays are NumPy's missing values, the package's one dependency, and
  pandas' missing values are already refused.
- **A history level that is not finite** is refused where the anchor
  has a level too (#49, item 7), naming the series and period: NaN agreed
  with nothing and an infinity with every level (|a − ∞| ≤ 1e-12 · ∞), so
  an infinite level was taken as agreeing.

Settled 2026-12-18 (review's suggestions, #74, #49, #75):

- **A boolean column is a 0/1 indicator** (#74), in `data`, a scenario
  and `history`: `True` is 1 and `False` is 0, as statsmodels and
  scikit-learn read the column the model was fitted on (`get_dummies`
  writes booleans). A JSON `true` in a file stays refused (§7.3): the
  file states numbers. Reason: refusing it made every model fitted on
  dummies unscorable on the frame it was fitted from.
- **An empty mapping is one row, or one period** (#49 item 7): a model
  whose terms read no series scores `predict({})` once, and `{"s": {}}`
  once per scenario. Reason: an intercept-only model's check stores
  `{"input": {}}`, which the adapters write, and a refusal would make it
  unloadable.
- **History adds levels before the anchor, never replaces them** (#49
  item 7): where both give a level, they must agree (above) and the
  anchor's is used; `history` only adds earlier levels. Reason: a
  forecast then never depends on the last bits of a history that agrees,
  so §8.6's "a history could not change the result" holds exactly.
- **A scenario that runs past 9999** (the last period a label names,
  `_periods.LAST`) is an `InputError` naming the scenario and that
  period, for a mapping as for a frame (#49 item 7).
- **MultiIndex columns** are refused with a message that says to flatten
  them (#75 item 3), in `data`, a scenario, `history` and a segmented
  set's keys: a series is named by one string.
- **An integer past 64 bits** in a column, which NumPy holds only as an
  object, is an `InputError` that names it and says to give floats (#75
  item 9).

### 8.2 The linear predictor and the link

η = Σ estimate × term value, with the constant and trend as terms.
`predict` returns the mean response g⁻¹(η): a probability under a logit
link, a rate under a log link; `what="link"` returns η.

For AR errors (0.2), the error at the origin decays by the AR
coefficients at each step, and SARIMAX's intercept is a term of the
error process, not of the regression; both are pinned by conformance
cases taken from statsmodels.

Settled 2026-12-17 (Stage 4): a `const` term's value is 1 and a
`series` term's is its column through its chain; η is the product of
that matrix, terms in `spec` order, with the estimates. g⁻¹ is
1 / (1 + exp(−η)) for `logit` and exp(η) for `log`, as statsmodels'
links compute them. `what="link"` returns η with its intervals on the
link scale. A model with `errors` is read but raises `UnsupportedError`
from `predict` until 0.2 scores it. A non-finite η, mean or bound (an
exp that overflows) is an `InputError` naming the row's position.

Settled 2026-12-17 (Stage 5), with a time layer, as `dazflow`'s
`Design.future` builds its term matrix: a `trend` term's value at period
p is p − start + 1, counted in periods (1 at its start); a `series` term
reads its levels up to the origin (§8.1) then the scenario's path,
through its chain, and its value at p is the chain's at p − lag. A
non-finite value is an `InputError` naming the period.

Settled 2026-12-18 (review's suggestions, #75 item 4, decided): a
finite mean whose bound is not finite (η = 700 under a log link) is
refused, naming the bound and level; with `levels=()` the same row
scores. The default levels are asked for unless the caller says
otherwise, so they decide whether that row comes back: a bound that
overflows is stated, never returned as `inf`.

### 8.3 Anchoring

Horizon h adds to the mean and both bounds, on the model's scale, the
gap (`carry`), gap × (1 − decay)^h (`decay`, `dazflow`'s default, with
decay 0.5), or nothing (`none`).

Settled 2026-12-17 (Stage 5), as `dazflow` does (`adjustment`, then
`back_transform`): h counts from 1 at the period after the origin, and
the anchoring is added to the model-scale mean before it goes back to
the target's levels, so under a nonlinear chain it moves the centre of
the normal variable of §8.4, not the levels.

### 8.4 Back to the target's levels

The target's chain is inverted with the anchor. In every case below
except `growth`, the level at horizon h is a monotone function of one
normal variable: the model-scale mean cumulated through the chain's
linear part, with sd from the horizons' variances summed, errors
independent across horizons (as `dazflow`'s linear rule). So bounds are
exact inverses of the normal bounds, and the mean is an expectation
computed without randomness:

| Target chain | Mean | Intervals |
| --- | --- | --- |
| None, `diff`, `seasonal_diff` | Inverse of the mean | Linear: summed variances through the chain |
| `log` without a lag | Smearing factor (Duan, 1983), one stored number | Bounds inverted |
| `boxcox` without a lag | Smearing over stored residuals | Bounds inverted |
| `log` or `logdiff` with differences | Closed form: exp(μ + σ²/2) | Bounds inverted |
| `logit` or `boxcox`, with or without differences | Gauss-Hermite quadrature, 40 nodes | Bounds inverted |
| `growth` | Mean of simulated paths, stored `draws` and `seed` | Quantiles of the simulated paths |

Mean reversion (`time.reversion`, a level and a number of periods) is
applied last, on the target's scale, as in `dazflow`. Only `growth`
targets use `numpy.random.default_rng(seed)`, with the same draws for
every scenario in the draw order documented with the schema.

Quadrature agrees with 100,000 of `dazflow`'s simulated draws within
their Monte Carlo error. It replaces simulation because simulation made
point forecasts depend on the seed and, through `dazflow`'s reading of
the sd from the widest interval, on the requested levels, and because a
reader in another language cannot reproduce NumPy's random stream (D12).

Settled 2026-12-17 (Stage 5). Where the table left a number open,
`dazmodel` does what `dazflow` does; each point is tested against it.

- **The table as a rule** (`_corrections.assigned`, which the reader
  applies, §5.3). Write `logdiff(lag=k)` as `log` then `diff(lag=k)`.
  A chain is a *head* of at most one of `log`, `logit`, `boxcox`
  followed by a *tail* of `diff` and `seasonal_diff`, or it contains a
  `growth`. No head: `none`. `log` alone: `smearing` by a factor. `log`
  and a tail (so a lone `logdiff`): `closed_form`. `boxcox` alone:
  `smearing` over residuals. `boxcox` and a tail, and `logit` with or
  without one: `quadrature`. A `growth` anywhere: `simulation`. Any other
  chain is refused at load.
- **The normal variable.** z_h is the anchored model-scale mean at
  horizon h (§8.3) and σ_h its standard error, sqrt(x_h′Σx_h + s²)
  (§8.5), kept as computed and never read back from an interval (D12).
  The centre c_h is z cumulated through the tail from the anchor's last
  levels taken through the head; the spread is
  S_h = sqrt(Σ_j L_hj² σ_j²), L the tail's linear part (its inverse
  applied to unit impulses with a zero history): errors are independent
  across horizons, as in `dazflow`'s linear rule. Settled 2026-12-18
  (third review, #65): through one difference of lag k, L_hj is 1 where
  h − j is a multiple of k, so S_h² = σ_h² + S_{h−k}², a cumulative sum
  over each class of horizons, O(H); it equals the matrix form to a
  relative 1e-15 up to 200 periods and every conformance number. Two or
  more differences have no such exact recursion without cancellation, so
  they keep the H × H form, and §7.3 bounds H² for a check. The bounds are
  head⁻¹(c ∓ q·S), q the quantile of `uncertainty.dist` (§8.5); a bound
  outside the head's domain is an `InputError`, as in `dazflow`. The
  means below integrate over a normal variable, and `simulation` draws
  standard normals, whatever `dist` is, as `dazflow` draws them: `dist`
  sets only the quantile of the bounds.
- **Smearing.** A `log` target's mean is exp(c)·f, with f the stored
  factor: adapters store Duan's f = mean(exp(e)) over the fit's
  model-scale residuals e. A `boxcox` target's mean is
  mean over e of boxcox⁻¹(c + e), the stored residuals being the fit's
  model-scale residuals, as `dazflow` smears. Neither uses S, so they
  need no `uncertainty` unless intervals are asked for.
- **Closed form.** exp(c + S²/2), the lognormal mean.
- **Quadrature.** Σ_i v_i g(c + S·t_i), g the head's inverse and
  (t_i, v_i) the 40 nodes and weights of the probabilists' Gauss-Hermite
  rule (E f(Z) for a standard normal Z), stored as constants correctly
  rounded from 80-digit values. They equal NumPy's `hermgauss(40)`
  scaled by √2 and 1/√π to 1e-15 and 1e-13, and integrate the normal
  moments up to degree 79. Against `scipy.integrate.quad` the `logit`
  mean is within a relative 2e-15 for S ≤ 1, 1.4e-10 at S = 1.5 and
  4.4e-8 at S = 2 (with S = 2, a 50% rate's band of two standard
  errors runs from 2% to 98%); conformance cases at 1e-12 stay
  within S ≤ 1. A `boxcox(lmbda)` level
  exists only where lmbda·u + 1 > 0, and the integrand is not smooth at
  that edge, so the mean is within 1e-15 of `quad` over the domain when
  the edge is 10 S or more from the centre (lmbda 0.3, 0.7, −0.3, −0.5)
  and loses digits nearer (1.2e-9 at 8 S for lmbda −0.3). The outermost
  nodes lie 11.45 S from the centre. Nodes past the edge: for
  lmbda > 0 the level tends to 0 there, so they count as 0 and the
  prediction carries a note naming the series and period (settled
  2026-12-18, third review, #70: whatever the centre, which may itself be
  past the edge; the rule is then within 0.6% of the integral over the
  domain at a spread of 1 S from the edge, and 3e-5 at 2 S inside); for
  lmbda < 0 the level has a pole at the edge and the mean does not
  exist, an `InputError` naming the series and the first such period.
- **The draw order of `simulation`**, `dazflow`'s `_simulate`: for each
  scenario a new generator,
  `eps = numpy.random.default_rng(seed).standard_normal((draws, H))`,
  H the scenario's number of periods, so every scenario of the same
  length gets the same draws. Row d is path d on the model's scale,
  z + σ ⊙ eps[d] (σ per horizon, not cumulated: the chain's inverse
  cumulates), taken through the whole target chain's inverse with the
  anchor. The mean is the mean of the paths; the bounds at a level are
  `numpy.quantile(paths, [(1 − level)/2, (1 + level)/2], axis=0)`, NumPy's
  default linear method. The mean depends on `seed` and `draws`, never on
  `levels` or the global random state. `dazflow` reads σ from the widest
  interval, so its forecast equals this one when its intervals encode σ
  exactly; the tests give it one that does.
  Settled 2026-12-18 (review's suggestions, #75 item 5, decided): since
  the draws are `(draws, H)` in row order, a scenario's length decides
  which numbers each horizon gets, so the horizon-1 mean of a 2-period
  scenario differs from a 4-period one's by its Monte Carlo error
  (0.032538 against 0.032528). It is `dazflow`'s order, and the mean
  depends only on `seed`, `draws` and the scenario.
- **No uncertainty.** `none` and `smearing` score without
  `uncertainty`; the other three need it (§5.3). `what="link"` returns
  z with bounds z ∓ q·σ, horizon by horizon, on the model's scale.
- Mean reversion and AR errors are not scored yet: a file
  with `errors` raises `UnsupportedError` from `predict` (§8.2), and
  `reversion` is refused at load as newer (§5.3).

### 8.5 Intervals

Half-widths on the model's scale combine parameter uncertainty, x′Σx
with Σ the stored covariance, and the residual variance, with the
quantile of `uncertainty.dist`: Student t with `df` degrees of freedom
for `nonrobust` covariance, the normal for `HC*` and `HAC`, as
statsmodels' `get_prediction` does. The t quantile is computed in pure
Python (D13); scipy is the test oracle. The standard error is stored,
never read back from an interval, so the mean never depends on `levels`.

A model with `uncertainty: null`, as every scikit-learn model is, has no
intervals: asking for `levels` raises `InputError`, and the default
prediction has `lower` and `upper` as `None`.

Settled 2026-12-17 (Stage 4), from what statsmodels' `get_prediction`
does, which the oracle tests reproduce to 1e-10. The design said "x′Σx
plus residual variance" without saying when the residual variance is
there, and statsmodels returns a different interval for OLS (both, with
`summary_frame`'s `obs_ci_*` for a new observation) and for a GLM (only
`mean_ci_*`, the interval of the mean, whose `var_resid` it never uses):

- **Under an identity link**, the bounds are η ± q·sqrt(x′Σx + s²),
  with s the stored `residual_sd`. With `residual_sd` stored (OLS, WLS
  and GLS write sqrt of `mse_resid`, statsmodels' `scale`) this is the
  interval for a new observation, `conf_int(obs=True)`; without it (a
  Gaussian GLM, which has no `mse_resid`) it is the interval of the
  mean. A WLS observation interval is the one at unit weight: the format
  has no weights for new rows.
- **Under a `logit` or `log` link**, the bounds are those of the mean:
  η ± q·sqrt(x′Σx) on the link scale, mapped through g⁻¹, as a GLM's
  `get_prediction` does by default (`method="endpoint"`). `residual_sd`,
  if stored, is not used: no residual variance is normal on the link
  scale.
- **q** is the two-sided quantile at the level, `ppf(1 − (1 − level)/2)`,
  of Student t with `df` when `dist` is `t` and of the normal otherwise:
  `dist` records statsmodels' `use_t`, so a GLM fitted with
  `use_t=True` gets t. `family` does not change the interval.
- **Levels** are numbers strictly between 0 and 1, none repeated; `None`
  gives 0.8 and 0.95 (`dazflow`'s forecast default) for a model with
  uncertainty and none for one without, and `()` gives none. A row whose
  x′Σx + s² is negative (a covariance that is not positive
  semi-definite, which the reader does not check) is an `InputError`
  naming its position.
- **The t quantile** (D13) is Newton's method on the t tail, written as
  a regularized incomplete beta function evaluated by its continued
  fraction, below 2,000 degrees of freedom, and the four-term expansion
  in 1/df around the normal quantile (Abramowitz and Stegun 26.7.5) from
  there, where its error is below 1e-15; the normal quantile is the
  standard library's `NormalDist().inv_cdf`. Both equal scipy to a
  relative 1e-12 over levels 0.5 to 0.999 and df 1 to 10^6.

Settled 2026-12-18 (review's suggestions, #49, #73, #75):

- **A variance negative only by rounding is the residual variance** (#49
  item 1): where x′Σx is negative but no further below 0 than
  `_limits.VARIANCE` (1e-12) × |x|′|Σ||x|, the rounding x′Σx can carry, it
  is taken as 0. A larger negative is refused as above, naming the row's
  position, or the scenario and period with a time layer. Reason: §5.3's
  fitted covariances are semi-definite only up to rounding, and a
  collinear direction gave −5.7e-22 on a positive definite matrix.
- **Levels** are binary64 numbers (#75 item 7): a 0-d array is one
  level; a `float32` level is refused, naming what it is as a double,
  since its column would be named `0.949999988079071`; a level whose
  quantile, at 1 − (1 − level)/2, rounds to 1 is refused as too close to
  1 (#49 item 7). Every refusal is an `InputError`.
- **`Prediction(...)`** checks what it is given (#73): levels as above,
  and an index with one label per row; it cannot be deleted from (#75
  item 6). Settled 2026-12-18 (#87): `model=None` too, a sequence of one
  model name per row, each a string (a `str` subclass kept as its value,
  as `scenario` is), else an `InputError`; a string itself is refused.
- **The t quantile below 1 degree of freedom** (#49 item 4) uses the
  tail's logarithmic form once t/sqrt(df) passes 1e100, where t² would
  overflow, and is infinite where the quantile passes the largest
  double (below about 0.003 df at the default levels); an infinite bound
  is then refused as above. mpmath is its oracle there, scipy being
  wrong below about 0.05 df. The schema's `df > 0` is kept.

### 8.6 Checks

`checks` are input and output pairs computed by the producer, PMML's
`ModelVerification` in JSON. `load` rescores them (to 1e-10) and refuses
a model that fails, so any reader proves on the model it deploys that it
scores it as the producer did. Adapters write them (§10.1); a hand-built
model may have none.

Settled 2026-12-17 (Stage 6):

- **What a check holds.** Without a time layer, `input` is `predict`'s
  `data` as a mapping: each series the terms read to a number (one row)
  or an array of numbers (one per row), and `mean` is a number or an
  array with one value per row. With a time layer, `input` is **one
  scenario** in §8.1's mapping form, each driver to its levels for the
  periods after the origin, in order; several scenarios are several
  checks. The schema types `input`'s values as numbers or arrays of
  numbers.
- **History is the file's `state`.** A time-series check carries no
  history: it is rescored from the model's own `state.anchor` and
  `state.gap`, so the file alone proves it. The anchor holds every level
  the chains and lags read, and a longer `history` must agree with it
  (§8.1), so a history could not change the result. A time-series
  check's `origin` is therefore required (by the schema) and must be
  `state.origin` (by the reader, at `.../checks/<k>/origin`): a check of
  another origin was computed from a state the file no longer holds, so
  re-anchoring (§5.4, D25) drops the checks. Without a time layer
  rows assume no state, and the schema refuses an `origin`.
- **Rescoring.** Every way in (`load`, `from_dict`, the constructors)
  rescores each check of a model that has no other problem, after the
  schema and the checks of §7.3: `predict(input, levels=())` (with a time
  layer, the one scenario), compared value by value with `mean`, to
  |rescored − stored| ≤ 1e-10 · max(1, |stored|) (`_limits.CHECK`):
  absolute below 1, relative above. The stored number is the producer's
  double exactly, written in shortest round-trip form, so the two differ
  only by another machine's last bits, which this covers at any scale.
  A failure is one problem per check, at `.../checks/<k>/mean` (or
  `.../mean/<j>`, the first value that differs), naming the model and
  both values; input `predict` refuses is a problem at
  `.../checks/<k>/input` with `predict`'s message; a `mean` of another
  length than the rows is one at `.../checks/<k>/mean`. Only the mean
  is checked: intervals follow from the stored covariance by §8.5.
  A `simulation` check is rescored with the stored `draws` and `seed`, so
  in NumPy's stream (§8.4); a reader without it can verify the other
  corrections only. One whose `draws` × periods passes §7.3's limit is
  refused at `.../checks/<k>/input` without being rescored (2026-12-17,
  #42).
- **AR errors.** A model with `spec.errors` that has checks is refused at
  `.../checks` as needing a newer `dazmodel`, since 0.1 does not score AR
  errors (§4): a file that loads has had its checks rescored, so 0.1
  cannot load checks it cannot rescore. Without checks such a model
  loads, and `predict` refuses it (§9).
- The examples of §11 and `tests/files/` store the exact means (`churn`'s
  0.1783 became 0.1782864981307029), as a producer would write them.

### 8.7 Segmented sets

Settled 2026-12-17 (Stage 14), `ModelSet.predict(data, *, levels=None,
history=None, what="mean")` on a segmented set (§5.6, D17):

- **Inputs.** `data` is a frame or a mapping of columns, one row per
  observation, as for a model without a time layer (§8.1). The `by`
  columns are read as they are, not as numbers, and give the rows; a
  missing key column, or key columns of different lengths, is an
  `InputError` naming it. A key column may also be a model's input.
  Settled 2026-12-17 (Stage 15, review, #51): a mapping's columns are
  arrays whatever their array type, as `Model.predict` reads them: a
  pandas Series, Index or array (`StringArray`, `IntegerArray`,
  `Categorical`, the `values` of a string column in pandas 3) through its
  own `to_numpy` and `take`, anything else through `np.asarray`; only a
  string, a number, None or a 0-d array is one row. Before, such a column
  was taken for one value, so a one-row mapping went to the fallback.
- **Routing.** A row's key is its values in the `by` columns, matched as
  §5.6 says; the route of that key gives its model, and a row no route
  takes goes to the fallback. Each route's rows, in `data`'s order, are
  scored by one call of that model's `predict` on those rows alone (a
  frame's rows by position, a mapping's columns at those positions), all
  the rows no route takes by one call of the fallback's, and the results
  are put back in `data`'s order; a model on two routes is called once
  for each. A model that gets no row is not called and reads no column.
  Reason: the prediction is then, number for number, each segment's rows
  scored by its own model, which is also the test oracle (bit for bit
  only for the same calls: a product's last bit may depend on how many
  rows it takes at once); every rule of §8 holds row by row.
- **Rows without a route.** Without a fallback, any row whose key has no
  route (a missing value included) is an `InputError` before any model
  scores, naming up to five unmatched keys with their row counts and
  first positions (`segment = 'corporate' (2 rows, first at position
  4)`, `segment missing (1 row, at position 7)`); its `series` is the key
  column when `by` has one, else None. With a fallback, the fallback
  model scores them and the prediction's last note names the same keys.
- **Levels** are the set's: None gives 0.8 and 0.95 when every model has
  `uncertainty`, and no intervals when one has none; `levels` asked of a
  set with a model without uncertainty is an `InputError` naming it.
  Reason: one `Prediction` has one set of levels, and a default that
  followed the rows a call happens to route would change the result's
  shape with the data. `what` is as for one model, row by row; `history`
  is an `InputError`, as for a model without a time layer; a model with
  AR errors is an `UnsupportedError` whatever rows come.
- **Errors and notes** of a model are prefixed with the model and its
  route, `model 'sme' (segment = 'sme'): `, or `model 'pooled'
  (fallback): `, and name positions in `data`, not in the route's rows.
  The notes follow the routes' order, then the fallback's.
  Settled 2026-12-18 (review's suggestions, #55 item 8, decided): when
  rows of two routes are both refused, the error raised is the first
  route's in `set.routes` order, which may name a later row than the
  other's. Each message is right, and the order is the one the notes
  follow.
- **Column lengths** (#55 item 5): a mapping's columns are checked
  against the key columns' length before any row is routed, so a column
  no called model reads (or a call with no row) is refused as
  `Model.predict` refuses it, naming both columns.
- The prediction's `origin`, `scenario` and `period` are None; a frame's
  index is kept, so `frame()` is indexed like `data`.
- **The model of each row.** Settled 2026-12-18 (#87, D21):
  `Prediction.model` is a tuple of model names, one per row, in
  `data`'s order: the name of the route's model, or the fallback's for a
  row no route takes. It is None for every other prediction (`Model.predict`,
  a set of another kind, `ms[name].predict` on a segmented set). One name
  per output row: a segmented set has no time-series member (D17), so
  today a time-series prediction's `model` is None; should one come, its
  rows are its scenarios' periods (§9), and each gets a name. `frame()`
  and `to_dict()` carry it (§9). Reason: with a fallback, the numbers
  alone do not say which rows a segment's model scored, and the notes
  name keys, not rows; a name is what `show` and `ms[name]` use, and it is
  unique in a set, where an id may serve several routes alike.

### 8.8 Model terms

Settled 2026-12-30 (D26). The value of a `model` term is the mean (§8.2,
§8.4: the response, in levels) that the model it names predicts for the
same row, or the same scenario and period, from that model's own `state`.
It enters η as a series would, times its `estimate`; this model's link and
anchoring then apply as to any other.

- `data` needs every series this model or a model it reads needs, and the
  columns agree in length across all of them. `history` goes to each.
- `what="link"` gives this model's η; the models it reads still give
  their means.
- No intervals (§5.3): `levels` other than `()` is refused, as for any
  model without uncertainty.
- An error or a note from a model it reads names that model first.
- A check (§8.6) is rescored through the models read. What they allocate
  on its input is summed and held to §7.3's limit, so a small file cannot
  ask for the work of a thousand models at once. One that reads a model
  with AR errors cannot be rescored, so it is refused as theirs are.

## 9. API

```python
ms = dm.load("models.json")       # ModelSet; schema, ids and checks verified
ms.names                          # ('default_rate', 'churn')
m = ms["default_rate"]            # also ms[0], ms["sha256:28a8"]; len, in, iteration
fc = m.predict(scenarios)         # Prediction
fc.mean, fc.lower, fc.upper       # arrays; bounds None without uncertainty
fc.frame()                        # pandas, imported here only

ms.default                        # the only model, else the selected one
ms.predict(data)                  # ms.default.predict(data), else AmbiguousModelError
ms.select("default_rate", reviewer="pb", reason="signs as expected")
ms.save("models.json")
m.save("default_rate.json")       # a file of one model, same id

dm.ModelSet([dm.from_statsmodels(res, data=df, terms=t),
             dm.from_sklearn(clf, name="churn")]).save("models.json")
```

- `load(path_or_file) -> ModelSet`. Validation is part of loading; a
  file that loads is valid.
- `ModelSet(models=(), *, set=None)`: a read-only sequence of `Model`,
  indexable by position, name or id (a unique id prefix is enough);
  `names`, `default`, `predict`, `select`, `add`, `table` (one row per
  model: name, id, estimator, terms, fit statistics), `estimates` (one
  row per model and term), `save`, `to_dict`. `add` and `select` return a new `ModelSet`.
- `Model` (frozen): `id`, `name`, `spec`, `state`, `inputs`,
  `coefficients` (name to estimate), `estimates(level=0.95)` (the
  coefficient table, settled below), `predict(data, *, levels=None,
  history=None, what="mean")`, `reanchor(history, *, origin=None)` (a new
  `state`, the same id, §5.4, D25), `equation()` (text and LaTeX), `save`,
  `to_dict`, `from_dict`.
  Settled 2026-12-30 (D26): `Model(..., members=())` and
  `Model.from_dict(entry, members=())` take the models the `model` terms
  read, any iterable of them, a `ModelSet` included; one the terms do not
  name is ignored and one missing is a `ValidationError`, so a `Model`
  always scores. `Model.members` gives them, and they count in equality,
  as another `state` of theirs predicts otherwise. In a `ModelSet` the
  members are the set's own models. `ms.default` is, when none is
  selected, also the only model no other reads, so a saved model with
  model terms predicts as it stands. `equation()` writes such a term
  `model(<term name>)`, a hat in LaTeX.
- `Prediction`: `mean`, `lower`, `upper` (per level), `levels`,
  `origin`, `notes`, `model` (a segmented set's, §8.7), `frame()`,
  `to_dict()`.
- `identity(spec_or_model) -> str`, `canonical(obj) -> bytes`,
  `parse_chain(text) -> Chain` (a tuple; settled below).
- Errors: `DazmodelError`, with `ValidationError` (every problem, by
  JSON pointer), `UnsupportedError` (an adapter's unsupported class or a
  newer schema feature), `InputError`, `AmbiguousModelError`.
  Settled 2026-12-16 (Stage 1), so callers can catch the builtin they
  already expect: `ValidationError` and `InputError` are also
  `ValueError`s and `AmbiguousModelError` a `LookupError`;
  `UnsupportedError` is only a `DazmodelError`. `ValidationError.problems`
  is a tuple of `(pointer, message)` pairs, at least one, and its message
  lists them, `(root)` for the pointer `""`.
  Settled 2026-12-16 (Stage 2): a file of a later major version raises
  `UnsupportedError`; a newer key inside `spec` or `state` is one of the
  `ValidationError`'s problems (§7.2).
  Settled 2026-12-16 (Stage 3), so a caller can tell which value failed
  without reading the message: `InputError(message, *, series=None,
  period=None)` keeps both as attributes, through pickling too.
  Settled 2026-12-18 (third review, #67, #68): `ValidationError` keeps
  at most 100 problems and counts the rest in one closing
  `("", "and <k> more problems")` (§7.3), and every error survives
  pickling with its message and attributes, so a refusal crosses a
  process pool as itself.
- Settled 2026-12-16 (Stage 3): `parse_chain(text)` returns a `Chain`, a
  tuple of `Operation`s (§6), rather than a `list`, so a chain is as
  immutable as the `spec` it goes into; it is still a sequence of mappings
  equal to the file's objects. `Chain` and `Operation` are exported.
- Settled 2026-12-16 (Stage 2), the container without prediction:
  `Model(name, spec, state=None, *, inputs=None, fit=None,
  provenance=None, card=None, checks=None)` validates and copies its
  parts and computes `id`; `Model.from_dict(entry)` takes a file's entry,
  whose `id` must match. A `Model` exposes `name`, `id`, `spec`, `state`
  (or `None`), `inputs`, `fit`, `provenance`, `card`, `checks` (each `None`
  when absent) and `annotations` (every annotation key, unknown ones
  included), as read-only mappings with tuples for arrays; `to_dict()`
  gives plain JSON back. `ModelSet(models=(), *, set=None)` holds `Model`s
  with distinct names and an optional, validated `set`, read as `ms.set`;
  `ModelSet.from_dict(doc)` takes a whole file. Both are immutable,
  compare equal when their canonical forms are (so `1` equals `1.0`, `true`
  is not `1`), hash, pickle and copy. Every way in (`load`, `from_dict`,
  the constructors) applies the same checks; pointers are into what was
  passed. An empty `ModelSet` exists but does not save.

- Settled 2026-12-17 (Stage 4), prediction without a time layer:
  `Model.predict(data, *, levels=None, what="mean")`; `history` joins it
  with the time layer (Stage 5). `data` is a pandas DataFrame or a
  mapping of column names to arrays, one row per observation, a scalar
  being one row; columns the terms do not read are not looked at. A
  missing column, a value that is not a finite number, a value outside a
  chain's domain and columns of different lengths are `InputError`s
  naming the series (`InputError.series`; `period` is None, and the
  message names the row's position); `data` of another type is a
  `TypeError` and a `what` other than `"mean"` or `"link"` a
  `ValueError`. `Prediction(mean, *, levels=(), lower=None, upper=None,
  origin=None, notes=(), index=None)` holds read-only float arrays:
  `mean` has one value per row and `lower` and `upper` the shape
  `(len(levels), rows)`, row i at `levels[i]` (as `dazflow` keeps one
  bound per level), or `None` without levels. `origin` is `None` and
  `notes` empty without a time layer (out-of-range notes come with
  Stage 5). `frame()` gives `mean`, then `lower_<level>` and
  `upper_<level>` per level, the level as Python prints it (`lower_0.95`,
  as `dazflow`'s `lower_{level:g}` for every level up to six digits),
  indexed like the input frame; `to_dict()` gives `mean`, `levels`,
  `lower`, `upper`, `origin` and `notes` as plain JSON.

- Settled 2026-12-17 (Stage 5), prediction with a time layer:
  `Model.predict(data, *, levels=None, history=None, what="mean")`,
  `data` and `history` as §8.1 gives them. The rows are each scenario's
  periods after the origin, in order, scenario after scenario (in
  `data`'s order). `Prediction` gains `scenario` and `period`, one label
  per row as tuples of strings (both `None` without a time layer, and
  given together or not at all to the constructor); `origin` is
  `state.origin`. `frame()` starts with the columns `scenario` and
  `period`, on a `RangeIndex`; `to_dict()` adds the keys `scenario` and
  `period` after `notes`. A time-series model scores without pandas when
  its scenarios and history are mappings.
  Settled 2026-12-18 (#87, D21): `Prediction` gains `model`, one model
  name per row for a segmented set's prediction (§8.7), else None. Only
  then does `frame()` have a `model` column, after `scenario` and
  `period` and before `mean` (a label first, as those are, then the
  numbers); `to_dict()` adds the key `model` after `period`, None outside
  a segmented set. Every other prediction's `frame()` is as before.

- Settled 2026-12-17 (Stage 6), the loading interface:
  - **Lookup.** `ms[key]`: an integer is a position (`IndexError` past
    the end), a slice gives a tuple of models, a string that starts with
    `sha256:` is an id prefix and any other string a name (no name starts
    with `sha256:`, §5.2). No model of that name or prefix is a
    `KeyError`; a prefix that matches several models is an
    `AmbiguousModelError` naming them (even the bare `sha256:`); another
    key is a `TypeError`. `key in ms` is true for a `Model` equal to a
    member, a name of the set and a prefix of a member's id.
  - **`ms.id`**, the set id (§5.6), `None` without a `set` block;
    **`ms.names`**, a tuple of the names in file order, as arrays are
    tuples elsewhere (§9, Stage 2).
  - **`ms.default`**: the only model, else the one `set.selected` names,
    else an `AmbiguousModelError` (D15); an empty set raises
    `LookupError`, as it is not ambiguous but empty. **`ms.predict(data,
    *, levels=None, history=None, what="mean")`** is
    `ms.default.predict(...)`, so it returns one `Prediction` or raises.
  - **`ms.select(key, *, reviewer=None, date=None, reason=None)`** takes
    any key indexing takes and returns a new set (§5.6 says what it
    writes); a non-string `reviewer`, `date` or `reason` is a
    `ValidationError` at `/set/selected/...`. **`ms.add(model)`** returns
    a new set with `model` last and the same `set` block, refusing a
    second name or id as the constructor does.
  - **`ms.table()`** is a list of plain dicts, one per model in file
    order: `name`, `id`, `estimator` (`fit.estimator` or `None`), `terms`
    (the term names, a tuple), then every number at the top of any
    model's `fit` (`r2`, `aic`, `deviance`) in the order first seen,
    `None` where a model lacks it. Plain values, so the command line
    prints it without pandas and `pandas.DataFrame(ms.table())` is the
    frame.
  - **Checks** are rescored on the way in (§8.6), by `Model(...)` and
    `Model.from_dict` too: their problems point into the entry
    (`/checks/0/mean`).

`ms.predict` never returns a type that varies with the number of models
(D15). `save` writes deterministically: keys in schema order, numbers in
shortest round-trip form, so saving an unchanged set gives the same
bytes; a hand-edited file loads by its values, not its layout.
Settled 2026-12-16 (Stage 2): "schema order" is the order of
`properties` in the published schema; keys it does not name (series
names, model ids, unknown annotations) follow in code point order, so
the bytes depend on the values only. An integral float in an integer
field (`"lag": 1.0`) is written as an integer. The file is UTF-8 (not
`\u` escapes), indented by two spaces, with a final newline.
Settled 2026-12-17 (Stage 15, review, #46): `save` refuses a file larger
than `load` reads (§7.3) with a `ValidationError` at the root, naming its
size, before anything is written, so a saved file always loads.
Settled 2026-12-18 (third review, #62): a text file gets the same bytes.
When the stream has a binary buffer (any file `open(p, "w")` returns),
`save` flushes the text layer and writes the UTF-8 bytes to the buffer,
whatever the stream's encoding (cp1252, Windows' default) and newline
translation. A text stream without one (a `StringIO`, a custom writer) is
given the text only when it writes those bytes: one whose `encoding`
names another codec, or a `StringIO` opened with `newline="\r\n"` or
`"\r"`, is refused with an `UnsupportedError` before anything is
written; one that says neither is given the text (2026-12-18: nothing
else can be known about it without writing).

The command line covers the same: `dazmodel show models.json` (the
table), `dazmodel validate models.json` and
`dazmodel predict models.json scenarios.csv [--model MODEL]`, where the
CSV is long, with a `scenario` column for time-series models.

- Settled 2026-12-17 (Stage 9), the coefficients and the equation:
  - **`Model.coefficients`** is a read-only mapping of each term's name
    to its estimate as a float, in term order.
  - **`Model.equation(*, latex=False)`** returns the equation as one
    line of text. Each operation is a function of its argument, with its
    parameters, as §6's text form names them:
    `diff(logit(default_rate), lag=1)`. With a time layer the target and
    every series term carry their period, `[t]` or `[t-2]`, and a trend
    is `trend(start=2020Q1)[t]`. A logit or log link puts the link on
    the left, `logit(E[churned])`. Terms are joined with ` + ` and
    ` - `. Products are `estimate*term`. Numbers are in shortest
    round-trip form, so the text reads back to the file's estimates bit
    for bit. §11's models read
    `diff(logit(default_rate), lag=1)[t] = 0.0021 + 0.231*diff(unemployment, lag=1)[t] - 1.874*growth(hpi, lag=4)[t-2]`
    and `logit(E[churned]) = -1.12 - 0.034*tenure`.
  - **`latex=True`** gives the same equation in LaTeX: `\Delta` and
    `\Delta_{k}` for the differences, `\Delta_{k} \log` for `logdiff`,
    and `\log`, `\operatorname{logit}`, `\operatorname{growth}_{k}` and
    `\operatorname{boxcox}_{\lambda}` for the others. Names go in
    `\text{}`, with LaTeX's special characters escaped. Periods are
    subscripts (`_{t-2}`), products are `\,` and exponents are
    `\times 10^{n}`.
- Settled 2026-12-18 (#84, D22), the coefficient table from the file
  alone, in statsmodels' vocabulary (`params`, `bse`, `pvalues`,
  `conf_int`) rather than broom's `tidy()`:
  - **`Model.estimates(level=0.95)`** is a list of plain dicts, one per
    term in `spec.terms` order: `term`, `estimate` (a float), `std_error`
    (sqrt of the stored covariance's diagonal, on the input scale,
    §5.3), `statistic` (estimate / std_error), `p_value` (two-sided,
    2 P(T > |statistic|) under `uncertainty.dist`: Student t with `df`,
    or the normal) and `conf_low` and `conf_high` (estimate ±
    q · std_error, q the quantile of §8.5's intervals at `level`). So
    `pandas.DataFrame(m.estimates())` is the frame, and for a statsmodels
    export the columns are its `params`, `bse`, `tvalues`, `pvalues` and
    `conf_int(1 - level)`. `level` is checked as one of `predict`'s levels
    (§8.5, the same `InputError` and message), with or without
    uncertainty. **`ModelSet.estimates(level=0.95)`** is every model's
    rows in file order, with `model` (the name) and `id` first: a long
    table that compares challengers term by term; an empty set gives `[]`
    after checking the level.
  - **A variance of 0** gives `std_error` 0.0, `statistic` and `p_value`
    None and an interval equal to the estimate; **a negative diagonal**
    (positive semi-definiteness is not checked at load, §5.3) gives None
    for `std_error`, `statistic`, `p_value` and both bounds; **no
    `uncertainty`** (every scikit-learn model) gives None for every
    column but `estimate`. Reason: a file that loads and scores should
    not fail to describe itself, and a refusal here would make one bad
    term hide the rest. A statistic past the largest double is infinite,
    its p-value 0.
  - **The tails** are pure Python next to the quantile (D13):
    `normal_sf` is `math.erfc(x/√2)/2`, and the t tail is
    I_x(df/2, 1/2)/2, x = df/(df + t²), by the quantile's continued
    fraction below 1,000 degrees of freedom and, from there, DiDonato and
    Morris's asymptotic expansion for a large and b ≤ 1 (TOMS 708's
    BGRAT) with b = 1/2: Hill's normalising z = (df/2 − 1/4) ln(1 + t²/df)
    and a series in 1/(df/2 − 1/4)² that converges in at most 12 terms
    there. Reason: the fraction converges slowly from about df 1,000 and
    stopping it at a step of 1e-16 left an error of 4e-11 at 10^6
    degrees of freedom (t near √3), while the expansion's error against
    mpmath is about 5e-16 · max(1, z) (1e-15 at t = 3). Both equal
    scipy's `t.sf` to a relative 1e-12 over df 0.1 to 10^7 wherever
    scipy's tail is a normal double, and mpmath where t² overflows (t
    past 1e150), where scipy's does not hold; in the far tail every
    binary64 evaluation carries about z times the rounding of t²/df
    (4e-13 between the two at z near 700), and below the smallest normal
    double (2.2e-308) only an absolute agreement holds; scipy 1.18.1's
    df 1 tail loses digits near t = 0 (1e-9 at t = 1e-8), so the Cauchy
    tail is the oracle there. The quantile is unchanged.
  - **`dazmodel show FILE`** prints, under a model's equation, a blank
    line and its card's fields (#93, D23), `key  value` with the keys
    aligned, in the order `purpose`, `owner`, `limitations` (one line
    each), `approval` (`reviewer, date`) and `review_date`; keys the card
    does not name are not printed, and a model without any of the fields
    prints as before, character for character.
  - **`dazmodel show FILE --estimates`** prints, under each model's
    equation (and its card), a blank line and its table at the level 0.95, indented by
    two spaces and aligned as the models' table is: the columns of
    `Model.estimates` as named there, numbers in `.6g`, None as an empty
    cell. Without `--estimates` the output is as before, character for
    character. A `--level` is not offered (the default is statsmodels'
    `summary()`'s), and nor is a CSV of the table, which
    `ms.estimates()` gives in Python.

- Settled 2026-12-17 (Stage 9), the command line. It is `dazmodel`, a
  console script and `python -m dazmodel`, with `--version`.
  - **Output and exit codes.** Each command writes its result on stdout
    and exits with 0. A `DazmodelError`, a file that cannot be opened,
    or a CSV it refuses (below) writes `dazmodel: error: <message>` on
    stderr and exits with 1; the message is the library's own. A usage
    error exits with 2, as argparse does. Settled 2026-12-17 (Stage 15,
    review, #53), by the coordinator: `predict` writes each of the
    prediction's notes to stderr after the CSV, in `Prediction.notes`'
    order, one `dazmodel: note: <note>` line each, and still exits with
    0; stdout is unchanged. A fallback that scores rows (D17, §8.7) and a
    value outside its fitted range (§8.1) are then seen in a batch job,
    as the library shows them. Whether a note should fail the command (a
    `--strict` flag) is left to the owner.
  - **`show FILE`** prints the number of models and the selected one,
    then `ModelSet.table()` aligned in columns. Ids are cut to 19
    characters, terms are counted and numbers are printed with `.6g`.
    Last, each model's full id and its equation.
  - **`validate FILE`** prints `FILE: valid, N models (names)`.
  - **`predict FILE CSV [--model MODEL]`** scores the default model, or
    the one `--model` names (a name, position or id prefix, as
    `ms[key]` takes it). Settled 2026-12-18 (third review, #72): the
    argument is always text, so it is tried as a name first, then, when
    it is a whole number (`[0-9]+`), as a 0-based position (`--model 0`
    is `ms[0]`), then as an id prefix; a model named `"0"` is found by
    its name before `ms[0]`, since a name is what a file's reader sees
    (`show`). A position past the end is refused naming the count.
    Its output equals `Prediction.frame()` written
    by pandas' `to_csv(index=False)`, character for character: numbers
    in shortest round-trip form, with `\n` line endings. Settled
    2026-12-17 (Stage 12): `\n` on every platform, Windows included,
    where stdout would write `\r\n` (and pandas' default
    `lineterminator`, `os.linesep`, too): the output is the same bytes
    wherever it is made, so two runs diff clean across platforms.
    Settled 2026-12-18 (third review, #64): every command writes UTF-8
    bytes, with `\n`, to the buffers of stdout and stderr, whatever the
    locale (`PYTHONIOENCODING=ascii`, a cp1252 pipe); `show` and
    `validate` too, which kept the platform's line endings before. The
    whole output is encoded before its first byte, so it cannot stop
    half-way, and a failure to encode or write is `dazmodel: error:`
    with exit 1, never a traceback.
  - **The CSV** is UTF-8, a byte order mark allowed, with a header row.
    A time-series model needs a `scenario` column. Its rows are each
    scenario's periods after the origin, in order, and scenarios come in
    their first appearance's order. An optional `period` column is
    checked against those periods. Settled 2026-12-18 (third review,
    #75): a blank line after the header is skipped, as `pandas.read_csv`
    skips it, so a blank line in the middle no longer refuses the file.
    The series the model reads must hold
    decimal numbers; other columns are not looked at. A CSV with no
    header, two columns of one name, a row of the wrong length, a value
    that is not a number or bytes that are not UTF-8 is refused, naming
    its line and column. `--levels` and `--history` are not offered,
    because §9 does not name them: the default levels are used and the
    anchor is the history.
  - **No pandas.** The command line uses the `csv` module and
    `ModelSet.table()`, so it works with NumPy alone.

- Settled 2026-12-17 (Stage 14), segmented sets (§5.6, §8.7, D17):

  ```python
  seg = dm.segmented({"retail": m_retail, "sme": m_sme}, by="segment",
                     fallback=m_pooled)
  seg = dm.segmented({("north", 1): m1, ("south", 1): m2}, by=["region", "band"])
  seg.save("pd.json"); p = dm.load("pd.json").predict(df)  # one Prediction, df's rows
  ```

  - **`segmented(models, *, by, fallback=None) -> ModelSet`.** `models`
    maps each key to its `Model`. With one column (`by="segment"` or
    `["segment"]`) a key is a value or a 1-tuple; with several, a tuple
    of values in `by`'s order. A model may serve several keys and is in
    the file once; the file holds the models in the order they first
    appear, then the fallback if it is new. The set goes through the
    `ModelSet` constructor, so it and `load` refuse alike; a key tuple
    of the wrong length is a problem at `/set/routes/<k>/key`. A
    `models` that is not a mapping, a value or a `fallback` that is not
    a `Model`, and a `by` that is neither a string nor a sequence of
    them are `TypeError`s.
  - **On a segmented set,** `ms.predict` routes (§8.7). `ms.default`
    raises `AmbiguousModelError`, even with one model, since no one model
    scores every row and its `predict` would score past the routes (D15
    holds for the other kinds). `select` is refused at `/set/selected`
    and `add` at the new model's `/models/<n>`, which no route reaches:
    a set with other routes is built again with `segmented`. Lookup,
    `in`, `names`, `table()` (one row per model, as before; the routes
    are `ms.set["routes"]`), `save`, `to_dict`, `from_dict`, equality and
    pickling are as for any set.
  - **The command line.** `dazmodel predict FILE CSV` on a segmented
    file routes the CSV's rows, with no `--model`; `--model MODEL` scores
    every row with that model, as `ms[MODEL].predict` does. A key
    column's cells are read as the routes' values are written: as text
    where they are strings, as numbers where they are integers (a cell
    that is no number is kept as text, and matches nothing); an empty
    cell is missing, as pandas reads it. Settled 2026-12-18 (third
    review, #75 item 10): only an empty cell is missing, in every key
    column; a cell of spaces is the text it holds, in an integer column
    as in a string one, so one rule reads every key cell. Settled
    2026-12-18 (#75 item 2): a cell `NA` is the text `"NA"` here, which
    `pandas.read_csv` reads as missing unless `keep_default_na=False`;
    the command line reads no text as missing but the empty cell, so a
    route keyed `"NA"` (Namibia) is reached from a CSV, and a caller who
    reads the CSV with pandas passes `keep_default_na=False` to route
    alike. In a column a model reads, an
    empty cell is a missing value, refused by the model that scores its
    row (position k is line k + 2), and other text is refused naming its
    line, as for one model. `show` says `segmented by <columns>` in its
    heading and prints the routes after the table, one `key -> model`
    line each, then `otherwise -> <model>` or `otherwise: refused`.
    Settled 2026-12-18 (#87, D21): routed, the output starts with a
    `model` column, the name of each row's model, as `frame()` has it;
    with `--model`, and for a file of another kind, the output is as
    before, character for character.

## 10. Producers

### 10.1 Adapters

```python
dm.from_statsmodels(res, *, name=None, target=None, terms=None, data=None) -> Model
dm.from_sklearn(est, *, name=None, target=None, features=None, data=None) -> Model
```

Both are duck-typed on `type(obj).__module__` and a registry of
supported classes; neither imports the library, and an unknown class
raises `UnsupportedError` naming the supported ones. A results object
knows its design matrix, not how it was made, so `terms` maps each
column to its series, chain and lag (objects or text forms). With
`data`, the raw frame, the adapter rebuilds the matrix, **refuses to
export unless it reproduces `fittedvalues` or `est.predict` to 1e-10**
(of the size of the sum compared, D20), and fills `state`,
`inputs.range` and `checks`.

| Source | Captured | Not captured |
| --- | --- | --- |
| statsmodels | `params`, `cov_params()`, `cov_type`, `cov_kwds`, `scale`, `df_resid`, `use_t`, GLM family and link, offset | Formula functions (`np.log(x)`, `C()`, `bs()`) unless declared in `terms`; GLS `sigma` and WLS weights (new rows weigh 1, as statsmodels predicts) |
| scikit-learn | `coef_`, `intercept_`, `feature_names_in_` (else `features=`), `classes_`, hyper-parameters; affine scalers of a `Pipeline` folded into the coefficients | Covariance, so no intervals (`uncertainty: null`); float32 parity; any pipeline step off the list of supported ones |

Settled 2026-12-17 (Stage 7), `from_statsmodels`, exported as
`dm.from_statsmodels` and from `dazmodel.adapters`, which imports without
statsmodels. The part every adapter shares is `dazmodel.adapters._export`
(a `Fitted` record of what the library gives, and `export`), so
`from_sklearn` (Stage 8) follows the same rules for terms, `data`, parity,
the time layer, ranges and checks.

- **Recognition.** The class of `res.model`, by module and name exactly:
  `statsmodels.regression.linear_model` `OLS`, `WLS`, `GLS`;
  `statsmodels.genmod.generalized_linear_model` `GLM`;
  `statsmodels.discrete.discrete_model` `Logit`, `Poisson`. A subclass
  (`GLSAR`) or any other class (SARIMAX, RLM, QuantReg, a scikit-learn
  estimator) is an `UnsupportedError` naming the six; so is an unfitted
  model, which says to pass `fit()`'s results. A GLM must be Gaussian with
  the identity link, Binomial with logit or Poisson with log (the family
  and link classes by module and name), else `UnsupportedError` naming
  both. **An offset or exposure is refused** (`UnsupportedError`) until
  0.2 scores them (§4): the table's "offset" is captured from 0.2, since
  the 0.1 schema has nowhere to put it. A `cov_type` other than
  `nonrobust`, `HC0`–`HC3` and `HAC` is refused naming it: `cluster`'s t
  uses the groups' degrees of freedom, not `df_resid`. Reason: an exact
  list is skops' rule (§14); anything else might score differently.
- **Captured.** `params` as the estimates, `cov_params()` as the matrix
  as statsmodels returns it, `cov_type` as its `type` (HAC's
  `cov_kwds["maxlags"]` as `maxlags`), `use_t` as `dist`, `df_resid` as
  `df`, sqrt(`mse_resid`) (`scale`) as `residual_sd` for OLS, WLS and GLS
  only (§8.5), the family as `uncertainty.family` (Logit binomial,
  Poisson poisson) and the link. `fit` holds `estimator`
  (`statsmodels.OLS`), `library` (`statsmodels 0.15.0`, read from the
  loaded module, never imported), `sample` (`n`; with a time layer also
  `start` and `end`), the fit statistics (`r2`, `r2_adj`, `aic`, `bic`,
  `llf` for regressions; `deviance`, `aic`, `llf` for a GLM; `pseudo_r2`,
  `aic`, `bic`, `llf` for Logit and Poisson), `scale`, and `params` with
  `cov_type` and `cov_kwds`'s scalars; `provenance.producer` is
  `dazmodel <version>`.
- **Terms.** One term per column of `exog_names`, in order, named after
  it. `terms` maps a column to a series name, or to `{"series", "chain",
  "lag"}` (a chain as text, a list of text forms or objects, or a
  `Chain`), `{"type": "const"}` or `{"type": "trend"}` with an optional
  `start` (else the period where the fitted column counts 1). A column
  left out is the constant when every fitted value is 1, else a series of
  its own name with no chain and no lag; a column `terms` names that the
  fit lacks is refused. Defaults are omitted (§7.1).
- **The target is the column statsmodels fitted.** `target` is a series
  name or `{"series", "chain"}`; None gives `endog_names` (a two-column
  Binomial endog has none, so it must be named). An OLS fitted on
  `np.log(y)` (a formula, or a transformed column) is **exported with
  that column as its target**, named `np.log(y)` unless `target` names it
  otherwise, and predicts it on that scale, as statsmodels' own `predict`
  does; a target chain belongs to a time layer (§5.3), so a
  cross-sectional log target is declared by its name, not a chain. With
  `data`, a target column `data` holds must reproduce `endog` through
  its chain, so `target="y"` on raw `y` is refused at `/spec/target`.
  Reason (2026-12-17): the exported model then reproduces statsmodels'
  predictions exactly and says what it predicts; refusing would refuse a
  model the format holds, and the parity check refuses a target named for
  a column it is not.
- **With `data`, the parity refusal.** Each column rebuilt from `data`
  through its term, the target through its chain, and the fitted values
  g⁻¹(Xb) against `res.predict()` agree to 1e-10 · max(1, |library's
  value|) (`_limits.PARITY`), the fitted values to 1e-10 of
  max(1, |library's value|, |g⁻¹′(xb)| · Σⱼ|xⱼ||bⱼ|) at each row, else a
  `ValidationError` at `/spec/terms/<j>` naming the column and its first
  differing row or period, at `/spec/target`, or at `/spec/terms` for
  the fitted values.
  Settled 2026-12-18 (#102, D20): a fitted value is a sum, whose
  rounding is about ε · Σⱼ|xⱼ||bⱼ| whatever its total, so two libraries
  that add the same terms in another order differ by more than
  1e-10 · |ŷ| when large terms cancel (columns in levels near 1000 with
  offsetting coefficients, Σ about 10⁶ |ŷ|), and a correct fit was
  refused. g⁻¹′ takes the sum's rounding to the mean's scale (1, μ for
  `log`, μ(1 − μ) for `logit`). A wrong series, chain, lag, row or column
  order moves a fitted value by far more than 1e-10 of that sum, and the
  columns are compared first anyway. The columns and the target keep
  max(1, |library's value|): each is one chain of the elementwise
  operations of §6 on one or two levels, not a sum, its rounding
  relative to its own value (a difference of two levels is correctly
  rounded, so the same levels give the same bits).
  `data` that cannot be read (a missing series, a non-finite value where
  it is read, a period gap, rows the fit used that it lacks) is an
  `InputError` naming the series and period. The rows are matched by the
  fit's row labels when it has them (periods with a time layer, a
  frame's index without), else by position: the last `nobs` periods
  with a time layer, exactly `nobs` rows without.
- **A frame indexed by period makes a time-series model**: a
  `PeriodIndex`, or labels that are all period text (`2025Q4`) of `M`,
  `Q` or `Y`, consecutive; integer labels never count, and a
  `PeriodIndex` of another frequency is an `InputError`. Without one, a
  term with a difference or lag, a trend and a target chain are refused,
  naming the column. With one: `frequency` from the index; anchoring
  `{"rule": "decay", "decay": 0.5}`, `dazflow`'s default (§8.3), since
  statsmodels has none to give; the correction §8.4 assigns, a log
  target's Duan factor and a Box-Cox target's residuals from the fit's
  model-scale residuals (`endog − Xb`), a `growth` target's `draws` 2000
  and `seed` 0 (`dazflow`'s defaults). `state.origin` is the fit's last
  period and `gap` observed minus fitted there on the model's scale, as
  `dazflow`'s forecast takes it; under a logit or log link that scale is
  the link's, g(y) − η, refused at `/state/gap` when g(y) is not finite
  (y = 0). `state.anchor` holds, per series, exactly the levels up to the
  origin its chains and lags read.
- **`inputs.range`** is each driver's [min, max] over the levels the fit
  read (with a time layer, from the first period a chain or lag reads).
  **One check** (§8.6): without a time layer, the first five rows the fit
  used (or fewer); with one, a single scenario holding each driver at its
  origin level for four periods. Its `mean` is `Model.predict`'s, exact.

Settled 2026-12-18 (review's suggestions, #49 items 5 and 6, #75 item 11):

- **The constant is read from the fit** (#75 item 11, decided): a column
  left out of `terms` whose fitted values are all 1 is the constant even
  when `data` holds a column of that name that varies on new rows; name
  it in `terms` to make it a series. Reason: statsmodels' design has no
  other mark of the constant, and `data` is read only for parity.
- **Refusals, never raw exceptions** (#49 item 5): a fit with no
  `cov_type` (`fit_regularized()`) is an `UnsupportedError` that says to
  export `fit()`'s results; a HAC fit whose `maxlags` is not an integer
  is one that says to fit with an integer; a trend whose fitted count
  puts its period 1 before 0000 or after 9999 is refused at its term,
  saying to give `start`.
- **Messages that name the cause** (#49 item 6): a repeated index label
  the fit uses is an `InputError` saying to give a unique index; with a
  time layer, a missing level at a period no chain or lag reads is not
  read; the export's own check, when it cannot score the origin's path
  (a `growth` driver at 0), says that, without naming a scenario the
  caller never passed; an unknown `terms` or `features` column is
  reported at `/spec/terms`; `features` may be any sequence of names, a
  NumPy array or a pandas Index included. The probe of `from_sklearn`
  moved to the link scale and the scalers' centre (2026-12-18, #85, D24,
  below).

Settled 2026-12-17 (Stage 8), `from_sklearn`, exported as
`dm.from_sklearn` and from `dazmodel.adapters`, which imports without
scikit-learn. It builds a `Fitted` with no design, target or fitted
values (scikit-learn keeps none of them) and a `predict` function, and
`export` follows the rules above with the differences below.

- **Attribute names, checked against scikit-learn 1.10.0 and 1.4.2.** The
  table's `coef_`, `intercept_`, `feature_names_in_` and `classes_` are
  right; the adapter also reads a CV estimator's `alpha_` and
  `l1_ratio_`, `fit_intercept`,
  `get_params(deep=False)`, `Pipeline.steps`, and the scalers' `mean_`,
  `scale_` (`with_mean`, `with_std`), `center_`, `scale_`
  (`with_centering`, `with_scaling`), MaxAbsScaler's `scale_` and
  MinMaxScaler's `scale_`, `min_` and `clip`. Nothing differed.
- **Recognition.** The class's public package and name exactly, whatever
  private module defines it (`sklearn.linear_model._ridge.Ridge`):
  LinearRegression, Ridge, RidgeCV, Lasso, LassoCV, ElasticNet,
  ElasticNetCV, LogisticRegression (logit link) and PoissonRegressor (log
  link) in `sklearn.linear_model`, alone or last in a `sklearn.pipeline`
  `Pipeline` whose other steps are StandardScaler, MinMaxScaler,
  MaxAbsScaler or RobustScaler (`sklearn.preprocessing`), `"passthrough"`
  or None. Anything else is an `UnsupportedError` naming the supported
  classes (LogisticRegressionCV too: not on the §4 list), or naming the
  pipeline step and the scalers; so is a MinMaxScaler with `clip=True`,
  which is not affine. Reason: the module paths are private and move
  between releases; the names are the public API.
- **Refused:** a LogisticRegression of more than two classes (multinomial
  logit is later, §4), naming the count; a `coef_` of several targets (a
  y of one column, `(1, p)`, is one target); an unfitted estimator or
  scaler; and **a fit in float32**: any of `coef_`, `intercept_` or a
  scaler's arrays not float64 is an `UnsupportedError` naming the dtype.
  A solver that upcasts (lbfgs in 1.4) gives float64 coefficients, which
  are exported and checked as any others.
- **The fold (D14).** Each scaler is x ↦ a·x + m per column; composed
  in order and folded, the slopes are `coef_`·a and the intercept
  `intercept_` + `coef_`·m. `intercept_` becomes the term `const`, first,
  unless `fit_intercept` is false and the folded intercept is 0; a
  feature named `const` next to it is refused. Then **the coefficients
  are always checked** (with or without `data`) against scikit-learn's
  own linear predictor, on the link scale: `predict` for an identity
  link, `decision_function` for LogisticRegression, the log of `predict`
  for PoissonRegressor (scikit-learn gives its linear predictor no public
  name), at p + 1 rows: where the estimator sees its columns at 0 (the
  scalers' centre −m/a, the origin without scalers) and at 1 each in turn,
  to `_limits.PARITY` of the size of the sum the pipeline computes there
  (D20), else a `ValidationError` at `/spec/terms` naming the probe row.
  For a log link whose linear predictor at those rows is past ±700, where
  `predict` overflows or underflows, the rows move along `coef_` to where
  it is 0, each step 1 / max(1, |`coef_`ⱼ|); a `coef_` all 0 cannot move
  them, and one that fails the probe past ±700 is refused saying so (D24,
  #109). The pipeline sums
  `intercept_` and `coef_` times each scaled column t, so the size of its
  sum is |`intercept_`| + Σⱼ|`coef_`ⱼ|·(|tⱼ| + eⱼ), eⱼ what its scalers'
  arithmetic can round tⱼ by, each operation rounding on its result: 0 for
  the caller's column; a step t = (x − c)·a (StandardScaler, RobustScaler,
  MaxAbsScaler, which subtract first) gives |a|·e + |t|, a step t = x·a + m
  (MinMaxScaler) |a|·e + |a·x| + |t|. Without scalers that is Σⱼ|xⱼ||bⱼ|.
  The same size, times g⁻¹′, is the parity scale on `data` (below).
  Reason: without `data` nothing else would catch a fold that does not
  reproduce the pipeline; an affine map agrees everywhere once it agrees
  at those p + 1 points, and on the link scale g⁻¹ neither overflows nor
  saturates away a difference. The folded coefficients sum terms that may
  be far larger than the pipeline's (a standardised column far from 0 for
  its spread): their rounding is the file's, not the pipeline's, so a fold
  that cannot hold the pipeline's predictions to 1e-10 on the columns' own
  scale is refused, with or without `data`, saying to centre the column
  before the pipeline.
  Settled 2026-12-18 (#85, D24): 0.1 probed on the mean scale at the raw
  origin, which refused a PoissonRegressor whose intercept is past 709
  (`predict` inf there, inf − inf NaN), checked nothing where a logit
  saturates (a StandardScaler and a LogisticRegression on years:
  `predict_proba` exactly 0 at every probe row), and exported a
  StandardScaler fold on a column at 1.7e9 or 1e15 that differs from the
  pipeline on its own rows by 5e-5 and 1 relative; D20 had sized the
  pipeline's sum with its scalers' shifts, which a scaler that subtracts
  first never adds, so `data` exported it too. A library value that is
  not finite now differs from every value (its bound was inf).
- **Names, `features` and target.** The columns are `feature_names_in_`;
  a fit on an array has none, and is refused without `features`.
  `features` is a list of the columns' names (each a series of its own
  name, equal to `feature_names_in_` when there is one), or a mapping:
  with `feature_names_in_` it maps some columns to terms exactly as
  `from_statsmodels`'s `terms` does; without, its keys name every column
  in order. A trend needs its `start`, refused at
  `/spec/terms/<j>/start` without one, as there is no fitted column to
  find it from. scikit-learn keeps no target name, so `target` defaults
  to `name` (as `name` defaults to the target); with neither, a
  `ValidationError` at `/spec/target`. Reason: §9's
  `dm.from_sklearn(clf, name="churn")` stays valid, and no argument is
  added to §10.1's signature.
  Settled 2026-12-17 (Stage 15, review, #44): a `Pipeline`'s
  `feature_names_in_` are those of its first step that is not
  `"passthrough"` or `None` (a scaler, else the final estimator): that
  step saw the caller's columns. scikit-learn delegates the attribute to
  the first step, which has none when it is a passthrough, so a pipeline
  fitted on a frame read as one fitted on an array and a swapped
  `features` list exported unchecked. A later step is not asked, since it
  saw what the earlier ones gave it.
- **With `data`.** The design is rebuilt from `data` alone: its rows are
  all of `data`'s (with a time layer, its periods from the first one
  every chain, lag and the target chain can read), which is why `data`
  must be the frame the estimator was fitted on. The parity refusal
  compares `est.predict` on that design with the coefficients' (at
  `/spec/terms`, to 1e-10 of the size of the pipeline's sum above, times
  g⁻¹′), since there is no fitted design or target to compare
  columns with; a wrong mapping the estimator cannot reveal is the
  caller's. The target's column is read only with a time layer, for the
  gap at the origin and the smearing residuals (refused as an
  `InputError` naming it when absent). `fit.sample` is written only with
  `data` (`n`; `start` and `end` with a time layer).
- **No intervals.** `uncertainty` is `null`, so a target chain whose
  correction integrates over the standard error (`closed_form`,
  `quadrature`, `simulation`: logit, a lagged nonlinear chain, `growth`)
  is refused by the reader (§5.3); linear chains, `log` and `boxcox`
  (smearing) are exported.
- **`fit`** holds `estimator` (`sklearn.Ridge`, the final estimator),
  `library` (`scikit-learn 1.10.0`, from the loaded module), `params`
  (the JSON scalars of `get_params(deep=False)`, and a CV estimator's
  `alpha_` and `l1_ratio_`; a parameter left at scikit-learn's
  `"deprecated"` or `"warn"` sentinel, as 1.10's LogisticRegression `C`
  is, is left out, settled 2026-12-17 (Stage 12): it is not a value the
  estimator used, and the one it used, `alpha`, is there), `classes`
  for LogisticRegression and `pipeline` (the steps' class names) for a
  pipeline.

### 10.2 dazsubset

`dazsubset` (RFC 0089) writes a file of its finalists with
`set.kind: "search"` (or `"challenge"`, §5.7), filling `entries`,
`search` and `provenance.inference: "post_selection_naive"`; the
reviewer selects one with `ms.select`.

### 10.3 dazflow

After its 0.1.0, `dazflow` exports its chosen model from forecast's
result, which holds the record, the design (drivers, lags, chains,
trend), the origin, the gap, the chain and the correction. Its replay
then checks that `dazmodel` scores the export to the same paths. Its
`ModelRecord` is unchanged and stays the refit record;
`provenance.data` records its data fingerprint. Whether `dazflow`'s
forecast keeps its own code or calls `dazmodel` is D2; either way
`dazflow` adopts §8.4's deterministic corrections and stores the
standard error instead of reading it from an interval, a change made in
`dazflow`'s own design.

## 11. Example: a file with two models

Figures are illustrative.

```json
{"schema": "dazmodel/1",
 "models": [
  {"name": "default_rate", "id": "sha256:28a8672dbc62a2a0d05b178a03828643b647f52f3ec1e677071c70e65ca20bff",
   "spec": {"kind": "linear",
     "target": {"series": "default_rate",
                "chain": [{"op": "logit"}, {"op": "diff", "lag": 1}]},
     "terms": [
       {"name": "const", "type": "const", "estimate": 0.0021},
       {"name": "d_unemp", "type": "series", "series": "unemployment",
        "chain": [{"op": "diff", "lag": 1}], "lag": 0, "estimate": 0.231},
       {"name": "hpi_g4_l2", "type": "series", "series": "hpi",
        "chain": [{"op": "growth", "lag": 4}], "lag": 2, "estimate": -1.874}],
     "uncertainty": {"covariance": {"type": "HAC", "maxlags": 3,
                                    "matrix": [[1.6e-05, -2.1e-06, 9.4e-06],
                                               [-2.1e-06, 0.00168, -0.00061],
                                               [9.4e-06, -0.00061, 0.262]]},
                     "residual_sd": 0.061, "df": 81, "dist": "normal"},
     "time": {"frequency": "Q", "anchoring": {"rule": "decay", "decay": 0.5},
              "correction": "quadrature"}},
   "state": {"origin": "2025Q4", "gap": 0.004,
             "anchor": {"default_rate": [0.0214], "unemployment": [4.1],
                        "hpi": [181.2, 182.0, 183.5, 184.1, 184.9, 185.6]}},
   "inputs": {"default_rate": {"unit": "rate"},
              "unemployment": {"unit": "%", "range": [3.4, 10.1],
                               "expected_sign": 1},
              "hpi": {"unit": "index", "expected_sign": -1}},
   "fit": {"estimator": "statsmodels.OLS", "library": "statsmodels 0.15.0",
           "sample": {"start": "2005Q1", "end": "2025Q4", "n": 84},
           "r2": 0.62},
   "provenance": {"producer": "dazsubset 0.1.0",
                  "data": "dazflow.dataset/1:9b1e…40aa",
                  "inference": "post_selection_naive"}},
  {"name": "churn", "id": "sha256:a93c5d9a51dd8e338d94b84f02205263454d796671c277149c67657624dc1d04",
   "spec": {"kind": "linear", "target": {"series": "churned"},
            "link": "logit",
            "terms": [
              {"name": "const", "type": "const", "estimate": -1.12},
              {"name": "tenure", "type": "series", "series": "tenure",
               "estimate": -0.034}],
            "uncertainty": null},
   "fit": {"estimator": "sklearn.LogisticRegression",
           "library": "scikit-learn 1.8.0", "params": {"C": 1.0}},
   "checks": [{"input": {"tenure": 12}, "mean": 0.1782864981307029}]}],
 "set": {"kind": "collection", "selected": null}}
```

## 12. Testing and conformance

- **Conformance cases:** a folder of files, inputs and expected outputs
  to 1e-12, covering every operation, lag, link, anchoring rule and
  correction, and every refusal of §7. Another implementation, such as
  an R reader, is conformant when it reproduces them; only `growth`
  cases need NumPy's random stream, and they state a Monte Carlo
  tolerance instead.
- **Against statsmodels:** point predictions and prediction intervals
  of OLS, WLS and GLM (identity, logit, log) equal `get_prediction`; t
  quantiles equal scipy's to 1e-12.
- **Against scikit-learn:** every supported estimator and pipeline
  exports and scores to `est.predict` (`predict_proba` for
  LogisticRegression) to 1e-10.
- **Against `dazflow`:** an exported model scores to `dazflow`'s forecast
  to 1e-10 for linear chains and smearing, and to the Monte Carlo error
  of its draws for simulated corrections until `dazflow` adopts §8.4.
- **Ids:** `identity()` equals stored hashes; editing `state`, `fit`,
  `inputs` or `provenance` keeps the id; editing any number in `spec`
  changes it; writing `2` or `2.0` gives one id.
- **Parsing:** duplicate keys, non-finite numbers, unknown keys in
  `spec` and `state`, and over-limit files are refused with their JSON
  pointer.
- **Schema:** every example and conformance file validates against the
  published JSON Schema with `jsonschema`, and `dazmodel`'s own
  validator agrees with it on the corpus; property tests round-trip
  `ModelSet` through `save` and `load` to equal values and ids.
- **Challenger sets:** an incumbent's frozen out-of-time scores equal
  `predict` with the actual driver values; every challenger's `changes`
  turn the incumbent's terms into its own.

Settled 2026-12-17 (Stage 9), the conformance cases:

- **Where they live.** The corpus is `conformance/` at the top of the
  repository: `files/` holds the `dazmodel/1` files, `cases/` one JSON
  object per case, and `README.md` describes the format. It ships in the
  sdist but not in the wheel. The corpus is the format's contract for
  other implementations, which take it from the repository; the wheel is
  for scoring and needs none of it.
- **The runner.** `python -m dazmodel.conformance [DIRECTORY]`, with
  `conformance` in the current directory as the default, reads the
  corpus. It prints each failing case and a count, and exits with 1 if
  any case fails. `dazmodel.conformance.run(directory)` returns one
  `Result` per case. Settled 2026-12-17 (Stage 10), as the reference
  lists the module's `__all__`: `run_case(root, path)`, one case's
  `Result`, is public too, with `run`, `Result` and `main`. The runner
  uses NumPy alone. The CI's `package` job
  runs it from the installed wheel on the checkout's corpus.
- **A case** names a file and optionally a model and a prediction. It
  expects the models the file loads (names and ids in order), or the
  error that refuses it, and then the prediction or its error. An error
  is checked by its class. A `ValidationError` must report exactly the
  JSON pointers listed, in any order. An `InputError` must report its
  `series` and `period`.
  Settled 2026-12-18 (#89, D19): a case also expects the set id
  (`expect.set_id`, `null` without a `set` block) of every file that
  loads, which the generator computes with `hashlib` from §5.6 and checks
  against the ids the test suite stores; and a column of `data` may be
  typed, `{"type": "number" | "integer" | "string" | "boolean", "values":
  [...]}`, so a boolean key column is a case. Each `expect` field is
  compared only when the case has it, so a later field (`expect.model`,
  #87) is added without touching the cases before it.
  Settled 2026-12-18 (#87, D21): a segmented case that predicts states
  `expect.model`, the name of each row's model (`null` when it names a
  `model` to score every row), which the generator writes from the
  routes it scores apart, and the runner compares when it is there.
- **Tolerance.** Numbers agree when |got − expected| ≤ 1e-12 ·
  |expected| + 1e-14. The absolute part covers values near 0, such as a
  bound found by cancellation; on the corpus, `dazmodel`'s worst relative
  difference is 1.7e-14. A `growth` case adds five Monte Carlo standard
  errors. Each standard error is for the difference between two
  estimates from independent draws, taken from 100 replications with
  other seeds. A prediction's notes are not compared.
- **Generation.** `tools/make_conformance.py` never imports `dazmodel`;
  the test that reruns it blocks the import. It computes ids with its own
  canonical form and checks them against §11's.
  - Expected values come from statsmodels' `get_prediction`, on results
    whose numbers are replaced with the file's, and from scikit-learn's
    `predict`, `predict_proba` and `decision_function`.
  - Time-series values come from `dazflow`'s `Design.future`,
    `adjustment` and `back_transform`. Closed forms and quadrature use
    `scipy.integrate.quad`, centred and spread by `dazflow`'s linear
    rule. A `growth` case's paths are `dazflow`'s; NumPy's replications
    give the same paths at the file's seed and supply the tolerance.
  - `jsonschema` gives its verdict on every file. A file that loads is
    valid. A refusal the schema states is invalid, and a refusal it
    cannot state is valid.
  - The cases stay within the limits found at Stage 5: S ≤ 1 for logit,
    and Box-Cox edges at least 10 S from the centre.
- **"Regenerating changes nothing."** Model files hold hand-written
  numbers, so they are the same bytes everywhere; check means come from
  the oracles. Rerunning the generator, on the locked versions and on
  the lowest direct ones, gives the same files and cases. Strings and
  structure are exact. Numbers agree to a relative 1e-13, for the
  oracles' last bits. The recorded oracle versions are the only thing
  allowed to change.
- **Segmented sets** (Stage 14). A case without a `model` on a segmented
  file is the set's routed prediction. Its expected values are each
  segment's rows scored by that segment's oracle (statsmodels'
  `get_prediction`, scikit-learn's `predict`) and put back in the rows'
  order, so the routing is checked against the generator's own
  grouping, not dazmodel's. A case's `data` may hold a column of strings,
  a key column, where `null` is a missing value; a column of numbers is
  read as floats, so integer keys are matched by integral floats there.

Settled 2026-12-17 (Stage 11), the checks on the tests themselves:

- **Fuzzing is hypothesis, in pytest.** `tests/test_fuzz.py` holds the
  reader to two oracles: Python's `json` on the same text, with §7.3's
  rules applied to what it returns, and `jsonschema` on mutated generated
  files, which `load` must refuse whenever `jsonschema` does, with a
  `DazmodelError` and nothing else. The full profile runs every
  hypothesis test at 1,000 examples (`HYPOTHESIS_PROFILE=full`), and its
  `fuzz-reach` job keeps the branch coverage the reader's hypothesis
  tests reach in `_json.py` and `_schema.py` at or above the floor
  reached here, so a strategy that stops producing an input is seen.
- **Mutation testing is mutmut**, on the four modules whose numbers or
  bytes other implementations reproduce: the canonical form
  (`_ids.py`), the transformations, the corrections and the t quantile.
  It runs their oracle tests in file order under a derandomised
  hypothesis profile (`mutation`), weekly and on demand, and gates
  nothing: a survivor is a question about a test, which a red pull
  request would not answer. The first run's survivors were read; those
  that marked a missing oracle got a test, and the equivalent ones are
  listed with their reasons in `.agents/assurance.md`.

### 12.1 Oracles

Settled 2026-12-16 with the roadmap. Every oracle is a dev-group
dependency, never a runtime one:

| Boundary | Oracle |
| --- | --- |
| Canonical form and ids | `dazflow`'s canonical serialiser (from PyPI) on the same objects; ids stored in the suite |
| Parsing and validation | `jsonschema` on the published schema (differential with `dazmodel`'s own validator); hypothesis-generated files |
| Transformations | `dazflow.transforms` forward and inverse on the same series |
| Linear predictions and intervals | statsmodels `get_prediction` (OLS `nonrobust` with t, `HC3` and `HAC` with the normal, GLM) |
| t quantile | `scipy.stats.t.ppf` |
| t and normal tails, coefficient table | `scipy.stats.t.sf` and `norm.sf` (mpmath where t² overflows); statsmodels' `params`, `bse`, `tvalues`, `pvalues` and `conf_int` |
| Time-series corrections | `dazflow`'s `back_transform` for linear chains, smearing and `growth` (same draws and seed); `scipy.integrate.quad` over the normal density for quadrature and closed forms |
| Adapters | the library's own `fittedvalues`, `predict` and `predict_proba` |
| Conformance cases | generated by `tools/make_conformance.py` from the oracles above, never from `dazmodel`, with the oracles' versions recorded in each case |

Settled 2026-12-17 (Stage 4): scipy is an oracle from 1.17.0 and
statsmodels from 0.14.5. Before 1.17, scipy's `t.ppf` (`stdtrit`, before
it moved to Boost) is accurate to about 1e-11, not 1e-12:
`t.ppf(0.75, 1)` is 1 + 1.3e-11 where the answer is 1. statsmodels
before 0.14.5 does not import with scipy 1.17.

Settled 2026-12-17 (Stage 5): `dazflow` is the time-series oracle piece
by piece, on the same model and data: `Design.future` builds the term
matrix from the drivers' levels, `adjustment` the anchoring and
`back_transform` the levels, to 1e-10. Only x′Σx + s² and its quantile
are computed in the tests. `dazflow` reads σ back from the widest
interval (`_sigma`), so the forecast it is given has bounds
z ± q·σ with exactly the model's σ: for `growth`, q is the normal
quantile its `_sigma` inverts, so its draws are the model's. The Monte
Carlo comparison of quadrature and closed forms uses 100,000 of its
draws (2,000 for a lone `logdiff`, which it inverts path by path) and
four Monte Carlo standard errors, the standard deviation from `quad`.

Settled 2026-12-17 (Stage 7): the statsmodels adapter's oracle is the
results object itself, on new data: `predict`, and `get_prediction`'s
`obs_ci_*` (OLS, WLS, GLS), `mean_ci_*` (GLM) and `ci_*` (Logit and
Poisson, whose default interval in statsmodels 0.15 is the link-scale
one mapped through g⁻¹, as §8.5's), to 1e-10, for all eleven fitted
forms (OLS `nonrobust`, `HC3`, `HAC`; WLS; GLS; GLM Gaussian, Binomial
with `use_t` both ways, Poisson; Logit; Poisson) with and without
`data`. A time-series export is compared with `dazflow`'s projection of
the same fit: `Design` builds the fitted and the future design,
`get_prediction` scores the future one, `adjustment` anchors it with the
fit's last residual and `back_transform` takes it to the target's levels.

Settled 2026-12-17 (Stage 8): the scikit-learn adapter's oracle is the
estimator itself on new data, `predict` and LogisticRegression's
`predict_proba[:, 1]`, to 1e-10 for the nine estimators alone, with and
without `data`, and to 1e-12 for every scaler (and a chain of them)
folded in front of five of them (D14); the folded coefficients equal
those of the same estimator fitted on the unscaled columns. A
time-series export is compared with `dazflow`'s projection of the same
fit, the future design scored by the estimator's `predict`. scikit-learn
is an oracle from 1.4.2; Stage 8 checked its attribute names on 1.10.0
and 1.4.2. From 1.4 to at least 1.7 (not 1.10) its lbfgs solvers pass
`iprint` to scipy, which scipy 1.17 deprecates, so the adapter tests
ignore that one warning, raised inside the oracle's fit; raising the
floor to dodge it would drop the oldest releases from the comparison.

## 13. New features

| Feature | When |
| --- | --- |
| Embedded `checks`, rescored on load | 0.1 |
| Adapters' export-time parity check | 0.1 |
| Published JSON Schema (2020-12, with `$id`), shipped in the wheel | 0.1 |
| `inputs` with units and fitted ranges, out-of-range notes | 0.1 |
| Strict parsing and limits | 0.1 |
| Command line: `show`, `validate`, `predict` | 0.1 |
| `provenance` with `supersedes` | 0.1 |
| `dm.diff(a, b)`: term changes and coefficient z-scores; writes `changes` | 0.2 |
| `m.reanchor(history)`: a new `state`, same id | 0.2 |
| `card` | 0.2 |
| `estimates()`: the coefficient table (standard errors, tests, intervals) from the file, and `show --estimates` | 0.2 |
| `model` terms: a fixed weighting of other models' predictions (D26) | Unreleased |
| JSON Lines container (header line, one model per line) and `.gz` | 0.2 |
| `to_sql()` for models without a time layer | Later |
| R reader (D8) | Later |
| PMML export of point predictions | Later |
| Residual or conformal intervals for scikit-learn models | Later |
| ONNX export, unit conversion, signatures inside the file, plug-in transforms, Parquet input | Rejected |

## 14. Prior art and alternatives

Borrowed: PMML's verification records and declared inputs; ONNX's
versioned set of operations; skops' refusal of anything off a list of
supported types; MLflow's signature and input example; treelite's
importers from several libraries into one model with a small runtime.

Avoided: PMML's XML and breadth, and its lack of lags, anchoring and
covariance (it stays a later export for point predictions); ONNX's
opaque graphs, built for tensors; MLflow's flavours and pickled
payloads; statsmodels' `save`, a pickle with the training data;
generated scoring code (`dazflow` §7.10's first idea), easy to run but
hard to validate, diff or score from another language. Embedded
residuals and anchors are training data too, so `log` targets store one
smearing factor and only `boxcox` targets store residuals.

Rejected designs: one file per model only (search context lost); a set
that references separate model files (they drift); two document types,
`model` and `model_set` (the reader must know the type before opening
the file; a file of one model is the same thing); the format inside
`dazsubset` (`dazflow` would depend on a compiled search to write its
models).

## 15. Decisions

Settled on 2026-12-16 in the review, unless stated otherwise.

- **D1, schema versions:** `"dazmodel/1"`, major only; additions are
  refused in `spec` and `state` and ignored elsewhere (§7.2). Minor
  versions add nothing once readers refuse what they cannot score.
- **D2, one implementation:** **open.** 0.1 tests against `dazflow`'s
  `back_transform` as an oracle (§12.1); whether `dazflow`'s forecast
  then calls `dazmodel` is settled once `dazflow` adopts §8.4.
- **D3, forms:** replaced by D9.
- **D4, anchor or history:** both: `state.anchor` is stored, outside the
  id, and `history` overrides it.
- **D5, data in the id:** no; the fingerprint is in `provenance.data`.
- **D6, set size:** gone: any count; `dazsubset` chooses its default.
- **D7, segments:** one model per segment in one file, each named for
  its segment.
- **D8, an R reader:** later; `checks` and the conformance cases make
  it cheap.
- **D9, scope:** one `kind: "linear"` with optional layers, the line of
  §4. The estimator is provenance, so OLS and Ridge share one form.
- **D10, one root shape:** every file is a container of one or more
  models; no `load_set`, no bare-model file.
- **D11, spec, state, annotations:** identity by position; re-anchoring
  and annotation keep the id, at the cost that one id can project from
  different origins, which `Prediction.origin` and `checks` make
  visible.
- **D12, deterministic corrections:** quadrature and closed forms
  replace simulation except for `growth` targets (§8.4), here and in
  `dazflow`, because simulation made the mean depend on the seed and the
  levels and blocked other-language readers.
- **D13, t quantile:** pure Python, not an optional scipy, keeping NumPy
  the only dependency.
- **D14, scalers:** folded into the coefficients; parity with the
  pipeline to 1e-12, not bitwise.
- **D15, `ms.predict` on several models:** the only or selected model,
  else `AmbiguousModelError`.
- **D16, 0.1 scope:** the container, links and both adapters come in
  0.1, before challenger sets and AR errors.
- **D17, segmented models** (2026-12-17; the owner's request, refining
  D7): a `segmented` set routes each row of one frame to a model by the
  exact values of one or more key columns, and `ms.predict(frame)` is one
  `Prediction` in the frame's row order (§5.6, §8.7, §9). In 0.1.0, by
  the owner's decision; a row whose key has no route, or is missing, is
  an `InputError` naming the values unless the file names a fallback
  model, which scores them with a note, also the owner's. Exact JSON
  matching and a rule that is data in the file keep the routing
  reproducible in any language; time-series members, other key types and
  models no route reaches are refused for now, each reversible.
- **D18, a lagged target** (2026-12-17, Stage 15, #45): with `time`, a
  term on the target's own series is refused (§5.3), as `dazflow`
  refuses such a driver, until recursive scoring (#37) is designed.
- **D19, set ids and typed columns in the conformance cases**
  (2026-12-18, #89): every case of a file that loads states its set id,
  and a case's column may name its JSON type, so the set id's rules and
  "a boolean matches nothing" are part of the contract (§12).
- **D20, parity on the scale of the sum** (2026-12-18, #102): an
  export's fitted values (and `from_sklearn`'s probe) are compared to
  1e-10 of max(1, |value|, |g⁻¹′| · Σ|x||b|), since a sum's rounding is
  on the scale of its terms and correct fits of offsetting terms were
  refused; columns and the target keep max(1, |value|) (§10.1).
- **D21, the model of each row** (2026-12-18, #87): a segmented set's
  `Prediction.model` names each row's model, fallback included, and
  `frame()`, `to_dict()`, `dazmodel predict` and the conformance cases
  carry it (a `model` column before `mean`); single-model output is
  unchanged, so no existing reader of it breaks (§8.7, §9, §12).
- **D22, the coefficient table** (2026-12-18, #84): `estimates()`
  computes standard errors, tests and intervals from `spec.uncertainty`
  alone, a zero variance giving no test and a negative one no standard
  error rather than a refusal, so a file that loads always describes
  itself; the p-values' t tail is pure Python (D13), with an asymptotic
  expansion from 1,000 degrees of freedom where the continued fraction
  loses digits (§9).
  Amended 2026-12-18 (#106): the tail of a t > 0 is in [0, 1/2], and
  1/2 where t · density(0) is half an ulp of 1/2 or less, so a p-value
  is in [0, 1] and a statistic near 0 is never a refusal.
- **D23, a typed card** (2026-12-18, #93): `card` keeps an annotation's
  rules (outside the id, unknown keys ignored and kept) with types for
  `purpose`, `owner`, `limitations`, `approval` and `review_date`, and its
  dates are days of the calendar, checked by readers since a pattern
  cannot; a model card is a record reviewers act on, so a wrong type is a
  refusal rather than a value no one reads (§5.5).
  Amended 2026-12-18 (#110): a card date is the whole string `YYYY-MM-DD`
  (a trailing newline, which a pattern's `$` may let through, is refused
  as not of that form) and a day of the proleptic Gregorian calendar from
  year 1, so `0000-01-01`, which RFC 3339 allows, is refused as not a day,
  as `2027-02-29` and `1900-02-29` are; the schema's description lists the
  rule among those every reader checks, and the corpus holds it.
- **D24, the probe on the link scale** (2026-12-18, #85):
  `from_sklearn`'s probe compares the linear predictor
  (`decision_function`, the log of `predict`) where the estimator sees its
  columns at 0 and 1 (the scalers' centre), to 1e-10 of the size of the
  sum the pipeline computes, scalers' rounding included, which is also
  the scale on `data`; so a saturating logit or an overflowing exp hides
  nothing, and a fold the file cannot hold to 1e-10 is refused with or
  without `data` (§10.1).
  2026-12-18 (#109): a PoissonRegressor whose `coef_` is all 0 has the
  linear predictor `intercept_` at every row, so no row moves the probe;
  past ±700, where the log of `predict` does not give it back (inf at 800,
  0 at −800, a subnormal's few digits at −730), nothing checks
  `intercept_` against `predict`, and it is refused saying so, not as an
  estimator that disagrees with its coefficients; within e^±709 the log
  gives it back and it is exported, as any `coef_` not all 0 is.
- **D25, re-anchoring** (2026-12-18, #94): `m.reanchor(history, *,
  origin=None)` computes the new `state` from the caller's levels by the
  code an export takes it from the fit's data with (the anchor windows,
  and the target through its chain or link minus η rebuilt from `spec` at
  the origin), keeps the id and every annotation but `checks`, which it
  drops rather than rewrite with its own `predict`, and keeps a set
  member's citation of its set, whose id does not hash `state`; a
  mapping's arrays have no periods, so with one the origin is named
  (§5.4, §8.6, §9).
- **D26, model terms** (2026-12-30): a term may read another model of the
  file, by id, so a weighted average of models is a model with an id that
  covers them all (§5.3, §8.8). A set kind for ensembles was the
  alternative; it would have given the combination no id, name or check
  of its own, and a segmented route could not have named it. One level,
  means only.

## 16. Roadmap

The order of work, with exit criteria and CI tiers, is in
[roadmap.md](roadmap.md).
