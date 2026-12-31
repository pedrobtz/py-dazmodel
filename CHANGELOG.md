# Changelog

## Unreleased

## 0.2.0 (2026-12-30)

### New features

- A model can read other models' predictions: a term of type `model` names
  another model of the file by its id, and its value is that model's
  predicted mean, so a fixed weighting of models is itself a model that
  `predict`, `save` and `load` take as any other. Editing one of the models
  it reads changes its id. `Model(..., members=...)` and
  `Model.from_dict(..., members=...)` take the models read, and
  `Model.members` gives them. A segmented set may route to such a model.
  Without a selected model, `ModelSet.default` is also the only model that
  no other reads. One level deep, and point predictions only. Earlier
  versions refuse a file with such a term.
- `Model.estimates(level=0.95)` gives the coefficient table from the file
  alone, without the data, a refit or statsmodels: one row per term with
  `term`, `estimate`, `std_error` (from the stored covariance),
  `statistic`, a two-sided `p_value` under the stored distribution
  (Student t with the stored degrees of freedom, or the normal) and
  `conf_low` and `conf_high` at `level`. For a statsmodels export these
  are its `params`, `bse`, `tvalues`, `pvalues` and `conf_int`.
  `ModelSet.estimates()` gives every model's rows, with `model` and `id`
  first, and `dazmodel show FILE --estimates` prints each model's table
  under its equation. A zero variance has a standard error of 0 and no
  test; a negative one, and a model without uncertainty (scikit-learn's),
  give the estimate alone. The p-values come from a pure-Python t tail,
  so NumPy stays the only dependency (#84).
- The `card` annotation is typed (design §5.5): `purpose` and `owner`
  strings, `limitations` a list of strings, `approval` a `reviewer` and a
  `date`, and `review_date`, dates in ISO form (`2027-06-30`) and days of
  the calendar from year 1: `2027-02-29`, `1900-02-29` and `0000-01-01`
  are refused, and so is a date with a trailing newline, as not of the
  form `YYYY-MM-DD`. Every field is optional, but an `approval` needs
  both its `reviewer` and its `date`; other keys are still kept; the card stays outside the id. `dazmodel show` prints a model's
  card under its equation (#93, #110).
- A segmented set's prediction names the model that scored each row:
  `Prediction.model`, one name per row (the fallback's for a row no
  route takes), None for any other prediction. `to_dict()` has a `model`
  key, and `Prediction(model=...)` checks one name per row (#87).
- `Model.reanchor(history, *, origin=None)` moves a time-series model
  to a new origin: a new `state` (origin, gap and anchor) computed from
  the levels in `history`, a frame indexed by period or a mapping of
  arrays ending at the origin, exactly as an export computes it from the
  fit's data. The spec, and so the id, are unchanged; the stored `checks`
  are dropped, since they assume the old state, and every other
  annotation is kept. With a frame the origin defaults to the last period
  at which the target and every driver have a value (#94).

### Changes

- A `card` with a wrongly typed `purpose`, `owner`, `limitations`,
  `approval` or `review_date` is now refused by `load` and `Model(card=)`
  at its pointer (`/models/0/card/owner`); 0.1 accepted any object (#93).
  So is an `approval` without its `reviewer` or its `date`, and a date
  that is not a day of the calendar (`2023-02-29`, `2024-04-31`,
  `1900-02-29`, `0000-01-01`) or not of the form `YYYY-MM-DD` (#110).
- `dazmodel show` prints a model's card, when it has one, under its
  equation; output for a model without a card is unchanged (#93).
- `Prediction.to_dict()` has a `model` key for every prediction: the
  names on a segmented set, None otherwise (#87).
- `from_sklearn` refuses a StandardScaler fold on a column far from 0 for
  its spread, which 0.1 exported without `data` (see Bug fixes, #85).
  Without `data` its probe can still miss a fold just past the tolerance
  (at about 1e6 spreads from 0), which `data` refuses (#118).
- `from_sklearn` now exports, with `data`, a MinMaxScaler or MaxAbsScaler
  pipeline on a column far from 0 that 0.1 refused: its predictions are
  then as close to the stored parameters' exact arithmetic as
  scikit-learn's own (about 1e-7 at an offset of 1e8, 8e-4 at 1e12),
  under the size of the sum of #102.

- On a segmented set, `Prediction.frame()` and `dazmodel predict`'s CSV
  start with a new `model` column, before `mean`; a script reading that
  CSV by position must skip it. Every other prediction's frame and CSV
  are unchanged, character for character (#87).

### Bug fixes

- `Chain.inverse`, and so a forecast of a `growth(lag=k)` target, no longer refuses a 0
  among the last `k` levels when the horizon is too short for a value to be divided by it.
- The refusals of a model with AR errors, and of a GLM with an offset or
  exposure, no longer say that version 0.2 scores them: no version does yet.
- `from_statsmodels` and `from_sklearn` no longer refuse correct fits
  whose fitted values are sums of much larger terms that cancel (columns
  in levels with offsetting coefficients): the fitted values, and
  `from_sklearn`'s probe, are compared to 1e-10 of the size of the sum,
  max(1, |value|, Σ|x||b| on the mean's scale), where rounding alone
  reached past 1e-10 · max(1, |value|). For `from_statsmodels`, a wrong
  column, lag or column order is still refused; `from_sklearn`, which
  keeps no design, cannot see a wrong lag or swapped series in `features`
  (as in 0.1, #113) (#102).
- `from_sklearn` compares the folded coefficients with the estimator's
  linear predictor (`decision_function` for LogisticRegression, the log
  of `predict` for PoissonRegressor), where the estimator sees its columns
  at 0 and 1: the scalers' centre, not the raw origin. A PoissonRegressor
  whose linear predictor is past ±700 at one of those rows is probed along
  `coef_`, where it is 0, so one whose intercept is past 709 (`predict`
  inf at the origin) is exported when its `coef_` is not all 0; with
  `coef_` all 0 the linear predictor is the intercept at every row, and
  one the log of `predict` does not give back (an intercept of 800, −800
  or −730) is refused saying so, not as an estimator whose `predict`
  disagrees with its coefficients (#109). A logit that saturates at the
  origin (`predict_proba` 0 there) is checked. A StandardScaler fold on a column far from 0 for its spread,
  whose coefficients on the column's scale cannot reproduce the
  pipeline's predictions to 1e-10 (5e-5 off at 1.7e9, 1.0 off at 1e15),
  is now refused with or without `data`, saying to centre the column
  before the pipeline; 0.1 exported it without `data` (#85).
- `from_statsmodels` on a time-series GLM whose observed target at the
  origin is exactly 1 under a `logit` link raises the `ValidationError` at
  `/state/gap` that a target of 0 raises, not a `ZeroDivisionError`
  (#94).
- `Model.estimates()` and `dazmodel show FILE --estimates` give a
  p-value of 1 for a statistic near 0: below 1,000 degrees of freedom a
  statistic under about 1e-162 · sqrt(df) (an estimate of 1e-200, say)
  raised a `ValueError` (a traceback from the command), and from 1,264
  the t tail rounded past 1/2, so p-values reached 1.0000000000000018.
  The tail is now 1/2 where the statistic is too small to move it, and
  never past 1/2 (#106).
- A covariance row of the wrong length is refused as having "3 entries",
  not "3 entrys", and `from_sklearn` on a PoissonRegressor whose
  intercept and coefficients sum past the largest double no longer warns
  of an overflow (#86).

### Conformance

- Every case of a file that loads states its set id (`expect.set_id`,
  `null` without a `set` block), computed by the generator apart from
  the package; new cases pin what reaches a set id and what does not
  (a choice, names, the order of a segmented set's routes, models and
  `by` columns), against the ids the test suite stores (#89).
- A case's `data` column may be typed, `{"type": ..., "values": [...]}`
  (`number`, `integer`, `string` or `boolean`), so a runner written to
  0.1's case format must read that form to run the new cases; new cases show that a
  boolean key column matches no integer key: the fallback scores its rows,
  or the prediction is refused without one (#89).
- A segmented case states the model of each row (`expect.model`), which
  the runner compares when a case has it; no expected number moved (#87).
- New cases refuse card dates that are not days of the calendar, a rule
  every reader applies beyond the schema (#110).

## 0.1.0 (2026-12-18)

The first release. `dazmodel` stores fitted linear models as JSON and
scores them. One `dazmodel/1` file holds one or more models, and
`dm.load()` checks it and gives any model by name, position or id. It
needs Python 3.12 or later and NumPy alone; the `pandas` extra
(`pip install "dazmodel[pandas]"`) adds frame input and output.

### The file and its ids

- The `dazmodel/1` format, published as a JSON Schema (2020-12) that
  ships in the wheel as `dazmodel/schema/dazmodel-1.json`. A model holds
  its `spec` (terms with their chains and lags, coefficients, link,
  covariance and time layer), its `state` (origin, gap and anchor) and
  annotations. A file of several models may add a `set` that records
  which one was chosen, by whom and why, or that routes each row to the
  model of its segment.
- `canonical(obj)` gives the canonical JSON bytes that ids hash (sorted
  keys, ASCII, every number as binary64 hex). `identity(spec_or_model)`
  gives a model's `sha256:` id, computed from its `spec` alone, so
  re-anchoring or annotating a model keeps its id. A `str` subclass (a
  `(str, Enum)` member) is hashed and written as its value. `ModelSet.id`
  is the set's id, and recording a choice does not change it; a
  segmented set's id does not depend on the order of its models or of
  its `by` columns.
- `load(path_or_file)` reads a file into a `ModelSet`. It refuses a bad
  file with one `ValidationError` that lists every problem by JSON
  pointer: schema violations, duplicate keys, `NaN` and `Infinity`,
  numbers beyond binary64, integers of 2^53 or more, unknown keys in
  `spec` and `state` ("this model needs a newer dazmodel"), a wrong id,
  two models of one spec, a name that reads as an id, a covariance that
  is not symmetric, a `time.correction` other than the one the target
  chain takes, and, in a time-series model, a term on the target's own
  series. A model without a time layer may not have lags, differencing
  in a term's chain or a target chain. The limits are 64 MiB, 64 levels
  of nesting (counted from the file's root by the constructors too),
  1,000 models, 1,000,000 `draws`, 64 `set.by` columns and 4,000,000
  values allocated to rescore one check (rows × terms, draws × periods,
  residuals × periods, quadrature nodes × periods, and periods² through
  two or more differences). A refusal keeps its first 100 problems and
  counts the rest. Unknown keys elsewhere are kept. A `dazmodel/2` file
  raises `UnsupportedError`.
- `load` also rescores each model's stored `checks` and refuses a model
  whose mean differs by more than 1e-10 × max(1, |mean|).
- `Model` and `ModelSet` are immutable, and are validated however they
  are made (constructors, `from_dict`, `load`). `to_dict()` and `save()`
  write the same bytes for the same values: keys in schema order,
  shortest round-trip numbers. `save` refuses, before writing anything,
  a file larger than `load` reads. A text file gets the same UTF-8
  bytes, with LF, whatever its encoding or newline translation; a text
  stream with no binary buffer that would change them is refused.
  `load` reads a text file as its bytes, so the size limit counts
  bytes, as it does for a path.
- The errors are `DazmodelError` and its subclasses `ValidationError`
  (with `problems`), `UnsupportedError`, `InputError` (with `series` and
  `period`) and `AmbiguousModelError`. Each survives pickling with its
  problems and attributes, so a refusal crosses a process pool.

### Transformations

- Seven operations: `diff`, `seasonal_diff`, `log`, `logdiff`, `growth`,
  `logit` and `boxcox`. Each has `forward(x, lag=...)` and
  `inverse(y, anchor)` on NumPy arrays, and they match
  `dazflow.transforms`, except that `inverse` refuses an anchor outside
  the domain of the operation that continues from it (so `logdiff` and
  `log, diff` refuse the same anchors).
- `parse_chain(text)` reads `dazflow`'s text form (`"log, diff(lag=1)"`)
  into a `Chain` of operations, and `str` writes it back. An operation
  equals its object in a file (`{"op": "diff", "lag": 1}`).

### Scoring

- `Model.predict(data, *, levels=None, history=None, what="mean")`
  returns a `Prediction`, with `mean`, `lower` and `upper` (one row per
  level), `levels`, `scenario`, `period`, `origin`, `notes`, `frame()`
  and `to_dict()`.
- A model without a time layer scores rows from a DataFrame or a mapping
  of arrays, through the identity, logit or log link. `what="link"`
  gives the linear predictor itself. Intervals come from the stored
  covariance with Student t or normal quantiles, as statsmodels'
  `get_prediction` computes them. The default levels are 0.8 and 0.95,
  and a model with `uncertainty: null` has no intervals. The t quantile
  is pure Python and equals scipy's to 1e-12.
- A time-series model takes each scenario's driver paths in levels and
  returns the target's path in levels. The drivers go through their
  chains and lags, the trend counts periods from its start and the gap
  is anchored (`carry`, `decay` or `none`). The target goes back to its
  levels by the inverse of a linear chain, a smearing factor or smeared
  residuals, the lognormal closed form, 40-node Gauss-Hermite
  quadrature, or simulated paths for `growth`. The mean never depends on
  `levels` or the seed; only `growth` uses random numbers. `history`,
  the levels up to the origin, must agree with `state.anchor`.
- Missing drivers, gaps in the periods, non-finite or overflowing
  values (a masked entry of a NumPy masked array is missing), and a
  `history` that disagrees with the anchor or holds a level that is not
  finite are `InputError`s that name the series and the period. Values
  outside an input's fitted range are scored, with a note.
- A boolean column is read as a 0/1 indicator, as statsmodels and
  scikit-learn read it. `history` adds levels before the anchor and
  never replaces the anchor's. A scenario that runs past 9999,
  MultiIndex columns and integers past 64 bits are refused with a
  message that says what to do.
- A prediction variance that is negative only by rounding (at most
  1e-12 of |x|′|Σ||x|) is taken as the residual variance. A larger
  negative variance is refused, naming the row, or the scenario and
  period.
- Levels are binary64 numbers. A 0-d array is one level. A `float32`
  level is refused, and so is a level whose quantile rounds to 1. Each
  refusal is an `InputError`. `Prediction(...)` checks its levels and its
  index, and is immutable. The t quantile is correct below 1 degree of
  freedom, and infinite where it passes the largest double.

### Model sets

- `ms[key]` takes a position, a name, an id or a unique prefix of an id
  (`"sha256:28a8"`); a prefix two models share is an
  `AmbiguousModelError`. A `ModelSet` also has `in`, `names`, `default`,
  `predict` (the default model's), `select(key, *, reviewer=None,
  date=None, reason=None)`, `add(model)` and `table()`.
- `segmented(models, *, by, fallback=None)` builds a segmented set: one
  model per segment, keyed by the values of the `by` columns (a value, or
  a tuple of them for several columns). Its `predict` scores each row
  with its segment's model and returns one `Prediction` in the rows'
  order, equal number for number to each segment's rows scored on their
  own. Its columns may be of any array type (NumPy, a pandas Series,
  array, Categorical or Index, a masked array). A key matches by JSON
  equality: strings, booleans and Python or NumPy numbers (a `Fraction`
  or a `Decimal` matches no route). A row whose key has no route, or is
  missing, is an `InputError` naming the keys, unless the set has a
  `fallback` model, which scores those rows and adds a note. The file holds the routes (`by`, `routes`,
  `fallback`), which the set's id hashes; `load` refuses a route to a
  model not in the file, a key without exactly the `by` columns, two
  routes with one key, a key column of strings and integers, and a model
  no route reaches, or an integer key of 2^53 or more, written as a
  float. Before routing, `predict` checks every column of a mapping
  against the key columns' length. A segmented set of time-series models
  raises `UnsupportedError`, and it has no `default`.
- A `set.kind` this version does not know is refused ("needs a newer
  dazmodel").
- `Model.coefficients` maps each term's name to its estimate.
  `Model.equation(*, latex=False)` writes the equation as text or LaTeX.

### Adapters

- `from_statsmodels(res, *, name=None, target=None, terms=None,
  data=None)` exports the results of OLS, WLS, GLS, GLM (Gaussian with
  identity, Binomial with logit, Poisson with log), Logit and Poisson.
  The model holds the parameters, `cov_params()`, the residual standard
  deviation and the degrees of freedom, and scores and bounds as
  `get_prediction` does. `terms` maps each fitted column to its series,
  chain and lag, the constant or a trend.
- `from_sklearn(est, *, name=None, target=None, features=None,
  data=None)` exports LinearRegression, Ridge, RidgeCV, Lasso, LassoCV,
  ElasticNet, ElasticNetCV, binary LogisticRegression and
  PoissonRegressor, alone or after StandardScaler, MinMaxScaler,
  MaxAbsScaler or RobustScaler in a `Pipeline`. The scalers are folded
  into the coefficients, and the model has no intervals. A pipeline's
  feature names are those of its first step that is not `"passthrough"`.
- Both recognise their objects by class, without importing the library.
  They refuse to export unless the file reproduces the library's fitted
  values to 1e-10. With `data`, the frame the model was fitted on, they
  write the inputs' fitted range and one check, and a frame
  indexed by period gives a time-series model; a fit with a term on the
  target's own series is refused, as `load` refuses it. Other classes,
  families, links and pipeline steps are refused with `UnsupportedError`.
  Without `data`, `from_sklearn` compares its folded coefficients with
  `predict` at p + 1 points, and `from_statsmodels` checks nothing.
- A regularized statsmodels fit, a HAC fit whose `maxlags` is not an
  integer, and a trend outside years 0000 to 9999 are refused with a
  `DazmodelError`, not a raw exception. A repeated index label is
  refused with a message that names the label. A missing level that no
  chain reads is accepted. `features` may be a NumPy array or a pandas
  Index.

### Command line

- `dazmodel show FILE` prints the models, their ids and their equations.
  `dazmodel validate FILE` checks a file. `dazmodel predict FILE CSV
  [--model MODEL]` scores a long CSV with a `scenario` column (and a
  `period` column for a time-series model) and writes the CSV that
  `Prediction.frame()` gives, with `\n` line endings on every platform.
  `--model` takes a name, then a position (0 for the first model), then
  an id prefix. A blank line after the header is skipped, as pandas
  skips it, and an error names the line in the file.
  Every command writes UTF-8 whatever the locale's encoding, and a
  failure to write is an error, not a traceback. On a segmented file, `predict` routes the CSV's rows without
  `--model`, and `show` lists the routes.
- A refusal writes `dazmodel: error: <message>` on stderr and exits
  with 1. `predict` writes each of the prediction's notes (rows a
  fallback scored, values outside their fitted range) on stderr as
  `dazmodel: note: <note>`, and exits with 0. The command needs only
  NumPy, also runs as `python -m dazmodel`, and has `--version`.

### Conformance cases, examples and documentation

- 145 conformance cases, in `conformance/` in the repository and the
  sdist: files, inputs and expected outputs that another reader of the
  format must reproduce to a relative 1e-12. They cover every operation,
  lag, link, anchoring rule, correction and refusal of the format, and
  segmented sets by one and two key columns;
  `tools/make_conformance.py` writes them from statsmodels,
  scikit-learn, `dazflow` and scipy, never from `dazmodel`.
  `python -m dazmodel.conformance [DIRECTORY]` runs them.
- `examples/models.json` holds the design's two models, written by the
  adapters from synthetic data, with the scenarios and customers they
  score.
- `examples/macro.json` holds two models fitted on statsmodels' US
  `macrodata`, Okun's law and a consumption function, with two GDP and
  income scenarios for 2009Q4 to 2010Q4; the guide's Okun's law page
  scores them.
- A documentation site, <https://pedrobtz.github.io/py-dazmodel/>, with
  a Get started page and the reference of every public name.
