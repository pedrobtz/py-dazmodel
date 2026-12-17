# Changelog

## Unreleased

- `predict` raises only its `InputError` when a value overflows (the
  linear predictor, the variance or an interval's bound); NumPy's
  overflow `RuntimeWarning` no longer escapes first, which was an error
  under `-W error` (#14).
- `from_sklearn` leaves out of `fit.params` a parameter left at
  scikit-learn's `"deprecated"` or `"warn"` sentinel, such as 1.10's
  LogisticRegression `C`, `dual` and `intercept_scaling`: they are not
  values the estimator used (#14). `examples/models.json` is written
  again without them.
- `dazmodel predict` ends its CSV lines in `\n` on Windows too, where it
  wrote `\r\n` (#14).
- `load` and `ModelSet.from_dict` refuse a file whose
  `spec.time.frequency` is an array or an object with a
  `ValidationError` at that pointer; they raised `TypeError` (#29).
- A documentation site, <https://pedrobtz.github.io/py-dazmodel/>: the
  README as its home page, a Get started page whose output is pasted
  from a real run, and the API reference of every public name, with
  numpy docstrings. `Documentation` is in the package's URLs.
- `dazmodel.conformance.run_case` is in the module's `__all__`.
- The `dazmodel` command: `dazmodel show FILE` prints the models, their
  ids and their equations; `dazmodel validate FILE` checks a file;
  `dazmodel predict FILE CSV [--model NAME]` scores a CSV. The CSV is
  long, with a `scenario` column and an optional `period` column for a
  time-series model. The output is the CSV that `Prediction.frame()`
  writes. A refusal writes `dazmodel: error: <message>` on stderr and
  exits with 1. The command needs only NumPy; it also runs as
  `python -m dazmodel`, and has `--version`.
- `Model.coefficients` maps each term's name to its estimate.
  `Model.equation(*, latex=False)` writes the equation as text or LaTeX:
  `diff(logit(default_rate), lag=1)[t] = 0.0021 + 0.231*diff(unemployment, lag=1)[t] - ...`.
- The conformance cases, in `conformance/` in the repository and the
  sdist: 112 files, inputs and expected outputs that another reader of
  the format reproduces. They cover every operation, lag, link,
  anchoring rule, correction and refusal of the format, to a relative
  1e-12. `tools/make_conformance.py` writes them from statsmodels,
  scikit-learn, `dazflow` and scipy, never from `dazmodel`.
  `python -m dazmodel.conformance [DIRECTORY]` runs them.
- `examples/models.json`: the design's two models, written by
  `from_statsmodels` and `from_sklearn` from synthetic data, with the
  scenarios and customers they score.

- `dm.from_sklearn(est, *, name=None, target=None, features=None,
  data=None)` exports scikit-learn's LinearRegression, Ridge, RidgeCV,
  Lasso, LassoCV, ElasticNet, ElasticNetCV, binary LogisticRegression
  (the probability of `classes_[1]`) and PoissonRegressor, alone or last
  in a `Pipeline` after StandardScaler, MinMaxScaler, MaxAbsScaler or
  RobustScaler, which are folded into the coefficients. It is recognised
  by class without importing scikit-learn, has no intervals
  (`uncertainty: null`), and refuses to export unless the coefficients
  reproduce the estimator's `predict` (`predict_proba`) to 1e-10.
  `features` names the columns of a fit on an array, or maps columns to
  their series, chain and lag; `target` defaults to `name`. With `data`,
  the frame it was fitted on, it writes `inputs.range`, `fit.sample` and
  one check, and a frame indexed by period gives a time-series model.
  Multiclass LogisticRegression, other pipeline steps, several targets
  and float32 fits are refused with `UnsupportedError`.

- `dm.from_statsmodels(res, *, name=None, target=None, terms=None,
  data=None)` exports the results of statsmodels' OLS, WLS, GLS, GLM
  (Gaussian with identity, Binomial with logit, Poisson with log), Logit
  and Poisson, recognised by class without importing statsmodels. The
  model holds `params`, `cov_params()`, `cov_type`, `use_t`, `df_resid`
  and sqrt of `mse_resid`, and predicts and bounds as `predict` and
  `get_prediction` do on new data. `terms` maps each fitted column to its
  series, chain and lag, the constant or a trend; the target is the column
  statsmodels fitted (a fit on `np.log(y)` predicts `np.log(y)`).
- With `data`, the raw frame, `from_statsmodels` rebuilds the design and
  refuses to export unless the columns, the target and the fitted values
  match statsmodels' to 1e-10, naming the column; it writes
  `inputs.range` and one check. A frame indexed by period gives a
  time-series model, its `state` taken from the fit's last period
  (anchoring `decay` 0.5). Other classes (SARIMAX, GLSAR, RLM), other GLM
  families and links, offsets and exposures, and cluster covariance are
  refused with `UnsupportedError`.

- `ModelSet` is the loading interface: `ms[key]` by position, name or id
  (a unique prefix such as `"sha256:28a8"` is enough; a prefix shared by
  two models is an `AmbiguousModelError` naming them), `in`, `names`,
  `default` (the only or the selected model), `predict` (the default
  model's prediction, else `AmbiguousModelError`, never a list),
  `select(key, *, reviewer=None, date=None, reason=None)` and `add(model)`
  returning a new set, and `table()`, one plain row per model.
- `ModelSet.id` is the set id of design §5.6, which recording a choice
  does not change; `m.save` on a model taken from a set with a `set`
  block writes `provenance.set` with it, keeping the model's id.
- `load`, `from_dict` and the constructors rescore every model's `checks`
  with `predict` and refuse one whose mean differs by more than 1e-10 ×
  max(1, |mean|), naming the model, by pointer. A time-series check is
  one scenario, scored from the file's `state`, and names its `origin`.
- A file may not hold two models of one spec (one id), nor a model whose
  name starts with `sha256:`.

- `Model.predict(data, *, levels=None, history=None, what="mean")` scores
  a time-series model: `data` maps scenario names to each driver's path
  in levels (a frame indexed by the periods after the origin, or a
  mapping of arrays), `history` optionally gives the levels up to the
  origin and must agree with `state.anchor`. The drivers go through their
  chains and lags, the trend counts periods from its start, the gap is
  anchored (`carry`, `decay`, `none`), and the target goes back to its
  levels by the correction of design §8.4: the inverse of a linear
  chain, a smearing factor or smeared residuals, the lognormal closed
  form, 40-node Gauss-Hermite quadrature, or simulated `growth` paths in
  `dazflow`'s draw order. The mean never depends on `levels`, and only
  `growth` uses random numbers. Missing drivers, period gaps, non-finite
  values and a history that disagrees with the anchor are `InputError`s
  naming the series and period; values outside an input's fitted range
  are scored and noted, with or without a time layer.
- `Prediction.scenario` and `Prediction.period` label each row of a
  time-series prediction, and `origin` is the model's; `frame()` and
  `to_dict()` carry them.
- `load` refuses a `time.correction` other than the one design §8.4
  assigns to the target chain, a target chain with no correction, a
  smearing value of the wrong form, an integrating correction without
  `uncertainty`, and a covariance matrix that is not symmetric (to 1e-10
  in correlation units), each by JSON pointer.

- `Model.predict(data, *, levels=None, what="mean")` scores a model
  without a time layer, from a pandas DataFrame or a mapping of arrays:
  the linear predictor through the identity, logit or log link, or the
  linear predictor itself with `what="link"`. Intervals come from the
  stored covariance with Student t or normal quantiles, as statsmodels'
  `get_prediction` computes them: for a new observation when an identity
  link stores `residual_sd`, for the mean otherwise. The default levels
  are 0.8 and 0.95; a model with `uncertainty: null` has none and refuses
  `levels`. Missing or non-finite inputs are `InputError`s naming the
  series.
- `Prediction`: `mean`, `lower` and `upper` (one row per level), `levels`,
  `origin`, `notes`, `frame()` (pandas imported there only) and
  `to_dict()`.
- A Student t quantile in pure Python, equal to scipy's to 1e-12; NumPy
  stays the only dependency.
- Without `spec.time`, `load` refuses a term with a lag, a term chain with
  `diff`, `seasonal_diff`, `logdiff` or `growth`, and a target chain:
  rows are independent, so these would read the row above.
- `parse_chain(text)` reads a chain's text form (`"log, diff(lag=1)"`,
  `dazflow`'s grammar) into a `Chain`, a tuple of `Operation`s; `str` of
  either gives the text back. Each operation equals its object in a file
  (`{"op": "diff", "lag": 1}`), so a chain goes into a `spec` as it is.
  Bad text is a `ValidationError` naming each operation by pointer.
- The seven operations of design §6 (`diff`, `seasonal_diff`, `log`,
  `logdiff`, `growth`, `logit`, `boxcox`): `forward(x, lag=...)` and
  `inverse(y, anchor)` on NumPy arrays, matching `dazflow.transforms`. A
  value outside an operation's domain, a non-finite value and a too-short
  anchor are `InputError`s naming the series and the period.
- `InputError` has `series` and `period` attributes.
- `load(path_or_file)` reads a `dazmodel/1` file into a `ModelSet`, or
  refuses it with one `ValidationError` listing every problem by JSON
  pointer: duplicate keys, `NaN` and `Infinity`, numbers beyond binary64,
  integers of 2^53 or more, unknown keys in `spec` and `state` ("this
  model needs a newer dazmodel"), a wrong id, and files past the limits
  (64 MiB, 64 levels of nesting, 1,000 models, 1,000,000 `draws`). A
  `dazmodel/2` file raises `UnsupportedError`.
- `Model` and `ModelSet`: immutable, validated on every way in
  (constructors, `from_dict`, `load`), with `to_dict()` and `save()`;
  `save` writes the same bytes for the same values (keys in schema order,
  shortest round-trip numbers).
- The JSON Schema of the format, `dazmodel/schema/dazmodel-1.json` (JSON
  Schema 2020-12), ships in the wheel; `dazmodel` validates with its own
  code, not `jsonschema`.
- `canonical()` and `identity()` refuse nesting deeper than 64 levels with
  a `ValidationError` instead of a `RecursionError`.
- `canonical(obj)` and `identity(spec_or_model)`: the canonical JSON bytes
  ids hash (sorted keys, ASCII, every number as binary64 hex) and a model's
  `sha256:` id, computed from its `spec` alone (design §7.1). NaN,
  infinities and integers of 2^53 or more are refused by JSON pointer.
- The error classes: `DazmodelError` and its subclasses `ValidationError`
  (every problem by JSON pointer, in `problems`), `UnsupportedError`,
  `InputError` and `AmbiguousModelError`.
- Package identity: an installable, empty `dazmodel` (`__version__` from the
  installed metadata, NumPy the only dependency, a `pandas` extra), MIT
  licence, and CI with a quick and a full profile.
