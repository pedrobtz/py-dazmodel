# CLAUDE.md

<!-- markdownlint-disable-next-line MD013 -->
This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`dazmodel` stores fitted linear models as JSON and scores them. One file
format holds one or more models, with optional search and review context;
`dm.load()` returns a `ModelSet` that gives any model by name, position or
id. Sources are statsmodels results and scikit-learn estimators, through
adapters, and the portfolio's `dazsubset` (RFC 0089) and `dazflow`
(RFC 0079). Time-series models take scenario paths in levels and return
the target's path in levels, with intervals. Pure Python, NumPy the only
required dependency, pandas optional for frame input and output, no
compiled code, MIT. It never fits anything, and covers only models whose
prediction is a linear predictor with an optional link and AR errors
(design §4; AR errors are not scored yet).

## Shared conventions

<!-- r-skills: shared-rules -->

The shared rules come from the [r-skills](https://github.com/pedrobtz/r-skills)
plugin's `rules/`, loaded at session start because of the marker above: the
common part and the Python part. Never copy them here. Where this file and a
shared rule disagree, this file wins. Cloud sessions run without them.

## Where things are decided

- `.agents/design.md` is the single source of truth for what the package
  is and why: scope (§4), the file (§5), ids (§7), scoring semantics
  (§8), API (§9), adapters (§10), tests (§12) and decisions (§15;
  only D2 is open). A
  decision changes the design, with a dated one-line reason. It was
  adopted from RFC 0090 in `pedrobtz/packages`, which becomes a pointer
  here.
- `.agents/roadmap.md` owns the order of work: stages, exit criteria, CI
  tiers and issue links. Each stage is a sub-issue of `v0.1.0`, closed by
  one pull request titled like the stage, with `Closes #<n>`.
- Scoring semantics follow `dazflow`'s design (§5.1.1, §6, §7.7) and its
  code (`transforms/_builtin.py`, `models/_design.py`,
  `steps/forecast.py`) in `pedrobtz/py-dazflow`. Where this design and
  `dazflow` disagree on a projection, that is a bug in one of them, not a
  divergence.

## Current state

As of 2026-12-31: 0.2.0 and 0.1.0 are on PyPI.
`pyproject.toml` (hatchling, `numpy` the only dependency, a `pandas`
extra, the oracles in the dev group), the test
markers in `tests/conftest.py`, CI and `.agents/assurance.md`;
`canonical()`, `identity()` and the error classes; the JSON Schema, the
strict reader, `Model`, `ModelSet`, `load` and `save`; the
transformations (`Operation`, `Chain`, `parse_chain`); `Model.predict`
and `Prediction`, with the pure-Python t quantile, for models without a
time layer and for time-series models on scenario paths (anchoring and
the corrections of §8.4); `ModelSet` lookup by position, name and id
prefix, `default`, `predict`, `select`, `add`, `table`, the set id and
extraction citing it, and `checks` rescored on every way in;
`from_statsmodels` (OLS, WLS, GLS, GLM, Logit, Poisson), with the parity
refusal, `inputs.range`, a check and, from a frame indexed by period, a
time layer and `state`; `from_sklearn` (the linear estimators of §4,
binary LogisticRegression, PoissonRegressor, pipelines with affine
scalers folded in), checked against `predict`; `Model.coefficients`
and `Model.equation()`; the `dazmodel` command (`show`, `validate`,
`predict`); the conformance corpus in `conformance/`, its generator
and its runner; `examples/models.json`, written by both adapters; the
documentation site (`docs/great-docs.yml`, `README.md` as its home page,
`docs/user_guide/get-started.qmd` with output pasted from a real run, numpy
docstrings), built by `.github/workflows/docs.yml`; the assurance of
Stage 11: every row of `.agents/assurance.md` filled, the reader fuzzed
(`tests/test_fuzz.py`) with its reach measured, and mutation testing
(`.github/workflows/mutation.yml`); and the full profile green, with a
coverage floor, after Stage 12; the 0.1.0 section of `CHANGELOG.md`,
README installation from PyPI, and `.github/workflows/release.yml`
(Stage 13); segmented sets (`segmented`, a set of kind `segmented` whose
`predict` routes each row to its segment's model, with an optional
fallback; the CLI routes a segmented file's rows, Stage 14). Stage 15
(Review, #16): three critical reviews, their findings fixed in #57, #82
and #90, and the packaging review in #58; only the release (#17) is
left.

## Versions and dependents

The current version's parent issue is
[#1](https://github.com/pedrobtz/py-dazmodel/issues/1) (`v0.1.0`); the
release is tracked in
[#17](https://github.com/pedrobtz/py-dazmodel/issues/17). `version` in
`pyproject.toml` is the one source: `dazmodel.__version__` and
`dazmodel --version` read it from the installed metadata. Dependents:
`dazsubset` (RFC 0089, 0.1.0 on PyPI) writes `model` and `model_set` documents;
`dazflow` would export its chosen model after its 0.1.0, and whether its
forecast step calls `dazmodel` is open (D2).

## Commands

```sh
uv sync --all-extras          # install, with the dev group and the pandas extra
uv run pytest                 # tests, in random order (seed in the header)
uv run pytest -n auto         # the same in parallel, as the quick job runs them
uv run pytest -p no:randomly  # tests in file order
uv run pytest --randomly-seed=<seed>   # replay a CI order
uv run pytest -m core         # only the tests that need neither pandas nor an oracle
uv run pytest -n auto --cov=dazmodel --cov-branch   # as the quick job runs them
uv run ruff check .           # lint
uv run ruff format .          # format (CI runs `ruff format --check .`)
uv build                      # sdist and wheel into dist/
uv run twine check --strict dist/*
uv add '<pkg>>=<lowest>'      # a core dependency; then commit uv.lock
uv add --optional <extra> '<pkg>>=<lowest>'   # a package in an extra
uv add --dev '<pkg>>=<lowest>'                # a dev-group tool
uv run --resolution lowest-direct --isolated --all-extras --python 3.12 pytest
git checkout uv.lock          # the run above rewrites uv.lock in lowest-direct mode
HYPOTHESIS_PROFILE=full uv run pytest   # ten times the hypothesis examples, as the full profile
OMP_NUM_THREADS=1 uv run --all-extras mutmut run   # mutation testing ([tool.mutmut]; about an hour on 6 cores), then
uv run mutmut results            # the survivors; `mutmut show <name>` prints one's diff
uv run dazmodel show examples/models.json      # also validate FILE, predict FILE CSV [--model MODEL]
uv run dazmodel predict examples/models.json examples/scenarios.csv --model default_rate
uv run python -m dazmodel.conformance          # run conformance/ (or a DIRECTORY)
uv run python tools/make_conformance.py        # rewrite conformance/files and cases from the oracles
uv run python tools/make_examples.py           # rewrite examples/ through the adapters
uv run great-docs build       # the site into docs/_site (great-docs is in the dev group)
uv run great-docs preview     # serve it locally
gh workflow run release.yml --repo pedrobtz/py-dazmodel --ref main   # TestPyPI, then install and run
git tag v0.1.0 && git push origin v0.1.0   # PyPI, then the GitHub release (owner only, see #17)
```

mutmut copies the package into `mutants/` (ignored) and forks one
process per mutant. Run it with `HYPOTHESIS_PROFILE=mutation`, as the
workflow does, so a test gives the same verdict against every mutant. On
macOS, set `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES` and
`VECLIB_MAXIMUM_THREADS=1` too: without them a forked child that calls
scipy can crash, and mutmut reports the mutant as `segfault`. Linux, where
the workflow runs, needs neither. On every platform set
`OMP_NUM_THREADS=1`: scikit-learn's OpenMP pool deadlocks in a forked
child, and the hung mutants show as timeouts (#86). To run one group,
pass its patterns, e.g. `mutmut run 'dazmodel._quantile*'`.

The site build needs Quarto 1.11.9 on `PATH` (the `Docs` workflow installs
it; Positron ships one under `Contents/Resources/app/quarto/bin`). The
guide's output is pasted, not rendered: after changing what a block
prints, rerun it and paste again, or `tests/test_guide.py` fails.

Test markers (`tests/conftest.py`, `--strict-markers` is on): `core` marks
a test that needs neither pandas nor an oracle (the NumPy-only job runs
`pytest -m core`); `oracle("<distribution>", ...)` skips a test unless
those distributions are installed, and fails it instead when
`DAZMODEL_REQUIRE_ORACLES=1`, which `ci.yml` sets on every job that
installs the oracles (`quick`, `test`, `lowest`, `fuzz-reach`), so an
oracle missing from the lock fails the job. Put
`pytestmark = pytest.mark.core` on a module that qualifies. `conftest.py` imports hypothesis only if present,
because the NumPy-only job installs pytest and pytest-randomly alone.

A new dependency's lower bound is the oldest release that installs on
Python 3.12 and passes the lowest-direct run above.
`uv.lock` is committed and CI runs with `--frozen`, so relock (`uv lock`)
whenever `pyproject.toml` changes. A change to scoring that moves a
conformance number is a bug in one of the two, never a reason to
regenerate the corpus; regenerate it only when the generator gains cases
(its test fails until the committed corpus matches).

Lint and pytest come from the shared `tests.yml` of
[`py-actions`](https://github.com/pedrobtz/py-actions).
CI (`.github/workflows/ci.yml`): pull requests run `quick` (lint, then
pytest with every extra and branch coverage (`--cov-branch`) on Ubuntu /
3.13, failing below 100% of statements and branches, as the full test jobs
do; the floor measured at the third review, #79); pushes to `main`,
manual runs and pull requests labelled `full-ci` run `full` (the matrix,
lowest direct dependencies, NumPy only, package; the package job also
runs the installed wheel's `dazmodel` on `examples/` and its conformance
runner on `conformance/`). Its `changes` job skips
every other job when a pull request touches only `*.md` files (other
than `README.md`, whose code is tested) or `.agents/`. The full profile's
test jobs run hypothesis' `full` profile, and its `fuzz-reach` job fails
when the branch coverage of `_json.py` and `_schema.py` reached by the
hypothesis tests of `tests/test_fuzz.py` and `tests/test_schema.py`
alone falls below the floor set at Stage 11. One run per pull request
event does the work: a label other than `full-ci` runs nothing and
cancels nothing, and the `opened` run of a pull request opened with
`gh pr create --label full-ci` skips its jobs for the `labeled` run's
full profile (its own concurrency group, so neither is cancelled).
Labels: `full-ci`, `ci:docs`, `stage`, `mutation`, `gap`.

Mutation (`.github/workflows/mutation.yml`): mutmut on the modules
`[tool.mutmut]` lists (since #86, v0.2.0: `_ids`, `_transforms`,
`_corrections`, `_quantile`, `_estimates`, `_state`, `_inputs`,
`_prediction`, `_segmented`, `_cli`, `_container` and the adapters'
`_export` and `_sklearn`, about 8,500 mutants) against the test modules it
lists, in four jobs (numerics, container, inputs, adapters), weekly, on dispatch and on a pull request
labelled `mutation` (never otherwise, so it costs nothing per pull
request). It gates nothing: the survivors are in the job summary and an
artefact, to be read. `.agents/assurance.md` (Mutation) lists the
equivalent survivors with their reasons; a new survivor that marks a
missing oracle gets a test, or an issue labelled `gap`.

Release (`.github/workflows/release.yml`), by trusted publishing, with
no token: a `v*` tag that equals `v` + the version publishes to PyPI
(environment `pypi`, which waits for the owner's approval, as in
`py-dazflow`) and then makes the GitHub release with the
version's `CHANGELOG.md` section; a manual dispatch publishes to TestPyPI
(environment `testpypi`), installs that version into a clean environment
(its dependencies from PyPI alone) and runs `dazmodel --version`,
`validate` and `predict` on `examples/`; a pull request that changes the
file builds only. Every event fails without a `CHANGELOG.md` section for
the version (for a `.dev` version, `## Unreleased`). TestPyPI and PyPI keep a version's files for ever, so
dispatch once per version, on the release commit. The trusted publishers
(owner `pedrobtz`, repository `py-dazmodel`, workflow `release.yml`,
environments `pypi` and `testpypi`) are registered by the owner.

Docs (`.github/workflows/docs.yml`): builds the site with the locked
great-docs on Quarto 1.11.9 and fails on a docstring griffe misreads or a
`docs/great-docs.yml` it cannot parse; pushes to `main` deploy it to GitHub
Pages (environment `github-pages`, <https://pedrobtz.github.io/py-dazmodel/>).
Its own `changes` job builds only when `docs/great-docs.yml`, `README.md`,
`docs/user_guide/`, `src/`, `pyproject.toml`, `uv.lock` or the workflow
changed (against the pull request's base, or the previous `main`); a
manual run always builds and deploys.

## Architecture

To be written as stages land; see `.agents/design.md` §5 to §10.

- `src/dazmodel/_errors.py`: `DazmodelError` and its subclasses (§9).
- `src/dazmodel/_ids.py`: `canonical()` and `identity()` (§7.1).
- `src/dazmodel/schema/dazmodel-1.json`: the published JSON Schema (§5),
  shipped in the wheel. `src/dazmodel/_schema.py` interprets the subset
  of 2020-12 it uses (`problems`) and lays a document out as `save`
  writes it (`shaped`); a new keyword in the schema needs code there, and
  `tests/test_schema.py` fails until it has it.
- `src/dazmodel/_json.py`: strict parsing (`read`, `parse`), `plain`
  (the same rules for Python objects) and `dumps`.
  `src/dazmodel/_limits.py`: the limits of §7.3 (size, which `save`
  keeps to too, depth, models, draws, `set.by` columns, the values a
  values a check's rescoring allocates, `MAX_RESCORED`, and the problems a
  `ValidationError` keeps, `MAX_PROBLEMS`) and the tolerances (§5.3,
  §8.6, §10.1).
- `src/dazmodel/_container.py`: `Model`, `ModelSet`, `load`, and the
  checks a schema cannot state (`_model_problems`, `_set_problems`,
  `_id_problems`, `_symmetry_problems`, `_correction_problems`,
  `_card_problems` for the card's calendar dates), then
  `_check_problems`, which rescores a model's `checks` with `predict`
  (after `_rescored` has bounded what that allocates, §7.3)
  once the model has no other problem (§8.6). A `Model` taken from a
  `ModelSet` with a `set` block is a copy that knows the set id
  (`_in_set`), which `Model.save` writes to `provenance.set`; it is not
  one of the model's values. `ModelSet._unchecked` builds a set from
  models already checked. `_ids.set_identity` is the set id (§5.6).
  `segmented()`, at its end, builds a segmented set through the
  `ModelSet` constructor. `_schema.Found` indexes problems by pointer
  prefix, so "has this part a problem?" is constant time (#67).
  `save` writes a text file's bytes to its buffer (`_is_text`,
  `_refuse_changing`, #62).
- Model terms (D26, §5.3, §8.8) have no module: `_container._term_problems`
  checks them for every way in, a `Model` holds the models it reads
  (`members`, `_bind`; `_bound` gives a set's readers the set's own
  models), and `_predict._members` scores them. `_inputs.series_of` is the
  series a model reads, its members' included: use it, not `spec.terms`,
  to ask what `data` must hold.
- `src/dazmodel/_segmented.py`: segmented sets (§5.6, §8.7, D17): key
  tokens (`token`, JSON equality, None for a missing value), the reader's
  checks (`problems`, `refuse_time`), the `set` block `segmented` writes
  (`block`) and routed scoring (`predict`, which `ModelSet.predict`
  calls): one `_predict.predict` call per route on its rows alone, with
  `rows=` the rows' positions in the data, so errors and notes name
  them.
- `src/dazmodel/_state.py`: a time-series model's `state` (§5.4, D25),
  shared by an export and `Model.reanchor`: `windows` and `anchor` (the
  levels up to the origin each series' chains and lags read), `gap` and
  `link_scale`, and `reanchor`, the new state from a caller's history,
  with η at the origin rebuilt by `_predict._time_design`.
- `src/dazmodel/_transforms.py`: the operations of §6 (`Operation`, one
  private subclass each), `Chain` (forward with a term lag, inverse with an
  anchor, `consumed`) and `parse_chain`; errors name the series and period
  through `InputError.series` and `.period`.
- `src/dazmodel/_periods.py`: period labels as pandas prints them, to
  and from ordinals (`ordinal`, `label`, `labels`).
- `src/dazmodel/_predict.py`: `predict`, which `Model.predict` calls; it
  dispatches to `_predict_rows` (no time layer) or `_predict_time`.
  `_design` and `_time_design` build the term matrix, `_past` merges
  `state.anchor` and `history`, `_anchoring` is §8.3, `_variance` is
  x′Σx plus the residual variance, `_quantile` and `_inverse_link` the
  rest of §8.5, `_range_notes` the out-of-range notes.
  `src/dazmodel/_inputs.py` reads `data` and `history` (`columns`,
  `scenarios`, `history`, `agreeing`). `src/dazmodel/_corrections.py`:
  §8.4, the correction a target chain takes (`assigned`, which the
  reader applies) and `back_transform` (linear, smearing, closed form,
  40-node Gauss-Hermite quadrature, simulated `growth`).
  `src/dazmodel/_prediction.py`: `Prediction`.
  `src/dazmodel/_quantile.py`: `t_quantile` and `normal_quantile`
  (D13).
- `src/dazmodel/adapters/`: `from_statsmodels` (`_statsmodels.py`:
  recognition by `res.model`'s module and class name, `SUPPORTED`, and
  what it reads from a results object into a `Fitted`) and the part
  every adapter shares (`_export.py`: `columns` and `target_of` read
  `terms` and `target`, `export` rebuilds the design from `data` and
  checks it to `_limits.PARITY`, builds the time layer, `state`,
  `inputs.range` and the check), and `from_sklearn` (`_sklearn.py`:
  recognition by public package and class name, `SUPPORTED` and
  `SCALERS`, the fold of the scalers, `_probe`, the check of the folded
  coefficients on the link scale (`decision_function`, the log of a
  Poisson `predict`) at the scalers' centre and each unit column, D24).
  scikit-learn keeps no design or target, so its `Fitted` has
  `exog=None` and a `predict` function, and `export` rebuilds the design
  from `data` alone (all its rows, from the first period its chains read)
  and compares `predict` there. Parity is measured on the scale of the
  sum compared (`Fitted.size(x)`, `_export._parity_scale`, D20).
- `src/dazmodel/_equation.py`: `equation(spec, *, latex=False)`, which
  `Model.equation` calls (design §9).
- `src/dazmodel/_estimates.py`: `estimates(spec, level)`, the coefficient
  table (`COLUMNS`), which `Model.estimates` and `ModelSet.estimates` call
  (design §9, D22).
- `src/dazmodel/_cli.py`: the `dazmodel` command (`main`, the console
  script; `src/dazmodel/__main__.py` for `python -m dazmodel`). It reads
  the CSV with the `csv` module (`_read_csv`, `_columns`, `_scenarios`,
  and `_routed_columns` for a segmented file) and writes `Prediction.frame()`'s CSV by hand (`_write`), then
  every output as UTF-8 bytes to the stream's buffer (`_emit`, #64), so it needs
  no pandas; `_inputs.frame_periods` checks a `period` column.
- `src/dazmodel/conformance.py`: the conformance runner, public (`run`,
  `run_case`, `Result`, `main`; `python -m dazmodel.conformance`).
  `conformance/` (in the sdist, not the wheel) holds `files/`, `cases/`
  and `README.md`, the case format; `tools/make_conformance.py` writes
  `files/` and `cases/` from the oracles and never imports `dazmodel`.
  `examples/` holds `models.json`, `scenarios.csv` and `customers.csv`,
  and `macro.json` (`okun` and `consumption`, OLS fits on statsmodels'
  US `macrodata`) with `macro_scenarios.csv`, all written by
  `tools/make_examples.py` through the adapters.
- Public names are re-exported from `src/dazmodel/__init__.py`.
- The documentation site is `docs/great-docs.yml` (the API reference groups),
  `README.md` (the home page), `docs/user_guide/get-started.qmd`,
  `docs/user_guide/okuns-law.qmd` and the
  docstrings (numpy parser). A new public name goes into a `reference`
  group, and each of its parameters into its docstring's `Parameters`
  section, or `tests/test_docs.py` fails.

## Invariants that are easy to break

All are fixed by the design; each breaks a promise the package makes.

- **NumPy is the only required dependency.** pandas is imported inside
  the functions that take or return frames, never at module level, so
  `import dazmodel` works without it. The t quantile is pure Python
  (D13). statsmodels, scikit-learn, scipy and `dazflow` are test oracles
  only; adapters recognise their objects by module name and never import
  them.
- **The id hashes `spec`, and only `spec`.** `state` (origin, gap,
  anchor) and annotations stay out, so re-anchoring keeps an approved
  model's id. Every JSON number is hashed as binary64 hex, integers
  included; changing the canonical form (`dazflow` D16) changes every
  stored id and breaks the trace from production to its set.
- **Unknown keys are refused in `spec` and `state`, ignored elsewhere.**
  This rule is the versioning scheme (§7.2). Accepting an unknown key in
  `spec` scores a model the reader does not understand.
- **Point forecasts never depend on the seed or on `levels`.**
  Corrections are closed forms, smearing or quadrature; only `growth`
  targets simulate (§8.4). The standard error is stored, never read back
  from an interval as `dazflow` does today.
- **Coefficients are on the caller's input scale.** Adapters fold
  scalers in and, given the fit's `data`, refuse to export unless the
  document reproduces the library's fitted values to 1e-10 (without it,
  `from_sklearn` probes `predict`, and `from_statsmodels` checks nothing).
- **Loading is validating.** A file that `load` returns has passed the
  schema, strict parsing (no duplicate keys, no NaN), its ids and its
  `checks`. Never add a path that builds a `ModelSet` from a file
  without them.

## Testing

`tests/test_canonical.py` compares `canonical()` with the bytes
`dazflow`'s `Dataset.fingerprint()` hashes, on generated datasets;
`tests/test_identity.py` stores the ids of design §11.
`tests/test_schema.py` compares the validator's verdicts with
`jsonschema`'s on the example files in `tests/files/` (§11's, and four
that use every field, a segmented set's among them), on mutations of them and on generated files;
`tests/_documents.py` holds the examples, the mutations and the
hypothesis strategy for valid files. `tests/test_parse.py` asserts each
refusal's pointer, and each limit at limit − 1, limit and limit + 1;
`tests/test_roundtrip.py` checks `save` and `load`.
`tests/test_modelset.py` covers lookup, `default`, `predict`, `select`,
`add`, `table`, the set id (stored hashes computed apart from the
package), extraction, unique ids and names, and the rescoring of checks
(with `Model.predict` as the oracle, and the 1e-10 tolerance straddled).
The example files store exact check means, and the hypothesis strategy
writes its checks with `predict`, so a spec edit in a test drops the
model's checks (`_refit` in `tests/test_parse.py`).
`tests/test_transforms.py` compares the operations, chains, term lags,
domain errors and text form with `dazflow.transforms` (pandas and dazflow
imported inside the oracle tests), with the round trip and §6's table as
`core` tests. `tests/test_predict_linear.py` compares means and intervals
with statsmodels' `get_prediction` (OLS and GLM, specs written from the
fitted results in the test) and holds the `core` refusals and the
no-pandas test; `tests/test_tquantile.py` compares the t quantile with
`scipy.stats.t.ppf`. `tests/test_corrections.py` compares §8.4's
corrections with `scipy.integrate.quad`, `dazflow`'s `back_transform` and
its simulated means; `tests/test_predict_time.py` scores whole
time-series models against `dazflow` (`Design.future`, `adjustment`,
`back_transform`, given intervals that encode the model's σ exactly) and
holds the scenario and history refusals.
`tests/adapters/test_statsmodels.py` compares every exported form with
the results object's `predict` and `get_prediction` on new data, and a
time-series export with `dazflow`'s projection of the same fit; it holds
the refusals (class, family and link, offset, covariance type, mapping,
target, parity at 1e-10 straddled, data) and two `core` tests: the
adapters import without statsmodels, and a results object made of
classes named like statsmodels' exports.
`tests/adapters/test_sklearn.py` compares every estimator with its
`predict` (`predict_proba[:, 1]`) on new data to 1e-10, every scaler
folded into a pipeline with the pipeline's `predict` to 1e-12, and a
time-series export with `dazflow`'s projection scored by `predict`; it
holds the refusals (class, pipeline step, multiclass, several targets,
float32, features, target, trend start) and `core` tests on estimators
made of classes named like scikit-learn's (recognition, the fold, both
parity paths straddled at 1e-10).
`tests/test_conformance.py` runs every case of `conformance/` (one test
each, `core`) and the runner as a module, shows that a case tampered
past its tolerance fails and within it passes, checks what the corpus
covers, reruns `tools/make_conformance.py` with `dazmodel`'s import
blocked and finds the committed corpus again (numbers to a relative
1e-13), and validates every file that loads with `jsonschema`.
`tests/test_model_terms.py` (`core`) compares a model of models with the
weighted sum of its members' own predictions, and holds the refusals by
pointer, extraction, equality, checks and segmented routing.
`tests/test_segmented.py` (`core`, with pandas and hypothesis tests
guarded) compares a segmented set's prediction with each route's rows
scored by its own `Model.predict`, bit for bit (its property tests
draw missing values, integral floats, booleans, `str` subclasses and
frames, against a JSON-equality oracle written apart), and holds the
matching rules, the refusals by pointer, the set id against `hashlib` and the
constructor; `tests/files/segmented.json` is its example file.
`tests/test_cli.py` compares `dazmodel predict`'s output with
`Prediction.frame()` written by pandas, character for character, holds
the `core` refusals (each exits 1 with the library's message) and runs
the command without pandas. `tests/test_equation.py` evaluates the text
equation with `dazflow.transforms` against `predict(what="link")` and
compares `coefficients` with statsmodels' `params`.
`tests/test_examples.py` checks `examples/` against §11, `macro.json`'s
coefficients against a statsmodels refit and the command line on
`macro_scenarios.csv` against `Model.predict`, and reruns
`tools/make_examples.py`. `tests/test_guide.py` runs every Python block
of `docs/user_guide/get-started.qmd` and `docs/user_guide/okuns-law.qmd`
on a copy of `examples/` and compares what each prints with the output block pasted after it (numbers to a
relative 1e-9), runs the `dazmodel` lines of its `sh` blocks the same
way, and runs the README's Python block without pandas (`core`).
`tests/test_fuzz.py` fuzzes the reader: arbitrary bytes into `load`
(only a `DazmodelError` may come out), JSON text near and far from
valid into `parse` against Python's `json` with design §7.3's rules
applied apart from the package, and mutated generated files through
`ModelSet.from_dict` and `load` against `jsonschema`'s verdict (a file it
refuses must not load), checks that `ModelSet.from_dict` and every way
of `load` give one verdict, and that most generated models carry a
check for `load` to rescore; it also checks the hypothesis profiles the
workflows rely on. Tests that mutation testing showed missing say so in
a comment (`Mutation testing (Stage 11)`).
`tests/test_docs.py` checks that every name in the public `__all__`s is
in a `docs/great-docs.yml` reference group and that every public function,
method and class documents each parameter (`core`). A module with
hypothesis tests defines them only when hypothesis is installed, so the
NumPy-only job can still collect it. The design's §12 lists the oracles: conformance cases in the
repository (files, inputs and expected outputs to 1e-12, the contract
other implementations meet), statsmodels' `get_prediction`,
scikit-learn's `predict`, `dazflow`'s forecast, scipy's t quantile,
stored id hashes and the published JSON Schema.
