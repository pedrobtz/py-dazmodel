# dazmodel: roadmap

Status: draft 2026-12-16; re-planned 2026-12-17 (Stage 14, segmented models, added before the Review at the owner's request). Implements [design.md](design.md).
Target: v0.1.0, the first PyPI release.
Tracking: [v0.1.0 (#1)](https://github.com/pedrobtz/py-dazmodel/issues/1),
with one sub-issue per stage;
[PyPI-release (#17)](https://github.com/pedrobtz/py-dazmodel/issues/17).

Adapted from the `pkg-roadmap` skill for R packages, as `py-dazflow`'s
roadmap is: GitHub Actions running pytest replace r-actions, and a PyPI
release replaces the CRAN submission.

## Starting point

As of 2026-12-16 the repository has no commits. It holds
`.agents/design.md`, this roadmap, `CLAUDE.md` and an unexecuted
`docs/user_guide/get-started.qmd`. No `pyproject.toml`, source, tests or CI.

## Scope of 0.1.0

The 0.1 line of design [§4](design.md#4-scope-the-linear-family): the
container with `spec`, `state`, annotations and a `set` with `kind`,
`entries` and `selected`; the identity, logit and log links; every
operation of §6; the time layer with anchoring and §8.4's corrections;
intervals; `load`, `ModelSet`, `Model`, `Prediction`; ids and strict
parsing; `checks`; both adapters; the JSON Schema; the conformance cases;
the command line. Everything else is under [After 0.1.0](#after-010).

## CI policy

- **`quick`**, under five minutes: `ruff check`, `ruff format --check`,
  and pytest in random order (pytest-randomly, seed printed) with
  coverage, on Ubuntu, Python 3.13, latest dependencies, every oracle of
  design §12.1 installed.
- **`full`**: pytest on Ubuntu and Windows × Python 3.12–3.14 and macOS ×
  3.12 and 3.14; a lowest-direct-dependencies job
  (`uv run --resolution lowest-direct`); a **NumPy-only** job that
  installs the package without pandas or any oracle and runs the tests
  marked `core`; build sdist and wheel, `twine check`, and, from Stage 9,
  `dazmodel validate` and `dazmodel predict` from the installed wheel on
  the example file.

Pull requests run `quick`; pushes to `main` and pull requests labelled
`full-ci` run `full`. A pull request's superseded runs are cancelled; a
push to `main` never is. Documentation-only pull requests (Markdown,
`.agents/`) skip the tests. A stage earns `full` only when the full set
checks something the stage introduces and later stages build on.

## Stages

| Stage | Title | CI | Issue | Pull request | Done |
| --- | --- | --- | --- | --- | --- |
| 0 | [Package identity](#stage-0--package-identity) | quick | [#2](https://github.com/pedrobtz/py-dazmodel/issues/2) | [#18](https://github.com/pedrobtz/py-dazmodel/pull/18) | 2026-12-16 |
| 1 | [Canonical form and ids](#stage-1--canonical-form-and-ids) | quick | [#3](https://github.com/pedrobtz/py-dazmodel/issues/3) | [#19](https://github.com/pedrobtz/py-dazmodel/pull/19) | 2026-12-16 |
| 2 | [Container, strict parsing and schema](#stage-2--container-strict-parsing-and-schema) | quick | [#4](https://github.com/pedrobtz/py-dazmodel/issues/4) | [#20](https://github.com/pedrobtz/py-dazmodel/pull/20) | 2026-12-16 |
| 3 | [Transformations](#stage-3--transformations) | quick | [#5](https://github.com/pedrobtz/py-dazmodel/issues/5) | [#21](https://github.com/pedrobtz/py-dazmodel/pull/21) | 2026-12-16 |
| 4 | [Linear predictions, links and intervals](#stage-4--linear-predictions-links-and-intervals) | quick | [#6](https://github.com/pedrobtz/py-dazmodel/issues/6) | [#22](https://github.com/pedrobtz/py-dazmodel/pull/22) | 2026-12-17 |
| 5 | [Time-series scoring](#stage-5--time-series-scoring) | full | [#7](https://github.com/pedrobtz/py-dazmodel/issues/7) | [#23](https://github.com/pedrobtz/py-dazmodel/pull/23) | 2026-12-17 |
| 6 | [ModelSet, checks and selection](#stage-6--modelset-checks-and-selection) | quick | [#8](https://github.com/pedrobtz/py-dazmodel/issues/8) | [#24](https://github.com/pedrobtz/py-dazmodel/pull/24) | 2026-12-17 |
| 7 | [statsmodels adapter](#stage-7--statsmodels-adapter) | quick | [#9](https://github.com/pedrobtz/py-dazmodel/issues/9) | [#25](https://github.com/pedrobtz/py-dazmodel/pull/25) | 2026-12-17 |
| 8 | [scikit-learn adapter](#stage-8--scikit-learn-adapter) | quick | [#10](https://github.com/pedrobtz/py-dazmodel/issues/10) | [#26](https://github.com/pedrobtz/py-dazmodel/pull/26) | 2026-12-17 |
| 9 | [Conformance cases and command line](#stage-9--conformance-cases-and-command-line) | full | [#11](https://github.com/pedrobtz/py-dazmodel/issues/11) | [#27](https://github.com/pedrobtz/py-dazmodel/pull/27) | 2026-12-17 |
| 10 | [Documentation site](#stage-10--documentation-site) | quick | [#12](https://github.com/pedrobtz/py-dazmodel/issues/12) | [#28](https://github.com/pedrobtz/py-dazmodel/pull/28) | 2026-12-17 |
| 11 | [Assurance](#stage-11--assurance) | quick | [#13](https://github.com/pedrobtz/py-dazmodel/issues/13) | [#31](https://github.com/pedrobtz/py-dazmodel/pull/31) | 2026-12-17 |
| 12 | [Full CI](#stage-12--full-ci) | full | [#14](https://github.com/pedrobtz/py-dazmodel/issues/14) | [#38](https://github.com/pedrobtz/py-dazmodel/pull/38) | 2026-12-17 |
| 13 | [v0.1.0 readiness](#stage-13--v010-readiness) | full | [#15](https://github.com/pedrobtz/py-dazmodel/issues/15) | [#39](https://github.com/pedrobtz/py-dazmodel/pull/39) | 2026-12-17 |
| 14 | [Segmented models](#stage-14--segmented-models) | full | [#40](https://github.com/pedrobtz/py-dazmodel/issues/40) | [#50](https://github.com/pedrobtz/py-dazmodel/pull/50) | 2026-12-17 |
| 15 | [Review](#stage-15--review) | full | [#16](https://github.com/pedrobtz/py-dazmodel/issues/16) | [#57](https://github.com/pedrobtz/py-dazmodel/pull/57), [#58](https://github.com/pedrobtz/py-dazmodel/pull/58), [#82](https://github.com/pedrobtz/py-dazmodel/pull/82), [#90](https://github.com/pedrobtz/py-dazmodel/pull/90) | 2026-12-18 |

The two `full` feature stages:

- **Stage 5** — the scoring numbers that conformance freezes at 1e-12
  must hold on Windows, macOS and the lowest NumPy before Stages 6–9
  build on them.
- **Stage 9** — the conformance corpus and the installed-wheel command
  line are what other implementations and the package job rely on;
  every platform must reproduce the corpus before it is published.

## Stage 0 — Package identity

**Issue.** [#2](https://github.com/pedrobtz/py-dazmodel/issues/2), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `quick`.

**Goal.** An installable, empty `dazmodel` on `main`, licensed, linted and
checked by CI on every pull request.

**Work.**

- `pyproject.toml` (hatchling, `requires-python = ">=3.12"`, MIT, project
  URLs, classifiers, `numpy` the only dependency, a `pandas` extra), a dev
  group with ruff, pytest, pytest-randomly, pytest-cov, pytest-xdist,
  hypothesis and the oracles of design §12.1 (statsmodels, scikit-learn,
  scipy, jsonschema, dazflow); `src/dazmodel/__init__.py` with
  `__version__` from package metadata; `uv.lock`.
- `LICENSE` (MIT); `.agents/` excluded from the sdist.
- `tests/conftest.py`: the `core` marker (tests that need neither pandas
  nor an oracle) and `@pytest.mark.oracle("<distribution>")`, which skips
  only when that distribution is not installed; hypothesis profiles
  `quick` and `full` from `HYPOTHESIS_PROFILE`.
- `.github/workflows/ci.yml` with both profiles (the NumPy-only job
  included), the `full-ci` label switch, the documentation-only skip and
  a `concurrency` block; labels `full-ci` and `ci:docs` created.
- `CHANGELOG.md` with `## Unreleased`; `CLAUDE.md` commands section
  filled; `.agents/assurance.md` from `templates/assurance.md` in
  `pedrobtz/packages`, adapted for Python, declaring `untrusted-input`
  (`load`), `spec` (the format) and `emits` (`save`, the command line).

**Tests.**

- The package imports and `dazmodel.__version__` equals the installed
  metadata version: `importlib.metadata`, in `tests/test_package.py`.
- `import dazmodel` imports neither pandas nor any oracle: `sys.modules`
  after import in a subprocess, in `tests/test_package.py`.

**Exit criteria.**

- The quick profile is green on the pull request in under five minutes.
- `uv build` produces an sdist without `.agents/`.
- Both tests exist and were seen to fail before what they check was
  wired.

**Design.** [§3](design.md#3-goals-and-non-goals) (goal 8).

**Recorded at implementation (2026-12-16).** `tests/conftest.py` imports
hypothesis only if present, because the NumPy-only job installs pytest and
pytest-randomly alone. The package ships `py.typed` and a short
`README.md` (the readme the metadata names). The assurance file's rows are
all `gap #13` (Stage 11), as nothing is built yet.

## Stage 1 — Canonical form and ids

**Issue.** [#3](https://github.com/pedrobtz/py-dazmodel/issues/3), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `quick`.

**Goal.** `canonical()` and `identity()` give every producer the same id,
before anything is stored under one.

**Work.**

- `canonical(obj) -> bytes` and `identity(spec_or_model) -> str` (design
  §7.1): sorted keys, `,` and `:`, ASCII, every number as binary64 hex,
  −0.0 as 0.0, refusal of non-finite numbers and integers at or beyond
  2^53.
- The error hierarchy of §9 (`DazmodelError` and its subclasses).

**Tests.**

- Canonical bytes equal `dazflow`'s canonical serialiser on generated
  objects (hypothesis): `dazflow` oracle, in `tests/test_canonical.py`.
- `2` and `2.0`, `0.0` and `-0.0` give one id; a changed digit in any
  number changes it: in `tests/test_identity.py`.
- Ids of the two models in design §11 (with the `…` filled) are stored in
  the suite and reproduced: in `tests/test_identity.py`.
- NaN, infinity and an integer of 2^53 are refused with their path: in
  `tests/test_canonical.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The quick profile is green.

**Design.** [§7.1](design.md#71-ids).

**Recorded at implementation (2026-12-16).** `dazflow` has no generic
canonical serialiser: its §5.1.1 form is `Dataset.fingerprint()`. The
differential test generates datasets, records the bytes `fingerprint()`
hashes, and compares them with `canonical()` of the same document; where
the two forms differ on purpose (integers, NaN) is written in design §7.1.
Generic nesting and key order are checked against Python's `json` reading
the bytes back. The hypothesis tests are defined only where hypothesis is
installed, so the NumPy-only job still collects `tests/test_canonical.py`.
The error classes have their own `tests/test_errors.py`. Design §11's ids
are filled, and §9's id-prefix example follows them; §5.7's incumbent and
refit ids stay illustrative.

## Stage 2 — Container, strict parsing and schema

**Issue.** [#4](https://github.com/pedrobtz/py-dazmodel/issues/4), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `quick`.

**Goal.** Any `dazmodel/1` file loads into frozen objects, or is refused
with every problem by JSON pointer, and saves deterministically.

**Work.**

- `src/dazmodel/schema/dazmodel-1.json` (JSON Schema 2020-12 with `$id`),
  shipped in the wheel, for the container, `spec`, `state`, annotations
  and `set` (design §5).
- A strict reader: duplicate keys, `NaN` and `Infinity` refused; limits
  on nesting depth, file size, `draws` and model count; unknown keys
  refused in `spec` and `state`, ignored elsewhere; ids checked.
- `dazmodel`'s own validator (no `jsonschema` at runtime) raising one
  `ValidationError` that lists every problem by JSON pointer.
- `Model` and `ModelSet` as frozen data (`from_dict`, `to_dict`, `save`)
  without prediction; `load` returning a `ModelSet`; deterministic
  `save` (schema key order, shortest round-trip numbers).

**Tests.**

- Validator verdicts equal `jsonschema`'s on every example, on mutated
  copies and on hypothesis-generated files: `jsonschema` differential, in
  `tests/test_schema.py`.
- Duplicate keys, non-finite numbers, unknown `spec` and `state` keys,
  a wrong id and each limit at `limit` and `limit + 1` are refused with
  the right pointer; unknown annotation keys load: in
  `tests/test_parse.py`.
- `save` then `load` gives equal values and ids, and saving twice gives
  the same bytes (hypothesis): in `tests/test_roundtrip.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The `untrusted-input` row of `.agents/assurance.md` names these tests.
- The quick profile is green.

**Design.** [§5](design.md#5-the-file), [§7.2](design.md#72-versions),
[§7.3](design.md#73-strict-parsing), [§9](design.md#9-api).

**Recorded at implementation (2026-12-16).** The limits (64 MiB, 64
levels, 1,000,000 `draws`, 1,000 models) and their reasons are in design
§7.3; the schema's reading of §5's tables in §5.1 to §5.6. A file of a
later major version is an `UnsupportedError`, a newer key inside `spec`
or `state` a `ValidationError` problem (§7.2). Besides the three test
files named above, `tests/test_container.py` covers `Model` and
`ModelSet` built in Python, and `tests/_documents.py` holds the example
files of `tests/files/`, their mutations and the hypothesis strategy.
`m.save` writes a file of one model with the same id; citing the set id
in `provenance.set` on extraction stays with Stage 6. The package job of
the full profile also checks that the wheel ships the schema.

## Stage 3 — Transformations

**Issue.** [#5](https://github.com/pedrobtz/py-dazmodel/issues/5), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `quick`.

**Goal.** Every operation of the design, forward and inverse, in NumPy,
with the text form for display.

**Work.**

- The seven operations of design §6 as objects, forward and inverse
  with an anchor, and term lags.
- `parse_chain(text)` and the text form of a chain.

**Tests.**

- Forward and inverse of every operation equal `dazflow.transforms` on
  generated series and parameters: `dazflow` oracle, in
  `tests/test_transforms.py`.
- Inverse of forward returns the series, with the anchor, for every
  chain of up to three operations (hypothesis): in
  `tests/test_transforms.py`.
- Domain errors (log of a non-positive value, logit outside (0, 1),
  growth on a zero) are `InputError` naming the series and period: in
  `tests/test_transforms.py`.
- `parse_chain` of each text form gives the object, and printing the
  object gives the text: in `tests/test_transforms.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The quick profile is green.

**Design.** [§6](design.md#6-transformations).

**Recorded at implementation (2026-12-16).** The operations are
`Operation`s, read-only mappings equal to their objects in the file, and
a chain is a `Chain`, a tuple of them, which `parse_chain` returns (design
§6, §9). How series names and periods reach the transforms, what
`forward` returns, what `inverse` reads from the anchor, and each
deliberate difference from `dazflow` are in design §6. `InputError`
gained `series` and `period` attributes (§9), tested in
`tests/test_errors.py`. Beyond the four tests named above, the suite
compares the term lags, `consumed` and the first period outside a domain
with `dazflow`, and the operation objects' verdicts with `jsonschema`.
`dazflow`'s `inverse` raises on an empty chain (a `zip(strict=True)` in
its `transforms/_base.py`), so the oracle helper treats the empty chain
as the identity there.

## Stage 4 — Linear predictions, links and intervals

**Issue.** [#6](https://github.com/pedrobtz/py-dazmodel/issues/6), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `quick`.

**Goal.** A model without a time layer predicts like statsmodels, with
intervals where it has uncertainty and none where it has not.

**Work.**

- `Model.predict(data, *, levels=None, what="mean")` for models without
  `time`: the linear predictor, the identity, logit and log links,
  `what="link"`.
- Intervals from `uncertainty` (§8.5): x′Σx plus residual variance,
  quantile by `dist` and `df`; a pure-Python t quantile (D13).
- `Prediction` with `mean`, `lower`, `upper`, `levels`, `notes`,
  `frame()` (pandas imported there only); inputs from a frame or a
  mapping of columns; `InputError` for missing or non-finite inputs.

**Tests.**

- Means and intervals equal statsmodels `get_prediction` for OLS with
  `nonrobust`, `HC3` and `HAC` covariance and for GLM Gaussian, Binomial
  (logit) and Poisson (log), to 1e-10: statsmodels oracle, in
  `tests/test_predict_linear.py`.
- The t quantile equals `scipy.stats.t.ppf` to 1e-12 over levels 0.5 to
  0.999 and df 1 to 10^6: scipy oracle, in `tests/test_tquantile.py`.
- `uncertainty: null` with `levels` raises `InputError`, without returns
  bounds `None`: in `tests/test_predict_linear.py`.
- Prediction from a mapping of arrays works without pandas: `core`
  marker, in `tests/test_predict_linear.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The quick profile is green.

**Design.** [§8.2](design.md#82-the-linear-predictor-and-the-link),
[§8.5](design.md#85-intervals), [§9](design.md#9-api).

**Recorded at implementation (2026-12-17).** Which interval `predict`
returns is settled in design §8.5 from statsmodels: the interval for a
new observation under an identity link that stores `residual_sd`, the
interval of the mean otherwise (a GLM's, on the link scale then mapped).
By the coordinator's decision of 2026-12-17, without `time` a term's
chain holds only `log`, `logit` and `boxcox`, its lag is 0 and the target
has no chain; the schema refuses the rest at load (design §5.3, §8.1,
§7.1), tested in `tests/test_parse.py`, and the generated files of
`tests/_documents.py` follow. `Prediction`'s shape, the default levels
(0.8 and 0.95) and the refusals are in design §9. A model with `time`
reaches `_predict_time` in `src/dazmodel/_predict.py`, which raises
`UnsupportedError` until Stage 5 fills it; a model with `errors` raises
`UnsupportedError` (0.2). The scipy and statsmodels oracles' lower bounds
rose to 1.17.0 and 0.14.5 (design §12.1): scipy's `t.ppf` reaches 1e-12
only from 1.17. Beyond the four tests named above, the suite checks
`what="link"` against statsmodels' `which="linear"`, a GLM fitted with
`use_t=True`, a frame input and `frame()`, and the closed forms of the t
quantile for df 1 and 2.

## Stage 5 — Time-series scoring

**Issue.** [#7](https://github.com/pedrobtz/py-dazmodel/issues/7), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `full` — the numbers conformance freezes at 1e-12 must hold on
every OS and on the lowest NumPy before later stages build on them.

**Goal.** A time-series model scores scenario paths in levels, matching
`dazflow` where both are deterministic and exact integrals elsewhere.

**Work.**

- Scenario inputs (§8.1): per-scenario frames or mappings of arrays,
  `state.anchor` or `history` (which must agree on overlap), period
  checks, out-of-range notes from `inputs.range`.
- Anchoring `carry`, `decay` and `none` (§8.3).
- Back-transformation (§8.4): linear chains, smearing (factor and
  residuals), the closed lognormal form, 40-node Gauss-Hermite
  quadrature, and simulated `growth` paths in `dazflow`'s draw order.
- `Prediction.origin`.

**Tests.**

- Linear chains and smearing equal `dazflow`'s `back_transform` to 1e-10
  for every chain of §8.4 that it covers: `dazflow` oracle, in
  `tests/test_predict_time.py`.
- Simulated `growth` paths equal `dazflow`'s with the same draws and
  seed to 1e-10: `dazflow` oracle, in `tests/test_predict_time.py`.
- Closed-form and quadrature means equal `scipy.integrate.quad` over the
  normal density to 1e-12, and their bounds the inverses of the normal
  bounds: scipy oracle, in `tests/test_corrections.py`.
- Quadrature means agree with `dazflow`'s simulated means within four
  Monte Carlo standard errors at 100,000 draws: `dazflow` oracle, in
  `tests/test_corrections.py`.
- The mean does not change with the seed or with `levels` (hypothesis):
  in `tests/test_corrections.py`.
- `history` disagreeing with the anchor, a period gap and a missing
  driver are `InputError`s naming series and period: in
  `tests/test_predict_time.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- A full-profile run is green on the pull request.

**Design.** [§8.1](design.md#81-inputs), [§8.3](design.md#83-anchoring),
[§8.4](design.md#84-back-to-the-targets-levels).

**Recorded at implementation (2026-12-17).** §8.4's table is a rule on
the target chain (`src/dazmodel/_corrections.py`), and the reader now
refuses, by pointer, a correction the chain does not take, a smearing
value of the wrong form, an integrating correction without
`uncertainty` and an asymmetric covariance (to 1e-10 in correlation
units); positive semi-definiteness is not checked (design §5.3), tested
in `tests/test_parse.py`. The numbers §8.4 left open follow `dazflow`
and are settled in design §8.1–§8.4 and §9: the history agreement
tolerance (a relative 1e-12), errors independent across horizons, the
Gauss-Hermite constants and their accuracy, Box-Cox's domain edge, the
draw order of `growth`, and `Prediction.scenario` and `period`. The
`dazflow` oracle is used piece by piece (`Design.future`, `adjustment`,
`back_transform`, design §12.1). A period gap is in a frame's index,
which its columns share, so its `InputError` names the period and the
scenario, not a series. "The mean does not change with the seed" reads:
no correction but `simulation` uses random numbers, so the global random
state changes no mean, and `simulation`'s mean depends on its stored
`seed` but not on `levels` (hypothesis, in `tests/test_corrections.py`).
The full run on `main` after Stage 4 found the Stage 3 round-trip
property failing on an ill-conditioned `growth` chain whose denominator
cancels (hypothesis 6.100 on the lowest dependencies); the property now
assumes well-conditioned chains and the falsifying example is a test of
its own (`tests/test_transforms.py`), the 1e-8 tolerance unchanged.
The full profile on the lowest dependencies, run before the pull
request, found the Stage 3 inverse property failing where `dazflow`'s
inverse overflows: it passes the inf on with NumPy's warning, which the
suite's `filterwarnings = error` raised. The oracle now runs under
`np.errstate(over="ignore")`, and the example is a test of its own,
which checks that `dazmodel` refuses it (design §6).

## Stage 6 — ModelSet, checks and selection

**Issue.** [#8](https://github.com/pedrobtz/py-dazmodel/issues/8), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `quick`.

**Goal.** The loading interface of the design: one object that gives any
model, predicts with the only or selected one, and proves its models on
load.

**Work.**

- `ModelSet` indexing by position, name and unique id prefix; `names`,
  `default`, `predict`, `add`, `table`; `AmbiguousModelError` (D15).
- `set` with `kind`, `entries` and `selected`; `select(...)` returning a
  new `ModelSet`; the set id (§5.6), which ignores `selected`.
- `checks` (§8.6) rescored on load to 1e-10; `m.save` extracting one
  model with its id.

**Tests.**

- A file whose check fails, or whose id prefix matches two models, is
  refused by name: in `tests/test_modelset.py`.
- `ms.predict` on one model, on a selected model and on two unselected
  models (error), never returning a list: in `tests/test_modelset.py`.
- Selecting keeps the set id and every model id; extraction keeps the
  model id: in `tests/test_modelset.py`.

**Exit criteria.**

- Every test above exists and was seen to fail.
- The quick profile is green.

**Design.** [§5.6](design.md#56-set), [§8.6](design.md#86-checks),
[§9](design.md#9-api).

**Recorded at implementation (2026-12-17).** The points Stages 2 and 5
left here are settled in the design: a file holds each id once and no
name starts with `sha256:` (§5.2); the set id's document, extraction
citing it in `provenance.set`, and what `select` writes (§5.6); what a
check holds, a time-series check as one scenario rescored from the
file's `state` at its `origin`, the 1e-10 · max(1, |mean|) tolerance and
checks on AR models (§8.6); lookup, `ms.id`, `names` as a tuple,
`default` on an empty set, and `table`'s rows (§9). The schema now
requires a time-series check's `origin`, refuses one without a time
layer, types `input`'s values and refuses a name that reads as an id;
`tests/test_schema.py` still agrees with `jsonschema` on every example.
The example files' checks store exact means. "A file whose id prefix
matches two models is refused by name" reads as: a lookup by a prefix
that matches two models raises `AmbiguousModelError` naming both, since
ids are unique in a file. Besides `tests/test_modelset.py`, the
hypothesis strategy of `tests/_documents.py` writes checks with
`predict` (cross-sectional and time-series) and generates files with
distinct ids, so the round-trip and schema properties rescore them.

## Stage 7 — statsmodels adapter

**Issue.** [#9](https://github.com/pedrobtz/py-dazmodel/issues/9), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `quick`.

**Goal.** `dm.from_statsmodels` exports every 0.1 statsmodels form, and
refuses whatever the document would not reproduce.

**Work.**

- `from_statsmodels(res, *, name, target, terms, data)` for OLS, WLS,
  GLS, GLM (Gaussian, Binomial with logit, Poisson with log), Logit and
  Poisson, recognised by module name without importing statsmodels.
- Capture of `params`, `cov_params()`, `cov_type` and `cov_kwds`,
  `scale`, `df_resid`, `use_t`, family and link (§10.1).
- With `data`: the design matrix rebuilt through `terms`, the 1e-10
  parity refusal, and `state`, `inputs.range` and `checks` filled.

**Tests.**

- For each form, the exported model's predictions and intervals equal
  the results object's `predict` and `get_prediction` on new data:
  statsmodels oracle, in `tests/adapters/test_statsmodels.py`.
- A wrong `terms` mapping and an unsupported class (SARIMAX in 0.1) are
  refused, naming the column or the supported classes: in
  `tests/adapters/test_statsmodels.py`.
- `dazmodel.adapters` imports without statsmodels installed: `core`
  marker, in `tests/adapters/test_statsmodels.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The quick profile is green.

**Design.** [§10.1](design.md#101-adapters).

**Recorded at implementation (2026-12-17).** The choices the stage
needed are settled in design §10.1: recognition by the model's class
exactly (GLSAR, RLM, SARIMAX refused), an offset or exposure refused
until 0.2 (§4) although the §10.1 table lists offset as captured, the
covariance types the schema holds, the column mapping and its defaults,
the parity rule for columns, target and fitted values, the time layer
that a frame indexed by period gives (anchoring `decay` 0.5 and a
`growth` target's 2,000 draws and seed 0, `dazflow`'s defaults), and the
one check. The item carried here, an OLS fitted on `np.log(y)`, is
exported with that column as its target, predicting it as statsmodels
does; with `data`, a target column that is not what was fitted is
refused at `/spec/target`. Besides the tests above, the time-series
export is compared with `dazflow`'s projection of the same fit, and a
`core` test exports a results object recognised by its classes' module
and name alone, without statsmodels.

## Stage 8 — scikit-learn adapter

**Issue.** [#10](https://github.com/pedrobtz/py-dazmodel/issues/10), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `quick`.

**Goal.** `dm.from_sklearn` exports the 0.1 scikit-learn estimators and
pipelines, with scalers folded into the coefficients.

**Work.**

- `from_sklearn(est, *, name, target, features, data)` for
  LinearRegression, Ridge, Lasso, ElasticNet and their CV variants,
  binary LogisticRegression and PoissonRegressor, recognised by module
  name.
- `Pipeline` with `StandardScaler` and other affine scalers folded into
  the coefficients (D14); `uncertainty: null`.
- The attribute names the design took from memory checked against the
  installed scikit-learn, and design §10.1 corrected if any differ.

**Tests.**

- Every estimator and pipeline exports and scores to `est.predict`
  (`predict_proba` for LogisticRegression) to 1e-10, folded scalers to
  1e-12: scikit-learn oracle, in `tests/adapters/test_sklearn.py`.
- Multiclass LogisticRegression, an unsupported pipeline step and a
  float32 fit are refused by name: in `tests/adapters/test_sklearn.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- The quick profile is green.

**Design.** [§10.1](design.md#101-adapters), [§4](design.md#4-scope-the-linear-family).

**Recorded at implementation (2026-12-17).** The choices the stage
needed are settled in design §10.1: the attribute names checked against
scikit-learn 1.10.0 and 1.4.2 (none differed), recognition by public
package and class name, the fold and its check against `predict` at the
origin and each unit column (with or without `data`), `features` as a
list of names or a mapping like `from_statsmodels`'s `terms`, `target`
defaulting to `name`, a trend needing its `start`, and `data` taken as
the rows the estimator was fitted on, since scikit-learn keeps no design
or target. "A float32 fit" reads as one whose `coef_`, `intercept_` or
scalers are not float64; a solver that upcasts a float32 input (lbfgs in
1.4) gives a float64 fit, which is exported. Besides the tests above, a
time-series export is compared with `dazflow`'s projection of the same
fit, and `core` tests fold and refuse estimators made of classes named
like scikit-learn's, straddling the parity tolerance on both paths.

## Stage 9 — Conformance cases and command line

**Issue.** [#11](https://github.com/pedrobtz/py-dazmodel/issues/11), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `full` — the corpus other implementations rely on, and the
installed-wheel command line, must reproduce on every platform before
they are published.

**Goal.** A published corpus that any implementation can test against,
and a command line that does what the library does.

**Work.**

- `conformance/`: files, inputs and expected outputs for every
  operation, lag, link, anchoring rule, correction and refusal of §7,
  generated by `tools/make_conformance.py` from the oracles of §12.1,
  never from `dazmodel`, each case recording the oracles' versions.
- A runner that scores the corpus to 1e-12 (Monte Carlo tolerance for
  `growth`), as a test and as `python -m dazmodel.conformance`.
- `dazmodel show`, `validate` and `predict` (long CSV with a `scenario`
  column, `--model`), exit 1 on a `DazmodelError` with the message on
  stderr.
- `examples/models.json`, the two models of design §11, written by the
  adapters; the full profile's package job runs `validate` and `predict`
  on it from the installed wheel.
- Added 2026-12-17 (coordinator, on #11): `Model.coefficients` (name to
  estimate) and `Model.equation()` (text and LaTeX) from design §9, and
  a check that every other name §9 lists exists.

**Tests.**

- The runner passes on the corpus, and regenerating the corpus with
  `tools/make_conformance.py` changes nothing: oracle-generated corpus,
  in `tests/test_conformance.py`.
- `dazmodel predict` output equals `ms.predict(...).frame()` written as
  CSV, and each refusal exits 1 with its message: in `tests/test_cli.py`.
- Added 2026-12-17 (coordinator, on #11): `coefficients` equals the
  fit's `params`, and the text equation, evaluated with
  `dazflow.transforms`, equals `predict(what="link")`: statsmodels and
  `dazflow` oracles, in `tests/test_equation.py`.

**Exit criteria.**

- Every test above exists and was seen to fail.
- The `spec` and `emits` rows of `.agents/assurance.md` name these tests.
- A full-profile run is green on the pull request.

**Design.** [§12](design.md#12-testing-and-conformance),
[§12.1](design.md#121-oracles), [§9](design.md#9-api).

**Recorded at implementation (2026-12-17).** The choices the stage
needed are settled in design §9 and §12.

- Of the names §9 lists, only `coefficients` and `equation()` were
  missing; both are added.
- The command line works without pandas: it reads CSV with the `csv`
  module and prints `table()`. Usage errors exit with 2, as argparse
  does. The CSV may have a `period` column, which is checked. There are
  no `--levels` or `--history` options, because §9 does not name them.
- The corpus is `conformance/`, in the sdist and not in the wheel. The
  runner, `dazmodel.conformance`, reads `./conformance` by default.
- "To 1e-12" reads as a relative 1e-12 with an absolute 1e-14 floor, for
  bounds near 0 found by cancellation.
- "Regenerating changes nothing" reads as: the same files and cases,
  numbers to a relative 1e-13, the recorded oracle versions aside.
  Model files hold hand-written numbers, so they are byte-identical.
- A `growth` case's tolerance is five standard errors of the difference
  of two estimates. The generator replicates the paths with NumPy, and
  at the file's seed they match `dazflow`'s.
- `examples/` holds `models.json`, written by `tools/make_examples.py`
  from synthetic data through both adapters, with `scenarios.csv` and
  `customers.csv`. The package job runs `validate`, `show` and `predict`
  on them, and the runner on the corpus, from the installed wheel.

## Stage 10 — Documentation site

**Issue.** [#12](https://github.com/pedrobtz/py-dazmodel/issues/12), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `quick`.

**Goal.** A documentation site with an executed Get started page and the
API reference, as `py-dazflow`'s.

**Work.**

- `docs/great-docs.yml` with the API reference groups, `README.md` as the home
  page, `docs/user_guide/get-started.qmd` run for real and its output pasted;
  numpy-style docstrings on every public name.
- `.github/workflows/docs.yml`: build on pull requests, deploy to GitHub
  Pages from `main`.

**Tests.**

- Every public name is in a reference group: in `tests/test_docs.py`.
- Every Python block of `get-started.qmd` and the README runs on
  `examples/models.json`: in `tests/test_guide.py`.

**Exit criteria.**

- Both tests exist and were seen to fail.
- The docs workflow builds the site on the pull request.
- The quick profile is green.

**Design.** [§9](design.md#9-api).

**As built** (2026-12-17). great-docs is a dev-group dependency
(`>=0.17.0`, py-dazflow's version; 0.18.0 locked), so the `Docs`
workflow builds with the locked version on Quarto 1.11.9, where
py-dazflow runs a pinned `uv run --with`. The reference has seven groups
(loading and saving, prediction, adapters, transformations, ids, errors,
conformance). `tests/test_guide.py` does more than run the blocks: each
Python block's printed output, and each `dazmodel` line of an `sh`
block, must match the output block pasted after it, numbers to a
relative 1e-9; the README's block runs without pandas, as a `core`
test. `tests/test_docs.py` also checks that each public function,
method and class documents every parameter. The `Docs` workflow has a
`changes` job, as `ci.yml` does: it builds only when the configuration,
README, guide, `src/`, `pyproject.toml`, `uv.lock` or the workflow
changed, and deploys from `main`. `ci.yml`'s documentation-only skip no
longer covers `README.md`, whose code is now tested. GitHub Pages was not
enabled when this stage merged, so the first deploy waits for it (a
repository setting, Source: GitHub Actions).

## Stage 11 — Assurance

**Issue.** [#13](https://github.com/pedrobtz/py-dazmodel/issues/13), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `quick`.

**Goal.** No new features. The oracles of design §12 are all in place
and their gaps are filed.

**Work.**

- Every row of `.agents/assurance.md` filled: one per boundary (reader,
  validator, canonical form, transformations, corrections, adapters,
  command line) with its oracle.
- Mutation testing with mutmut on the canonical form, transformations,
  corrections and the t quantile, on a schedule
  (`.github/workflows/mutation.yml`); survivors read.
- The hypothesis `full` profile run in the full profile's test jobs.

**Tests.**

- Each survivor that marks a missing oracle gets a test or an issue
  labelled `gap`.

**Exit criteria.**

- Every row of `.agents/assurance.md` filled.
- Every remaining `gap #<issue>` closed or moved under After 0.1.0 with
  a reason.

**Design.** [§12](design.md#12-testing-and-conformance).

Done 2026-12-17. The hypothesis `full` profile was already in the full
profile's test jobs (Stage 0); Stage 11 adds `tests/test_fuzz.py`, the
full profile's `fuzz-reach` job, `.github/workflows/mutation.yml` and the
tests the survivors asked for, and fixes the one defect the fuzz test
found (#29, a `TypeError` out of `load`). As a `quick` stage, the
`fuzz-reach` job ran locally with the same commands, not on GitHub; its
first run on GitHub is Stage 12's. No `gap` was left to move under After
0.1.0: the one open `gap #13` row (the fitted values' parity) is now
straddled.

## Stage 12 — Full CI

**Issue.** [#14](https://github.com/pedrobtz/py-dazmodel/issues/14), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `full`.

**Goal.** No new features. Everything the full profile finds on `main` is
fixed.

**Work.**

- Start from the full run on the last feature merge.
- Fix every platform, Python-version, lowest-dependencies and NumPy-only
  failure.
- Coverage floor set in CI at the level reached (at least 95%).

**Tests.**

- None new beyond the fixes' regressions.

**Exit criteria.**

- A full-profile run is green on the pull request and on the merge
  commit.

**Design.** [§3](design.md#3-goals-and-non-goals).

Done 2026-12-17. The full run on 950008a failed only on the lowest
dependencies: the round-trip property's conditioning filter missed a
small growth denominator made by a `log`. The filter is now a bound on
binary64 rounding through the chain, and the tolerance is unchanged.
The comments on #14 added four more items. `predict` raises only its
`InputError` on an overflow. `fit.params` leaves out scikit-learn's
sentinels. The CLI's CSV ends lines in `\n` on every platform (design
§9). CI runs once per pull request event. The coverage floor is 99%
(statements), the level every leg reached, so it is above the 95% asked.
The Docs `deploy` job needs GitHub Pages enabled, which is a repository
setting for the owner, and is left as it is.

## Stage 13 — v0.1.0 readiness

**Issue.** [#15](https://github.com/pedrobtz/py-dazmodel/issues/15), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `full`.

**Goal.** The package is ready to publish.

**Work.**

- `version = "0.1.0"`; `CHANGELOG.md` 0.1.0 section.
- `.github/workflows/release.yml`: build, then publish with PyPI trusted
  publishing on a `v*` tag, behind a `pypi` environment; a manual
  TestPyPI dispatch that installs the upload into a clean environment
  and runs `dazmodel validate` and `dazmodel predict` on the example.
- README: installation from PyPI, badges.

**Tests.**

- Installed-wheel smoke run, in the full profile's package job.

**Exit criteria.**

- `twine check --strict` passes on the sdist and wheel.
- The TestPyPI package installs and `dazmodel --version` prints 0.1.0.
- A full-profile run is green on the merge commit.

**Design.** [§3](design.md#3-goals-and-non-goals).

Done 2026-12-17. `release.yml` follows `py-dazflow`'s: a `v*` tag that
equals the version publishes to PyPI and then makes the GitHub release
from the `CHANGELOG.md` section (#17 asks for both); a dispatch publishes
to TestPyPI, installs the upload with its dependencies from PyPI alone,
and checks that `dazmodel --version` prints `dazmodel 0.1.0` before
`validate` and `predict`. The package job already ran the installed
wheel's `--version`, `validate` and `predict`; it now also checks the
version printed against `pyproject.toml`. The second exit criterion is
pending the owner (2026-12-17): no trusted publisher is registered on
TestPyPI yet (Blocking open questions), so the dispatch cannot publish.
GitHub Pages is now enabled, and `docs.yml` deploys on `main`.

## Stage 14 — Segmented models

**Issue.** [#40](https://github.com/pedrobtz/py-dazmodel/issues/40), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `full` — a new set kind in the published schema and new
conformance cases, which other implementations and the frozen corpus rely
on, must reproduce on every platform.

Added 2026-12-17 at the owner's request, before the Review: the typical
use is one model per population (D7), applied together to one frame in
which a column, or several, says which population each row belongs to.
The owner settled two points: it is in 0.1.0, and a row whose key has no
model is refused unless the file names a fallback model.

**Goal.** A file can hold models and the rule that routes each row to one
of them, and `ms.predict(frame)` scores every row with its own model, as
one `Prediction` in the frame's row order.

**Work.**

- Design first, in the same pull request: the `segmented` set kind in
  §5.6 (`by`, the routes from key values to model ids, `fallback`), its
  part in the set id, the refusals at load (a route to a missing id, two
  routes for one key, key values of the wrong type, members with a
  `time` layer if 0.1 leaves them out), what `ms.default`, `ms.predict`,
  `select`, `add`, `table` and `m.save` do on such a set (§9), and a
  decision line under §15. The constructor that composes in-memory
  models with `by=` (one column or several).
- Scoring: rows grouped by key, each group scored by its model, results
  put back in the frame's order; the key columns may be the models'
  inputs too; intervals, levels and notes as for one model; a row with
  no route raises `InputError` naming the unmatched values, unless a
  fallback scores them with a note; a missing key value counts as
  unmatched.
- The schema, the command line (`dazmodel predict` on a segmented file
  needs no `--model`), conformance cases for routing, fallback and
  refusal, and the Get started page.

**Tests.**

- Scoring a segmented set equals scoring each segment's rows with its own
  `Model.predict` and putting them back in order, for one and two key
  columns and shuffled rows: in `tests/test_segmented.py`.
- Unmatched and missing keys are refused naming the values; a fallback
  scores them and adds its note: in `tests/test_segmented.py`.
- Each load refusal by its JSON pointer, and the set id stable under
  reordering the file's routes if the design says so: in
  `tests/test_segmented.py` and `tests/test_schema.py` (compared with
  `jsonschema`).
- Conformance cases generated from the oracles, and the CLI on a
  segmented file: in `tests/test_conformance.py` and `tests/test_cli.py`.

**Exit criteria.**

- Every test above exists, compares with its named oracle and was seen
  to fail.
- A full-profile run is green on the pull request.

**Design.** [§5.6](design.md#56-set), [§8](design.md#8-scoring),
[§9](design.md#9-api), [§15](design.md#15-decisions).

## Stage 15 — Review

**Issue.** [#16](https://github.com/pedrobtz/py-dazmodel/issues/16), sub-issue of
[v0.1.0](https://github.com/pedrobtz/py-dazmodel/issues/1).

**CI.** `full`.

**Goal.** No new features. The release candidate is reviewed twice.

**Work.**

1. Critical review of code, tests and style (`/code-review` and
   `review-testing`). Blocking and required findings become sub-issues of
   this issue, fixed in pull requests that close them.
2. Packaging review after those fixes: metadata, sdist and wheel
   contents, the schema file in the wheel, README rendering on PyPI,
   supported versions matching CI.

**Tests.**

- Each fix carries a regression test.

**Exit criteria.**

- Every blocking and required finding closed; packaging review clean;
  `CHANGELOG.md` reflects user-visible fixes.
- A full-profile run green on `main`, whose head becomes the release
  commit.

No pull request closes this issue; it closes when both reviews are done.

**Design.** [§15](design.md#15-decisions).

## After 0.1.0

- [§5.6](design.md#56-set) and [§5.7](design.md#57-challenger-sets): the
  `search` and challenger blocks, `supersedes` lineage. 0.1's `set`
  covers selection; the blocks follow `dazsubset`'s needs.
- [§13](design.md#13-new-features): `dm.diff`, `reanchor`, `card`, the
  JSON Lines container (0.2); `to_sql`, PMML export, the R reader
  (later).
- [§4](design.md#4-scope-the-linear-family): AR(p) errors, one-hot
  levels, offset and exposure (0.2); multinomial logit, interactions,
  more links (later).
- [§10.3](design.md#103-dazflow): `dazflow`'s export of its chosen model,
  its replay check, and its adoption of §8.4 (D2, D12). Changes in
  `dazflow`'s repository.
- [§5.3](design.md#53-spec) mean reversion (`time.reversion`), when a
  producer exports it.

## Blocking open questions

- The PyPI release needs a trusted publisher on PyPI (repository
  `pedrobtz/py-dazmodel`, workflow `release.yml`, environment `pypi`)
  and on TestPyPI (environment `testpypi`), registered by the maintainer
  before Stage 13's TestPyPI criterion can hold. It blocks no feature
  stage.
