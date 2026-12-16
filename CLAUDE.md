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
(design §4).

Like `py-dazflow` and `py-dazdiff`, this is a Python package, so the
r-skills shared rules (R package, CRAN, testthat) do not apply and are not
imported.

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

Empty repository as of 2026-12-16: the design, the roadmap, this file
and an unexecuted Get started page. No `pyproject.toml`, source, tests or CI
yet. The roadmap in `.agents/roadmap.md` takes it to v0.1.0.

## Versions and dependents

The current version's parent issue is
[#1](https://github.com/pedrobtz/py-dazmodel/issues/1) (`v0.1.0`); the
release is tracked in
[#17](https://github.com/pedrobtz/py-dazmodel/issues/17). Dependents: `dazsubset`
(RFC 0089, not started) writes `model` and `model_set` documents;
`dazflow` would export its chosen model after its 0.1.0, and whether its
forecast step calls `dazmodel` is open (D2).

## Commands

None yet. The layout follows `py-dazflow`: `src/dazmodel/`, hatchling,
uv, ruff and pytest, so once `pyproject.toml` exists the loop is
`uv sync`, `uv run pytest`, `uv run ruff check .` and
`uv run ruff format .`. The design also plans a `dazmodel` command
(`show`, `validate`, `predict`).

## Architecture

To be written as stages land; see `.agents/design.md` §5 to §10.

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
  scalers in and refuse to export unless the document reproduces the
  library's fitted values to 1e-10.
- **Loading is validating.** A file that `load` returns has passed the
  schema, strict parsing (no duplicate keys, no NaN), its ids and its
  `checks`. Never add a path that builds a `ModelSet` from a file
  without them.

## Testing

None yet. The design's §12 lists the oracles: conformance cases in the
repository (files, inputs and expected outputs to 1e-12, the contract
other implementations meet), statsmodels' `get_prediction`,
scikit-learn's `predict`, `dazflow`'s forecast, scipy's t quantile,
stored id hashes and the published JSON Schema.
