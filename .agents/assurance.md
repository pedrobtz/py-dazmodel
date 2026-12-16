# Assurance

How this package meets the shared `assurance.md` rules, adapted for Python
(the template is `templates/assurance.md` in `pedrobtz/packages`; the
headings and table columns are kept so the portfolio's check can read the
file; `py-dazflow`'s file is the worked example).

- **Statuses:** a cell is a fact, `gap #<issue>` or `n/a: <reason>`.
- **Python, not R.** The `compiled` checks (sanitizers, valgrind, rchk,
  gctorture, alloc-failure) have nothing to run on: the package is pure
  Python. `fuzz` is hypothesis, in pytest; `mutation` is mutmut, on a
  schedule (design §12, roadmap Stage 11).
- **Oracle** names what knows the answer; **Carried by** names the test
  that compares against it. A test that only runs the code is not one.
- Written at Stage 0, when the package has no behaviour: every row below
  is a `gap` that Stage 11 (#13) fills as the stage that builds the
  boundary adds its oracle (design §12.1).

## Kinds

`untrusted-input` `spec` `emits`

Evidence, one line per kind (no code marks here: the check reads every
one in this section as a kind):

- untrusted-input: `load` parses JSON files the package did not produce.
- spec: the file format (design §5), its published JSON Schema and
  canonical form (§7.1), which other implementations reproduce.
- emits: `save` writes the format and the command line prints and writes
  results (Stage 9).

## Required checks

`Where` names the workflow file under `.github/workflows/` that runs the
check. `(own)`: the workflow is this repository's, not a call to r-actions.

| Check      | Status  | Where |
| ---------- | ------- | ----- |
| fuzz       | gap #13 |       |
| fuzz-reach | gap #13 |       |
| mutation   | gap #13 |       |

## Boundaries

One row per boundary the package crosses, in each direction it crosses it.

<!-- markdownlint-disable MD013 -->
| Boundary | Oracle | Carried by |
| --- | --- | --- |
| `load`: strict parsing of a file | `jsonschema` on the published schema, differential with the package's own validator; hypothesis-generated files (design §12.1) | gap #13 |
| `spec`: canonical form and ids | `dazflow`'s canonical serialiser on the same objects; ids stored in the suite | gap #13 |
| `spec`: the published JSON Schema and conformance cases | every example and conformance file validates; another implementation reproduces the expected outputs to 1e-12 | gap #13 |
| `save`: a `ModelSet` written to a file | round trip through `load` to equal values and ids | gap #13 |
| the command line: output and exit codes | the library's own results and the files it writes | gap #13 |
<!-- markdownlint-enable MD013 -->

## Objects

One row per object that keeps state between calls. None yet: the package
is empty. Python frees memory itself, so **Fork** reads "a second process
or worker using the same object", **Unwind** reads "an exception part-way
through", and **Owner** reads "who writes or frees what it holds".

<!-- markdownlint-disable MD013 -->
| Object | Sequences | Fork | Unwind | Owner |
| --- | --- | --- | --- | --- |
| `ModelSet` | gap #13 | n/a: an immutable value, no handle | n/a: holds no resource | n/a: holds no file or handle |
<!-- markdownlint-enable MD013 -->

## Limits

One row per limit or threshold. "Straddled by" is the test at, just below
and just above it.

<!-- markdownlint-disable MD013 -->
| Limit | Unit | Straddled by |
| --- | --- | --- |
| over-limit files refused by `load` (design §7.3) | bytes, nesting depth, entries | gap #13 |
| a number above 2^53 refused by the canonical form | integer value: 2^53 - 1, 2^53 | gap #13 |
<!-- markdownlint-enable MD013 -->
