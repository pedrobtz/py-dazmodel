# Changelog

## Unreleased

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
  shortest round-trip numbers). Prediction comes later.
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
