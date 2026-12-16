# Changelog

## Unreleased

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
