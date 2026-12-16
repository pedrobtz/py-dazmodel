"""The reader's limits (design §7.3); each value and its reason is written there."""

__all__ = ["MAX_BYTES", "MAX_DEPTH", "MAX_DRAWS", "MAX_MODELS"]

# A file's size in bytes: 64 MiB. A 1,000-term covariance matrix is about 25 MB.
MAX_BYTES = 64 * 2**20

# Nested arrays and objects, the root counting as 1. A valid model reaches about 10.
MAX_DEPTH = 64

# Models in one file; the schema's `models.maxItems` states the same number.
MAX_MODELS = 1000

# `spec.time.draws`; the schema's maximum states the same number.
MAX_DRAWS = 1_000_000
