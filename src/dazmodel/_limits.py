"""The reader's limits (design §7.3) and tolerances (§5.3, §8.6); each value and its reason is there."""

__all__ = ["CHECK", "MAX_BYTES", "MAX_DEPTH", "MAX_DRAWS", "MAX_MODELS", "SYMMETRY"]

# A file's size in bytes: 64 MiB. A 1,000-term covariance matrix is about 25 MB.
MAX_BYTES = 64 * 2**20

# Nested arrays and objects, the root counting as 1. A valid model reaches about 10.
MAX_DEPTH = 64

# Models in one file; the schema's `models.maxItems` states the same number.
MAX_MODELS = 1000

# `spec.time.draws`; the schema's maximum states the same number.
MAX_DRAWS = 1_000_000

# The covariance matrix's symmetry, in correlation units: |S[i][j] - S[j][i]| may be at most
# this times sqrt(|S[i][i]| |S[j][j]|) (design §5.3). Rounding in a fitted covariance is
# about 1e-15 there; a transposed or misordered matrix is far beyond it.
SYMMETRY = 1e-10

# A check's stored mean against the rescored one (design §8.6): |rescored - stored| may be at
# most this times max(1, |stored|), absolute below 1 and relative above. The stored number is
# the producer's double exactly (shortest round-trip decimals), so only the last bits of
# another machine's arithmetic separate the two.
CHECK = 1e-10
