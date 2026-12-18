"""The reader's limits (design §7.3) and tolerances (§5.3, §8.5, §8.6, §10.1); each value and its reason is there."""

__all__ = [
    "CHECK",
    "MAX_BY",
    "MAX_BYTES",
    "MAX_DEPTH",
    "MAX_DRAWS",
    "MAX_MODELS",
    "MAX_PROBLEMS",
    "MAX_RESCORED",
    "PARITY",
    "SYMMETRY",
    "VARIANCE",
]

# A file's size in bytes: 64 MiB, which `save` keeps to as `load` does. As `save` lays it out,
# one number a line, a 1,000-term covariance matrix of full-precision doubles is about 38 MiB
# and the ceiling is near 1,290 terms.
MAX_BYTES = 64 * 2**20

# Nested arrays and objects, the root counting as 1. A valid model reaches about 10.
MAX_DEPTH = 64

# Models in one file; the schema's `models.maxItems` states the same number.
MAX_MODELS = 1000

# The problems a `ValidationError` keeps (design §7.3): the first 100, then one closing
# ("", "and <k> more problems"). A file can hold millions, and a message joining them all
# was some 70 million characters; the first hundred say what is wrong.
MAX_PROBLEMS = 100

# `spec.time.draws`; the schema's maximum states the same number.
MAX_DRAWS = 1_000_000

# The values rescoring one check allocates at once (design §7.3, §8.6): the largest of its rows
# times terms, a simulation's draws times periods, a Box-Cox smearing's residuals times periods,
# the quadrature's 40 nodes times periods, and periods squared for a tail of two or more
# differences. A simulated value is about 36 bytes at the peak, so some 140 MiB. The adapters'
# check is 4 periods at 2,000 draws; 4 periods at the most draws reach it (#42, #65, #66).
MAX_RESCORED = 4_000_000

# A segmented set's key columns, `set.by`; the schema's `maxItems` states the same number. A
# segment is named by a few columns (a region, a band); a key holds every one of them.
MAX_BY = 64

# The covariance matrix's symmetry, in correlation units: |S[i][j] - S[j][i]| may be at most
# this times sqrt(|S[i][i]| |S[j][j]|) (design §5.3). Rounding in a fitted covariance is
# about 1e-15 there; a transposed or misordered matrix is far beyond it.
SYMMETRY = 1e-10

# A row's x'Σx below 0 by rounding (design §8.5): a negative x'Σx no further below 0 than this
# times |x|'|Σ||x| is 0. Summing p products in binary64 errs by at most about p · 2^-53 times
# that sum, some 1.4e-13 at the 1,290 terms a file can hold; a covariance that is indefinite in
# the row's direction is far beyond it (#49).
VARIANCE = 1e-12

# A check's stored mean against the rescored one (design §8.6): |rescored - stored| may be at
# most this times max(1, |stored|), absolute below 1 and relative above. The stored number is
# the producer's double exactly (shortest round-trip decimals), so only the last bits of
# another machine's arithmetic separate the two.
CHECK = 1e-10

# An adapter's export (design §10.1): each column rebuilt from `data`, the target through its
# chain and the fitted values may differ from the library's by at most this times
# max(1, |library's value|), absolute below 1 and relative above. The rebuilt columns go
# through the same NumPy operations the library's caller used, so they differ by rounding at
# most; a wrong series, chain, lag or row is far beyond it. A fitted value is a sum whose
# rounding is on the scale of its terms, not of its total, so it is held to this times the
# larger of that and Σ|x||b| (times the slope of g⁻¹ there, design §10.1, #102).
PARITY = 1e-10
