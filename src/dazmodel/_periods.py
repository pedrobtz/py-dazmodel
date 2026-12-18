"""Periods of a model's frequency, as pandas prints them (design §5.4), and as integers.

A period is text: ``2025`` (``Y``), ``2025Q4`` (``Q``), ``2025-03`` (``M``).
`ordinal` turns it into a count of periods, so consecutive periods differ by
one, and `label` turns the count back into text. No pandas: a frame's
``PeriodIndex`` is read through ``str()`` of each period, its year padded to
four digits (`dazmodel._inputs`).
"""

import re

__all__ = ["EXAMPLES", "LAST", "PATTERNS", "label", "labels", "ordinal"]

PATTERNS = {
    "Y": re.compile(r"([0-9]{4})"),
    "Q": re.compile(r"([0-9]{4})Q([1-4])"),
    "M": re.compile(r"([0-9]{4})-(0[1-9]|1[0-2])"),
}
EXAMPLES = {"Y": "2025", "Q": "2025Q4", "M": "2025-03"}
# The last period of each frequency a four-digit year names: a path past it has no label.
LAST = {"Y": "9999", "Q": "9999Q4", "M": "9999-12"}
_PER_YEAR = {"Y": 1, "Q": 4, "M": 12}


def ordinal(text: object, frequency: str) -> int | None:
    """The period `text` as a count of periods of `frequency`, or None if it is not one."""
    match = PATTERNS[frequency].fullmatch(text) if isinstance(text, str) else None
    if match is None:
        return None
    year = int(match.group(1))
    if frequency == "Y":
        return year
    return year * _PER_YEAR[frequency] + int(match.group(2)) - 1


def label(n: int, frequency: str) -> str:
    """The text of the period `n` of `frequency` (the inverse of `ordinal`)."""
    if frequency == "Y":
        return f"{n:04d}"
    year, k = divmod(n, _PER_YEAR[frequency])
    return f"{year:04d}Q{k + 1}" if frequency == "Q" else f"{year:04d}-{k + 1:02d}"


def labels(first: int, count: int, frequency: str) -> list[str]:
    """The texts of `count` consecutive periods from the period `first`."""
    return [label(first + i, frequency) for i in range(count)]
