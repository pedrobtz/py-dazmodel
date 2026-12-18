"""The errors `dazmodel` raises (design §9)."""

from collections.abc import Iterable

from dazmodel._limits import MAX_PROBLEMS

__all__ = [
    "AmbiguousModelError",
    "DazmodelError",
    "InputError",
    "UnsupportedError",
    "ValidationError",
]


class DazmodelError(Exception):
    """Base class of every error `dazmodel` raises on purpose.

    Catch this to handle any refusal from `dazmodel`; its subclasses say
    which kind it is.
    """


class ValidationError(DazmodelError, ValueError):
    """A document, or a value bound for one, is not valid; every problem is listed.

    Parameters
    ----------
    problems
        ``(pointer, message)`` pairs, at least one. ``pointer`` is a JSON
        pointer (RFC 6901) into the object that was checked: ``""`` for the
        object itself, ``"/terms/0/estimate"`` for a value inside it.

    Attributes
    ----------
    problems : tuple of (str, str)
        The ``(pointer, message)`` pairs, in the order they were found: the
        first 100 (design §7.3), then, when there were more, one
        ``("", "and <k> more problems")``.
    """

    def __init__(self, problems: Iterable[tuple[str, str]]) -> None:
        kept: list[tuple[str, str]] = []
        more = 0
        for pointer, message in problems:
            if len(kept) < MAX_PROBLEMS:
                kept.append((str(pointer), str(message)))
            else:
                more += 1
        if not kept:
            raise ValueError("a ValidationError needs at least one problem")
        if more:  # the rest are counted, not kept: a file can hold millions (design §7.3)
            kept.append(("", f"and {more} more {'problem' if more == 1 else 'problems'}"))
        self._restore(tuple(kept))

    def _restore(self, problems: tuple[tuple[str, str], ...]) -> None:
        self.problems: tuple[tuple[str, str], ...] = problems
        lines = [f"{pointer or '(root)'}: {message}" for pointer, message in problems]
        if len(lines) == 1:
            text = lines[0]
        else:
            text = "\n".join([f"{len(lines)} problems:", *(f"  {line}" for line in lines)])
        super().__init__(text)

    def __reduce__(self):
        return (_validation_error, (self.problems,))


def _validation_error(problems: tuple[tuple[str, str], ...]) -> ValidationError:
    """A `ValidationError` of exactly `problems`, as pickled: already capped, not counted again."""
    err = ValidationError.__new__(ValidationError)
    err._restore(tuple((str(p), str(m)) for p, m in problems))
    return err


class UnsupportedError(DazmodelError):
    """Something `dazmodel` does not support.

    An adapter given a class it cannot export, a file that uses a feature
    of a newer `dazmodel`, or a text stream `save` cannot write UTF-8 to.
    """


class InputError(DazmodelError, ValueError):
    """The data passed to a prediction cannot be scored: missing, non-finite or out of domain.

    Parameters
    ----------
    message
        What is wrong, naming the series and the period (or the position,
        where the data has no periods).
    series
        The series the value belongs to, when there is one.
    period
        The period of the first value at fault, as written in a file
        (``"2025Q4"``), when the data has periods.

    Attributes
    ----------
    series : str or None
    period : str or None
    """

    def __init__(self, message: str, *, series: str | None = None, period: str | None = None):
        self.series = series
        self.period = period
        super().__init__(message)

    def __reduce__(self):
        return (_input_error, (str(self), self.series, self.period))


def _input_error(message: str, series: str | None, period: str | None) -> InputError:
    return InputError(message, series=series, period=period)


class AmbiguousModelError(DazmodelError, LookupError):
    """A request matches more than one model.

    An id prefix shared by two models, or `ModelSet.predict` on several
    models with none selected (design D15).
    """
