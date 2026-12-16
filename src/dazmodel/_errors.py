"""The errors `dazmodel` raises (design §9)."""

from collections.abc import Iterable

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
        The ``(pointer, message)`` pairs, in the order they were found.
    """

    def __init__(self, problems: Iterable[tuple[str, str]]) -> None:
        self.problems: tuple[tuple[str, str], ...] = tuple(
            (str(pointer), str(message)) for pointer, message in problems
        )
        if not self.problems:
            raise ValueError("a ValidationError needs at least one problem")
        lines = [f"{pointer or '(root)'}: {message}" for pointer, message in self.problems]
        if len(lines) == 1:
            text = lines[0]
        else:
            text = "\n".join([f"{len(lines)} problems:", *(f"  {line}" for line in lines)])
        super().__init__(text)


class UnsupportedError(DazmodelError):
    """Something `dazmodel` does not support.

    An adapter given a class it cannot export, or a file that uses a
    feature of a newer `dazmodel`.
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
