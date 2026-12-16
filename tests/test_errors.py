"""The error hierarchy of design §9: one base class, four kinds."""

import pytest

import dazmodel as dm
from dazmodel import (
    AmbiguousModelError,
    DazmodelError,
    InputError,
    UnsupportedError,
    ValidationError,
)

pytestmark = pytest.mark.core

KINDS = [ValidationError, UnsupportedError, InputError, AmbiguousModelError]


@pytest.mark.parametrize("kind", KINDS, ids=lambda k: k.__name__)
def test_every_error_is_a_dazmodel_error(kind):
    assert issubclass(kind, DazmodelError)
    assert issubclass(DazmodelError, Exception)


@pytest.mark.parametrize(
    ("kind", "builtin"),
    [
        (ValidationError, ValueError),
        (InputError, ValueError),
        (AmbiguousModelError, LookupError),
    ],
)
def test_each_error_is_also_the_builtin_a_caller_would_catch(kind, builtin):
    assert issubclass(kind, builtin)


def test_unsupported_is_only_a_dazmodel_error():
    assert UnsupportedError.__mro__[1:] == (DazmodelError, Exception, BaseException, object)


def test_the_kinds_are_distinct():
    for kind in KINDS:
        assert [k for k in KINDS if issubclass(kind, k)] == [kind]


def test_validation_error_carries_every_problem_by_pointer():
    err = ValidationError([("/models/0/spec/kind", "unknown kind"), ("", "not a container")])

    assert err.problems == (("/models/0/spec/kind", "unknown kind"), ("", "not a container"))
    text = str(err)
    assert text.splitlines()[0] == "2 problems:"
    assert "/models/0/spec/kind: unknown kind" in text
    assert "(root): not a container" in text


def test_validation_error_with_one_problem_reads_as_one_line():
    err = ValidationError([("/spec/terms/0/estimate", "NaN is not a finite number")])

    assert str(err) == "/spec/terms/0/estimate: NaN is not a finite number"


def test_validation_error_needs_a_problem():
    with pytest.raises(ValueError, match="at least one problem"):
        ValidationError([])


def test_the_errors_are_exported():
    for name in ["DazmodelError", *(k.__name__ for k in KINDS)]:
        assert getattr(dm, name).__name__ == name
        assert name in dm.__all__
