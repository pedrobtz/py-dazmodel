"""dazmodel: fitted linear models stored as JSON and scored from it."""

from importlib.metadata import PackageNotFoundError, version

from dazmodel._container import Model, ModelSet, load
from dazmodel._errors import (
    AmbiguousModelError,
    DazmodelError,
    InputError,
    UnsupportedError,
    ValidationError,
)
from dazmodel._ids import canonical, identity

try:  # one source: the version in pyproject.toml, read from the installed metadata
    __version__ = version("dazmodel")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0+unknown"

__all__ = [
    "AmbiguousModelError",
    "DazmodelError",
    "InputError",
    "Model",
    "ModelSet",
    "UnsupportedError",
    "ValidationError",
    "__version__",
    "canonical",
    "identity",
    "load",
]
