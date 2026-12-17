"""dazmodel: fitted linear models stored as JSON and scored from it."""

from importlib.metadata import PackageNotFoundError, version

from dazmodel._container import Model, ModelSet, load, segmented
from dazmodel._errors import (
    AmbiguousModelError,
    DazmodelError,
    InputError,
    UnsupportedError,
    ValidationError,
)
from dazmodel._ids import canonical, identity
from dazmodel._prediction import Prediction
from dazmodel._transforms import Chain, Operation, parse_chain
from dazmodel.adapters import from_sklearn, from_statsmodels

try:  # one source: the version in pyproject.toml, read from the installed metadata
    __version__ = version("dazmodel")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0+unknown"

__all__ = [
    "AmbiguousModelError",
    "Chain",
    "DazmodelError",
    "InputError",
    "Model",
    "ModelSet",
    "Operation",
    "Prediction",
    "UnsupportedError",
    "ValidationError",
    "__version__",
    "canonical",
    "from_sklearn",
    "from_statsmodels",
    "identity",
    "load",
    "parse_chain",
    "segmented",
]
