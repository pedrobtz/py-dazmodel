"""Adapters: a fitted model of another library as a `Model` (design §10.1).

Each adapter recognises its library's objects by their classes' module and
name, without importing the library, and refuses any class off its list.
"""

from dazmodel.adapters._sklearn import from_sklearn
from dazmodel.adapters._statsmodels import from_statsmodels

__all__ = ["from_sklearn", "from_statsmodels"]
