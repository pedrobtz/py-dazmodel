"""Shared test settings: markers, and the hypothesis profiles.

Two markers (registered below):

- `core`: the test needs neither pandas nor an oracle, so it runs in the
  NumPy-only job (`pytest -m core`, package installed without extras).
- `oracle("<distribution>", ...)`: the test needs these distributions
  (statsmodels, scikit-learn, scipy, jsonschema, dazflow, pandas). It skips
  only when one is not *installed* (its metadata), not when it fails to
  import, so a broken install fails the test instead of skipping it. With
  ``DAZMODEL_REQUIRE_ORACLES=1`` (the CI jobs that install every extra and
  the dev group) a missing distribution fails the test instead: an oracle
  that fell out of the lock on one leg would otherwise skip hundreds of
  tests and leave the leg green (#49).
"""

import importlib.metadata
import os

import pytest

try:  # absent from the NumPy-only job, which installs pytest alone
    from hypothesis import HealthCheck, settings
except ImportError:  # pragma: no cover - only in the core-only environment
    pass
else:
    # Chosen by HYPOTHESIS_PROFILE: `quick` (the default and the quick CI job),
    # `full` (ten times the examples, the full profile's jobs) and `mutation`
    # (the mutation workflow, where a test must give the same verdict against
    # every mutant, so its examples come from a fixed seed). A test that sets
    # its own max_examples keeps it.
    settings.register_profile("quick", max_examples=100, deadline=None)
    settings.register_profile(
        "full", max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow]
    )
    settings.register_profile(
        "mutation",
        max_examples=100,
        deadline=None,
        derandomize=True,
        suppress_health_check=[HealthCheck.too_slow],
    )
    settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))


def installed(distribution: str) -> bool:
    """True when `distribution` is installed in this environment."""
    try:
        importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "core: needs neither pandas nor an oracle; runs in the NumPy-only job"
    )
    config.addinivalue_line(
        "markers", "oracle(*distributions): skip unless these distributions are installed"
    )


#: Set to 1 where every oracle is installed: a missing one then fails the test.
REQUIRE_ORACLES = "DAZMODEL_REQUIRE_ORACLES"


def pytest_runtest_setup(item):
    for marker in item.iter_markers("oracle"):
        missing = [d for d in marker.args if not installed(d)]
        if missing:
            reason = f"needs {', '.join(missing)}; not installed"
            if os.environ.get(REQUIRE_ORACLES) == "1":
                pytest.fail(f"{reason}, and {REQUIRE_ORACLES}=1 requires every oracle")
            pytest.skip(reason)


@pytest.fixture
def distribution_installed():
    return installed
