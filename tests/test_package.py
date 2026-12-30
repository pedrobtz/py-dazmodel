"""The package imports, reports the version it was installed with and needs only NumPy."""

import importlib
import importlib.metadata
import subprocess
import sys

import pytest

pytestmark = pytest.mark.core


def test_package_imports():
    module = importlib.import_module("dazmodel")

    assert module.__name__ == "dazmodel"


def test_version_is_the_installed_metadata_version():
    import dazmodel

    assert dazmodel.__version__ == importlib.metadata.version("dazmodel")


def test_import_loads_neither_pandas_nor_an_oracle():
    """Design goal 8: `import dazmodel` works with NumPy alone."""
    banned = ["pandas", "statsmodels", "sklearn", "scipy", "jsonschema", "dazflow"]
    code = (
        "import sys, dazmodel; "
        f"loaded = [m for m in {banned!r} if m in sys.modules]; "
        "print(loaded); sys.exit(bool(loaded))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_the_package_is_marked_as_typed():
    from importlib.resources import files

    assert (files("dazmodel") / "py.typed").is_file()


@pytest.mark.core
def test_importing_the_main_module_runs_nothing_issue_79(capsys):
    from dazmodel._cli import main

    # Left imported, `python -m dazmodel` in a later test would warn that it is in sys.modules.
    assert "dazmodel.__main__" not in sys.modules
    try:
        module = importlib.import_module("dazmodel.__main__")
    finally:
        sys.modules.pop("dazmodel.__main__", None)

    assert module.main is main
    assert capsys.readouterr() == ("", "")


class _Item:
    """A test item with one oracle marker, as `pytest_runtest_setup` reads it."""

    def __init__(self, *distributions):
        self._marker = pytest.mark.oracle(*distributions).mark

    def iter_markers(self, name):
        return [self._marker] if name == "oracle" else []


@pytest.mark.parametrize("required", [None, "0", "1"])
def test_a_missing_oracle_skips_unless_every_oracle_is_required_issue_49_item_9(
    monkeypatch, required
):
    # tests/conftest.py: a missing distribution skips the test, and fails it where CI sets
    # DAZMODEL_REQUIRE_ORACLES=1 (every job that installs the extras and the dev group).
    import conftest

    if required is None:
        monkeypatch.delenv("DAZMODEL_REQUIRE_ORACLES", raising=False)
    else:
        monkeypatch.setenv("DAZMODEL_REQUIRE_ORACLES", required)
    missing = _Item("numpy", "no-such-distribution-9f2c")

    outcome = pytest.fail.Exception if required == "1" else pytest.skip.Exception
    with pytest.raises(outcome) as caught:
        conftest.pytest_runtest_setup(missing)
    assert "needs no-such-distribution-9f2c; not installed" in str(caught.value)
    conftest.pytest_runtest_setup(_Item("numpy"))  # installed: neither


def test_ci_requires_every_oracle_where_it_installs_them_issue_49_item_9():
    import re
    from pathlib import Path

    workflow = (Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml").read_text("utf-8")
    jobs = re.split(r"\n  (?=[a-z][\w-]*:\n)", workflow)  # one piece per job
    # A job runs pytest itself, or calls the shared workflow of py-actions.
    own = [j for j in jobs if "--all-extras pytest" in j]
    shared = [j for j in jobs if "py-actions/" in j and "uv-args: --all-extras" in j]

    assert len(own) == 1  # fuzz reach
    assert len(shared) == 3  # quick, the matrix, lowest direct dependencies
    for job in own:
        assert 'DAZMODEL_REQUIRE_ORACLES: "1"' in job, job.splitlines()[0]
    for job in shared:
        assert re.search(r"^        DAZMODEL_REQUIRE_ORACLES=1$", job, re.M), job.splitlines()[0]
