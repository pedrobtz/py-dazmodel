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
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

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
