"""The guide's code runs, and prints what the page says it prints.

Every Python block of `docs/user_guide/get-started.qmd`, in page order, runs in
one namespace in a folder holding a copy of `examples/` (the page opens
``models.json``). A block followed directly by an output block (a fence
with no language) must print it: what it prints, then the value of its
last line when that is an expression, as the interactive interpreter shows
it. Each ``dazmodel`` line of an ``sh`` block runs the command line in
process, and the output block after it holds what those lines print.
Numbers agree to a relative 1e-9 (the output was pasted from a run on one
machine), the text between them exactly, up to runs of spaces.

The README's Python block runs on the same copy, without pandas.
"""

import ast
import contextlib
import io
import re
import shlex
import shutil
from pathlib import Path

import pytest

import dazmodel as dm
from dazmodel import _cli

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "user_guide" / "get-started.qmd"
README = ROOT / "README.md"
FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.DOTALL | re.MULTILINE)
NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def blocks(path: Path) -> list[tuple[str, str]]:
    """The fenced blocks of a page as ``(language, code)``, in page order."""
    return [(m[1], m[2]) for m in FENCE.finditer(path.read_text(encoding="utf-8"))]


def run_python(source: str, name: str, namespace: dict) -> str:
    """Run `source` and return what it prints, then its last expression's repr."""
    tree = ast.parse(source, name)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(tree, name, "exec"), namespace)
        if last is not None:
            value = eval(compile(ast.Expression(last.value), name, "eval"), namespace)
            if value is not None:
                print(repr(value))
    return out.getvalue()


def run_shell(source: str) -> str:
    """Run each ``dazmodel`` line of `source` in process and return what they print."""
    out = io.StringIO()
    for line in source.splitlines():
        argv = shlex.split(line, comments=True)
        if argv and argv[0] == "dazmodel":
            with contextlib.redirect_stdout(out):
                assert _cli.main(argv[1:]) == 0, line
    return out.getvalue()


def same(got: str, expected: str) -> bool:
    """`got` reads as `expected`: the same text and numbers to a relative 1e-9."""
    text = [re.sub(r"\s+", " ", t).strip() for t in NUMBER.split(got.strip())]
    want = [re.sub(r"\s+", " ", t).strip() for t in NUMBER.split(expected.strip())]
    if text != want:
        return False
    numbers = [float(x) for x in NUMBER.findall(got)]
    wanted = [float(x) for x in NUMBER.findall(expected)]
    return len(numbers) == len(wanted) and all(
        abs(a - b) <= 1e-9 * max(abs(b), 1e-300) for a, b in zip(numbers, wanted, strict=True)
    )


@pytest.fixture
def examples(tmp_path, monkeypatch):
    """A working directory holding a copy of examples/."""
    shutil.copytree(ROOT / "examples", tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.core
def test_blocks_reads_every_fence_in_order():
    found = blocks(GUIDE)
    assert [lang for lang, _ in found][:3] == ["sh", "python", ""]
    assert found[1][1].startswith("import pandas as pd\nimport dazmodel as dm\n")
    assert sum(lang == "python" for lang, _ in found) >= 8


@pytest.mark.core
def test_same_compares_text_exactly_and_numbers_closely():
    assert same("(0.0218, 'a')\n", "(0.0218,  'a')")
    assert same("x = 1.0000000001", "x = 1.0")
    assert not same("x = 1.00001", "x = 1.0")
    assert not same("(0.0218, 'b')", "(0.0218, 'a')")
    assert not same("1 2", "1")


@pytest.mark.oracle("pandas", "statsmodels", "scikit-learn")
# scikit-learn 1.4 (the lowest direct version) passes L-BFGS-B options SciPy 1.17 deprecates.
@pytest.mark.filterwarnings(
    "ignore:.*`disp` and `iprint` options of the L-BFGS-B:DeprecationWarning"
)
def test_get_started_runs_on_the_examples_and_prints_its_output(examples):
    found = blocks(GUIDE)
    namespace: dict = {}
    compared = 0
    for i, (lang, code) in enumerate(found):
        if lang == "python":
            got = run_python(code, f"get-started.qmd, block {i + 1}", namespace)
        elif lang == "sh":
            got = run_shell(code)
        else:
            continue
        following = found[i + 1] if i + 1 < len(found) else None
        if following is not None and following[0] == "":
            assert same(got, following[1]), f"block {i + 1} prints\n{got}\nnot\n{following[1]}"
            compared += 1
    assert compared >= 10

    # The page's claims, checked here so a block that silently does less fails.
    ms = namespace["ms"]
    assert ms.names == ("default_rate", "churn")
    assert ms.default.name == "default_rate"  # the selection the page records
    assert dm.load(examples / "default_rate.json")[0].id == ms["default_rate"].id
    assert dm.load(examples / "fitted.json").names == ("loss_rate", "churn")


@pytest.mark.core
def test_readme_python_runs_on_the_examples_without_pandas(examples, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pandas", None)  # an import of pandas fails
    (code,) = [c for lang, c in blocks(README) if lang == "python"]
    namespace: dict = {}
    run_python(code, "README.md", namespace)
    fc = namespace["fc"]
    assert fc.scenario == ("baseline",) * 4 + ("adverse",) * 4
    assert fc.origin == "2025Q4"
    assert fc.levels == (0.8, 0.95)
    assert (fc.lower < fc.mean).all() and (fc.mean < fc.upper).all()
