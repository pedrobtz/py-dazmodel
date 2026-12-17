"""The site's API reference (docs/great-docs.yml) lists every public name, and only real ones.

The oracle is each public module's ``__all__``. A name is covered when the
reference lists the same object, under any name (the adapters are in
``dazmodel.__all__`` and in ``dazmodel.adapters.__all__``, and listed once).
Every public function and method documents each of its parameters in a
numpy ``Parameters`` section, which is what great-docs' numpy parser reads.
"""

import importlib
import importlib.metadata
import inspect
import re
import types
from pathlib import Path

import pytest

import dazmodel

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ["dazmodel", "dazmodel.adapters", "dazmodel.conformance"]
SECTION = re.compile(r"^(\w[\w ]*)\n-{3,}\n", re.MULTILINE)


# PyYAML comes with the dev group (great-docs); the NumPy-only job lacks it.
needs_yaml = pytest.mark.oracle("PyYAML")


def reference() -> list[str]:
    import yaml

    config = yaml.safe_load((ROOT / "docs" / "great-docs.yml").read_text(encoding="utf-8"))
    return [name for group in config["reference"] for name in group["contents"]]


def resolve(name: str):
    """The object a reference entry names, relative to the package (as great-docs reads it)."""
    obj, path = dazmodel, "dazmodel"
    for part in name.split("."):
        path = f"{path}.{part}"
        if not hasattr(obj, part) and isinstance(obj, types.ModuleType):
            importlib.import_module(path)  # a submodule `import dazmodel` does not load
        obj = getattr(obj, part)
    return obj


def public_names() -> list[tuple[str, str, object]]:
    found = []
    for modname in PUBLIC:
        mod = importlib.import_module(modname)
        for name in mod.__all__:
            obj = getattr(mod, name)
            if not isinstance(obj, types.ModuleType) and name != "__version__":
                found.append((modname, name, obj))
    return found


def documented() -> list[tuple[str, object]]:
    """Every public function, class and public method or property, by its qualified name."""
    seen, out = set(), []
    for modname, name, obj in public_names():
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        out.append((f"{modname}.{name}", obj))
        if inspect.isclass(obj):
            for attr, member in vars(obj).items():
                if attr.startswith("_"):
                    continue
                if isinstance(member, (staticmethod, classmethod)):
                    member = member.__func__
                if inspect.isfunction(member) or isinstance(member, property):
                    out.append((f"{modname}.{name}.{attr}", member))
    return out


def sections(doc: str) -> dict[str, str]:
    """A numpy docstring's sections, by heading, each with its body."""
    parts = SECTION.split(doc)
    return {parts[i].strip(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


@needs_yaml
def test_every_reference_entry_is_listed_once_and_resolves():
    names = reference()
    assert len(names) == len(set(names)), "a name is listed twice"
    for name in names:
        resolve(name)  # AttributeError names the stale entry


@needs_yaml
@pytest.mark.parametrize("modname", PUBLIC)
def test_every_public_name_is_in_a_reference_group(modname):
    entries = [resolve(name) for name in reference()]
    missing = [
        f"{m}.{n}"
        for m, n, obj in public_names()
        if m == modname and not any(o is obj for o in entries)
    ]
    assert not missing, f"not in docs/great-docs.yml: {', '.join(missing)}"


@pytest.mark.core
def test_the_public_modules_export_what_they_define():
    # A public module's public function or class missing from its __all__
    # would be missing from the reference without test_docs noticing.
    for modname in ["dazmodel.adapters", "dazmodel.conformance"]:
        mod = importlib.import_module(modname)
        defined = [
            n
            for n, o in vars(mod).items()
            if not n.startswith("_")
            and (inspect.isfunction(o) or inspect.isclass(o))
            and o.__module__.startswith(modname)
        ]
        assert sorted(set(defined) - set(mod.__all__)) == [], modname


@pytest.mark.core
def test_every_public_name_has_a_numpy_docstring():
    undocumented, unlisted = [], []
    for qualname, obj in documented():
        doc = inspect.getdoc(obj.fget if isinstance(obj, property) else obj) or ""
        if not doc.strip():
            # A property may be described in its class's Attributes section instead.
            owner = (
                resolve(qualname.split(".", 1)[1].rsplit(".", 1)[0]) if "." in qualname else None
            )
            attrs = sections(inspect.getdoc(owner) or "").get("Attributes", "")
            name = qualname.rsplit(".", 1)[1]
            if not (isinstance(obj, property) and re.search(rf"^{name}\b", attrs, re.MULTILINE)):
                undocumented.append(qualname)
            continue
        if inspect.isfunction(obj) or inspect.isclass(obj):
            try:
                signature = inspect.signature(obj)
            except (TypeError, ValueError):  # pragma: no cover - builtins only
                continue
            params = [
                p
                for p in signature.parameters
                if p not in ("self", "cls") and not p.startswith("_")
            ]
            found = sections(doc)
            # A dataclass may describe its fields as Attributes.
            body = found.get("Parameters", "") + found.get("Attributes", "")
            listed = {
                n.strip().lstrip("*")
                for line in body.splitlines()
                if line and not line[0].isspace()
                for n in line.split(" : ", 1)[0].split(",")
            }
            unlisted += [f"{qualname}({p})" for p in params if p not in listed]
    assert not undocumented, f"no docstring: {', '.join(undocumented)}"
    assert not unlisted, f"parameter not in a Parameters section: {', '.join(unlisted)}"


@needs_yaml
def test_the_documentation_url_is_the_site_and_the_readme_links_it():
    import yaml

    site = yaml.safe_load((ROOT / "docs" / "great-docs.yml").read_text(encoding="utf-8"))[
        "site_url"
    ]
    urls = dict(
        u.split(", ", 1) for u in importlib.metadata.metadata("dazmodel").get_all("Project-URL")
    )
    assert urls["Documentation"] == site == "https://pedrobtz.github.io/py-dazmodel/"
    assert f"<{site}>" in (ROOT / "README.md").read_text(encoding="utf-8")
