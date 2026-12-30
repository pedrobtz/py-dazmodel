"""Write conformance/: the cases a reader of dazmodel/1 reproduces (design §12).

Every expected output comes from the oracles of design §12.1, never from
dazmodel, which this script does not import (the test that reruns it
blocks the import):

- cross-sectional means and intervals: statsmodels' ``get_prediction``
  on results whose parameters, covariance, scale and degrees of freedom
  are the file's numbers (OLS ``nonrobust`` with t, ``HC3`` and ``HAC``
  with the normal; GLM Gaussian, Binomial and Poisson), and scikit-learn's
  ``predict``, ``predict_proba`` and ``decision_function`` for models
  without uncertainty;
- time-series paths: ``dazflow``'s ``Design.future`` (the term matrix from
  the drivers' levels), ``adjustment`` (the anchoring) and
  ``back_transform`` (linear chains, smearing, simulated ``growth`` with
  the file's draws and seed); closed forms and quadrature are
  ``scipy.integrate.quad`` over the normal density, centred and spread by
  ``dazflow``'s linear rule; quantiles are scipy's;
- ids: this script's own canonical form (design §7.1), checked against the
  ids design §11 stores;
- model terms: the weighted sum of the oracles' own means;
- segmented sets: each route's rows scored on their own by the oracle of
  its model (statsmodels or scikit-learn), put back in the rows' order,
  with the name of the model each row's route (or the fallback) gives;
- verdicts: each file that should load is valid under the published JSON
  Schema by ``jsonschema``, and each refusal that the schema states is
  invalid under it, each one it cannot state valid.

Model files hold hand-written numbers, so they are the same bytes on every
platform and library version; expected outputs may differ in the last
bits between versions, far below the relative 1e-12 the cases ask. Each case
records the versions of the oracles it was computed with.

Run from the repository root, with the dev group installed:

    uv run python tools/make_conformance.py [DIRECTORY]

It rewrites DIRECTORY/files and DIRECTORY/cases (default conformance/).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "src" / "dazmodel" / "schema" / "dazmodel-1.json"
DESIGN_EXAMPLE = ROOT / "tests" / "files" / "design-example.json"
# Design §11's ids, as the design states them.
DESIGN_IDS = {
    "default_rate": "sha256:28a8672dbc62a2a0d05b178a03828643b647f52f3ec1e677071c70e65ca20bff",
    "churn": "sha256:a93c5d9a51dd8e338d94b84f02205263454d796671c277149c67657624dc1d04",
}
# The set ids of three example files, as tests/test_modelset.py and tests/test_segmented.py
# store them (computed there with hashlib over design §5.6's document).
SET_IDS = {
    "design-example": "sha256:b7027399dd8a2a5579398b35a41f1c1adc02659af6b4d651f07491ef07c5c4f0",
    "search": "sha256:685e004f6d2f13fe04c2374fe09c110d909d16b18fbbee395e7cb858f91d4a45",
    "segmented": "sha256:4a1231438640860f746e82fc577cae8eab8f5a902539a5bf4b9708b8802303d9",
}

# Design §7.3's limits.
MAX_BYTES = 64 * 1024 * 1024
MAX_DEPTH = 64
MAX_DRAWS = 1_000_000
MAX_MODELS = 1000
MAX_BY = 64
MAX_SIMULATED = 4_000_000  # the values a simulated check draws, draws times periods

RELATIVE, ABSOLUTE = 1e-12, 1e-14  # |got - expected| <= RELATIVE * |expected| + ABSOLUTE
MONTE_CARLO_K = 5
REPLICATIONS = 100


# --- ids (design §7.1), without dazmodel ------------------------------------------------------


def canonical(value) -> str:
    """Sorted keys, no spaces, ASCII, every number as the 16 hex digits of its binary64."""
    if value is None or isinstance(value, bool):
        return json.dumps(value)
    if isinstance(value, int | float):
        return '"' + struct.pack(">d", float(value) + 0.0).hex() + '"'
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, list):
        return "[" + ",".join(canonical(v) for v in value) + "]"
    if isinstance(value, dict):
        items = (
            json.dumps(k, ensure_ascii=True) + ":" + canonical(value[k]) for k in sorted(value)
        )
        return "{" + ",".join(items) + "}"
    raise TypeError(f"not JSON: {value!r}")


def identity(spec: dict) -> str:
    text = canonical({"dazmodel": 1, "spec": spec})
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()


def set_identity(doc: dict) -> str | None:
    """Design §5.6's set id of a file, None without a ``set`` block.

    The canonical form of ``{"dazmodel": 1, "models": [<ids>], "set": {...}}``, the set
    holding ``kind``, ``entries``, ``search`` and ``incumbent`` as the file has them. A
    segmented set adds ``by`` sorted, its routes as ``key`` and ``id`` alone sorted by their
    canonical form, and ``fallback`` when it is an id, and sorts the model ids; any other
    kind keeps the model ids in file order.
    """
    the_set = doc.get("set")
    if the_set is None:
        return None
    body = {k: the_set[k] for k in ("kind", "entries", "search", "incumbent") if k in the_set}
    models = [m["id"] for m in doc["models"]]
    if the_set["kind"] == "segmented":
        models.sort()
        body["by"] = sorted(the_set["by"])
        routes = [{"key": r["key"], "id": r["id"]} for r in the_set["routes"]]
        body["routes"] = sorted(routes, key=canonical)
        if the_set.get("fallback") is not None:
            body["fallback"] = the_set["fallback"]
    text = canonical({"dazmodel": 1, "models": models, "set": body})
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()


# --- documents --------------------------------------------------------------------------------


def chain(text: str) -> list[dict]:
    """A chain's text form, ``"log, diff(lag=1)"``, as the file's operations."""
    out = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        m = re.fullmatch(r"(\w+)(?:\((\w+)=([-0-9.e]+)\))?", part)
        op = {"op": m.group(1)}
        if m.group(2):
            op[m.group(2)] = float(m.group(3)) if m.group(2) == "lmbda" else int(m.group(3))
        out.append(op)
    return out


def entry(name: str, spec: dict, state: dict | None = None, **annotations) -> dict:
    """A model entry, its id this script's; a copy, so editing it changes nothing shared."""
    out = {"name": name, "id": identity(spec), "spec": spec}
    if state is not None:
        out["state"] = state
    out.update(annotations)
    return json.loads(json.dumps(out))


def document(*models: dict, set_: dict | None = None) -> dict:
    doc = {"schema": "dazmodel/1", "models": list(models)}
    if set_ is not None:
        doc["set"] = set_
    return doc


def dumps(doc, *, compact: bool = False) -> bytes:
    if compact:
        text = json.dumps(doc, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    else:
        text = json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def floats(values) -> list:
    """Plain floats from a NumPy array or a sequence, nested."""
    return np.asarray(values, dtype=np.float64).tolist()


def versions(*names: str) -> dict[str, str]:
    return {n: importlib.metadata.version(n) for n in sorted(set(names) | {"numpy"})}


class Corpus:
    """The files and cases, kept in memory and written at the end."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.cases: dict[str, dict] = {}
        from jsonschema import Draft202012Validator

        self._validator = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))

    def file(self, name: str, content, *, schema: bool | None = True, compact=False) -> str:
        """Add a file; `schema` is jsonschema's expected verdict (None: not JSON to check)."""
        data = content if isinstance(content, bytes) else dumps(content, compact=compact)
        path = f"files/{name}.json"
        if self.files.get(path, data) != data:
            raise ValueError(f"two different files named {path}")
        if schema is not None:
            valid = self._validator.is_valid(json.loads(data))
            if valid != schema:
                raise AssertionError(
                    f"{path}: jsonschema finds it {'valid' if valid else 'invalid'}"
                )
        self.files[path] = data
        return path

    def case(self, name, description, file, *, expect, oracles=(), model=None, predict=None,
             tolerance=None, pad_to=None) -> None:  # fmt: skip
        if name in self.cases:
            raise ValueError(f"two cases named {name}")
        case: dict = {"case": name, "description": description}
        case["file"] = file if pad_to is None else {"path": file, "pad_to": pad_to}
        if model is not None:
            case["model"] = model
        if predict is not None:
            case["predict"] = predict
        case["expect"] = expect
        case["tolerance"] = tolerance or {"relative": RELATIVE, "absolute": ABSOLUTE}
        case["oracles"] = versions(*oracles)
        self.cases[name] = case

    def write(self, directory: Path) -> None:
        for sub in ("files", "cases"):
            shutil.rmtree(directory / sub, ignore_errors=True)
            (directory / sub).mkdir(parents=True)
        for path, data in sorted(self.files.items()):
            (directory / path).write_bytes(data)
        for name, case in sorted(self.cases.items()):
            text = json.dumps(case, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
            (directory / "cases" / f"{name}.json").write_bytes(text.encode("utf-8"))


def loads(doc: dict) -> dict:
    """What a valid file's case expects of loading: its models' names and ids, in order, and
    its set id (None without a set block)."""
    return {"models": [[m["name"], m["id"]] for m in doc["models"]], "set_id": set_identity(doc)}


def refused(error: str, pointers=None, **fields) -> dict:
    out = {"error": error}
    if pointers is not None:
        out["pointers"] = list(pointers)
    out.update(fields)
    return out


# --- cross-sectional models: statsmodels and scikit-learn -------------------------------------

XS_DATA = {
    "x": [0.5, -1.2, 2.0, 0.0],
    "income": [32.0, 41.5, 27.25, 55.0],
    "share": [0.2, 0.45, 0.7, 0.05],
    "size": [3.0, 10.0, 0.5, 25.0],
}
XS_TERMS = [
    {"name": "const", "type": "const", "estimate": -2.2},
    {"name": "x", "type": "series", "series": "x", "estimate": -0.35},
    {"name": "log_income", "type": "series", "series": "income", "chain": [{"op": "log"}],
     "estimate": 0.6},
    {"name": "logit_share", "type": "series", "series": "share", "chain": [{"op": "logit"}],
     "estimate": 0.25},
    {"name": "bc_size", "type": "series", "series": "size",
     "chain": [{"op": "boxcox", "lmbda": 0.5}], "estimate": -0.12},
]  # fmt: skip
XS_MATRIX = [
    [0.09, -0.004, -0.02, 0.003, 0.001],
    [-0.004, 0.0025, 0.0005, -0.0002, 0.0001],
    [-0.02, 0.0005, 0.0064, -0.0004, -0.0003],
    [0.003, -0.0002, -0.0004, 0.0016, 0.0002],
    [0.001, 0.0001, -0.0003, 0.0002, 0.0009],
]


def _xs_exog(data: dict) -> np.ndarray:
    """The term matrix, each chain applied by NumPy and scipy."""
    from scipy import special

    return np.column_stack(
        [
            np.ones(len(data["x"])),
            np.asarray(data["x"]),
            np.log(np.asarray(data["income"])),
            special.logit(np.asarray(data["share"])),
            special.boxcox(np.asarray(data["size"]), 0.5),
        ]
    )


def _estimates(terms) -> np.ndarray:
    return np.array([t["estimate"] for t in terms], dtype=np.float64)


def _xs_spec(*, link="identity", uncertainty=None, terms=XS_TERMS) -> dict:
    spec = {"kind": "linear", "target": {"series": "y"}, "terms": terms}
    if link != "identity":
        spec["link"] = link
    spec["uncertainty"] = uncertainty
    return spec


def _statsmodels_results(kind: str, *, family=None, cov_type="nonrobust", cov_kwds=None,
                         use_t=None, params, cov, scale=1.0, df):  # fmt: skip
    """A statsmodels results object whose numbers are the file's: fit on stand-in data, then
    its params, cov_params, scale and df_resid replaced, which get_prediction reads."""
    import statsmodels.api as sm

    rng = np.random.default_rng(0)
    exog = np.column_stack([np.ones(40), rng.normal(size=(40, params.size - 1))])
    if kind == "OLS":
        endog = exog @ np.ones(params.size) + rng.normal(size=40)
        res = sm.OLS(endog, exog).fit(cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t)
    else:
        fam = {"gaussian": sm.families.Gaussian, "binomial": sm.families.Binomial,
               "poisson": sm.families.Poisson}[family]()  # fmt: skip
        endog = {"gaussian": rng.normal(size=40), "binomial": (rng.uniform(size=40) < 0.5) * 1.0,
                 "poisson": rng.poisson(2.0, size=40) * 1.0}[family]  # fmt: skip
        res = sm.GLM(endog, exog, family=fam).fit(use_t=use_t)
    inner = res._results
    inner.params = params
    inner.cov_params = lambda *args, **kwargs: np.asarray(cov)
    inner.scale = scale
    inner.df_resid = df
    if use_t is not None:
        inner.use_t = use_t
    return res


def _statsmodels_prediction(res, exog, levels, *, kind, which="mean"):
    """Mean and bounds from get_prediction: obs_ci for OLS, mean_ci for a GLM, ci for its
    linear predictor."""
    kwargs = {"which": "linear"} if which == "linear" else {}
    pred = res.get_prediction(exog, **kwargs)
    if which == "linear":
        names = ("predicted", "ci_lower", "ci_upper")
    elif kind == "OLS":
        names = ("mean", "obs_ci_lower", "obs_ci_upper")
    else:
        names = ("mean", "mean_ci_lower", "mean_ci_upper")
    out = {"mean": floats(pred.summary_frame(alpha=0.05)[names[0]]), "levels": list(levels)}
    if levels:
        frames = [pred.summary_frame(alpha=1.0 - level) for level in levels]
        out["lower"] = [floats(f[names[1]]) for f in frames]
        out["upper"] = [floats(f[names[2]]) for f in frames]
    return out


def cross_sectional(corpus: Corpus) -> None:
    exog = _xs_exog(XS_DATA)
    b = _estimates(XS_TERMS)
    oracles = ("statsmodels", "scipy", "pandas")
    residual_sd = 0.6

    def ols(name, covariance, dist, *, df=37.5, cov_type="nonrobust", cov_kwds=None):
        uncertainty = {"covariance": covariance, "residual_sd": residual_sd, "df": df,
                       "dist": dist}  # fmt: skip
        doc = document(entry(name, _xs_spec(uncertainty=uncertainty)))
        res = _statsmodels_results(
            "OLS", cov_type=cov_type, cov_kwds=cov_kwds, use_t=dist == "t", params=b,
            cov=XS_MATRIX, scale=residual_sd**2, df=df,
        )  # fmt: skip
        return corpus.file(name, doc), doc, res

    path, doc, res = ols("xs-ols-t", {"type": "nonrobust", "matrix": XS_MATRIX}, "t")
    for suffix, levels, given in [
        ("", (0.8, 0.95), None),
        ("-levels", (0.5, 0.9, 0.99), [0.5, 0.9, 0.99]),
        ("-mean-only", (), []),
    ]:
        predict = {"data": XS_DATA}
        if given is not None:
            predict["levels"] = given
        corpus.case(
            f"xs-ols-t{suffix}",
            "OLS, nonrobust covariance, t intervals: log, logit and boxcox term chains"
            + (f"; levels {list(levels)}" if given is not None else "; the default levels"),
            path,
            predict=predict,
            expect={**loads(doc), "prediction": _statsmodels_prediction(res, exog, levels,
                                                                         kind="OLS")},
            oracles=oracles,
        )  # fmt: skip

    path, doc, res = ols(
        "xs-ols-hc3", {"type": "HC3", "matrix": XS_MATRIX}, "normal", cov_type="HC3"
    )
    corpus.case(
        "xs-ols-hc3",
        "OLS with an HC3 covariance and normal intervals",
        path,
        predict={"data": XS_DATA},
        expect={**loads(doc), "prediction": _statsmodels_prediction(res, exog, (0.8, 0.95),
                                                                     kind="OLS")},
        oracles=oracles,
    )  # fmt: skip
    path, doc, res = ols(
        "xs-ols-hac",
        {"type": "HAC", "maxlags": 2, "matrix": XS_MATRIX},
        "normal",
        cov_type="HAC",
        cov_kwds={"maxlags": 2},
    )
    corpus.case(
        "xs-ols-hac",
        "OLS with a HAC covariance and normal intervals",
        path,
        predict={"data": XS_DATA},
        expect={**loads(doc), "prediction": _statsmodels_prediction(res, exog, (0.8, 0.95),
                                                                     kind="OLS")},
        oracles=oracles,
    )  # fmt: skip

    def glm(name, family, link, dist, df=35.0):
        uncertainty = {"covariance": {"type": "nonrobust", "matrix": XS_MATRIX}, "df": df,
                       "dist": dist, "family": family}  # fmt: skip
        doc = document(entry(name, _xs_spec(link=link, uncertainty=uncertainty)))
        res = _statsmodels_results(
            "GLM", family=family, use_t=dist == "t", params=b, cov=XS_MATRIX, df=df
        )
        return corpus.file(name, doc), doc, res

    for name, family, link, dist, link_case in [
        ("xs-glm-gaussian", "gaussian", "identity", "normal", False),
        ("xs-glm-binomial", "binomial", "logit", "normal", True),
        ("xs-glm-binomial-t", "binomial", "logit", "t", False),
        ("xs-glm-poisson", "poisson", "log", "normal", True),
    ]:
        path, doc, res = glm(name, family, link, dist)
        corpus.case(
            name,
            f"GLM {family}, {link} link, {dist} intervals on the link's scale mapped through "
            "its inverse",
            path,
            predict={"data": XS_DATA},
            expect={**loads(doc), "prediction": _statsmodels_prediction(res, exog, (0.8, 0.95),
                                                                         kind="GLM")},
            oracles=oracles,
        )  # fmt: skip
        if link_case:
            corpus.case(
                f"{name}-link",
                f'GLM {family}, what="link": the linear predictor and its intervals',
                path,
                predict={"data": XS_DATA, "what": "link"},
                expect={**loads(doc), "prediction": _statsmodels_prediction(
                    res, exog, (0.8, 0.95), kind="GLM", which="linear")},
                oracles=oracles,
            )  # fmt: skip

    scikit_learn(corpus, exog, b)


def _sklearn(kind: str, b: np.ndarray):
    """A scikit-learn estimator fitted on stand-in data, then given the file's coefficients."""
    from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor

    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, b.size - 1))
    est = {"linear": LinearRegression, "logistic": LogisticRegression,
           "poisson": PoissonRegressor}[kind]()  # fmt: skip
    y = {"linear": x.sum(axis=1), "logistic": (x[:, 0] > 0) * 1,
         "poisson": rng.poisson(2.0, size=60)}[kind]  # fmt: skip
    est.fit(x, y)
    if kind == "logistic":
        est.coef_ = b[None, 1:].copy()
        est.intercept_ = b[:1].copy()
    else:
        est.coef_ = b[1:].copy()
        est.intercept_ = float(b[0])
    return est


def scikit_learn(corpus: Corpus, exog: np.ndarray, b: np.ndarray) -> None:
    oracles = ("scikit-learn", "scipy")
    x = exog[:, 1:]
    for name, kind, link in [
        ("xs-sklearn-linear", "linear", "identity"),
        ("xs-sklearn-logistic", "logistic", "logit"),
        ("xs-sklearn-poisson", "poisson", "log"),
    ]:
        est = _sklearn(kind, b)
        doc = document(entry(name, _xs_spec(link=link)))
        path = corpus.file(name, doc)
        mean = est.predict_proba(x)[:, 1] if kind == "logistic" else est.predict(x)
        corpus.case(
            name,
            f"scikit-learn {type(est).__name__}: no uncertainty, so no intervals by default",
            path,
            predict={"data": XS_DATA},
            expect={**loads(doc), "prediction": {"mean": floats(mean), "levels": []}},
            oracles=oracles,
        )
        if kind == "logistic":
            corpus.case(
                f"{name}-link",
                'scikit-learn LogisticRegression, what="link": its decision_function',
                path,
                predict={"data": XS_DATA, "what": "link"},
                expect={**loads(doc), "prediction": {
                    "mean": floats(est.decision_function(x)), "levels": []}},
                oracles=oracles,
            )  # fmt: skip
        if kind == "linear":
            corpus.case(
                "xs-no-uncertainty-levels",
                "levels asked of a model without uncertainty are refused",
                path,
                predict={"data": XS_DATA, "levels": [0.9]},
                expect={**loads(doc), **refused("InputError", series=None, period=None)},
            )
            corpus.case(
                "xs-missing-column",
                "data without a column a term reads is refused, naming the series",
                path,
                predict={"data": {k: v for k, v in XS_DATA.items() if k != "share"}},
                expect={**loads(doc), **refused("InputError", series="share", period=None)},
            )
            corpus.case(
                "xs-domain",
                "a value outside its chain's domain (the log of 0) is refused, naming the series",
                path,
                predict={"data": {**XS_DATA, "income": [32.0, 0.0, 27.25, 55.0]}},
                expect={**loads(doc), **refused("InputError", series="income", period=None)},
            )
            corpus.case(
                "xs-not-finite",
                "a missing value (null, read as NaN) is refused, naming the series",
                path,
                predict={"data": {**XS_DATA, "x": [0.5, None, 2.0, 0.0]}},
                expect={**loads(doc), **refused("InputError", series="x", period=None)},
            )

    # A model whose check (design §8.6) rescores, and the same check off by 1e-6.
    est = _sklearn("logistic", b)
    rows = {k: v[:2] for k, v in XS_DATA.items()}
    means = floats(est.predict_proba(x[:2])[:, 1])
    spec = _xs_spec(link="logit")
    good = document(entry("checked", spec, checks=[{"input": rows, "mean": means}]))
    corpus.case(
        "xs-check",
        "a model whose embedded check rescores to scikit-learn's predict_proba loads",
        corpus.file("xs-check", good),
        expect=loads(good),
        oracles=oracles,
    )
    off = [means[0], means[1] * (1 + 1e-6)]
    bad = document(entry("checked", spec, checks=[{"input": rows, "mean": off}]))
    corpus.case(
        "refuse-check-fails",
        "a check that does not rescore within 1e-10 refuses the file at its mean",
        corpus.file("refuse-check-fails", bad),
        expect=refused("ValidationError", ["/models/0/checks/0/mean/1"]),
        oracles=oracles,
    )


# --- time-series models: dazflow and scipy ----------------------------------------------------

ORIGIN = "2025Q4"
HISTORY_PERIODS = [f"{y}Q{q}" for y in (2024, 2025) for q in (1, 2, 3, 4)]
UNEMPLOYMENT = [4.4, 4.3, 4.1, 4.0, 4.2, 4.1, 4.3, 4.1]
HPI = [176.0, 178.5, 179.0, 181.2, 182.0, 183.5, 184.1, 184.9]
SCENARIOS = {
    "base": {"unemployment": [4.2, 4.4, 4.5, 4.5, 4.4], "hpi": [186.0, 187.1, 188.0, 189.4, 190.2]},
    "adverse": {
        "unemployment": [4.9, 5.8, 6.9, 7.6, 8.0],
        "hpi": [183.0, 179.0, 174.5, 171.0, 169.8],
    },
}
TERMS = [
    {"name": "const", "type": "const", "estimate": 0.02},
    {"name": "d_unemp", "type": "series", "series": "unemployment",
     "chain": [{"op": "diff", "lag": 1}], "estimate": 0.031},
    {"name": "hpi_g4_l2", "type": "series", "series": "hpi",
     "chain": [{"op": "growth", "lag": 4}], "lag": 2, "estimate": -0.42},
    {"name": "trend", "type": "trend", "start": "2020Q1", "estimate": 0.0015},
]  # fmt: skip
MATRIX = [
    [4e-05, -1e-06, 2e-06, -1e-07],
    [-1e-06, 6e-05, -3e-06, 0.0],
    [2e-06, -3e-06, 0.011, 1e-08],
    [-1e-07, 0.0, 1e-08, 4e-09],
]
RESIDUALS = [-0.004, 0.002, 0.003, -0.001, 0.0005]
FACTOR = 1.0021
DESIGN = {
    "drivers": ("unemployment", "hpi"),
    "lags": {"hpi": 2},
    "chains": {"unemployment": ("diff(lag=1)",), "hpi": ("growth(lag=4)",)},
    "trend": True,
    "trend_start": "2020Q1",
}
COLUMNS = ["const", "unemployment", "hpi", "trend"]
# The target's levels up to the origin each target chain reads.
TARGET_LEVELS = {
    "": [0.031],
    "diff(lag=1)": [0.029, 0.031],
    "seasonal_diff(period=4), diff(lag=1)": [0.03, 0.031, 0.029, 0.03, 0.032],
    "log, seasonal_diff(period=4)": [0.03, 0.031, 0.029, 0.03],
    "growth(lag=4)": [0.03, 0.031, 0.029, 0.03],
}


class TimeModel:
    """A time-series model: its file entry and its projection by dazflow and scipy."""

    def __init__(self, *, name="m", target="rate", chain_text="", terms=TERMS, columns=COLUMNS,
                 design=DESIGN, frequency="Q", origin=ORIGIN, periods=HISTORY_PERIODS,
                 history=None, target_levels=None, matrix=MATRIX, residual_sd=0.004,
                 dist="t", df=37.0, link="identity", anchoring=None,
                 gap=0.0015, correction=None, draws=None, seed=None, anchor=None):  # fmt: skip
        self.name, self.target, self.chain_text = name, target, chain_text
        self.terms, self.columns, self.design = terms, columns, design
        self.frequency, self.origin, self.periods = frequency, origin, periods
        self.history = history if history is not None else {"unemployment": UNEMPLOYMENT,
                                                            "hpi": HPI}  # fmt: skip
        self.target_levels = (
            target_levels if target_levels is not None else TARGET_LEVELS.get(chain_text, [0.031])
        )
        self.matrix, self.residual_sd, self.dist, self.df = matrix, residual_sd, dist, df
        self.link = link
        self.anchoring = anchoring or {"rule": "decay", "decay": 0.5}
        self.gap, self.correction, self.draws, self.seed = gap, correction, draws, seed
        self.anchor = anchor

    # The file -----------------------------------------------------------------------------

    def spec(self) -> dict:
        spec = {"kind": "linear", "target": {"series": self.target}}
        if self.chain_text:
            spec["target"]["chain"] = chain(self.chain_text)
        spec["terms"] = self.terms
        if self.link != "identity":
            spec["link"] = self.link
        if self.matrix is None:
            spec["uncertainty"] = None
        else:
            u = {"covariance": {"type": "nonrobust", "matrix": self.matrix}}
            if self.residual_sd is not None:
                u["residual_sd"] = self.residual_sd
            if self.dist == "t":
                u["df"] = self.df
            u["dist"] = self.dist
            spec["uncertainty"] = u
        time = {"frequency": self.frequency, "anchoring": self.anchoring,
                "correction": self.correction}  # fmt: skip
        if self.correction == "smearing":
            time["smearing"] = (
                {"factor": FACTOR} if self.chain_text == "log" else {"residuals": RESIDUALS}
            )
        if self.correction == "simulation":
            time["draws"], time["seed"] = self.draws, self.seed
        spec["time"] = time
        return spec

    def state(self) -> dict:
        if self.anchor is not None:
            anchor = self.anchor
        else:
            anchor = {self.target: self.target_levels}
            for term in self.terms:
                if term["type"] != "series":
                    continue
                need = _consumed(term.get("chain", [])) + term.get("lag", 0)
                if need:
                    levels = self.history[term["series"]][-need:]
                    if len(anchor.get(term["series"], [])) < need:
                        anchor[term["series"]] = levels
        return {"origin": self.origin, "gap": self.gap, "anchor": anchor}

    def entry(self) -> dict:
        return entry(self.name, self.spec(), self.state())

    # The projection -----------------------------------------------------------------------

    def frame(self):
        import pandas as pd

        n = len(self.periods)
        target = [math.nan] * (n - len(self.target_levels)) + list(self.target_levels)
        index = pd.PeriodIndex(self.periods, freq=self.frequency)
        return pd.DataFrame({self.target: target, **self.history}, index=index)

    def quantiles(self, levels):
        from scipy import stats

        law = stats.t(self.df) if self.dist == "t" else stats.norm
        return [float(law.ppf(1 - (1 - lv) / 2)) for lv in levels]

    def model_scale(self, frame, paths):
        """z (anchored), sigma and the future periods of one scenario, from dazflow's Design."""
        import pandas as pd
        from dazflow.models import Design
        from dazflow.steps.forecast import adjustment

        design = Design(target=self.target, start=self.periods[0], end=self.origin, **self.design)
        h = len(next(iter(paths.values())))
        first = pd.Period(self.origin, freq=self.frequency) + 1
        ahead = pd.DataFrame(paths, index=pd.period_range(first, periods=h, freq=self.frequency))
        future = design.future(frame, ahead, h)
        x = np.column_stack(
            [np.ones(h) if c == "const" else np.asarray(future[c], dtype=float)
             for c in self.columns]
        )  # fmt: skip
        eta = x @ _estimates(self.terms)
        sigma = None
        if self.matrix is not None:
            var = np.einsum("ij,jk,ik->i", x, np.array(self.matrix), x)
            if self.link == "identity" and self.residual_sd is not None:
                var = var + self.residual_sd**2
            sigma = np.sqrt(var)
        rule = self.anchoring["rule"]
        z = eta + adjustment(self.gap, h, rule, self.anchoring.get("decay", 0.5))
        return z, sigma, [str(p) for p in ahead.index]

    def predict(self, scenarios, levels=(0.8, 0.95), *, what="mean", seed=None):
        """The expected prediction, long form: one row per scenario and period."""
        frame = self.frame()
        out = {"mean": [], "levels": list(levels), "lower": [[] for _ in levels],
               "upper": [[] for _ in levels], "origin": self.origin, "scenario": [],
               "period": []}  # fmt: skip
        for name, paths in scenarios.items():
            z, sigma, periods = self.model_scale(frame, paths)
            mean, lower, upper = self.levels(frame, z, sigma, levels, periods, what=what, seed=seed)
            out["mean"] += floats(mean)
            for i in range(len(levels)):
                out["lower"][i] += floats(lower[i])
                out["upper"][i] += floats(upper[i])
            out["scenario"] += [name] * len(periods)
            out["period"] += periods
        if not levels:
            del out["lower"], out["upper"]
        return out

    def levels(self, frame, z, sigma, levels, labels, *, what, seed):
        import pandas as pd
        from dazflow.models import Forecast
        from dazflow.steps.forecast import back_transform
        from scipy import special

        q = self.quantiles(levels)
        if what == "link" or (not self.chain_text and self.link == "identity"):
            return z, [z - qi * sigma for qi in q], [z + qi * sigma for qi in q]
        if self.link != "identity":
            g = special.expit if self.link == "logit" else np.exp
            return g(z), [g(z - qi * sigma) for qi in q], [g(z + qi * sigma) for qi in q]
        periods = tuple(labels)
        history = frame[self.target].dropna()
        dazflow_chain = [p.strip() for p in self.chain_text.split(",")]

        def forecast(bounds_q, lv):
            s = np.zeros_like(z) if sigma is None else sigma
            return Forecast(
                form="ols", frequency=self.frequency, periods=periods, mean=tuple(z),
                levels=tuple(lv), lower=tuple(tuple(z - qi * s) for qi in bounds_q),
                upper=tuple(tuple(z + qi * s) for qi in bounds_q),
            )  # fmt: skip

        if self.correction in ("none", "smearing"):
            fc = forecast(q, levels) if levels else forecast([1.0], [0.5])
            if self.correction == "smearing" and self.chain_text == "log":
                bt = back_transform(fc, dazflow_chain, history, correction="none").forecast
                mean = np.asarray(bt.mean) * FACTOR
            elif self.correction == "smearing":
                bt = back_transform(fc, dazflow_chain, history, residuals=RESIDUALS,
                                    correction="smearing").forecast  # fmt: skip
                mean = np.asarray(bt.mean)
            else:
                bt = back_transform(fc, dazflow_chain, history).forecast
                mean = np.asarray(bt.mean)
            lower = [np.asarray(v) for v in bt.lower][: len(levels)]
            upper = [np.asarray(v) for v in bt.upper][: len(levels)]
            return mean, lower, upper
        if self.correction == "simulation":
            from statistics import NormalDist

            normal = [NormalDist().inv_cdf((1 + lv) / 2) for lv in levels] or [1.0]
            fc = forecast(normal, levels or [NormalDist().cdf(1.0) * 2 - 1])
            bt = back_transform(
                fc,
                dazflow_chain,
                history,
                correction="simulation",
                draws=self.draws,
                seed=self.seed if seed is None else seed,
            )
            bt = bt.forecast  # fmt: skip
            lower = [np.asarray(v) for v in bt.lower][: len(levels)]
            upper = [np.asarray(v) for v in bt.upper][: len(levels)]
            return np.asarray(bt.mean), lower, upper
        # closed_form and quadrature: one normal variable per horizon (design §8.4).
        head, tail = _split(dazflow_chain)
        g, forward = _head(head)
        if tail:
            base = pd.Series(forward(np.asarray(history, dtype=float)), index=history.index)
            bt = back_transform(forecast([1.0], [0.5]), tail, base).forecast
            c = np.asarray(bt.mean)
            spread = np.asarray(bt.upper[0]) - c
        else:
            c, spread = z, sigma
        mean = np.array([_quad_mean(g, c[h], spread[h]) for h in range(len(z))])
        lower = [g(c - qi * spread) for qi in q]
        upper = [g(c + qi * spread) for qi in q]
        return mean, lower, upper

    def growth_paths(self, z, sigma, seed):
        """The paths through growth(lag=k)'s inverse by NumPy, in the draw order of §8.4."""
        k = int(re.fullmatch(r"growth\(lag=(\d+)\)", self.chain_text).group(1))
        base = np.asarray(self.target_levels[-k:], dtype=float)
        eps = np.random.default_rng(seed).standard_normal((self.draws, len(z)))
        y = z + sigma * eps
        paths = np.empty_like(y)
        for t in range(len(z)):
            paths[:, t] = (base[t] if t < k else paths[:, t - k]) * (1.0 + y[:, t])
        return paths

    def monte_carlo(self, scenarios, expected, levels=(0.8, 0.95)):
        """The tolerance of a simulated case: the standard error of the difference of two
        estimates from independent draws, from replications with other seeds.

        The replications take the paths through growth(lag=k)'s inverse by NumPy, in the draw
        order of §8.4; at the file's seed they must give dazflow's prediction.
        """
        frame = self.frame()
        drawn = [self.model_scale(frame, paths)[:2] for paths in scenarios.values()]

        def simulate(seed):
            out = {"mean": [], "lower": [[] for _ in levels], "upper": [[] for _ in levels]}
            for z, sigma in drawn:
                paths = self.growth_paths(z, sigma, seed)
                out["mean"] += floats(paths.mean(axis=0))
                for i, level in enumerate(levels):
                    lo, up = np.quantile(paths, [(1 - level) / 2, (1 + level) / 2], axis=0)
                    out["lower"][i] += floats(lo)
                    out["upper"][i] += floats(up)
            return out

        mine = simulate(self.seed)
        for key in ("mean", "lower", "upper"):
            ours, theirs = np.asarray(mine[key]), np.asarray(expected[key])
            if not np.allclose(ours, theirs, rtol=1e-12, atol=0.0):
                raise AssertionError(
                    f"the replications' {key} at seed {self.seed} is not dazflow's"
                )
        runs = [simulate(self.seed + 1 + r) for r in range(REPLICATIONS)]
        se = {}
        for key in ("mean", "lower", "upper"):
            values = np.array([run[key] for run in runs])
            se[key] = floats(math.sqrt(2.0) * values.std(axis=0, ddof=1))
        return {
            "relative": RELATIVE,
            "absolute": ABSOLUTE,
            "monte_carlo": {"k": MONTE_CARLO_K, **se},
        }


def _consumed(ops) -> int:
    n = 0
    for op in ops:
        n += op.get("lag", 0) + op.get("period", 0)
    return n


def _split(ops):
    """``logdiff(lag=k)`` as log then diff(lag=k); the head (log, logit, boxcox) and the tail."""
    expanded = []
    for op in ops:
        m = re.fullmatch(r"logdiff\(lag=(\d+)\)", op)
        expanded += ["log", f"diff(lag={m.group(1)})"] if m else [op]
    return expanded[0], expanded[1:]


def _head(head: str):
    from scipy import special

    if head == "log":
        return np.exp, np.log
    if head == "logit":
        return special.expit, special.logit
    lmbda = float(re.fullmatch(r"boxcox\(lmbda=([-0-9.e]+)\)", head).group(1))

    def inverse(u):  # 0 below the domain, where the level tends to 0 (design §8.4)
        u = np.asarray(u, dtype=float)
        with np.errstate(all="ignore"):
            return np.where(lmbda * u + 1 > 0, special.inv_boxcox(u, lmbda), 0.0)

    return inverse, lambda x: special.boxcox(x, lmbda)


def _quad_mean(g, c: float, s: float) -> float:
    """E g(c + s Z), Z standard normal, by adaptive quadrature over 40 standard deviations
    each side."""
    from scipy import integrate, stats

    value, _ = integrate.quad(
        lambda t: g(c + s * t) * stats.norm.pdf(t),
        -40.0,
        40.0,
        points=[0.0],
        epsabs=0.0,
        epsrel=1e-13,
        limit=500,
    )
    return float(value)


TIME_ORACLES = ("dazflow", "pandas", "scipy")


def time_series(corpus: Corpus) -> None:
    deterministic = [
        ("ts-none", "", {"rule": "decay", "decay": 0.5}, "t", "none"),
        ("ts-diff", "diff(lag=1)", {"rule": "carry"}, "t", "none"),
        ("ts-seasonal-diff", "seasonal_diff(period=4), diff(lag=1)", {"rule": "none"}, "normal",
         "none"),
        ("ts-log-smearing", "log", {"rule": "decay", "decay": 0.25}, "t", "smearing"),
        ("ts-boxcox-smearing", "boxcox(lmbda=0.5)", {"rule": "carry"}, "normal", "smearing"),
        ("ts-log-diff", "log, diff(lag=1)", {"rule": "decay", "decay": 0.5}, "t", "closed_form"),
        ("ts-logdiff", "logdiff(lag=1)", {"rule": "carry"}, "normal", "closed_form"),
        ("ts-log-seasonal-diff", "log, seasonal_diff(period=4)", {"rule": "none"}, "t",
         "closed_form"),
        ("ts-logit", "logit", {"rule": "decay", "decay": 0.5}, "t", "quadrature"),
        ("ts-logit-diff", "logit, diff(lag=1)", {"rule": "carry"}, "normal", "quadrature"),
        ("ts-boxcox-diff", "boxcox(lmbda=0.5), diff(lag=1)", {"rule": "decay", "decay": 0.5},
         "t", "quadrature"),
        ("ts-boxcox-negative-diff", "boxcox(lmbda=-0.5), diff(lag=1)", {"rule": "none"},
         "normal", "quadrature"),
    ]  # fmt: skip
    for name, chain_text, anchoring, dist, correction in deterministic:
        m = TimeModel(chain_text=chain_text, anchoring=anchoring, dist=dist, correction=correction)
        doc = document(m.entry())
        path = corpus.file(name, doc)
        corpus.case(
            name,
            f"target chain {chain_text or '(none)'}: correction {correction}, anchoring "
            f"{anchoring['rule']}, {dist} intervals; terms diff, growth(lag=4) at lag 2, trend",
            path,
            predict={"data": SCENARIOS},
            expect={**loads(doc), "prediction": m.predict(SCENARIOS)},
            oracles=TIME_ORACLES,
        )
        if name == "ts-diff":
            corpus.case(
                "ts-diff-link",
                'what="link": the anchored model-scale path, its bounds z -/+ q sigma',
                path,
                predict={"data": SCENARIOS, "what": "link"},
                expect={**loads(doc), "prediction": m.predict(SCENARIOS, what="link")},
                oracles=TIME_ORACLES,
            )
            corpus.case(
                "ts-diff-history-agrees",
                "history that agrees with the anchor gives the same prediction",
                path,
                predict={"data": SCENARIOS,
                         "history": {"unemployment": UNEMPLOYMENT, "hpi": HPI,
                                     "rate": [0.03, 0.029, 0.031]}},
                expect={**loads(doc), "prediction": m.predict(SCENARIOS)},
                oracles=TIME_ORACLES,
            )  # fmt: skip
            disagreeing = [*HPI[:5], 183.6, *HPI[6:]]
            corpus.case(
                "ts-diff-history-disagrees",
                "history that disagrees with the anchor is refused at the first such period",
                path,
                predict={"data": SCENARIOS, "history": {"hpi": disagreeing}},
                expect={**loads(doc), **refused("InputError", series="hpi", period="2025Q2")},
            )
            corpus.case(
                "ts-missing-driver",
                "a scenario without a driver's column is refused, naming the series",
                path,
                predict={"data": {"base": SCENARIOS["base"],
                                  "adverse": {"unemployment": [5.0]}}},
                expect={**loads(doc), **refused("InputError", series="hpi", period=None)},
            )  # fmt: skip
            corpus.case(
                "ts-not-finite",
                "a missing value (null, read as NaN) in a path is refused at its period",
                path,
                predict={"data": {"base": {"unemployment": [4.2, None, 4.5],
                                           "hpi": [186.0, 187.0, 188.0]}}},
                expect={**loads(doc), **refused("InputError", series="unemployment",
                                                period="2026Q2")},
            )  # fmt: skip
            corpus.case(
                "ts-levels-invalid",
                "a level outside (0, 1) is refused",
                path,
                predict={"data": SCENARIOS, "levels": [0.8, 1.0]},
                expect={**loads(doc), **refused("InputError", series=None, period=None)},
            )
        if name == "ts-logdiff":
            corpus.case(
                "ts-logdiff-levels",
                "a closed form's bounds at other levels: the inverses of the normal bounds",
                path,
                predict={"data": SCENARIOS, "levels": [0.5, 0.9]},
                expect={**loads(doc), "prediction": m.predict(SCENARIOS, (0.5, 0.9))},
                oracles=TIME_ORACLES,
            )
        if name == "ts-log-diff":
            corpus.case(
                "ts-log-diff-mean-only",
                "levels [] gives the mean alone, which no level changes",
                path,
                predict={"data": SCENARIOS, "levels": []},
                expect={**loads(doc), "prediction": m.predict(SCENARIOS, ())},
                oracles=TIME_ORACLES,
            )

    # The anchor lacks hpi; history gives it.
    m = TimeModel(chain_text="diff(lag=1)", anchoring={"rule": "carry"}, correction="none",
                  anchor={"rate": [0.029, 0.031], "unemployment": [4.1]})  # fmt: skip
    doc = document(m.entry())
    path = corpus.file("ts-history-supplies", doc)
    corpus.case(
        "ts-history-supplies",
        "history gives the levels of hpi that the anchor lacks",
        path,
        predict={"data": SCENARIOS, "history": {"hpi": HPI}},
        expect={**loads(doc), "prediction": m.predict(SCENARIOS)},
        oracles=TIME_ORACLES,
    )
    corpus.case(
        "ts-anchor-too-short",
        "without history, an anchor too short for growth(lag=4) at lag 2 is refused",
        path,
        predict={"data": SCENARIOS},
        expect={**loads(doc), **refused("InputError", series="hpi", period=ORIGIN)},
    )

    for name, chain_text in [("ts-growth", "growth(lag=1)"), ("ts-growth-4", "growth(lag=4)")]:
        m = TimeModel(chain_text=chain_text, dist="normal", correction="simulation", draws=2000,
                      seed=0, anchoring={"rule": "decay", "decay": 0.5})  # fmt: skip
        doc = document(m.entry())
        corpus.case(
            name,
            f"target chain {chain_text}: simulated paths, {m.draws} draws from seed {m.seed} in "
            "the draw order of §8.4; a Monte Carlo tolerance",
            corpus.file(name, doc),
            predict={"data": SCENARIOS},
            expect={**loads(doc), "prediction": (expected := m.predict(SCENARIOS))},
            tolerance=m.monte_carlo(SCENARIOS, expected),
            oracles=TIME_ORACLES,
        )

    m = TimeModel(link="logit", residual_sd=None, dist="normal", correction="none", gap=-0.2,
                  terms=[{**TERMS[0], "estimate": -3.4}, *TERMS[1:]])  # fmt: skip
    doc = document(m.entry())
    corpus.case(
        "ts-logit-link",
        "a logit link without a target chain: the path and its bounds through the inverse link",
        corpus.file("ts-logit-link", doc),
        predict={"data": SCENARIOS},
        expect={**loads(doc), "prediction": m.predict(SCENARIOS)},
        oracles=TIME_ORACLES,
    )

    every_operation(corpus)
    other_frequencies(corpus)
    design_example(corpus)


def every_operation(corpus: Corpus) -> None:
    """One driver per term chain: every operation, compositions and lags, and a trend."""
    drivers = {
        "a": ("log", 1),
        "b": ("logit", 0),
        "c": ("boxcox(lmbda=0.5)", 0),
        "d": ("diff(lag=1)", 2),
        "e": ("seasonal_diff(period=4)", 0),
        "f": ("logdiff(lag=1)", 0),
        "g": ("growth(lag=4)", 1),
        "h": ("log, diff(lag=1)", 1),
        "k": ("boxcox(lmbda=-0.5), diff(lag=2)", 0),
    }
    history = {
        "a": [10.0, 10.5, 11.0, 10.8, 11.2, 11.9, 12.4, 12.1],
        "b": [0.3, 0.32, 0.35, 0.31, 0.29, 0.33, 0.36, 0.4],
        "c": [5.0, 5.5, 6.25, 6.0, 7.1, 7.4, 8.0, 8.2],
        "d": [1.0, 1.2, 0.9, 1.1, 1.4, 1.3, 1.6, 1.5],
        "e": [20.0, 22.0, 25.0, 21.0, 21.5, 23.0, 26.5, 22.0],
        "f": [100.0, 101.0, 103.5, 102.0, 104.0, 106.0, 105.5, 107.0],
        "g": [50.0, 51.0, 52.5, 53.0, 54.0, 55.5, 55.0, 56.5],
        "h": [3.0, 3.1, 3.3, 3.2, 3.4, 3.6, 3.5, 3.7],
        "k": [2.0, 2.2, 2.1, 2.4, 2.6, 2.5, 2.8, 3.0],
    }
    paths = {
        "a": [12.5, 13.0, 12.8], "b": [0.42, 0.38, 0.45], "c": [8.5, 8.1, 9.0],
        "d": [1.7, 1.4, 1.8], "e": [22.5, 24.0, 27.0], "f": [108.0, 109.5, 108.5],
        "g": [57.0, 58.2, 59.0], "h": [3.8, 3.75, 3.9], "k": [3.1, 2.9, 3.3],
    }  # fmt: skip
    estimates = [0.4, -0.3, 0.8, 0.05, 0.6, 0.02, 1.5, -2.0, 0.7, -0.25]
    terms = [{"name": "const", "type": "const", "estimate": estimates[0]}]
    for (series, (text, lag)), b in zip(drivers.items(), estimates[1:], strict=True):
        term = {"name": f"t_{series}", "type": "series", "series": series, "chain": chain(text)}
        if lag:
            term["lag"] = lag
        term["estimate"] = b
        terms.append(term)
    terms.append({"name": "trend", "type": "trend", "start": "2023Q3", "estimate": -0.01})
    design = {
        "drivers": tuple(drivers),
        "lags": {s: lag for s, (_, lag) in drivers.items() if lag},
        "chains": {
            s: tuple(p.strip() for p in text.split(",")) for s, (text, _) in drivers.items()
        },
        "trend": True,
        "trend_start": "2023Q3",
    }
    m = TimeModel(target="y", terms=terms, columns=["const", *drivers, "trend"], design=design,
                  history=history, target_levels=[1.0], matrix=None, correction="none",
                  gap=0.01)  # fmt: skip
    doc = document(m.entry())
    path = corpus.file("ts-every-operation", doc)
    corpus.case(
        "ts-every-operation",
        "term chains of every operation (log, logit, boxcox, diff, seasonal_diff, logdiff, "
        "growth), two compositions, lags 1 and 2 and a trend; no uncertainty",
        path,
        predict={"data": {"only": paths}},
        expect={**loads(doc), "prediction": m.predict({"only": paths}, ())},
        oracles=TIME_ORACLES,
    )
    corpus.case(
        "ts-every-operation-domain",
        "a path value outside its term chain's domain (logit of 1) is refused at its period",
        path,
        predict={"data": {"only": {**paths, "b": [0.42, 0.38, 1.0]}}},
        expect={**loads(doc), **refused("InputError", series="b", period="2026Q3")},
    )


def other_frequencies(corpus: Corpus) -> None:
    months = [f"2025-{k:02d}" for k in range(7, 13)]
    monthly = TimeModel(
        name="monthly", target="y", chain_text="diff(lag=1)", frequency="M", origin="2025-12",
        periods=months, history={"x": [10.0, 10.4, 10.1, 10.9, 11.3, 11.0]},
        target_levels=[2.5],
        terms=[{"name": "const", "type": "const", "estimate": 0.05},
               {"name": "d_x", "type": "series", "series": "x",
                "chain": [{"op": "diff", "lag": 1}], "estimate": 0.4},
               {"name": "trend", "type": "trend", "start": "2025-01", "estimate": 0.002}],
        columns=["const", "x", "trend"],
        design={"drivers": ("x",), "lags": {}, "chains": {"x": ("diff(lag=1)",)},
                "trend": True, "trend_start": "2025-01"},
        matrix=[[0.0004, 0.0, 0.0], [0.0, 0.0025, -1e-05], [0.0, -1e-05, 1e-06]],
        residual_sd=0.05, dist="t", df=60.0, anchoring={"rule": "carry"}, gap=0.01,
        correction="none",
    )  # fmt: skip
    paths = {"one": {"x": [11.2, 11.8, 12.0]}}
    doc = document(monthly.entry())
    corpus.case(
        "ts-monthly",
        "a monthly model: periods 2026-01 on from the origin 2025-12",
        corpus.file("ts-monthly", doc),
        predict={"data": paths},
        expect={**loads(doc), "prediction": monthly.predict(paths)},
        oracles=TIME_ORACLES,
    )
    years = [str(y) for y in range(2020, 2026)]
    annual = TimeModel(
        name="annual", target="sales", chain_text="log", frequency="Y", origin="2025",
        periods=years, history={"income": [30.0, 30.8, 31.5, 32.0, 32.6, 33.1]},
        target_levels=[120.5],
        terms=[{"name": "const", "type": "const", "estimate": 1.7},
               {"name": "log_income", "type": "series", "series": "income",
                "chain": [{"op": "log"}], "estimate": 0.84}],
        columns=["const", "income"],
        design={"drivers": ("income",), "lags": {}, "chains": {"income": ("log",)},
                "trend": False, "trend_start": None},
        matrix=[[0.09, -0.02], [-0.02, 0.004]], residual_sd=0.065, dist="normal",
        anchoring={"rule": "none"}, gap=0.0, correction="smearing",
    )  # fmt: skip
    paths = {"one": {"income": [33.8, 34.5]}, "two": {"income": [33.0, 32.4]}}
    doc = document(annual.entry())
    path = corpus.file("ts-annual", doc)
    corpus.case(
        "ts-annual",
        "an annual model: a log target smeared by its factor, periods 2026 and 2027",
        path,
        predict={"data": paths},
        expect={**loads(doc), "prediction": annual.predict(paths)},
        oracles=TIME_ORACLES,
    )
    corpus.case(
        "ts-domain",
        "a path value outside its term chain's domain (the log of 0) is refused at its period",
        path,
        predict={"data": {"one": {"income": [33.8, 0.0]}}},
        expect={**loads(doc), **refused("InputError", series="income", period="2027")},
    )


def design_example(corpus: Corpus) -> None:
    """Design §11's file: its ids as the design states them, and both models scored."""
    doc = json.loads(DESIGN_EXAMPLE.read_text(encoding="utf-8"))
    for m in doc["models"]:
        if identity(m["spec"]) != DESIGN_IDS[m["name"]] or m["id"] != DESIGN_IDS[m["name"]]:
            raise AssertionError(f"design §11's id of {m['name']} is not this script's")
    if set_identity(doc) != SET_IDS["design-example"]:
        raise AssertionError("design-example.json's stored set id is not this script's")
    path = corpus.file("design-example", DESIGN_EXAMPLE.read_bytes())
    corpus.case("design-example", "design §11's file loads, with §11's ids", path,
                expect=loads(doc))  # fmt: skip
    corpus.case(
        "design-example-ambiguous",
        "ModelSet.predict on two models with none selected is refused",
        path,
        predict={"data": {"tenure": [12.0]}},
        expect={**loads(doc), **refused("AmbiguousModelError")},
    )
    spec = doc["models"][0]["spec"]
    state = doc["models"][0]["state"]
    m = TimeModel(
        name="default_rate", target="default_rate", chain_text="logit, diff(lag=1)",
        terms=spec["terms"], columns=["const", "unemployment", "hpi"],
        design={**DESIGN, "trend": False, "trend_start": None},
        periods=[f"{y}Q{q}" for y in (2024, 2025) for q in (1, 2, 3, 4)][-6:],
        history={"unemployment": [4.0, 4.0, 4.0, 4.0, 4.0, 4.1], "hpi": state["anchor"]["hpi"]},
        target_levels=state["anchor"]["default_rate"],
        matrix=spec["uncertainty"]["covariance"]["matrix"],
        residual_sd=spec["uncertainty"]["residual_sd"], dist="normal",
        anchoring=spec["time"]["anchoring"], gap=state["gap"], correction="quadrature",
    )  # fmt: skip
    scenarios = {
        "baseline": {"unemployment": [4.2, 4.3, 4.3, 4.4], "hpi": [186.4, 187.1, 188.0, 188.9]},
        "adverse": {"unemployment": [4.8, 5.6, 6.3, 6.9], "hpi": [183.0, 179.2, 175.5, 172.4]},
    }
    corpus.case(
        "design-example-default-rate",
        "design §11's default_rate under two scenarios: logit, diff(lag=1) by quadrature",
        path,
        model="default_rate",
        predict={"data": scenarios},
        expect={**loads(doc), "prediction": m.predict(scenarios)},
        oracles=TIME_ORACLES,
    )
    est = _sklearn("logistic", _estimates(doc["models"][1]["spec"]["terms"]))
    tenure = [3.0, 12.0, 24.0, 60.0]
    mean = est.predict_proba(np.array(tenure)[:, None])[:, 1]
    corpus.case(
        "design-example-churn",
        "design §11's churn, a logistic regression without uncertainty, by its name",
        path,
        model="churn",
        predict={"data": {"tenure": tenure}},
        expect={**loads(doc), "prediction": {"mean": floats(mean), "levels": []}},
        oracles=("scikit-learn",),
    )
    selected = json.loads(DESIGN_EXAMPLE.read_text(encoding="utf-8"))
    selected["set"] = {"kind": "collection", "selected": {"id": DESIGN_IDS["churn"]}}
    corpus.case(
        "design-example-selected",
        "ModelSet.predict scores the selected model",
        corpus.file("design-example-selected", selected),
        predict={"data": {"tenure": tenure}},
        expect={**loads(selected), "prediction": {"mean": floats(mean), "levels": []}},
        oracles=("scikit-learn",),
    )
    errors = json.loads((ROOT / "tests" / "files" / "time-series.json").read_text("utf-8"))
    ar = next(m for m in errors["models"] if "errors" in m["spec"])
    doc = document(ar)
    if identity(ar["spec"]) != ar["id"]:
        raise AssertionError("time-series.json's AR model has a wrong id")
    paths = {"one": {s: [1.0, 1.0] for s in _series(ar["spec"])}}
    corpus.case(
        "unsupported-ar-errors",
        "a model with AR errors loads, and predict refuses it as unsupported (design §8.4)",
        corpus.file("unsupported-ar-errors", doc),
        predict={"data": paths},
        expect={**loads(doc), **refused("UnsupportedError")},
    )


def _series(spec) -> list[str]:
    return sorted({t["series"] for t in spec["terms"] if t["type"] == "series"})


# --- what loading refuses, and the limits (design §7) -----------------------------------------


def _small() -> dict:
    """A small valid time-series document to break."""
    return document(TimeModel(chain_text="diff(lag=1)", anchoring={"rule": "carry"},
                              correction="none").entry())  # fmt: skip


def _refit(doc: dict) -> dict:
    for m in doc["models"]:
        m["id"] = identity(m["spec"])
    return doc


def _xs_small() -> dict:
    return document(entry("m", _xs_spec(uncertainty=None)))


def refusals(corpus: Corpus) -> None:
    def refuse(name, description, content, error, pointers=None, *, schema=None, **kw):
        path = corpus.file(name, content, schema=schema, **kw)
        corpus.case(name, description, path, expect=refused(error, pointers))

    def edited(edit, base=_small, refit=True) -> dict:
        doc = base()
        edit(doc)
        return _refit(doc) if refit else doc

    text = dumps(_small()).decode("utf-8")
    first = '"estimate": 0.031'

    # Ids and versions.
    doc = _small()
    doc["models"][0]["id"] = "sha256:" + "0" * 64
    refuse("refuse-wrong-id", "an id that is not the hash of its spec", doc, "ValidationError",
           ["/models/0/id"], schema=True)  # fmt: skip
    doc = edited(lambda d: d["models"][0]["spec"]["terms"][1].update(estimate=0.032), refit=False)
    refuse("refuse-edited-spec", "a number of spec edited without a new id", doc,
           "ValidationError", ["/models/0/id"], schema=True)  # fmt: skip
    refuse(
        "refuse-newer-major",
        "a file of dazmodel/2 is not read at all",
        edited(lambda d: d.update(schema="dazmodel/2")),
        "UnsupportedError",
        schema=False,
    )
    refuse("refuse-minor-version", "there are no minor versions: dazmodel/1.1 is not a schema",
           edited(lambda d: d.update(schema="dazmodel/1.1")), "ValidationError", ["/schema"],
           schema=False)  # fmt: skip
    for where, name in [
        (("spec",), "spec"),
        (("spec", "terms", 1), "term"),
        (("spec", "time"), "time"),
        (("spec", "uncertainty", "covariance"), "covariance"),
        (("state",), "state"),
    ]:

        def add(doc, where=where):
            node = doc["models"][0]
            for step in where:
                node = node[step]
            node["reversion"] = {"level": 0.02, "periods": 8}

        pointer = "/models/0/" + "/".join(map(str, where)) + "/reversion"
        refuse(f"refuse-unknown-key-{name}",
               f"an unknown key in {'/'.join(map(str, where))} needs a newer dazmodel",
               edited(add), "ValidationError", [pointer], schema=False)  # fmt: skip

    def annotations(doc):
        doc["x_root"] = {"ignored": True}
        doc["models"][0]["x_note"] = [1, "two"]
        doc["models"][0]["fit"] = {"x_fit": None, "r2": 0.5}
        doc["models"][0]["inputs"] = {"hpi": {"unit": "index", "x_source": "ons"}}

    doc = edited(annotations)
    corpus.case("load-unknown-annotations", "unknown keys outside spec and state are ignored",
                corpus.file("load-unknown-annotations", doc), expect=loads(doc))  # fmt: skip

    # A card's dates are days of the calendar, which the schema's pattern cannot state; the
    # card is outside the id (design §5.5, D23, #110). The calendar is Python's, from year 1.
    for name, description, card, pointer in [
        ("refuse-card-date-not-leap", "a card date the calendar has not (2027 is no leap year)",
         {"review_date": "2027-02-29"}, "review_date"),
        ("refuse-card-date-century", "a card date the calendar has not (1900 is no leap year)",
         {"approval": {"reviewer": "pb", "date": "1900-02-29"}}, "approval/date"),
        ("refuse-card-date-year-0", "a card date in year 0000, before the calendar's year 1",
         {"review_date": "0000-01-01"}, "review_date"),
        ("refuse-card-date-newline", "a card date with a trailing newline, not YYYY-MM-DD",
         {"review_date": "2024-01-01\n"}, "review_date"),
        ("load-card-date-leap", "a card date on a leap day (2024 is a leap year) loads",
         {"review_date": "2024-02-29"}, None),
        ("load-card-date-century", "a card date on a leap day (2000 is a leap year) loads",
         {"approval": {"reviewer": "pb", "date": "2000-02-29"}}, None),
    ]:  # fmt: skip
        doc = edited(lambda d, card=card: d["models"][0].update(card=card), refit=False)
        if pointer is None:
            corpus.case(name, description, corpus.file(name, doc), expect=loads(doc))
        else:
            refuse(name, description, doc, "ValidationError", [f"/models/0/card/{pointer}"],
                   schema=True)  # fmt: skip

    def unknown_op(doc):
        doc["models"][0]["spec"]["terms"][1]["chain"][0] = {"op": "ewma", "lag": 1}

    refuse("refuse-unknown-operation", "an operation dazmodel/1 does not define",
           edited(unknown_op), "ValidationError", ["/models/0/spec/terms/1/chain/0/op"],
           schema=False)  # fmt: skip

    # Strict parsing.
    refuse("refuse-duplicate-key", "a duplicate key, which Python's json would resolve silently",
           text.replace(first, first + ', "estimate": 0.5', 1).encode(), "ValidationError",
           ["/models/0/spec/terms/1/estimate"])  # fmt: skip
    for literal in ("NaN", "Infinity", "-Infinity"):
        refuse(f"refuse-{literal.lower().lstrip('-')}{'-negative' if literal[0] == '-' else ''}",
               f"{literal} is not a JSON number",
               text.replace(first, f'"estimate": {literal}', 1).encode(), "ValidationError",
               ["/models/0/spec/terms/1/estimate"])  # fmt: skip
    refuse("refuse-overflow", "a number that overflows binary64",
           text.replace('"gap": 0.0015', '"gap": -1e400', 1).encode(), "ValidationError",
           ["/models/0/state/gap"])  # fmt: skip
    big = str(2**53)
    refuse("refuse-integer-2-53-spec", "an integer of magnitude 2^53 in spec",
           text.replace('"lag": 2,', f'"lag": {big},', 1).encode(), "ValidationError",
           ["/models/0/spec/terms/2/lag"])  # fmt: skip
    annotated = dumps(edited(annotations)).decode("utf-8")
    refuse("refuse-integer-2-53-annotation", "an integer of magnitude 2^53 in an annotation",
           annotated.replace('"x_note": [\n    1,', f'"x_note": [\n    -{big},', 1).encode(),
           "ValidationError", ["/models/0/x_note/0"])  # fmt: skip
    below = annotated.replace('"x_note": [\n    1,', f'"x_note": [\n    {2**53 - 1},', 1)
    corpus.case("load-integer-below-2-53", "an integer just below 2^53 loads",
                corpus.file("load-integer-below-2-53", below.encode(), schema=True),
                expect=loads(json.loads(below)))  # fmt: skip
    refuse("refuse-not-utf8", "bytes that are not UTF-8",
           text.replace('"m"', '"m\udcff"', 1).encode("utf-8", "surrogateescape"),
           "ValidationError", [""])  # fmt: skip
    refuse("refuse-byte-order-mark", "a byte order mark", b"\xef\xbb\xbf" + text.encode(),
           "ValidationError", [""])  # fmt: skip
    refuse("refuse-unpaired-surrogate", "a string with an unpaired surrogate",
           annotated.replace('"unit": "index"', '"unit": "\\ud800"', 1).encode(),
           "ValidationError", ["/models/0/inputs/hpi/unit"])  # fmt: skip
    nonascii = annotated.replace('"unit": "index"', '"unit": "indice, \\u00e9t\\u00e9 …"', 1)
    corpus.case("load-non-ascii", "text beyond ASCII, escaped and raw, loads",
                corpus.file("load-non-ascii", nonascii.encode(), schema=True),
                expect=loads(json.loads(nonascii)))  # fmt: skip
    refuse("refuse-not-json", "text that is not JSON", text[:-3].encode(), "ValidationError",
           [""])  # fmt: skip
    refuse("refuse-root-not-object", "a root that is not an object", b"[]\n",
           "ValidationError", [""], schema=False)  # fmt: skip

    # The limits, each at the limit and one past it.
    def nested(levels: int) -> dict:
        deep: list = []
        for _ in range(levels - 1):
            deep = [deep]
        doc = _xs_small()
        doc["models"][0]["fit"] = {"params": {"deep": deep}}
        return doc

    # The root is depth 1, models 2, a model 3, fit 4, params 5, "deep" 6.
    doc = nested(MAX_DEPTH - 5)
    corpus.case(
        "load-depth-limit",
        f"nesting {MAX_DEPTH} deep loads",
        corpus.file("load-depth-limit", doc, compact=True),
        expect=loads(doc),
    )
    refuse("refuse-depth", f"nesting {MAX_DEPTH + 1} deep, refused at the first container too "
           "deep", nested(MAX_DEPTH - 4), "ValidationError",
           ["/models/0/fit/params/deep" + "/0" * (MAX_DEPTH + 1 - 6)], compact=True)  # fmt: skip
    small = _small()
    path = corpus.file("load-size", small)
    corpus.case("load-size-limit", f"a file of {MAX_BYTES} bytes (padded with spaces) loads",
                path, pad_to=MAX_BYTES, expect=loads(small))  # fmt: skip
    corpus.case("refuse-size", f"a file of {MAX_BYTES + 1} bytes is refused", path,
                pad_to=MAX_BYTES + 1, expect=refused("ValidationError", [""]))  # fmt: skip

    def simulated(draws):
        m = TimeModel(chain_text="growth(lag=1)", correction="simulation", draws=draws, seed=7,
                      dist="normal")  # fmt: skip
        return document(m.entry())

    doc = simulated(MAX_DRAWS)
    corpus.case("load-draws-limit", f"draws of {MAX_DRAWS} load",
                corpus.file("load-draws-limit", doc), expect=loads(doc))  # fmt: skip
    refuse("refuse-draws", f"draws of {MAX_DRAWS + 1}", simulated(MAX_DRAWS + 1),
           "ValidationError", ["/models/0/spec/time/draws"], schema=False)  # fmt: skip

    # A simulated check rescored at load (§8.6) at the limit on draws times periods, and one
    # past it, which is refused before it is simulated. The mean is the NumPy paths' of the
    # draw order, which the ts-growth cases hold to dazflow's at their seed: dazflow's own
    # simulation of 4,000,000 values would take minutes.
    def simulated_check(draws, periods):
        m = TimeModel(chain_text="growth(lag=1)", correction="simulation", draws=draws, seed=7,
                      dist="normal")  # fmt: skip
        scenario = {s: (v + [v[-1]] * periods)[:periods] for s, v in SCENARIOS["base"].items()}
        z, sigma, _ = m.model_scale(m.frame(), scenario)
        mean = floats(m.growth_paths(z, sigma, m.seed).mean(axis=0))
        check = {"input": scenario, "mean": mean, "origin": ORIGIN}
        return document(entry(m.name, m.spec(), m.state(), checks=[check]))

    doc = simulated_check(MAX_DRAWS, MAX_SIMULATED // MAX_DRAWS)
    corpus.case("load-simulated-check-limit", f"a check of {MAX_DRAWS} draws of "
                f"{MAX_SIMULATED // MAX_DRAWS} periods, {MAX_SIMULATED} values, is rescored and "
                "loads", corpus.file("load-simulated-check-limit", doc), expect=loads(doc),
                oracles=TIME_ORACLES)  # fmt: skip
    refuse("refuse-simulated-check", f"a check of 97561 draws of 41 periods, {MAX_SIMULATED + 1} "
           "values, refused before it is simulated", simulated_check(97_561, 41),
           "ValidationError", ["/models/0/checks/0/input"], schema=True)  # fmt: skip
    if MAX_SIMULATED + 1 != 97_561 * 41:
        raise AssertionError("the simulated check past the limit is not one value past it")

    def many(n):
        specs = [
            {"kind": "linear", "target": {"series": "y"},
             "terms": [{"name": "const", "type": "const", "estimate": float(i)}]}
            for i in range(n)
        ]  # fmt: skip
        return document(*(entry(f"m{i}", s) for i, s in enumerate(specs)))

    doc = many(MAX_MODELS)
    corpus.case(
        "load-models-limit",
        f"{MAX_MODELS} models load",
        corpus.file("load-models-limit", doc, compact=True),
        expect=loads(doc),
    )
    refuse("refuse-models", f"{MAX_MODELS + 1} models", many(MAX_MODELS + 1), "ValidationError",
           ["/models"], schema=False, compact=True)  # fmt: skip

    # What a schema cannot state (design §7.3), which the schema finds valid.
    def two(doc):
        other = _small()["models"][0]
        other["spec"]["terms"][0]["estimate"] = 0.03
        doc["models"].append(_refit(document(other))["models"][0])

    refuse("refuse-duplicate-name", "two models of one name",
           edited(two), "ValidationError", ["/models/1/name"], schema=True)  # fmt: skip

    def same_spec(doc):
        other = json.loads(json.dumps(doc["models"][0]))
        other["name"] = "again"
        doc["models"].append(other)

    refuse("refuse-duplicate-id", "two models of one spec, so of one id", edited(same_spec),
           "ValidationError", ["/models/1/id"], schema=True)  # fmt: skip
    refuse("refuse-duplicate-term", "two terms of one name",
           edited(lambda d: d["models"][0]["spec"]["terms"][2].update(name="const")),
           "ValidationError", ["/models/0/spec/terms/2/name"], schema=True)  # fmt: skip
    refuse("refuse-covariance-size", "a covariance row too short for the terms",
           edited(lambda d: d["models"][0]["spec"]["uncertainty"]["covariance"]["matrix"][1].pop()),
           "ValidationError", ["/models/0/spec/uncertainty/covariance/matrix/1"],
           schema=True)  # fmt: skip

    def asymmetric(doc):
        doc["models"][0]["spec"]["uncertainty"]["covariance"]["matrix"][1][0] = 1e-05

    refuse("refuse-asymmetric-covariance", "a covariance matrix that is not symmetric",
           edited(asymmetric), "ValidationError",
           ["/models/0/spec/uncertainty/covariance/matrix/0/1"], schema=True)  # fmt: skip
    refuse("refuse-period-frequency", "an origin that is not a period of the model's frequency",
           edited(lambda d: d["models"][0]["state"].update(origin="2025-12")),
           "ValidationError", ["/models/0/state/origin"], schema=True)  # fmt: skip
    other = "sha256:" + "1" * 64

    def stray_set(doc):
        doc["set"] = {"kind": "search", "entries": {other: {"rank": 4}},
                      "selected": {"id": other}}  # fmt: skip

    refuse("refuse-set-not-in-file", "set entries and a selected id that name no model of the "
           "file", edited(stray_set), "ValidationError", [f"/set/entries/{other}",
           "/set/selected/id"], schema=True)  # fmt: skip
    refuse("refuse-wrong-correction", "a correction other than the one its target chain takes",
           edited(lambda d: d["models"][0]["spec"]["time"].update(correction="quadrature")),
           "ValidationError", ["/models/0/spec/time/correction"], schema=True)  # fmt: skip

    def no_correction(doc):
        doc["models"][0]["spec"]["target"]["chain"] = chain("diff(lag=1), log")

    refuse("refuse-chain-without-correction", "a target chain no correction applies to",
           edited(no_correction), "ValidationError", ["/models/0/spec/target/chain"],
           schema=True)  # fmt: skip

    def needs_uncertainty(doc):
        doc["models"][0]["spec"]["target"]["chain"] = chain("log, diff(lag=1)")
        doc["models"][0]["spec"]["time"]["correction"] = "closed_form"
        doc["models"][0]["spec"]["uncertainty"] = None

    refuse("refuse-correction-needs-uncertainty", "a closed form without uncertainty",
           edited(needs_uncertainty), "ValidationError", ["/models/0/spec/time/correction"],
           schema=True)  # fmt: skip

    def target_term(doc):
        doc["models"][0]["spec"]["terms"][1]["series"] = doc["models"][0]["spec"]["target"][
            "series"
        ]

    refuse("refuse-target-term", "with spec.time, a term on the target's own series (§5.3)",
           edited(target_term), "ValidationError", ["/models/0/spec/terms/1/series"],
           schema=True)  # fmt: skip

    # The time layer and its absence, which the schema states.
    refuse("refuse-time-without-state", "a time-series model without a state",
           edited(lambda d: d["models"][0].pop("state")), "ValidationError",
           ["/models/0/state"], schema=False)  # fmt: skip
    refuse("refuse-simulation-without-seed", "a simulated correction without its seed",
           edited(lambda d: d["models"][0]["spec"]["time"].update(correction="simulation",
                                                                  draws=10)),
           "ValidationError", ["/models/0/spec/time/seed"], schema=False)  # fmt: skip
    refuse("refuse-t-without-df", "t intervals without degrees of freedom",
           edited(lambda d: d["models"][0]["spec"]["uncertainty"].pop("df")),
           "ValidationError", ["/models/0/spec/uncertainty/df"], schema=False)  # fmt: skip
    refuse("refuse-link-with-target-chain", "a logit link with a target chain",
           edited(lambda d: d["models"][0]["spec"].update(link="logit")), "ValidationError",
           ["/models/0/spec/target/chain"], schema=False)  # fmt: skip

    def xs_term(**term):
        def edit(doc):
            doc["models"][0]["spec"]["terms"][1].update(term)

        return edit

    refuse("refuse-no-time-lag", "without spec.time a term has no lag",
           edited(xs_term(lag=1), base=_xs_small), "ValidationError",
           ["/models/0/spec/terms/1/lag"], schema=False)  # fmt: skip
    refuse("refuse-no-time-difference", "without spec.time a term chain has no difference",
           edited(xs_term(chain=chain("diff(lag=1)")), base=_xs_small), "ValidationError",
           ["/models/0/spec/terms/1/chain/0/op"], schema=False)  # fmt: skip

    def trend(doc):
        doc["models"][0]["spec"]["terms"][1] = {"name": "trend", "type": "trend",
                                               "start": "2020Q1", "estimate": 0.1}  # fmt: skip

    refuse("refuse-no-time-trend", "without spec.time there is no trend", edited(trend,
           base=_xs_small), "ValidationError", ["/models/0/spec/terms/1/type"],
           schema=False)  # fmt: skip
    refuse("refuse-no-time-target-chain", "without spec.time the target has no chain",
           edited(lambda d: d["models"][0]["spec"]["target"].update(chain=chain("log")),
                  base=_xs_small),
           "ValidationError", ["/models/0/spec/target/chain"], schema=False)  # fmt: skip

    def stray_state(doc):
        doc["models"][0]["state"] = {"origin": "2025Q4", "gap": 0, "anchor": {}}

    refuse("refuse-no-time-state", "without spec.time a model has no state",
           edited(stray_state, base=_xs_small), "ValidationError", ["/models/0/state"],
           schema=False)  # fmt: skip

    # Ids hash every number as binary64: 2 and 2.0 are one id; a default written is another.
    whole = dumps(_xs_small()).decode("utf-8")
    two_point_oh = whole.replace('"estimate": -2.2', '"estimate": 2.0', 1)
    two_int = whole.replace('"estimate": -2.2', '"estimate": 2', 1)
    spec = json.loads(two_int)["models"][0]["spec"]
    for name, body in (("load-integer-estimate", two_int), ("load-float-estimate", two_point_oh)):
        body = body.replace(json.loads(whole)["models"][0]["id"], identity(spec))
        corpus.case(name, "an estimate written 2 or 2.0: one id, the binary64 of 2",
                    corpus.file(name, body.encode(), schema=True),
                    expect=loads(json.loads(body)))  # fmt: skip
    lag0 = _small()
    lag0["models"][0]["spec"]["terms"][1]["lag"] = 0
    lag0 = _refit(lag0)
    pair = document(_small()["models"][0], {**lag0["models"][0], "name": "lag0"})
    if pair["models"][0]["id"] == pair["models"][1]["id"]:
        raise AssertionError("lag 0 and no lag share an id")
    corpus.case("load-default-written", 'a default written ("lag": 0) and left out: two ids',
                corpus.file("load-default-written", pair), expect=loads(pair))  # fmt: skip


# --- segmented sets (design §5.6, §8.7) -------------------------------------------------------

SEG_TERMS = [
    {"name": "const", "type": "const", "estimate": 0.0},
    {"name": "x", "type": "series", "series": "x", "estimate": 0.0},
    {"name": "log_income", "type": "series", "series": "income", "chain": [{"op": "log"}],
     "estimate": 0.0},
]  # fmt: skip
SEG_MATRIX = [[0.09, -0.004, -0.02], [-0.004, 0.0025, 0.0005], [-0.02, 0.0005, 0.0064]]
SEG_DATA = {
    "segment": ["sme", "retail", "retail", "sme", "retail", "sme"],
    "x": [0.5, -1.2, 2.0, 0.0, 1.1, -0.4],
    "income": [32.0, 41.5, 27.25, 55.0, 38.0, 61.0],
}
SEG2_DATA = {
    "region": ["north", "south", "north", "south", "north", "south", "north"],
    "band": [1, 1, 2, 2, 1, 2, 2],
    "x": [0.5, -1.2, 2.0, 0.0, 1.1, -0.4, 0.3],
}


def _seg_terms(b, *, third=("log_income", "income", [{"op": "log"}])) -> list[dict]:
    name, series, ops = third
    third_term = {"name": name, "type": "series", "series": series, "estimate": float(b[2])}
    if ops:
        third_term["chain"] = ops
    return [
        {"name": "const", "type": "const", "estimate": float(b[0])},
        {"name": "x", "type": "series", "series": "x", "estimate": float(b[1])},
        third_term,
    ]


def _rows(data: dict, positions) -> dict:
    return {k: [v[i] for i in positions] for k, v in data.items()}


def _routed(n: int, parts, levels) -> dict:
    """Each segment's prediction, from its oracle on its rows alone, put back at their rows,
    and the name of the model that scored each row (`expect.model`, #87).

    `parts` holds ``(positions, prediction, name)``: a segment's rows, its oracle's
    prediction of them and its model's name.
    """
    out = {"mean": [None] * n, "levels": list(levels)}
    names = [None] * n
    if levels:
        out["lower"] = [[None] * n for _ in levels]
        out["upper"] = [[None] * n for _ in levels]
    for positions, pred, name in parts:
        for j, i in enumerate(positions):
            names[i] = name
            out["mean"][i] = pred["mean"][j]
            for k in range(len(levels)):
                out["lower"][k][i] = pred["lower"][k][j]
                out["upper"][k][i] = pred["upper"][k][j]
    if any(v is None for v in out["mean"]):
        raise AssertionError("a row no segment scored")
    return {"prediction": out, "model": names}


def _positions(column, value) -> list[int]:
    return [i for i, v in enumerate(column) if v == value]


def _seg_set(by, routes, fallback=None, **annotations) -> dict:
    out = {"kind": "segmented", "by": list(by),
           "routes": [{"key": dict(zip(by, key, strict=True)), "id": m["id"]}
                      for key, m in routes]}  # fmt: skip
    if fallback is not None:
        out["fallback"] = fallback["id"]
    out.update(annotations)
    return out


def segmented(corpus: Corpus) -> None:
    oracles = ("statsmodels", "scipy")
    levels = (0.8, 0.95)

    def ols(name, b, sd, df):
        uncertainty = {"covariance": {"type": "nonrobust", "matrix": SEG_MATRIX},
                       "residual_sd": sd, "df": df, "dist": "t"}  # fmt: skip
        spec = {"kind": "linear", "target": {"series": "pd"}, "terms": _seg_terms(b),
                "uncertainty": uncertainty}  # fmt: skip
        res = _statsmodels_results("OLS", use_t=True, params=np.asarray(b, dtype=np.float64),
                                   cov=SEG_MATRIX, scale=sd**2, df=df)  # fmt: skip
        return entry(name, spec, fit={"estimator": "statsmodels.OLS"}), res

    def seg_exog(data):
        return np.column_stack([np.ones(len(data["x"])), np.asarray(data["x"]),
                                np.log(np.asarray(data["income"]))])  # fmt: skip

    retail, retail_res = ols("retail", [0.4, 0.05, -0.02], 0.03, 38.0)
    sme, sme_res = ols("sme", [0.9, -0.08, 0.04], 0.05, 21.0)
    pooled, pooled_res = ols("pooled", [0.6, 0.01, 0.0], 0.04, 120.0)

    def part(name, res, data, value, column="segment", *, kind="OLS", which="mean",
             exog=seg_exog):  # fmt: skip
        positions = _positions(data[column], value)
        rows = _rows(data, positions)
        pred = _statsmodels_prediction(res, exog(rows), levels, kind=kind, which=which)
        return positions, pred, name

    # One key column: each segment's rows scored by its own OLS, put back in order.
    doc = document(retail, sme, set_=_seg_set(["segment"], [(("retail",), retail),
                                                            (("sme",), sme)]))  # fmt: skip
    path = corpus.file("seg-one-column", doc)
    n = len(SEG_DATA["x"])
    corpus.case(
        "seg-one-column",
        "a segmented set by one column: each row scored by its segment's OLS, in the rows' order",
        path,
        predict={"data": SEG_DATA},
        expect={**loads(doc), **_routed(n, [part("retail", retail_res, SEG_DATA, "retail"),
                                            part("sme", sme_res, SEG_DATA, "sme")], levels)},
        oracles=oracles,
    )  # fmt: skip
    corpus.case(
        "seg-one-column-model",
        "a segmented file with a model named: every row scored by that model",
        path,
        model="sme",
        predict={"data": SEG_DATA},
        expect={**loads(doc), "prediction": _statsmodels_prediction(
            sme_res, seg_exog(SEG_DATA), levels, kind="OLS"), "model": None},
        oracles=oracles,
    )  # fmt: skip
    for name, segment, series, what in [
        ("seg-unmatched", ["retail", "corporate", "sme"], "segment",
         "a key no route has, and no fallback"),
        ("seg-missing-key", ["retail", None, "sme"], "segment",
         "a missing key (null) counts as unmatched"),
    ]:  # fmt: skip
        corpus.case(
            name,
            f"{what}: an InputError naming the key column",
            path,
            predict={
                "data": {"segment": segment, "x": [0.1, 0.2, 0.3], "income": [30.0, 40.0, 50.0]}
            },
            expect={**loads(doc), **refused("InputError", series=series, period=None)},
        )

    # The fallback scores the rows no route takes, unmatched and missing keys, in one call.
    data = {"segment": ["sme", "corporate", "retail", None, "sme", "corporate"],
            "x": [0.5, -1.2, 2.0, 0.0, 1.1, -0.4],
            "income": [32.0, 41.5, 27.25, 55.0, 38.0, 61.0]}  # fmt: skip
    doc = document(retail, sme, pooled, set_=_seg_set(
        ["segment"], [(("retail",), retail), (("sme",), sme)], pooled))  # fmt: skip
    path = corpus.file("seg-fallback", doc)
    rest = [i for i, v in enumerate(data["segment"]) if v not in ("retail", "sme")]
    corpus.case(
        "seg-fallback",
        "a fallback model scores the rows whose key no route has, or is missing",
        path,
        predict={"data": data},
        expect={**loads(doc), **_routed(len(data["x"]), [
            part("retail", retail_res, data, "retail"), part("sme", sme_res, data, "sme"),
            (rest, _statsmodels_prediction(pooled_res, seg_exog(_rows(data, rest)), levels,
                                           kind="OLS"), "pooled")], levels)},
        oracles=oracles,
    )  # fmt: skip

    # Two key columns, one an integer and an input of the models; one model on two routes;
    # GLM binomial with a logit link, and what="link".
    def glm(name, b):
        uncertainty = {"covariance": {"type": "nonrobust", "matrix": SEG_MATRIX}, "df": 35.0,
                       "dist": "normal", "family": "binomial"}  # fmt: skip
        spec = {"kind": "linear", "target": {"series": "pd"}, "link": "logit",
                "terms": _seg_terms(b, third=("band", "band", None)),
                "uncertainty": uncertainty}  # fmt: skip
        res = _statsmodels_results("GLM", family="binomial", use_t=False,
                                   params=np.asarray(b, dtype=np.float64), cov=SEG_MATRIX,
                                   df=35.0)  # fmt: skip
        return entry(name, spec, fit={"estimator": "statsmodels.GLM"}), res

    def band_exog(data):
        return np.column_stack([np.ones(len(data["x"])), np.asarray(data["x"]),
                                np.asarray(data["band"], dtype=np.float64)])  # fmt: skip

    north, north_res = glm("north_1", [-3.0, 0.4, 0.1])
    south, south_res = glm("south_1", [-2.6, 0.3, 0.2])
    band2, band2_res = glm("band_2", [-2.0, 0.5, -0.1])
    routes = [(("north", 1), north), (("south", 1), south), (("north", 2), band2),
              (("south", 2), band2)]  # fmt: skip
    doc = document(north, south, band2, set_=_seg_set(["region", "band"], routes))
    path = corpus.file("seg-two-columns", doc)
    keys = list(zip(SEG2_DATA["region"], SEG2_DATA["band"], strict=True))
    for suffix, which in [("", "mean"), ("-link", "linear")]:
        parts = []
        for key, res, name in [(("north", 1), north_res, "north_1"),
                               (("south", 1), south_res, "south_1"),
                               (("north", 2), band2_res, "band_2"),
                               (("south", 2), band2_res, "band_2")]:  # fmt: skip
            positions = [i for i, k in enumerate(keys) if k == key]
            rows = _rows(SEG2_DATA, positions)
            parts.append((positions, _statsmodels_prediction(
                res, band_exog(rows), levels, kind="GLM", which=which), name))  # fmt: skip
        corpus.case(
            f"seg-two-columns{suffix}",
            "a segmented set by two columns, one an integer that the models also read, one "
            "model on two routes: GLM binomial"
            + (', what="link"' if which == "linear" else "") + ", each route's rows scored "
            "on their own",
            path,
            predict={"data": SEG2_DATA, **({"what": "link"} if which == "linear" else {})},
            expect={**loads(doc), **_routed(len(keys), parts, levels)},
            oracles=oracles,
        )  # fmt: skip
    corpus.case(
        "seg-two-columns-unmatched",
        "with two key columns, an unmatched key's InputError names no one series",
        path,
        predict={"data": {"region": ["north", "east"], "band": [1, 1], "x": [0.1, 0.2]}},
        expect={**loads(doc), **refused("InputError", series=None, period=None)},
    )
    corpus.case(
        "seg-two-columns-missing-integer-key",
        "a missing (null) integer key counts as unmatched, as a missing string key does: with "
        "no fallback, an InputError naming no one series",
        path,
        predict={"data": {"region": ["north", "north"], "band": [1, None], "x": [0.1, 0.2]}},
        expect={**loads(doc), **refused("InputError", series=None, period=None)},
    )

    # A model without uncertainty: the set has no intervals by default, and refuses levels.
    est = _sklearn("linear", np.array([0.9, -0.08, 0.04]))
    plain = entry("sme_plain", {"kind": "linear", "target": {"series": "pd"},
                                "terms": _seg_terms([0.9, -0.08, 0.04])},
                  fit={"estimator": "sklearn.LinearRegression"})  # fmt: skip
    doc = document(retail, plain, set_=_seg_set(["segment"], [(("retail",), retail),
                                                              (("sme",), plain)]))  # fmt: skip
    path = corpus.file("seg-no-uncertainty", doc)
    sme_rows = _positions(SEG_DATA["segment"], "sme")
    retail_rows, retail_mean, _ = part("retail", retail_res, SEG_DATA, "retail")
    mean = [None] * n
    for j, i in enumerate(retail_rows):
        mean[i] = retail_mean["mean"][j]
    for j, v in enumerate(est.predict(seg_exog(_rows(SEG_DATA, sme_rows))[:, 1:])):
        mean[sme_rows[j]] = float(v)
    corpus.case(
        "seg-no-uncertainty",
        "a segmented set with a model without uncertainty: means only, statsmodels' and "
        "scikit-learn's",
        path,
        predict={"data": SEG_DATA},
        expect={
            **loads(doc),
            "prediction": {"mean": mean, "levels": []},
            "model": ["sme_plain" if i in sme_rows else "retail" for i in range(n)],
        },
        oracles=("statsmodels", "scikit-learn", "scipy"),
    )
    corpus.case(
        "seg-no-uncertainty-levels",
        "levels asked of a segmented set with a model without uncertainty are refused",
        path,
        predict={"data": SEG_DATA, "levels": [0.9]},
        expect={**loads(doc), **refused("InputError", series=None, period=None)},
    )

    # A boolean key column (a typed column, conformance/README.md) matches no integer key:
    # true is not 1 (design §5.6). With a fallback every row is the fallback's; without one,
    # an InputError names the column. The same column as integers routes each row.
    flags = {"x": SEG_DATA["x"][:4], "income": SEG_DATA["income"][:4]}
    booleans = {**flags, "band": {"type": "boolean", "values": [True, False, True, False]}}
    integers = {**flags, "band": {"type": "integer", "values": [1, 0, 1, 0]}}
    by_band = [((1,), retail), ((0,), sme)]
    doc = document(retail, sme, pooled, set_=_seg_set(["band"], by_band, pooled))
    path = corpus.file("seg-integer-key-fallback", doc)
    corpus.case(
        "seg-boolean-key-fallback",
        "a boolean key column matches no integer key (true is not 1): the fallback scores "
        "every row",
        path,
        predict={"data": booleans},
        expect={**loads(doc), "prediction": _statsmodels_prediction(
            pooled_res, seg_exog(flags), levels, kind="OLS"), "model": ["pooled"] * 4},
        oracles=oracles,
    )  # fmt: skip
    band = [1, 0, 1, 0]
    corpus.case(
        "seg-integer-key-fallback",
        "an integer key column routes 1 and 0 to their models, which a boolean one does not",
        path,
        predict={"data": integers},
        expect={**loads(doc), **_routed(4, [
            part("retail", retail_res, {**flags, "band": band}, 1, "band"),
            part("sme", sme_res, {**flags, "band": band}, 0, "band")], levels)},
        oracles=oracles,
    )  # fmt: skip
    doc = document(retail, sme, set_=_seg_set(["band"], by_band))
    corpus.case(
        "seg-boolean-key-unmatched",
        "a boolean key column with no fallback: an InputError naming the key column",
        corpus.file("seg-integer-key", doc),
        predict={"data": booleans},
        expect={**loads(doc), **refused("InputError", series="band", period=None)},
    )

    # Loading: a route's annotation is kept, a null fallback is none.
    base = document(retail, sme, set_=_seg_set(
        ["segment"], [(("retail",), retail), (("sme",), sme)], x_note="ignored"))  # fmt: skip
    base["set"]["routes"][1]["x_label"] = "small business"
    base["set"]["fallback"] = None
    corpus.case("load-segmented-annotations", "a segmented set's annotations and a null "
                "fallback load", corpus.file("load-segmented-annotations", base),
                expect=loads(base))  # fmt: skip

    def refuse(name, description, edit, error, pointers=None, *, schema):
        doc = json.loads(json.dumps(base))
        edit(doc)
        corpus.case(name, description, corpus.file(name, doc, schema=schema),
                    expect=refused(error, pointers))  # fmt: skip

    other = "sha256:" + "1" * 64
    s = "set"
    refuse("refuse-segmented-route-not-in-file", "a route whose id names no model of the file",
           lambda d: d[s]["routes"][1].update(id=other) or d[s].update(fallback=d["models"][1]["id"]),
           "ValidationError", ["/set/routes/1/id"], schema=True)  # fmt: skip
    refuse("refuse-segmented-fallback-not-in-file", "a fallback that names no model of the file",
           lambda d: d[s].update(fallback=other), "ValidationError", ["/set/fallback"],
           schema=True)  # fmt: skip
    refuse("refuse-segmented-key-missing-column", "a key without one of the set.by columns",
           lambda d: d[s].update(by=["segment", "band"]) or [
               r["key"].update(band=i) for i, r in enumerate(d[s]["routes"][1:])],
           "ValidationError", ["/set/routes/0/key/band"], schema=True)  # fmt: skip
    refuse("refuse-segmented-key-extra-column", "a key with a column set.by does not name",
           lambda d: d[s]["routes"][0]["key"].update(band=1), "ValidationError",
           ["/set/routes/0/key/band"], schema=True)  # fmt: skip
    refuse("refuse-segmented-duplicate-key", "two routes with one key (JSON equality)",
           lambda d: d[s]["routes"][1]["key"].update(segment="retail") or d[s].update(
               fallback=d["models"][1]["id"]),
           "ValidationError", ["/set/routes/1/key"], schema=True)  # fmt: skip
    refuse("refuse-segmented-mixed-types", "a key column with strings and integers",
           lambda d: d[s]["routes"][1]["key"].update(segment=2), "ValidationError",
           ["/set/routes/1/key/segment"], schema=True)  # fmt: skip
    refuse("refuse-segmented-unreached-model", "a model no route takes and not the fallback",
           lambda d: d[s].update(routes=d[s]["routes"][:1]), "ValidationError", ["/models/1"],
           schema=True)  # fmt: skip
    for name, value, refuses in [("load-segmented-key-2-53", 2.0**53 - 1, False),
                                 ("refuse-segmented-key-2-53", 2.0**53, True)]:  # fmt: skip
        doc = json.loads(json.dumps(base))
        doc[s]["by"] = ["segment", "band"]
        for i, r in enumerate(doc[s]["routes"]):
            r["key"]["band"] = value if i == 0 else i
        what = "an integer key written as a float of 2^53" + (" - 1" if not refuses else "")
        if refuses:
            corpus.case(name, f"{what}, which a double does not hold exactly",
                        corpus.file(name, doc, schema=True),
                        expect=refused("ValidationError", ["/set/routes/0/key/band"]))  # fmt: skip
        else:
            corpus.case(name, f"{what}, an integer below 2^53, loads",
                        corpus.file(name, doc, schema=True), expect=loads(doc))  # fmt: skip
    refuse("refuse-segmented-boolean-key", "a key value that is a boolean",
           lambda d: d[s]["routes"][0]["key"].update(segment=True), "ValidationError",
           ["/set/routes/0/key/segment"], schema=False)  # fmt: skip
    refuse("refuse-segmented-by-repeated", "set.by naming a column twice",
           lambda d: d[s].update(by=["segment", "segment"]), "ValidationError", ["/set/by/1"],
           schema=False)  # fmt: skip

    def wide(n):
        def edit(doc):
            columns = ["segment"] + [f"c{i}" for i in range(1, n)]
            doc[s]["by"] = columns
            for r in doc[s]["routes"]:
                r["key"].update({c: 0 for c in columns[1:]})

        return edit

    doc = json.loads(json.dumps(base))
    wide(MAX_BY)(doc)
    corpus.case("load-segmented-by-limit", f"set.by of {MAX_BY} columns loads",
                corpus.file("load-segmented-by-limit", doc), expect=loads(doc))  # fmt: skip
    refuse("refuse-segmented-by-length", f"set.by of {MAX_BY + 1} columns", wide(MAX_BY + 1),
           "ValidationError", ["/set/by"], schema=False)  # fmt: skip
    refuse("refuse-segmented-selected", "a segmented set that selects a model",
           lambda d: d[s].update(selected={"id": d["models"][0]["id"]}), "ValidationError",
           ["/set/selected"], schema=False)  # fmt: skip
    refuse("refuse-segmented-entries", "a segmented set with search entries",
           lambda d: d[s].update(entries={}), "ValidationError", ["/set/entries"],
           schema=False)  # fmt: skip
    refuse("refuse-routes-outside-segmented", "routes in a set of another kind",
           lambda d: d[s].update(kind="collection"), "ValidationError",
           ["/set/by", "/set/fallback", "/set/routes"], schema=False)  # fmt: skip
    refuse("refuse-unknown-set-kind", "a set kind this reader does not know",
           lambda d: d[s].update(kind="stacked"), "ValidationError", ["/set/kind"],
           schema=False)  # fmt: skip
    timed = document(retail, _small()["models"][0], set_=None)
    timed["set"] = _seg_set(["segment"], [(("retail",), retail), (("ts",), timed["models"][1])])
    corpus.case("refuse-segmented-time-series", "a segmented set of a time-series model needs "
                "a newer dazmodel", corpus.file("refuse-segmented-time-series", timed),
                expect=refused("UnsupportedError"))  # fmt: skip


# --- model terms (design §5.3, §8.8) ----------------------------------------------------------


def _reads(name, parts, *, const=None, link=None, time=None, origin=None, **spec) -> dict:
    """A model of the predictions of `parts`, each (entry, estimate)."""
    terms = [] if const is None else [{"name": "const", "type": "const", "estimate": const}]
    terms += [{"name": m["name"], "type": "model", "model": m["id"], "estimate": b}
              for m, b in parts]  # fmt: skip
    body = {"kind": "linear", "target": {"series": "combined"}, "terms": terms}
    if link is not None:
        body["link"] = link
    if time is not None:
        body["time"] = time
    state = None if time is None else {"origin": origin, "gap": 0.0, "anchor": {}}
    return entry(name, {**body, **spec}, state)


def model_terms(corpus: Corpus) -> None:
    """Models of other models' predictions: the weighted sum of the oracles' own means."""
    data = {"x": SEG_DATA["x"], "income": SEG_DATA["income"]}
    exog = np.column_stack([np.ones(len(data["x"])), data["x"], np.log(data["income"])])
    parts, means = [], []
    for name, b in [("left", [0.4, 0.05, -0.02]), ("right", [0.9, -0.08, 0.04])]:
        spec = {"kind": "linear", "target": {"series": "y"}, "terms": _seg_terms(b)}
        res = _statsmodels_results("OLS", use_t=True, params=np.asarray(b), cov=SEG_MATRIX,
                                   scale=0.01, df=30.0)  # fmt: skip
        parts.append(entry(name, spec))
        means.append(np.asarray(_statsmodels_prediction(res, exog, (), kind="OLS")["mean"]))
    left, right = parts
    eta = 0.1 + 0.25 * means[0] + 0.75 * means[1]
    for name, link, mean in [("model-terms", None, eta), ("model-terms-link", "log", np.exp(eta))]:
        top = _reads("top", [(left, 0.25), (right, 0.75)], const=0.1, link=link)
        doc = document(top, left, right)  # the reading model comes first: order is free
        corpus.case(name, "a model of two models' predictions: the weighted sum of their "
                    "statsmodels means" + (", through a log link" if link else ""),
                    corpus.file(name, doc), model="top", predict={"data": data},
                    expect={**loads(doc), "prediction": {"mean": floats(mean), "levels": []}},
                    oracles=("statsmodels",))  # fmt: skip

    timed = [TimeModel(name="up", chain_text="diff(lag=1)", anchoring={"rule": "carry"},
                       correction="none"),
             TimeModel(name="down", target="other", link="log", target_levels=[0.03],
                       anchoring={"rule": "none"}, correction="none")]  # fmt: skip
    paths = {"base": {"unemployment": [4.2, 4.4, 4.5], "hpi": [186.0, 187.5, 188.0]},
             "low": {"unemployment": [5.0, 6.5], "hpi": [180.0, 171.0]}}  # fmt: skip
    plain = {"frequency": "Q", "anchoring": {"rule": "none"}, "correction": "none"}
    up, down = (m.entry() for m in timed)
    top = _reads("top", [(up, 0.5), (down, 0.5)], time=plain, origin=ORIGIN)
    expected, other = (m.predict(paths, ()) for m in timed)
    expected["mean"] = [(a + b) / 2 for a, b in zip(expected["mean"], other["mean"], strict=True)]
    doc = document(up, down, top)
    corpus.case("model-terms-time", "the mean of two time-series models' projected levels, each "
                "from its own state", corpus.file("model-terms-time", doc), model="top",
                predict={"data": paths}, expect={**loads(doc), "prediction": expected},
                oracles=("dazflow",))  # fmt: skip

    def refuse(name, description, doc, pointers, *, schema=True):
        corpus.case(name, description, corpus.file(name, doc, schema=schema),
                    expect=refused("ValidationError", pointers))  # fmt: skip

    where = "/models/0/spec/terms/0/model"
    pair = [(left, 0.5), (right, 0.5)]
    refuse("refuse-model-term-not-in-file", "a model term whose id is no model of the file",
           document(_reads("top", pair), right), [where])  # fmt: skip
    inner = _reads("inner", pair)
    refuse("refuse-model-term-nested", "a model term that reads a model with model terms",
           document(_reads("top", [(inner, 1.0)]), inner, left, right), [where])  # fmt: skip
    matrix = {"covariance": {"type": "nonrobust", "matrix": [[1.0, 0.0], [0.0, 1.0]]},
              "dist": "normal"}  # fmt: skip
    refuse("refuse-model-term-uncertainty", "a model with model terms and uncertainty",
           document(_reads("top", pair, uncertainty=matrix), left, right),
           ["/models/0/spec/uncertainty"])  # fmt: skip
    refuse("refuse-model-term-no-time", "a model without a time layer that reads one with one",
           document(_reads("top", [(up, 1.0)]), up), [where])  # fmt: skip
    refuse("refuse-model-term-origin", "a model term that reads a model of another origin",
           document(_reads("top", [(up, 1.0)], time=plain, origin="2020Q1"), up), [where])  # fmt: skip
    refuse("refuse-model-term-target", "a time-series model reads one that reads its target",
           document(_reads("top", [(up, 1.0)], time=plain, origin=ORIGIN,
                           target={"series": "hpi"}), up), [where])  # fmt: skip
    lagged = _reads("top", pair)
    lagged["spec"]["terms"][0]["lag"] = 0
    lagged["id"] = identity(lagged["spec"])
    refuse("refuse-model-term-lag", "a model term with a lag, even of 0", document(lagged, left, right),
           ["/models/0/spec/terms/0/lag"], schema=False)  # fmt: skip
    routed = document(inner, left, right, set_=_seg_set(["segment"], [(("a",), inner)]))
    corpus.case("load-segmented-model-terms", "a segmented set may hold a model that only a "
                "route's model reads", corpus.file("load-segmented-model-terms", routed),
                expect=loads(routed))  # fmt: skip


# --- set ids (design §5.6) --------------------------------------------------------------------


def set_ids(corpus: Corpus) -> None:
    """Set ids, against the ids the test suite stores, and what does and does not reach them."""
    docs = {}
    for name in ("search", "segmented"):
        docs[name] = json.loads((ROOT / "tests" / "files" / f"{name}.json").read_text("utf-8"))
        if set_identity(docs[name]) != SET_IDS[name]:
            raise AssertionError(f"{name}.json's stored set id is not this script's")
        corpus.case(f"load-set-id-{name}", f"a {docs[name]['set']['kind']} set's id, as the "
                    "test suite stores it", corpus.file(f"load-set-id-{name}", docs[name]),
                    expect=loads(docs[name]))  # fmt: skip

    def variant(name, base, description, edit) -> str:
        doc = json.loads(json.dumps(docs[base]))
        edit(doc)
        corpus.case(name, description, corpus.file(name, doc), expect=loads(doc))
        return set_identity(doc)

    def same(a, b, should):
        if (a == b) != should:
            raise AssertionError(f"set ids {a} and {b}: {'not ' if should else ''}the same")

    def chosen(doc):
        doc["set"].update(selected={"id": doc["models"][1]["id"], "reviewer": "pb"},
                          full_results="elsewhere.parquet", x_note=[1, 2])  # fmt: skip
        doc["models"][0]["name"] = "m1_renamed"

    same(variant("load-set-id-search-selected", "search", "a choice, the full results, an "
                 "unknown key of the set and a model's name do not reach the set id", chosen),
         SET_IDS["search"], True)  # fmt: skip
    same(variant("load-set-id-search-reordered", "search", "outside a segmented set, the "
                 "models' order in the file reaches the set id", lambda d: d["models"].reverse()),
         SET_IDS["search"], False)  # fmt: skip

    def reordered(doc):
        the_set = doc["set"]
        doc["models"].reverse()
        the_set["by"].reverse()
        the_set["routes"] = [{"key": dict(reversed(r["key"].items())), "id": r["id"]}
                             for r in reversed(the_set["routes"])]  # fmt: skip
        del the_set["x_set_note"]

    def swapped(doc):
        routes = doc["set"]["routes"]
        routes[0]["id"], routes[1]["id"] = routes[1]["id"], routes[0]["id"]

    same(variant("load-set-id-segmented-reordered", "segmented", "a segmented set's models, "
                 "by columns, routes and keys in another order, without annotations: the same "
                 "set id", reordered), SET_IDS["segmented"], True)  # fmt: skip
    same(variant("load-set-id-segmented-swapped", "segmented", "two routes' models swapped: "
                 "another set id", swapped), SET_IDS["segmented"], False)  # fmt: skip

    def fallback(model):
        def edit(doc):
            pooled = doc["models"].pop()
            if doc["set"].pop("fallback") != pooled["id"]:
                raise AssertionError("segmented.json's fallback is not its last model")
            if model is not None:
                doc["set"]["fallback"] = doc["models"][model]["id"]

        return edit

    same(variant("load-set-id-segmented-fallback", "segmented", "a fallback that a route also "
                 "takes", fallback(2)),
         variant("load-set-id-segmented-no-fallback", "segmented", "the same set without its "
                 "fallback: another set id", fallback(None)), False)  # fmt: skip


def main(argv: list[str]) -> None:
    directory = Path(argv[1]) if len(argv) > 1 else ROOT / "conformance"
    corpus = Corpus()
    cross_sectional(corpus)
    time_series(corpus)
    refusals(corpus)
    segmented(corpus)
    model_terms(corpus)
    set_ids(corpus)
    corpus.write(directory)
    print(f"{len(corpus.cases)} cases, {len(corpus.files)} files in {directory}")


if __name__ == "__main__":
    main(sys.argv)
