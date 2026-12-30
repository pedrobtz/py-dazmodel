"""A model's equation as text and as LaTeX (design §9): what ``Model.equation`` returns.

The equation is the linear predictor of design §8.2, written out: the
target on the model's scale on the left (its chain, or the link of its mean),
the terms in ``spec`` order on the right, each estimate times its value.
Neither form shows the error, the anchoring (§8.3) or the correction back to
the target's levels (§8.4); the file holds those.

Text. Every number is written in shortest round-trip form, so reading the
equation back gives the file's estimates exactly. An operation is a
function of the series it transforms, named and parametrised as its text
form is (design §6): ``diff(logit(default_rate), lag=1)``. With a time layer
each series term is read at ``[t]`` or ``[t-<lag>]``, and a trend counts
periods from its start, ``trend(start=2020Q1)[t]``. A link is applied to the
mean, ``logit(E[churned])``.

LaTeX. The same equation, for a document: ``\\Delta_{k}`` for a difference of
lag or period k (``\\Delta`` for 1, so ``diff(lag=4)`` and
``seasonal_diff(period=4)`` read alike, as they compute alike), ``\\log``,
``\\operatorname{logit}``, ``\\operatorname{growth}_{k}`` and
``\\operatorname{boxcox}_{\\lambda}``; series names in ``\\text{}``, escaped;
lags as subscripts; numbers with ``\\times 10^{n}`` for an exponent.
"""

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["equation"]

# The characters LaTeX's text mode gives a meaning, and how each is written as itself.
_LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
}
_EXPONENT = re.compile(r"(?P<mantissa>[^e]+)e(?P<exponent>[+-]?\d+)")


def _number(value: Any) -> str:
    """A number in shortest round-trip form: ``float(text)`` gives it back exactly."""
    return repr(float(value))


def _latex_number(value: Any) -> str:
    text = _number(value)
    match = _EXPONENT.fullmatch(text)
    if match is None:
        return text
    exponent = int(match.group("exponent"))
    return rf"{match.group('mantissa')} \times 10^{{{exponent}}}"


def _latex_text(name: str) -> str:
    return r"\text{" + "".join(_LATEX_SPECIAL.get(ch, ch) for ch in name) + "}"


def _applied(operation: Mapping[str, Any], inner: str) -> str:
    """One operation as a function of `inner`, with its parameters as its text form has them."""
    op = operation["op"]
    params = [f"{key}={_param(value)}" for key, value in operation.items() if key != "op"]
    return f"{op}({', '.join([inner, *params])})"


def _param(value: Any) -> str:
    return str(value) if isinstance(value, int) and not isinstance(value, bool) else _number(value)


def _latex_applied(operation: Mapping[str, Any], inner: str) -> str:
    op = operation["op"]
    if op in ("diff", "seasonal_diff", "logdiff", "growth"):
        k = operation["period" if op == "seasonal_diff" else "lag"]
        sub = "" if k == 1 else f"_{{{k}}}"
        if op == "growth":
            return rf"\operatorname{{growth}}_{{{k}}}({inner})"
        if op == "logdiff":
            return rf"\Delta{sub} \log({inner})"
        return rf"\Delta{sub}({inner})"
    if op == "log":
        return rf"\log({inner})"
    if op == "logit":
        return rf"\operatorname{{logit}}({inner})"
    return rf"\operatorname{{boxcox}}_{{{_latex_number(operation['lmbda'])}}}({inner})"


def _through(chain: Sequence[Mapping[str, Any]], series: str, latex: bool) -> str:
    """`series` taken through `chain`, the first operation innermost."""
    out = _latex_text(series) if latex else series
    for operation in chain:
        out = _latex_applied(operation, out) if latex else _applied(operation, out)
    return out


def _at(expression: str, lag: int, timed: bool, latex: bool) -> str:
    """`expression` read at period t - lag, when the model has a time layer."""
    if not timed:
        return expression
    when = "t" if lag == 0 else f"t-{lag}"
    return f"{expression}_{{{when}}}" if latex else f"{expression}[{when}]"


def _term(term: Mapping[str, Any], timed: bool, latex: bool) -> str | None:
    """The value a term multiplies its estimate by; None for the constant."""
    kind = term["type"]
    if kind == "const":
        return None
    if kind == "trend":
        if latex:
            return rf"\operatorname{{trend}}_{{{_latex_text(term['start'])}}}(t)"
        return f"trend(start={term['start']})[t]"
    if kind == "model":  # the spec has the model's id alone, so the term's name stands for it
        name = term["name"]
        value = rf"\widehat{{{_latex_text(name)}}}" if latex else f"model({name})"
        return _at(value, 0, timed, latex)
    value = _through(term.get("chain", ()), term["series"], latex)
    return _at(value, int(term.get("lag", 0)), timed, latex)


def _left(spec: Mapping[str, Any], latex: bool) -> str:
    target = spec["target"]
    timed = spec.get("time") is not None
    link = spec.get("link", "identity")
    if link != "identity":  # a link has no target chain (design §4)
        series = _at(_latex_text(target["series"]) if latex else target["series"], 0, timed, latex)
        if latex:
            name = r"\log" if link == "log" else r"\operatorname{logit}"
            return rf"{name}(\mathrm{{E}}[{series}])"
        return f"{link}(E[{series}])"
    return _at(_through(target.get("chain", ()), target["series"], latex), 0, timed, latex)


def equation(spec: Mapping[str, Any], *, latex: bool = False) -> str:
    """The linear predictor of `spec` as an equation; see `Model.equation`."""
    timed = spec.get("time") is not None
    pieces: list[str] = []
    for term in spec["terms"]:
        estimate = float(term["estimate"])
        negative = estimate < 0 or (estimate == 0 and math.copysign(1.0, estimate) < 0)
        magnitude = _latex_number(abs(estimate)) if latex else _number(abs(estimate))
        value = _term(term, timed, latex)
        product = magnitude if value is None else magnitude + (r"\," if latex else "*") + value
        if not pieces:
            pieces.append(f"-{product}" if negative else product)
        else:
            pieces.append(f"{'-' if negative else '+'} {product}")
    return f"{_left(spec, latex)} = {' '.join(pieces)}"
