# dazmodel

[![CI](https://github.com/pedrobtz/py-dazmodel/actions/workflows/ci.yml/badge.svg)](https://github.com/pedrobtz/py-dazmodel/actions/workflows/ci.yml)
[![Docs](https://github.com/pedrobtz/py-dazmodel/actions/workflows/docs.yml/badge.svg)](https://pedrobtz.github.io/py-dazmodel/)
[![PyPI](https://img.shields.io/pypi/v/dazmodel)](https://pypi.org/project/dazmodel/)

`dazmodel` stores fitted linear models as JSON and scores them. One file
holds one or more models, from statsmodels or scikit-learn, with the
search and review that chose among them; `dm.load()` checks it and gives
any model by name, position or id. Documentation:
<https://pedrobtz.github.io/py-dazmodel/>.

- **One file that scores itself.** Coefficients, covariance, links,
  every transformation and lag, and the last observed levels a forecast
  starts from, in a format a JSON Schema publishes.
- **Levels in, levels out.** A time-series model takes scenario paths of
  its drivers in levels and returns the target's path in its own units,
  with intervals. The mean is computed in closed form or by quadrature,
  never simulated, except for a target modelled in growth rates.
- **Ids that mean something.** A model's id hashes its equation alone,
  so re-anchoring it keeps the id and editing a coefficient changes it.
- **One model per segment.** A segmented set routes each row to the
  model of its segment, by the values of its key columns, and returns
  one prediction in the rows' order.
- **Models of models.** A term can read another model's prediction, so
  a weighted average of models is one model, whose id changes when any
  of them does.
- **Adapters that check themselves.** Given the fit's `data`,
  `from_statsmodels` and `from_sklearn` refuse to export a model unless
  the file reproduces the library's fitted values; without it,
  `from_sklearn` still compares the folded coefficients with `predict`.
- **NumPy only.** pandas is optional, for frames in and out; the
  `dazmodel` command needs neither.

It never fits anything, and covers models whose prediction is a linear
predictor with an optional link. The format also states AR errors, which
dazmodel reads but does not yet score.

## Installation

From [PyPI](https://pypi.org/project/dazmodel/):

```sh
pip install dazmodel
```

It needs Python 3.12 or later, and NumPy is its only dependency. The
`pandas` extra adds frame input and output:

```sh
pip install "dazmodel[pandas]"
```

The development version installs from GitHub:
`pip install "dazmodel[pandas] @ git+https://github.com/pedrobtz/py-dazmodel"`.

## A first look

With
[`examples/models.json`](https://github.com/pedrobtz/py-dazmodel/blob/main/examples/models.json),
a file of two models, in the working directory:

```python
import dazmodel as dm

ms = dm.load("models.json")  # schema, ids and stored checks verified
m = ms["default_rate"]
print(m.equation())
fc = m.predict(
    {
        "baseline": {"unemployment": [4.2, 4.3, 4.3, 4.4], "hpi": [186.4, 187.1, 188.0, 188.9]},
        "adverse": {"unemployment": [4.8, 5.6, 6.3, 6.9], "hpi": [183.0, 179.2, 175.5, 172.4]},
    }
)
fc.mean, fc.lower, fc.upper  # the default rate by scenario and quarter, 80% and 95% bounds
```

The same from the command line:

```sh
dazmodel show models.json
dazmodel validate models.json
dazmodel predict models.json scenarios.csv --model default_rate
```

[Get started](https://pedrobtz.github.io/py-dazmodel/user-guide/get-started.html)
walks through the example, and
[Okun's law](https://pedrobtz.github.io/py-dazmodel/user-guide/okuns-law.html)
scores two models fitted on US data; the
[reference](https://pedrobtz.github.io/py-dazmodel/reference/) lists every
public name.

## Status

0.1.0 is the first release; the interface may still change before 1.0.
Changes are listed in
[`CHANGELOG.md`](https://github.com/pedrobtz/py-dazmodel/blob/main/CHANGELOG.md).
The design, the file format field by field and the scoring rules, is in
[`.agents/design.md`](https://github.com/pedrobtz/py-dazmodel/blob/main/.agents/design.md),
and the order of work in
[`.agents/roadmap.md`](https://github.com/pedrobtz/py-dazmodel/blob/main/.agents/roadmap.md).
The [conformance cases](https://github.com/pedrobtz/py-dazmodel/blob/main/conformance/README.md)
are what another implementation of the format must reproduce.

## License

MIT
