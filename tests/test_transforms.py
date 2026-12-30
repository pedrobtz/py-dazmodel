"""Transformations: the seven operations of design §6, their chains and term lags.

The oracle is `dazflow.transforms` (its `_builtin.py`), fed the same
series and parameters: `forward`, `inverse` with the same levels as its
`history`, `consumed`, and its `TransformError.period` for the first value
outside a domain. Where `dazmodel` differs from it on purpose (design §6),
the test says so. The round trip, inverse of forward with the anchor,
needs no oracle and is `core`.

The NumPy-only job has no hypothesis, pandas or dazflow, so the generated
tests are defined only where hypothesis is installed, and the oracle ones
import pandas and dazflow inside the test.
"""

import copy
import math
import pickle

import numpy as np
import pytest

import dazmodel as dm
from dazmodel import Chain, InputError, Operation, ValidationError, parse_chain

try:  # absent from the NumPy-only job
    import hypothesis
except ImportError:  # pragma: no cover - only in the core-only environment
    hypothesis = None

QUARTERS = [f"{2000 + i // 4}Q{i % 4 + 1}" for i in range(400)]


def op(**params):
    return Operation.from_dict(params)


def chain(*ops):
    return Chain(ops)


# --- the operations, by hand (core) -------------------------------------------------------

FORWARD_CASES = [
    ({"op": "diff", "lag": 1}, [1.0, 3.0, 6.0, 10.0], [2.0, 3.0, 4.0]),
    ({"op": "diff", "lag": 2}, [1.0, 3.0, 6.0, 10.0], [5.0, 7.0]),
    ({"op": "seasonal_diff", "period": 4}, [1.0, 2.0, 3.0, 4.0, 6.0, 8.0], [5.0, 6.0]),
    ({"op": "log"}, [1.0, math.e], [0.0, 1.0]),
    ({"op": "logdiff", "lag": 1}, [1.0, math.e, math.e**3], [1.0, 2.0]),
    ({"op": "growth", "lag": 1}, [2.0, 3.0, 1.5], [0.5, -0.5]),
    ({"op": "logit"}, [0.5, 1 / (1 + math.e)], [0.0, -1.0]),
    ({"op": "boxcox", "lmbda": 1.0}, [1.0, 3.0], [0.0, 2.0]),
    ({"op": "boxcox", "lmbda": 0.5}, [4.0, 9.0], [2.0, 4.0]),
    ({"op": "boxcox", "lmbda": 0.0}, [1.0, math.e], [0.0, 1.0]),
]


@pytest.mark.core
@pytest.mark.parametrize(("obj", "x", "y"), FORWARD_CASES, ids=lambda v: str(v))
def test_forward_follows_the_designs_table(obj, x, y):
    out = op(**obj).forward(x)

    np.testing.assert_allclose(out, y, rtol=1e-15, atol=1e-15)


@pytest.mark.core
@pytest.mark.parametrize(("obj", "x", "y"), FORWARD_CASES, ids=lambda v: str(v))
def test_inverse_rebuilds_the_levels_after_the_anchor(obj, x, y):
    o = op(**obj)
    anchor = x[: o.consumed]

    np.testing.assert_allclose(o.inverse(y, anchor), x[o.consumed :], rtol=1e-14)


@pytest.mark.core
@pytest.mark.parametrize(
    ("obj", "consumed"),
    [
        ({"op": "diff", "lag": 3}, 3),
        ({"op": "seasonal_diff", "period": 12}, 12),
        ({"op": "log"}, 0),
        ({"op": "logdiff", "lag": 2}, 2),
        ({"op": "growth", "lag": 4}, 4),
        ({"op": "logit"}, 0),
        ({"op": "boxcox", "lmbda": 0.3}, 0),
    ],
)
def test_each_operation_consumes_its_lag_or_period(obj, consumed):
    assert op(**obj).consumed == consumed


@pytest.mark.core
def test_a_chain_consumes_the_sum_of_its_operations():
    c = chain({"op": "log"}, {"op": "diff", "lag": 1}, {"op": "seasonal_diff", "period": 4})

    assert c.consumed == 5
    assert Chain().consumed == 0


@pytest.mark.core
def test_only_diff_and_seasonal_diff_are_linear():
    linear = {name for name in ("diff", "seasonal_diff", "log", "logdiff", "growth", "logit")}
    params = {"diff": {"lag": 1}, "seasonal_diff": {"period": 2}, "logdiff": {"lag": 1}}
    params["growth"] = {"lag": 1}
    found = {n for n in linear if op(op=n, **params.get(n, {})).linear}

    assert found == {"diff", "seasonal_diff"}
    assert not op(op="boxcox", lmbda=1.0).linear


@pytest.mark.core
def test_forward_leaves_out_the_values_it_consumes():
    c = chain({"op": "diff", "lag": 1}, {"op": "diff", "lag": 2})

    assert c.forward([1.0, 2.0, 4.0, 7.0, 11.0]).tolist() == [2.0, 2.0]
    assert c.forward([1.0, 2.0, 4.0]).tolist() == []
    assert c.forward([1.0]).shape == (0,)


@pytest.mark.core
def test_a_chain_applies_its_operations_in_order():
    x = [1.0, 2.0, 4.0, 8.0]

    np.testing.assert_allclose(
        chain({"op": "log"}, {"op": "diff", "lag": 1}).forward(x), [math.log(2)] * 3
    )
    np.testing.assert_allclose(
        chain({"op": "diff", "lag": 1}, {"op": "log"}).forward(x),
        [0.0, math.log(2), math.log(4)],
        atol=1e-15,
    )


@pytest.mark.core
def test_the_empty_chain_is_the_identity():
    assert Chain().forward([1.0, -2.0]).tolist() == [1.0, -2.0]
    assert Chain().inverse([3.0], [9.0]).tolist() == [3.0]


@pytest.mark.core
def test_a_term_lag_shifts_the_transformed_series():
    x = [1.0, 2.0, 4.0, 7.0, 11.0]
    c = chain({"op": "diff", "lag": 1})

    # diff: [1, 2, 3, 4] on the last four periods; lagged by 2, the last two periods read 1, 2.
    assert c.forward(x, lag=2).tolist() == [1.0, 2.0]
    assert c.forward(x, lag=0).tolist() == c.forward(x).tolist()
    assert Chain().forward(x, lag=1).tolist() == [1.0, 2.0, 4.0, 7.0]
    assert c.forward(x, lag=4).tolist() == []


@pytest.mark.core
@pytest.mark.parametrize("lag", [-1, 1.5, True, "1"])
def test_a_term_lag_is_an_integer_of_zero_or_more(lag):
    with pytest.raises(InputError, match="lag"):
        Chain().forward([1.0, 2.0], lag=lag)


@pytest.mark.core
def test_inverse_reads_only_the_anchor_values_it_consumes():
    c = chain({"op": "log"}, {"op": "diff", "lag": 1})

    # The early 0.0 is outside log's domain, but the inverse needs only the last level.
    assert c.inverse([math.log(2)], [0.0, -5.0, 4.0]).tolist() == pytest.approx([8.0])


@pytest.mark.core
def test_inverse_rebuilds_a_lag_from_levels_it_has_already_rebuilt():
    c = chain({"op": "diff", "lag": 2})

    assert c.inverse([1.0, 1.0, 1.0, 1.0], [10.0, 20.0]).tolist() == [11.0, 21.0, 12.0, 22.0]


@pytest.mark.core
def test_inverse_takes_many_paths_at_once():
    c = chain({"op": "log"}, {"op": "diff", "lag": 1}, {"op": "diff", "lag": 2})
    rng = np.random.default_rng(5)
    anchor = np.exp(rng.normal(size=4).cumsum())
    paths = rng.normal(scale=0.1, size=(7, 6))

    both = c.inverse(paths, anchor)

    assert both.shape == (7, 6)
    for row, path in zip(both, paths, strict=True):
        assert row.tolist() == c.inverse(path, anchor).tolist()


@pytest.mark.core
def test_forward_takes_many_series_at_once():
    c = chain({"op": "log"}, {"op": "diff", "lag": 1})
    x = np.array([[1.0, 2.0, 4.0], [1.0, 3.0, 9.0]])

    np.testing.assert_allclose(c.forward(x), np.log([[2.0, 2.0], [3.0, 3.0]]))


@pytest.mark.core
def test_box_cox_is_continuous_across_its_small_lambda_threshold():
    x = np.array([0.5, 2.0, 30.0])
    near = [op(op="boxcox", lmbda=lm).forward(x) for lm in (0.99e-12, 1e-12, 1.01e-12)]
    back = [op(op="boxcox", lmbda=lm).inverse(near[1]) for lm in (0.99e-12, 1e-12, 1.01e-12)]

    for out in near:
        np.testing.assert_allclose(out, np.log(x), rtol=1e-11)
    for out in back:
        np.testing.assert_allclose(out, x, rtol=1e-11)


# --- domain errors (core) -----------------------------------------------------------------


def _refusal(c, x, **kwargs):
    with pytest.raises(InputError) as info:
        c.forward(x, **kwargs)
    return info.value


@pytest.mark.core
@pytest.mark.parametrize(
    ("obj", "x", "bad", "words"),
    [
        ({"op": "log"}, [1.0, 2.0, 0.0, -1.0], 2, "greater than 0"),
        ({"op": "log"}, [1.0, -2.0], 1, "greater than 0"),
        ({"op": "logdiff", "lag": 1}, [1.0, 2.0, -3.0], 2, "greater than 0"),
        ({"op": "boxcox", "lmbda": 0.5}, [0.0, 2.0], 0, "greater than 0"),
        ({"op": "logit"}, [0.5, 0.0], 1, "between 0 and 1"),
        ({"op": "logit"}, [0.5, 0.2, 1.0], 2, "between 0 and 1"),
        ({"op": "logit"}, [1.5], 0, "between 0 and 1"),
        ({"op": "growth", "lag": 1}, [1.0, 0.0, 2.0], 1, "earlier value"),
        ({"op": "growth", "lag": 2}, [0.0, 1.0, 2.0], 0, "earlier value"),
    ],
)
def test_a_value_outside_the_domain_is_an_input_error_naming_series_and_period(obj, x, bad, words):
    err = _refusal(Chain([obj]), x, series="gdp", periods=QUARTERS[: len(x)])

    assert (err.series, err.period) == ("gdp", QUARTERS[bad])
    assert "'gdp'" in str(err)
    assert QUARTERS[bad] in str(err)
    assert words in str(err)
    assert obj["op"] in str(err)


@pytest.mark.core
def test_growth_accepts_a_zero_that_is_no_value_s_base():
    assert chain({"op": "growth", "lag": 1}).forward([1.0, 2.0, 0.0]).tolist() == [1.0, -1.0]


@pytest.mark.core
def test_without_periods_the_error_names_the_position():
    err = _refusal(chain({"op": "log"}), [1.0, 2.0, -1.0], series="gdp")

    assert (err.series, err.period) == ("gdp", None)
    assert "position 2" in str(err)
    assert "'gdp'" in str(err)


@pytest.mark.core
def test_an_error_inside_a_chain_names_the_period_of_the_level():
    # diff gives [1, 0, 1] on the last three periods; log refuses the 0, at the third period.
    err = _refusal(
        chain({"op": "diff", "lag": 1}, {"op": "log"}),
        [1.0, 2.0, 2.0, 3.0],
        series="x",
        periods=QUARTERS[:4],
    )

    assert err.period == QUARTERS[2]
    assert "log" in str(err)


@pytest.mark.core
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_non_finite_input_is_an_input_error(value):
    err = _refusal(chain({"op": "diff", "lag": 1}), [1.0, value], series="x", periods=QUARTERS[:2])

    assert (err.series, err.period) == ("x", QUARTERS[1])
    assert "a value is not finite" in str(err)


@pytest.mark.core
def test_a_result_that_overflows_is_an_input_error():
    err = _refusal(
        chain({"op": "diff", "lag": 1}), [-1e308, 1e308], series="x", periods=QUARTERS[:2]
    )

    assert err.period == QUARTERS[1]
    assert "diff gives a value that is not finite" in str(err)


@pytest.mark.core
def test_an_inverse_that_overflows_is_an_input_error():
    with pytest.raises(
        InputError, match="the inverse of log gives a level that is not fin"
    ) as info:
        chain({"op": "log"}).inverse([1.0, 800.0], series="x", periods=QUARTERS[:2])

    assert info.value.period == QUARTERS[1]


@pytest.mark.core
def test_the_inverse_of_box_cox_refuses_a_value_with_no_level():
    # (x**0.5 - 1) / 0.5 is at least -2, so -2.5 is no value's transform.
    with pytest.raises(InputError, match="boxcox") as info:
        op(op="boxcox", lmbda=0.5).inverse(
            [1.0, -2.5], [], series="y", periods=["2020Q1", "2020Q2"]
        )

    assert (info.value.series, info.value.period) == ("y", "2020Q2")


@pytest.mark.core
def test_an_anchor_too_short_is_an_input_error_naming_what_is_needed():
    c = chain({"op": "log"}, {"op": "diff", "lag": 1}, {"op": "diff", "lag": 4})

    with pytest.raises(InputError, match="5 anchor values") as info:
        c.inverse([0.1], [1.0, 2.0, 3.0], series="y", periods=QUARTERS[:4])

    assert (info.value.series, info.value.period) == ("y", QUARTERS[3])


@pytest.mark.core
def test_an_anchor_outside_the_domain_names_its_period():
    c = chain({"op": "log"}, {"op": "diff", "lag": 1})

    with pytest.raises(InputError, match="greater than 0") as info:
        c.inverse([0.1], [-1.0], series="y", periods=QUARTERS[:2])

    assert info.value.period == QUARTERS[0]


@pytest.mark.core
def test_a_non_finite_anchor_or_value_to_invert_is_an_input_error():
    c = chain({"op": "diff", "lag": 1})

    with pytest.raises(InputError, match="an anchor value is not finite") as info:
        c.inverse([1.0], [math.nan], series="y", periods=QUARTERS[:2])
    assert info.value.period == QUARTERS[0]
    with pytest.raises(InputError, match="a value to invert is not finite") as info:
        c.inverse([1.0, math.inf], [1.0], series="y", periods=QUARTERS[:3])
    assert info.value.period == QUARTERS[2]


@pytest.mark.core
def test_periods_must_label_every_value():
    with pytest.raises(InputError, match="periods"):
        chain({"op": "log"}).forward([1.0, 2.0], periods=QUARTERS[:3])
    with pytest.raises(InputError, match="periods"):
        chain({"op": "diff", "lag": 1}).inverse([1.0], [1.0], periods=QUARTERS[:1])


@pytest.mark.core
@pytest.mark.parametrize(
    ("x", "why"),
    [(["a", "b"], "is not an array of numbers (found dtype <U1)"),
     ([1.0, None], "is not an array of numbers (found dtype object)"),
     (3.0, "is a single number, not a series"),
     ([[1.0], [2.0, 3.0]], "is not an array of numbers: its rows differ in length"),
     ([1 + 2j], "is not an array of numbers (found dtype complex128)")],
)  # fmt: skip
def test_input_that_is_not_a_numeric_series_is_an_input_error_naming_it_issue_80(x, why):
    with pytest.raises(InputError) as caught:
        chain({"op": "log"}).forward(x, series="x")

    assert str(caught.value) == f"series 'x' {why}"
    assert (caught.value.series, caught.value.period) == ("x", None)


@pytest.mark.core
def test_every_refusal_of_an_inverse_before_its_values_names_the_series_issue_80():
    d = chain({"op": "diff", "lag": 1})
    for call in (
        lambda: d.inverse(["a"], [1.0], series="x"),
        lambda: d.inverse([1.0], ["a"], series="x"),
        lambda: d.inverse([1.0], [[1.0], [2.0]], series="x"),
        lambda: d.inverse([1.0], [1.0], series="x", periods=QUARTERS[:1]),
        lambda: d.forward([1.0, 2.0], series="x", periods=QUARTERS[:3]),
        lambda: d.forward([1.0, 2.0], lag=-1, series="x"),
    ):
        with pytest.raises(InputError) as caught:
            call()
        assert (caught.value.series, caught.value.period) == ("x", None)


@pytest.mark.core
def test_the_anchor_is_one_series():
    with pytest.raises(InputError, match="anchor"):
        chain({"op": "diff", "lag": 1}).inverse([1.0], [[1.0], [2.0]])


@pytest.mark.core
def test_an_unnamed_series_is_called_the_series():
    err = _refusal(chain({"op": "log"}), [-1.0])

    assert err.series is None
    assert "the series" in str(err)


# --- the objects (core) -------------------------------------------------------------------


@pytest.mark.core
def test_an_operation_is_a_read_only_mapping_equal_to_its_object_in_the_file():
    o = op(op="diff", lag=2)

    assert o == {"op": "diff", "lag": 2}
    assert dict(o) == {"op": "diff", "lag": 2}
    assert list(o) == ["op", "lag"]
    assert op(op="log") == {"op": "log"}
    assert op(op="boxcox", lmbda=0.5)["lmbda"] == 0.5
    with pytest.raises(TypeError, match="object does not support item assignment"):
        o["lag"] = 3
    with pytest.raises(KeyError, match=r"^'period'$"):
        o["period"]
    with pytest.raises(AttributeError, match=r"^an operation is immutable; 'lag' cannot be set$"):
        o.lag = 3
    with pytest.raises(
        AttributeError, match=r"^an operation is immutable; 'op' cannot be deleted$"
    ):
        del o.op


@pytest.mark.core
def test_the_base_class_is_not_an_operation_by_itself():
    with pytest.raises(TypeError, match="from_dict"):
        Operation()


@pytest.mark.core
def test_an_integral_float_parameter_is_an_integer():
    o = op(op="diff", lag=2.0)

    assert o["lag"] == 2
    assert isinstance(o["lag"], int)
    assert isinstance(op(op="boxcox", lmbda=1)["lmbda"], float)


@pytest.mark.core
def test_operations_hash_compare_pickle_and_copy():
    ops = [op(op="diff", lag=1), op(op="diff", lag=2), op(op="log"), op(op="boxcox", lmbda=0.0)]

    assert len(set(ops)) == 4
    assert op(op="boxcox", lmbda=-0.0) == op(op="boxcox", lmbda=0.0)
    assert hash(op(op="boxcox", lmbda=-0.0)) == hash(op(op="boxcox", lmbda=0.0))
    for o in ops:
        assert pickle.loads(pickle.dumps(o)) == o
        assert copy.deepcopy(o) == o
        assert type(pickle.loads(pickle.dumps(o))) is type(o)


# Mutation testing (Stage 11) found the cases below unasserted: the mapping's length, equality
# of operations that share a name or parameters, the messages, and `Operation.forward` passing
# the series and periods on.


@pytest.mark.core
@pytest.mark.parametrize(
    "obj",
    [{"op": "log"}, {"op": "diff", "lag": 2}, {"op": "seasonal_diff", "period": 4},
     {"op": "boxcox", "lmbda": 0.5}],
    ids=lambda obj: obj["op"],
)  # fmt: skip
def test_an_operation_has_as_many_keys_as_its_object(obj):
    assert len(op(**obj)) == len(obj) == len(list(op(**obj)))


@pytest.mark.core
def test_operations_differ_by_name_and_by_parameter():
    assert op(op="diff", lag=1) != op(op="diff", lag=2)
    assert op(op="diff", lag=1) != op(op="growth", lag=1)
    assert op(op="diff", lag=4) != op(op="seasonal_diff", period=4)
    assert op(op="diff", lag=1) == op(op="diff", lag=1)


@pytest.mark.core
def test_setting_or_deleting_an_attribute_names_it():
    o = op(op="diff", lag=2)
    with pytest.raises(AttributeError, match="an operation is immutable; 'lag' cannot be set"):
        o.lag = 3
    with pytest.raises(AttributeError, match="an operation is immutable; 'op' cannot be deleted"):
        del o.op


@pytest.mark.core
@pytest.mark.parametrize(
    ("obj", "x", "message"),
    [
        (
            {"op": "log"},
            [1.0, -1.0],
            "log is not defined for -1.0 in series 'y' at 2000Q2: values must be greater than 0",
        ),
        (
            {"op": "growth", "lag": 1},
            [0.0, 1.0],
            "growth is not defined for 0.0 in series 'y' at 2000Q1: "
            "the earlier value must not be 0",
        ),
        ({"op": "diff", "lag": 1}, [1.0, math.nan], "a value is not finite (nan) in series 'y' at 2000Q2"),
    ],
    ids=["a domain", "growth's domain", "no rule"],
)  # fmt: skip
def test_an_operations_forward_names_the_series_and_period_it_is_given(obj, x, message):
    with pytest.raises(InputError) as info:
        op(**obj).forward(x, series="y", periods=QUARTERS[: len(x)])

    assert str(info.value) == message
    assert (info.value.series, info.value.period) == ("y", message.split(" at ")[1][:6])


@pytest.mark.core
def test_without_a_series_or_periods_the_error_names_the_series_and_the_position():
    with pytest.raises(InputError) as info:
        op(op="log").forward([1.0, -1.0])

    assert str(info.value) == (
        "log is not defined for -1.0 in the series at position 1: values must be greater than 0"
    )
    assert (info.value.series, info.value.period) == (None, None)


@pytest.mark.core
def test_an_anchor_too_short_for_no_values_names_the_position_after_the_labels():
    # Periods label the anchor, then the values; with no values, the missing level is past them.
    with pytest.raises(InputError, match="at position 1") as info:
        op(op="diff", lag=2).inverse([], [1.0], series="y", periods=QUARTERS[:1])

    assert (info.value.series, info.value.period) == ("y", None)


@pytest.mark.core
def test_a_chain_is_a_tuple_of_operations():
    c = Chain([{"op": "log"}, op(op="diff", lag=1)])

    assert isinstance(c, tuple)
    assert all(isinstance(o, Operation) for o in c)
    assert c == ({"op": "log"}, {"op": "diff", "lag": 1})
    assert isinstance(c[1:], Chain)
    assert c[1:] == ({"op": "diff", "lag": 1},)
    assert pickle.loads(pickle.dumps(c)) == c
    assert type(pickle.loads(pickle.dumps(c))) is Chain
    assert hash(c) == hash(Chain(c))


@pytest.mark.core
@pytest.mark.parametrize(
    ("obj", "pointer"),
    [
        ({"op": "diff", "lag": 0}, "/lag"),
        ({"op": "diff"}, "/lag"),
        ({"op": "diff", "lag": 1.5}, "/lag"),
        ({"op": "diff", "lag": True}, "/lag"),
        ({"op": "seasonal_diff", "lag": 4}, "/lag"),
        ({"op": "log", "lag": 1}, "/lag"),
        ({"op": "boxcox"}, "/lmbda"),
        ({"op": "boxcox", "lmbda": math.nan}, "/lmbda"),
        ({"op": "boxcox", "lmbda": math.inf}, "/lmbda"),
        ({"op": "boxcox", "lmbda": 0.5, "bound": 2.0}, "/bound"),
        ({"op": "square"}, "/op"),
        ({"lag": 1}, "/op"),
    ],
)
def test_an_invalid_operation_is_refused_at_its_pointer(obj, pointer):
    with pytest.raises(ValidationError) as info:
        Operation.from_dict(obj)
    assert pointer in [p for p, _ in info.value.problems]

    with pytest.raises(ValidationError) as info:
        Chain([{"op": "log"}, obj])
    assert f"/1{pointer}" in [p for p, _ in info.value.problems]


@pytest.mark.core
@pytest.mark.parametrize("value", [None, "log", 3, [("op", "log")]])
def test_an_operation_is_a_mapping(value):
    with pytest.raises(ValidationError) as caught:
        Chain([value])

    assert caught.value.problems == (("/0", "an operation is an object with an 'op'"),)


@pytest.mark.core
@pytest.mark.parametrize("value", ["log", b"log", {"op": "log"}])
def test_a_chain_is_an_array_not_a_string_or_one_operation(value):
    with pytest.raises(ValidationError, match="array of operations"):
        Chain(value)


@pytest.mark.core
def test_a_chain_is_built_from_a_loaded_models_spec_and_goes_back_into_one():
    spec = {
        "kind": "linear",
        "target": {"series": "y", "chain": Chain([{"op": "log"}, {"op": "diff", "lag": 1}])},
        "terms": [
            {"name": "const", "type": "const", "estimate": 0.1},
            {
                "name": "x",
                "type": "series",
                "series": "x",
                "chain": Chain([{"op": "growth", "lag": 4}]),
                "lag": 1,
                "estimate": 0.2,
            },
        ],
        "uncertainty": {
            "covariance": {"type": "nonrobust", "matrix": [[0.01, 0.0], [0.0, 0.04]]},
            "dist": "normal",
        },
        "time": {"frequency": "Q", "anchoring": {"rule": "none"}, "correction": "closed_form"},
    }
    state = {"origin": "2020Q4", "gap": 0.0, "anchor": {"y": [1.0], "x": [1.0] * 5}}
    m = dm.Model("m", spec, state)

    stored = m.to_dict()["spec"]["target"]["chain"]
    assert stored == [{"op": "log"}, {"op": "diff", "lag": 1}]
    assert type(stored[0]) is dict
    assert Chain(m.spec["target"]["chain"]) == spec["target"]["chain"]
    assert Chain(m.spec["terms"][1]["chain"]).consumed == 4


@pytest.mark.core
def test_the_transform_objects_are_exported():
    for name in ("Chain", "Operation"):
        assert name in dm.__all__
        assert getattr(dm, name).__name__ == name


# --- the text form and parse_chain (core) ------------------------------------------------

# Design §6's table: the object and its text form.
TEXT_FORMS = [
    ({"op": "diff", "lag": 4}, "diff(lag=4)"),
    ({"op": "seasonal_diff", "period": 12}, "seasonal_diff(period=12)"),
    ({"op": "log"}, "log"),
    ({"op": "logdiff", "lag": 1}, "logdiff(lag=1)"),
    ({"op": "growth", "lag": 4}, "growth(lag=4)"),
    ({"op": "logit"}, "logit"),
    ({"op": "boxcox", "lmbda": 0.5}, "boxcox(lmbda=0.5)"),
    ({"op": "boxcox", "lmbda": -1.25e-05}, "boxcox(lmbda=-1.25e-05)"),
    ({"op": "boxcox", "lmbda": 0.0}, "boxcox(lmbda=0.0)"),
]


@pytest.mark.core
@pytest.mark.parametrize(("obj", "text"), TEXT_FORMS, ids=[t for _, t in TEXT_FORMS])
def test_parse_chain_of_each_text_form_gives_the_object_and_printing_it_gives_the_text(obj, text):
    (o,) = dm.parse_chain(text)

    assert o == obj
    assert str(o) == text
    assert str(Operation.from_dict(obj)) == text


@pytest.mark.core
def test_a_chains_text_is_its_operations_joined_by_commas():
    c = dm.parse_chain("log, diff(lag=1), seasonal_diff(period=4)")

    assert isinstance(c, Chain)
    assert c == ({"op": "log"}, {"op": "diff", "lag": 1}, {"op": "seasonal_diff", "period": 4})
    assert str(c) == "log, diff(lag=1), seasonal_diff(period=4)"
    assert dm.parse_chain(str(c)) == c


@pytest.mark.core
def test_the_empty_chains_text_is_empty():
    assert dm.parse_chain("") == Chain() == ()
    assert dm.parse_chain("  ") == Chain()
    assert str(Chain()) == ""


@pytest.mark.core
@pytest.mark.parametrize(
    ("text", "printed"),
    [
        (" log ,diff( lag = 4 ) ", "log, diff(lag=4)"),
        ("diff", "diff(lag=1)"),
        ("diff()", "diff(lag=1)"),
        ("logdiff, growth", "logdiff(lag=1), growth(lag=1)"),
        ("diff(lag=4.0)", "diff(lag=4)"),
        ("diff(lag=1e0)", "diff(lag=1)"),
        ("boxcox(lmbda=1)", "boxcox(lmbda=1.0)"),
        ("boxcox(lmbda=+.5)", "boxcox(lmbda=0.5)"),
        ("boxcox(lmbda=0.5, bound=2.0)", "boxcox(lmbda=0.5)"),
        ("boxcox(bound=1, lmbda=-2)", "boxcox(lmbda=-2.0)"),
    ],
)
def test_parse_chain_reads_dazflows_grammar_and_prints_the_resolved_form(text, printed):
    assert str(dm.parse_chain(text)) == printed


@pytest.mark.core
@pytest.mark.parametrize(
    ("text", "pointer", "words"),
    [
        ("square", "/0/op", "not an operation"),
        ("log, sqrt(lag=1)", "/1/op", "not an operation"),
        ("seasonal_diff", "/0/period", "frequency"),
        ("seasonal_diff(period=None)", "/0/period", "frequency"),
        ("boxcox", "/0/lmbda", "estimate"),
        ("boxcox(lmbda=null)", "/0/lmbda", "estimate"),
        ("diff(lag=0)", "/0/lag", "minimum"),
        ("diff(lag=-1)", "/0/lag", "minimum"),
        ("diff(lag=1.5)", "/0/lag", "integer"),
        ("diff(lag=None)", "/0/lag", "integer"),
        ("seasonal_diff(period=0)", "/0/period", "minimum"),
        ("boxcox(lmbda=nan)", "/0/lmbda", "not a number"),
        ("boxcox(lmbda=inf)", "/0/lmbda", "not a number"),
        ("boxcox(lmbda=1e400)", "/0/lmbda", "finite"),
        ("diff(lag=1_0)", "/0/lag", "not a number"),
        ("diff(lag=one)", "/0/lag", "not a number"),
        ("diff(lag=1, lag=2)", "/0/lag", "twice"),
        ("log(lag=1)", "/0/lag", "takes no parameter"),
        ("diff(lags=1)", "/0/lags", "takes lag"),
        ("diff(bound=1)", "/0/bound", "takes lag"),
        ("boxcox(lmbda=0.5, bound=0)", "/0/bound", "positive"),
        ("boxcox(lmbda=0.5, bound=x)", "/0/bound", "positive"),
        ("diff(lag)", "/0", "name=value"),
        ("diff(lag=1,)", "/0", "name=value"),
        ("diff lag=1", "/0", "name(param=value"),
        ("log, , diff", "/1", "empty"),
        ("log,", "/1", "empty"),
        ("diff(lag=1", "", "parentheses"),
        ("diff(lag=1))", "", "parentheses"),
        ("diff((lag=1))", "", "parentheses"),
        ("diff((lag=1)", "", "parentheses"),
    ],
)
def test_parse_chain_refuses_text_by_the_pointer_of_the_operation(text, pointer, words):
    with pytest.raises(ValidationError) as info:
        dm.parse_chain(text)

    assert [p for p, _ in info.value.problems] == [pointer]
    assert words in info.value.problems[0][1]


@pytest.mark.core
def test_parse_chain_reports_every_problem_at_once():
    with pytest.raises(ValidationError) as info:
        dm.parse_chain("diff(lag=0), square, boxcox")

    assert [p for p, _ in info.value.problems] == ["/0/lag", "/1/op", "/2/lmbda"]
    assert "'diff(lag=0)'" in info.value.problems[0][1]


@pytest.mark.core
@pytest.mark.parametrize("value", [None, ["log"], b"log", 3])
def test_parse_chain_takes_a_string(value):
    with pytest.raises(TypeError, match="string"):
        dm.parse_chain(value)


@pytest.mark.core
def test_a_chains_repr_rebuilds_it():
    c = dm.parse_chain("log, diff(lag=2), boxcox(lmbda=0.1)")

    assert repr(c) == "parse_chain('log, diff(lag=2), boxcox(lmbda=0.1)')"
    assert eval(repr(c), {"parse_chain": dm.parse_chain}) == c
    assert repr(c[0]) == "<Operation log>"


@pytest.mark.core
def test_parse_chain_is_exported():
    assert "parse_chain" in dm.__all__


# --- against dazflow ----------------------------------------------------------------------


def _dazflow():
    import pandas as pd
    from dazflow import transforms

    return pd, transforms


def _transform_error():
    from dazflow.core.errors import TransformError

    return TransformError


def _series(pd, values, start=0, name="s"):
    index = pd.period_range("2000Q1", periods=400, freq="Q")[start : start + len(values)]
    return pd.Series(np.asarray(values, dtype=float), index=index, name=name)


def _theirs_forward(c, x, lag=0):
    pd, transforms = _dazflow()
    out = transforms.forward(_series(pd, x), [str(o) for o in c])[0] if c else _series(pd, x)
    return out.shift(lag).to_numpy()[c.consumed + lag :]


def _theirs_inverse(c, y, anchor):
    if not c:  # dazflow's inverse raises on an empty chain (a zip(strict=True) in _base.py)
        return np.asarray(y, dtype=float)
    pd, transforms = _dazflow()
    history = _series(pd, anchor)
    with np.errstate(over="ignore"):  # dazflow passes an overflow on, with NumPy's warning
        return transforms.inverse(
            _series(pd, y, start=len(anchor)), [str(o) for o in c], history
        ).to_numpy()


@pytest.mark.oracle("dazflow", "pandas")
def test_an_inverse_dazflow_lets_overflow_is_refused():
    """The case the full profile's hypothesis 6.100 found on the lowest dependencies (Stage 5).

    log(0.9375) is negative, so growth turns the anchor into -25.96 and its inverse
    multiplies the level by -24.96 each period: exp of 1003.6 overflows. `dazflow` passes
    the inf on with NumPy's overflow warning; `dazmodel` refuses it (design §6).
    """
    c = dm.parse_chain("log, growth(lag=1), diff(lag=1)")

    theirs = _theirs_inverse(c, [0.0, 0.0], [0.9375, 5.0])

    assert np.isinf(theirs[-1])
    with pytest.raises(InputError, match="not finite") as info:
        c.inverse([0.0, 0.0], [0.9375, 5.0], series="s", periods=QUARTERS[:4])
    assert info.value.period == QUARTERS[3]


@pytest.mark.oracle("dazflow", "pandas")
@pytest.mark.parametrize("lmbda", [0.0, 5e-324, 0.99e-12, -0.99e-12, 1e-12, 1.01e-12, -1.01e-12])
def test_box_cox_equals_dazflow_at_and_around_its_small_lambda_threshold(lmbda):
    c = chain({"op": "boxcox", "lmbda": lmbda})
    x = [0.5, 2.0, 30.0, 1e6]

    np.testing.assert_array_equal(c.forward(x), _theirs_forward(c, x))
    y = c.forward(x)
    np.testing.assert_array_equal(c.inverse(y), _theirs_inverse(c, y, []))


@pytest.mark.oracle("dazflow", "pandas")
def test_consumed_equals_dazflows():
    _, transforms = _dazflow()
    c = chain(
        {"op": "log"},
        {"op": "diff", "lag": 2},
        {"op": "seasonal_diff", "period": 4},
        {"op": "growth", "lag": 3},
        {"op": "logdiff", "lag": 1},
    )

    assert c.consumed == transforms.consumed([str(o) for o in c]) == 10


@pytest.mark.oracle("dazflow", "pandas")
def test_seasonal_diff_of_period_one_is_accepted_where_dazflow_refuses_it():
    """A deliberate difference (design §6): the schema allows period 1, which is diff(lag=1)."""
    _, transforms = _dazflow()
    x = [1.0, 4.0, 9.0]

    with pytest.raises(Exception, match="greater than or equal to 2"):
        transforms.parse("seasonal_diff(period=1)")
    assert (
        chain({"op": "seasonal_diff", "period": 1}).forward(x).tolist()
        == chain({"op": "diff", "lag": 1}).forward(x).tolist()
    )


_EPS = np.finfo(float).eps


def _forward_error(o, a, e, z):
    """Bound on the error of z = o.forward(a), from a's error bound `e` and the rounding.

    First order, from each operation's derivative, with two to four roundings of
    eps for each elementary function the formula evaluates.
    """
    k = o.consumed
    now, before = (a[k:], a[: len(a) - k]) if k else (a, a)
    e_now, e_before = (e[k:], e[: len(e) - k]) if k else (e, e)
    op = o["op"]
    if op in ("diff", "seasonal_diff"):
        return e_now + e_before + _EPS * np.abs(z)
    if op == "log":
        return e / a + 2 * _EPS * (1 + np.abs(z))
    if op == "logdiff":
        logs = np.abs(np.log(now)) + np.abs(np.log(before))
        return e_now / now + e_before / before + 2 * _EPS * (1 + logs + np.abs(z))
    if op == "growth":
        q = now / before
        return (e_now + np.abs(q) * e_before) / np.abs(before) + 2 * _EPS * (np.abs(q) + 1)
    if op == "logit":
        return e / (a * (1 - a)) + 4 * _EPS * (1 + np.abs(z))
    lmbda = o["lmbda"]  # boxcox
    return a ** (lmbda - 1) * e + 4 * _EPS * (a**lmbda * np.abs(np.log(a)) + np.abs(z) + 1)


def _inverse_error(o, a, e, h, b):
    """Bound on the error of the last `h` values of `a` that o.inverse recovers.

    `e` bounds the error of `a` as the forward computed it (the anchor's part is
    the same values, computed from the anchor's levels alone), and `b` that of
    the h values o.inverse is given.
    """
    k, n, z = o.consumed, len(a), Chain([o]).forward(a)[-h:]
    now = a[n - h :]
    op = o["op"]
    if op == "log":
        return now * (b + 2 * _EPS)
    if op == "logit":
        return now * (1 - now) * b + 4 * _EPS * now
    if op == "boxcox":
        lmbda = o["lmbda"]
        return now ** (1 - lmbda) * (b + 4 * _EPS * np.abs(z)) + 4 * _EPS * now * (
            np.abs(np.log(now)) + 1
        )
    out = e.copy()
    for j, t in enumerate(range(n - h, n)):
        prior = out[t - k]
        if op in ("diff", "seasonal_diff"):
            out[t] = prior + b[j] + _EPS * abs(a[t])
        elif op == "logdiff":
            out[t] = math.exp(z[j]) * prior + abs(a[t]) * (b[j] + 4 * _EPS * (1 + abs(z[j])))
        else:  # growth
            out[t] = abs(1 + z[j]) * prior + abs(a[t - k]) * (b[j] + 2 * _EPS * (1 + abs(z[j])))
            out[t] += _EPS * abs(a[t])
    return out[n - h :]


def _round_trip_error(c, levels, horizon):
    """A bound on |c.inverse(c.forward(levels)[-horizon:], anchor) - levels[-horizon:]|.

    The round trip is exact in real arithmetic; in binary64 every value each
    operation stores, forward and back, is rounded, and an operation amplifies the
    error of its input by its derivative. This follows that error through the
    chain, value by value: through the forward on every series an operation reads
    (its input, the series after the operations before it), then back through the
    inverses on the last `horizon` values. A growth whose denominator is small
    against the value it divides, or a difference that cancels, makes the bound
    large, whichever operation made the small value.
    """
    series = [np.asarray(levels, dtype=float)]
    errors = [np.zeros(len(levels))]
    for o in c:
        z = Chain([o]).forward(series[-1])
        errors.append(_forward_error(o, series[-1], errors[-1], z))
        series.append(z)
    b = errors[-1][len(errors[-1]) - horizon :]
    for o, a, e in reversed(list(zip(c, series, errors, strict=False))):
        b = _inverse_error(o, a, e, horizon, b)
    return b


def _well_conditioned(c, levels, horizon=None, *, rtol=1e-8):
    """True when the round trip's error bound is within the property's tolerance."""
    levels = np.asarray(levels, dtype=float)
    horizon = len(levels) - c.consumed if horizon is None else horizon
    x = np.abs(levels[len(levels) - horizon :])
    tolerance = rtol * x + rtol * max(1.0, np.abs(levels).max())
    with np.errstate(all="ignore"):
        bound = _round_trip_error(c, levels, horizon)
    return bool(np.all(bound <= tolerance))


@pytest.mark.core
def test_a_cancelled_growth_denominator_is_ill_conditioned():
    """The case the full run's hypothesis 6.100 found (after Stage 4): not a transform bug.

    diff(lag=3) turns 99.99999999999999 and 100 into 1.42e-14, growth divides by it
    (7.0e15), and the round trip gives 3.0 for the level 2.0. The round-trip
    property therefore leaves such cases out.
    """
    c = dm.parse_chain("diff(lag=3), growth(lag=3), seasonal_diff(period=2)")
    levels = [99.99999999999999, 2.0, 1.0, 100.0, 1.0, 3.0, 1.0, 1.0, 2.0]
    y = c.forward(levels)

    assert not _well_conditioned(c, levels)
    assert y[-1] > 1e15
    assert _well_conditioned(c, [9.0, 2.0, 1.0, 100.0, 1.0, 3.0, 1.0, 1.0, 2.0])


@pytest.mark.core
def test_a_small_growth_denominator_made_by_a_log_is_ill_conditioned_14():
    """The case the full run's hypothesis 6.100 found after Stage 11 (#14): not a transform bug."""
    c = dm.parse_chain("log, growth(lag=2), diff(lag=1)")
    levels = [0.9999895095825195, 0.5, 0.5, 0.9999895095825195, 1.0, 0.5]
    back = c.inverse(c.forward(levels)[-3:], levels[:-3])

    assert abs(back[-1] - 0.5) > 1e-8 * 0.5
    assert not _well_conditioned(c, levels)


if hypothesis is not None:
    from hypothesis import assume, example, given
    from hypothesis import strategies as st

    _lags = st.integers(1, 4)
    _operations = st.one_of(
        _lags.map(lambda k: op(op="diff", lag=k)),
        # dazflow refuses period 1, which design §6 accepts (tested above)
        st.integers(2, 6).map(lambda s: op(op="seasonal_diff", period=s)),
        st.just(op(op="log")),
        _lags.map(lambda k: op(op="logdiff", lag=k)),
        _lags.map(lambda k: op(op="growth", lag=k)),
        st.just(op(op="logit")),
        st.one_of(st.floats(-2, 2), st.sampled_from([0.0, 1e-13, -1e-13, 1.0])).map(
            lambda lm: op(op="boxcox", lmbda=lm)
        ),
    )
    _chains = st.lists(_operations, max_size=3).map(Chain)

    def _floats(lo, hi):
        return st.floats(lo, hi, allow_nan=False, allow_infinity=False)

    # Values each operation's forward accepts, and model-scale values its inverse turns into
    # finite levels, as for a model's prediction.
    _DOMAIN = {
        "diff": (_floats(-1e6, 1e6), _floats(-1e3, 1e3)),
        "seasonal_diff": (_floats(-1e6, 1e6), _floats(-1e3, 1e3)),
        "log": (_floats(1e-3, 1e6), _floats(-20, 20)),
        "logdiff": (_floats(1e-3, 1e6), _floats(-1, 1)),
        "growth": (_floats(-1e6, 1e6).filter(lambda v: abs(v) > 1e-3), _floats(-0.9, 2)),
        "logit": (_floats(1e-6, 1 - 1e-6), _floats(-20, 20)),
        "boxcox": (_floats(1e-3, 1e6), _floats(-0.4, 0.4)),
    }

    @st.composite
    def _one_operation_and_data(draw):
        o = draw(_operations)
        levels, model_scale = _DOMAIN[o["op"]]
        x = draw(st.lists(levels, max_size=30))
        anchor = draw(st.lists(levels, min_size=o.consumed, max_size=o.consumed))
        y = draw(st.lists(model_scale, max_size=12))
        return o, x, anchor, y

    @pytest.mark.oracle("dazflow", "pandas")
    @given(_one_operation_and_data())
    def test_forward_of_every_operation_equals_dazflows(case):
        o, x, _, _ = case
        c = Chain([o])

        np.testing.assert_allclose(c.forward(x), _theirs_forward(c, x), rtol=1e-12, atol=1e-12)

    @pytest.mark.oracle("dazflow", "pandas")
    @given(_one_operation_and_data())
    def test_inverse_of_every_operation_equals_dazflows(case):
        o, _, anchor, y = case
        c = Chain([o])
        theirs = _theirs_inverse(c, y, anchor)
        assume(np.isfinite(theirs).all())

        np.testing.assert_allclose(c.inverse(y, anchor), theirs, rtol=1e-12, atol=1e-12)

    # Level series of three shapes: increasing in (0, 1), positive, and of either sign.
    _levels = st.one_of(
        st.lists(_floats(1e-3, 0.05), min_size=1, max_size=24).map(
            lambda d: (0.01 + np.cumsum(d) / (1 + 0.05 * len(d))).tolist()
        ),
        st.lists(_floats(0.5, 100), min_size=1, max_size=24),
        st.lists(_floats(-100, 100).filter(lambda v: abs(v) > 1e-2), min_size=1, max_size=24),
    )

    @pytest.mark.oracle("dazflow", "pandas")
    @given(_chains, _levels, st.integers(0, 3))
    def test_forward_of_every_chain_and_lag_equals_dazflows_or_both_refuse(c, x, lag):
        try:
            theirs = _theirs_forward(c, x, lag)
        except _transform_error() as err:
            with pytest.raises(InputError) as info:
                c.forward(x, lag=lag, series="s", periods=QUARTERS[: len(x)])
            assert info.value.period == err.period
            return
        assume(np.isfinite(theirs).all())  # dazflow passes an overflow through (design §6)

        ours = c.forward(x, lag=lag)
        np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-12)

    @pytest.mark.oracle("dazflow", "pandas")
    @given(_chains, st.data())
    def test_inverse_of_every_chain_equals_dazflows_or_both_refuse(c, data):
        anchor = data.draw(_levels.filter(lambda v: len(v) >= c.consumed))[-c.consumed :]
        anchor = anchor if c.consumed else []
        y = data.draw(st.lists(_floats(-0.3, 0.3), min_size=1, max_size=8))
        periods = QUARTERS[: len(anchor) + len(y)]
        try:
            theirs = _theirs_inverse(c, y, anchor)
        except _transform_error() as err:
            with pytest.raises(InputError) as info:
                c.inverse(y, anchor, series="s", periods=periods)
            if info.value.period != err.period:
                # On purpose (design §6, #69): an anchor level outside the domain of the
                # operation that continues from it is refused at its own period, before
                # dazflow meets what it leads to in a later operation.
                assert info.value.period in periods[: len(anchor)]
                assert " is not defined for " in str(info.value)
            return
        assume(np.isfinite(theirs).all())  # an overflow: test_an_inverse_dazflow_lets_overflow_...

        try:
            ours = c.inverse(y, anchor, series="s", periods=periods)
        except InputError as err:
            # On purpose (design §6, #69): an anchor level outside the domain of the operation
            # that continues from it is refused, where dazflow inverts it.
            assert err.period in periods[: len(anchor)] and " is not defined for " in str(err)
            return
        np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-12)

    @pytest.mark.core
    @given(_chains, _levels, st.integers(1, 8))
    # The full runs' falsifying cases, which the filter below must leave out (the two
    # ill_conditioned tests above).
    @example(
        c=dm.parse_chain("diff(lag=3), growth(lag=3), seasonal_diff(period=2)"),
        levels=[99.99999999999999, 2.0, 1.0, 100.0, 1.0, 3.0, 1.0, 1.0, 2.0],
        horizon=1,
    )
    @example(
        c=dm.parse_chain("log, growth(lag=2), diff(lag=1)"),
        levels=[0.9999895095825195, 0.5, 0.5, 0.9999895095825195, 1.0, 0.5],
        horizon=3,
    )
    # growth's anchor is [-1, 0, 0, 0], and one value ahead only the -1 is a denominator.
    @example(
        c=dm.parse_chain("diff(lag=2), growth(lag=4)"),
        levels=[2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        horizon=1,
    )
    def test_inverse_of_forward_returns_the_series_with_the_anchor(c, levels, horizon):
        assume(len(levels) > c.consumed)
        horizon = min(horizon, len(levels) - c.consumed)
        anchor, x = levels[:-horizon], levels[-horizon:]
        try:
            y = c.forward(levels)
        except InputError:
            assume(False)
        # Only well-conditioned cases: where binary64 rounding alone can move a level by
        # more than the tolerance (a small growth denominator, whichever operation made
        # it), no inverse can recover it (_round_trip_error).
        assume(_well_conditioned(c, levels, horizon))

        assert y.shape == (len(levels) - c.consumed,)
        back = c.inverse(y[-horizon:], anchor)
        np.testing.assert_allclose(back, x, rtol=1e-8, atol=1e-8 * max(1.0, np.abs(levels).max()))

    @pytest.mark.core
    @given(_chains)
    def test_printing_a_chain_then_parsing_it_gives_the_chain(c):
        assert dm.parse_chain(str(c)) == c
        assert str(dm.parse_chain(str(c))) == str(c)

    @pytest.mark.oracle("dazflow", "pandas")
    @given(_operations)
    def test_dazflow_reads_the_text_form_as_the_same_operation(o):
        _, transforms = _dazflow()
        spec = transforms.parse(str(o))

        assert spec.key == o["op"]
        assert {k: v for k, v in spec.params.items() if k != "bound"} == {
            k: o[k] for k in o if k != "op"
        }
        if o["op"] == "boxcox":  # dazflow also prints the bound of an estimate (design §6)
            assert str(spec) == f"{str(o)[:-1]}, bound=2.0)"
        else:
            assert str(spec) == str(o)
        assert dm.parse_chain(str(spec)) == (o,)

    @pytest.mark.oracle("jsonschema")
    @given(
        st.dictionaries(
            st.sampled_from(["op", "lag", "period", "lmbda", "bound"]),
            st.one_of(
                st.sampled_from(["diff", "seasonal_diff", "log", "logdiff", "growth", "logit"]),
                st.sampled_from(["boxcox", "square"]),
                st.integers(-1, 3),
                _floats(-2, 2),
                st.booleans(),
            ),
        )
    )
    def test_an_operation_is_accepted_exactly_when_jsonschema_accepts_it(obj):
        import jsonschema

        from dazmodel._schema import SCHEMA

        schema = {"$schema": SCHEMA["$schema"], "$defs": SCHEMA["$defs"]}
        schema["$ref"] = "#/$defs/operation"
        valid = jsonschema.Draft202012Validator(schema).is_valid(obj)
        try:
            Operation.from_dict(obj)
        except ValidationError:
            assert not valid
        else:
            assert valid

    @pytest.mark.oracle("dazflow", "pandas")
    @given(
        st.sampled_from(["log", "logdiff", "boxcox", "logit", "growth"]),
        st.lists(st.sampled_from([-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]), min_size=1, max_size=20),
    )
    def test_the_first_value_outside_a_domain_is_dazflows(name, x):
        params = {"logdiff": {"lag": 1}, "growth": {"lag": 2}, "boxcox": {"lmbda": 0.5}}
        c = Chain([{"op": name, **params.get(name, {})}])
        try:
            _theirs_forward(c, x)
        except _transform_error() as err:
            with pytest.raises(InputError) as info:
                c.forward(x, series="s", periods=QUARTERS[: len(x)])
            assert (info.value.series, info.value.period) == ("s", err.period)
        else:  # accepted by both: the same values (#49 item 14)
            theirs = _theirs_forward(c, x)
            ours = c.forward(x, series="s", periods=QUARTERS[: len(x)])
            np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-15)


# --- every problem and its message (mutation testing, Stage 11) --------------------------------


@pytest.mark.core
@pytest.mark.parametrize(
    ("text", "problems"),
    [
        ("log,,diff", [("/1", "an empty operation: two commas in a row, or one at an end")]),
        ("1x", [("/0", "in '1x': not of the form name or name(param=value, ...), e.g. diff(lag=4)")]),
        ("cube", [("/0/op", "in 'cube': 'cube' is not an operation; the operations are diff, "
                   "seasonal_diff, log, logdiff, growth, logit, boxcox")]),
        ("diff(oops, lag=x)", [("/0", "in 'diff(oops, lag=x)': the parameter 'oops' is not name=value"),
                               ("/0/lag", "in 'diff(oops, lag=x)': 'x' is not a number; lag is an integer")]),
        ("diff(lag=1, lag=2, foo=3)", [("/0/lag", "in 'diff(lag=1, lag=2, foo=3)': 'lag' is given twice"),
                                       ("/0/foo", "in 'diff(lag=1, lag=2, foo=3)': diff takes lag, not 'foo'")]),
        ("log(a=1, b=2)", [("/0/a", "in 'log(a=1, b=2)': log takes no parameter"),
                           ("/0/b", "in 'log(a=1, b=2)': log takes no parameter")]),
        ("seasonal_diff(period=None, lag=2)", [
            ("/0/lag", "in 'seasonal_diff(period=None, lag=2)': seasonal_diff takes period, not 'lag'"),
            ("/0/period", "in 'seasonal_diff(period=None, lag=2)': seasonal_diff needs its period, which "
             "dazmodel does not read from a frequency: write seasonal_diff(period=4) for quarterly "
             "data, 12 for monthly")]),
        ("diff(lag=x, foo=1)", [("/0/lag", "in 'diff(lag=x, foo=1)': 'x' is not a number; lag is an integer"),
                                ("/0/foo", "in 'diff(lag=x, foo=1)': diff takes lag, not 'foo'")]),
        ("boxcox(lmbda=x)", [("/0/lmbda", "in 'boxcox(lmbda=x)': 'x' is not a number; lmbda is a number")]),
    ],
)  # fmt: skip
def test_parse_chain_reports_every_problem_of_a_text_with_its_message(text, problems):
    with pytest.raises(ValidationError) as caught:
        parse_chain(text)

    assert list(caught.value.problems) == problems


def _message(call):
    with pytest.raises((InputError, TypeError, KeyError, ValidationError)) as caught:
        call()
    return str(caught.value)


LOG = {"op": "log"}
D1 = {"op": "diff", "lag": 1}


@pytest.mark.core
@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: chain(LOG).forward([[1.0], [1.0, 2.0]]),
         "the series is not an array of numbers: its rows differ in length"),
        (lambda: chain(LOG).forward(["a", "b"]), "the series is not an array of numbers (found dtype <U1)"),
        (lambda: chain(LOG).forward(3.0), "the series is a single number, not a series"),
        (lambda: chain(LOG).forward([1.0, 2.0], periods=QUARTERS[:3]),
         "3 periods given for 2 values; periods label the values of the series"),
        (lambda: chain(LOG).inverse([[1.0], [1.0, 2.0]]),
         "the values to invert is not an array of numbers: its rows differ in length"),
        (lambda: chain(LOG).inverse([1.0], ["a"]), "the anchor is not an array of numbers (found dtype <U1)"),
        (lambda: chain(LOG).inverse([1.0], [[1.0]]), "the anchor is one series of levels, oldest first"),
        (lambda: chain(LOG).inverse([1.0], [], periods=QUARTERS[:3]),
         "3 periods given for 1 values; periods label the anchor, then the values"),
        (lambda: chain(D1).inverse([1.0], [math.nan], series="y", periods=QUARTERS[:2]),
         "an anchor value is not finite (nan) in series 'y' at 2000Q1"),
        (lambda: chain(D1).inverse([math.inf], [1.0], series="y", periods=QUARTERS[:2]),
         "a value to invert is not finite (inf) in series 'y' at 2000Q2"),
        (lambda: chain({"op": "diff", "lag": 2}, D1).inverse([1.0], [1.0, 2.0], series="y", periods=QUARTERS[:3]),
         "the chain 'diff(lag=2), diff(lag=1)' needs 3 anchor values, and 2 were given, before the value "
         "in series 'y' at 2000Q3"),
        (lambda: chain({"op": "logit"}).forward([0.5, 1.0], series="y", periods=QUARTERS[:2]),
         "logit is not defined for 1.0 in series 'y' at 2000Q2: values must be between 0 and 1, both excluded"),
        (lambda: Operation(), "build an operation with Operation.from_dict or parse_chain"),
        (lambda: Operation.from_dict(3, "/2"), "/2: an operation is an object with an 'op'"),
        (lambda: op(op="log")["lag"], "'lag'"),
        (lambda: parse_chain(3), "parse_chain takes a string, not a int"),
    ],
)  # fmt: skip
def test_each_refusal_of_a_chain_or_operation_says_what_is_wrong(call, message):
    assert _message(call) == message


@pytest.mark.core
@pytest.mark.parametrize(("lmbda", "y"), [(0.5, -2.0), (1.0, -1.5), (1.0, -1.0), (-0.5, 2.0)])
def test_the_inverse_of_box_cox_is_not_defined_where_lmbda_times_the_value_plus_one_is_not_positive(
    lmbda, y
):
    # At lmbda * y + 1 = 0 the level would be 0, outside the transform's domain: refused there,
    # not reached as a level that is not finite.
    with pytest.raises(InputError) as caught:
        op(op="boxcox", lmbda=lmbda).inverse([y], [], series="y", periods=QUARTERS[:1])

    assert str(caught.value) == (
        f"the inverse of boxcox is not defined for {y!r} in series 'y' at 2000Q1: "
        f"{lmbda!r} * value + 1 must be greater than 0"
    )


@pytest.mark.core
def test_an_error_after_two_lagged_operations_names_the_period_of_its_level():
    # diff twice gives [1, -1, -1, 2] for levels 2..5; log refuses the first -1, at level 3.
    err = _refusal(
        chain(D1, D1, LOG), [1.0, 2.0, 4.0, 5.0, 5.0, 7.0], series="y", periods=QUARTERS[:6]
    )

    assert err.period == QUARTERS[3]


@pytest.mark.core
def test_an_anchor_outside_a_later_operations_domain_names_the_period_of_its_level():
    # Only the last two anchor levels are read; their diff, -0.5, is the log's input at level 3.
    c = chain(D1, LOG, D1)

    with pytest.raises(InputError, match=r"log is not defined for -0\.5") as caught:
        c.inverse([0.1], [5.0, 9.0, 2.0, 1.5], series="y", periods=QUARTERS[:5])

    assert caught.value.period == QUARTERS[3]


# --- each operation's anchor in its domain, the last one's included (#69) ---------------------

# Chains design §6 and §8.4 give as the same computation, each pair written both ways.
EQUIVALENT = [
    ("logdiff(lag=1)", "log, diff(lag=1)"),
    ("logdiff(lag=2)", "log, diff(lag=2)"),
    ("logdiff(lag=1), diff(lag=1)", "log, diff(lag=1), diff(lag=1)"),
    ("diff(lag=1), logdiff(lag=1)", "diff(lag=1), log, diff(lag=1)"),
    ("seasonal_diff(period=4)", "diff(lag=4)"),
    ("boxcox(lmbda=0.0), diff(lag=1)", "log, diff(lag=1)"),
]
# Anchor levels on both sides of each domain edge: log's 0, and a diff's none.
EDGES = [-2.0, -5e-324, 0.0, 5e-324, 1e-300, 0.5, 2.0]


def _outcome(text: str, y, anchor):
    try:
        return parse_chain(text).inverse(
            y, anchor, series="y", periods=QUARTERS[: len(anchor) + len(y)]
        )
    except InputError as err:
        return (err.series, err.period)


@pytest.mark.core
@pytest.mark.parametrize(("one", "other"), EQUIVALENT, ids=[a for a, _ in EQUIVALENT])
def test_equivalent_chains_invert_alike_on_every_side_of_a_domain_edge_issue_69(one, other):
    need = parse_chain(one).consumed
    assert parse_chain(other).consumed == need
    y = [0.1, -0.05, 0.2]
    for position in range(need):
        for edge in EDGES:
            anchor = [1.5] * need
            anchor[position] = edge
            a, b = _outcome(one, y, anchor), _outcome(other, y, anchor)
            if isinstance(a, tuple) or isinstance(b, tuple):
                assert a == b, (anchor, a, b)
            else:
                # exp(log b + v) against b exp(v): log b near -700 carries 1e-13 of rounding
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-320, err_msg=str(anchor))


@pytest.mark.core
def test_logdiff_refuses_an_anchor_outside_its_domain_as_log_diff_does_issue_69():
    with pytest.raises(InputError) as caught:
        parse_chain("logdiff").inverse([0.1], [-2.0], series="y", periods=["2025", "2026"])

    assert (caught.value.series, caught.value.period) == ("y", "2025")
    assert str(caught.value) == (
        "logdiff is not defined for -2.0 in series 'y' at 2025: values must be greater than 0"
    )


@pytest.mark.core
@pytest.mark.parametrize(
    ("text", "anchor", "period"),
    [
        ("growth(lag=1)", [0.0], "2024"),
        ("growth(lag=2)", [1.0, 0.0], "2024"),
        ("growth(lag=2)", [0.0, 1.0], "2023"),
        ("growth(lag=1), diff(lag=1)", [1.0, 0.0], "2024"),  # growth's base, past diff's
        ("growth(lag=1), diff(lag=1)", [0.0, 1.0], "2023"),
    ],
)
def test_growth_refuses_a_zero_anchor_wherever_it_is_in_the_chain_issue_69(text, anchor, period):
    periods = [str(2025 - len(anchor) + i) for i in range(len(anchor) + 2)]

    with pytest.raises(InputError) as caught:
        parse_chain(text).inverse([0.1, 0.2], anchor, series="y", periods=periods)

    assert (caught.value.series, caught.value.period) == ("y", period)
    # Mutation testing (third review, #76): the rule's text was only searched for.
    assert str(caught.value) == (
        f"growth is not defined for 0.0 in series 'y' at {period}: the earlier value must not be 0"
    )


@pytest.mark.core
def test_growth_refuses_a_zero_anchor_only_if_a_value_is_divided_by_it():
    c, anchor = parse_chain("growth(lag=3)"), [2.0, 4.0, 0.0]

    np.testing.assert_allclose(c.inverse([0.5], anchor), [3.0])
    np.testing.assert_allclose(c.inverse([[0.5, 0.25], [0.0, 1.0]], anchor), [[3, 5], [2, 8]])
    for horizon in (3, 4):
        with pytest.raises(InputError, match=r"growth is not defined for 0\.0") as caught:
            c.inverse([0.5] * horizon, anchor, periods=[str(2023 + i) for i in range(3 + horizon)])
        assert caught.value.period == "2025"


@pytest.mark.core
def test_a_growth_target_anchored_at_zero_is_refused_by_predict_issue_69():
    spec = {
        "kind": "linear",
        "target": {"series": "y", "chain": [{"op": "growth", "lag": 1}]},
        "terms": [{"name": "const", "type": "const", "estimate": 0.1}],
        "uncertainty": {
            "covariance": {"type": "nonrobust", "matrix": [[0.0]]},
            "dist": "normal",
            "residual_sd": 0.1,
        },
        "time": {
            "frequency": "Y",
            "anchoring": {"rule": "none"},
            "correction": "simulation",
            "draws": 100,
            "seed": 1,
        },
    }
    model = dm.Model("g", spec, {"origin": "2025", "gap": 0.0, "anchor": {"y": [0.0]}})

    with pytest.raises(InputError) as caught:
        model.predict({"s": {"x": [0.0, 0.0, 0.0]}}, levels=())

    assert (caught.value.series, caught.value.period) == ("y", "2025")
