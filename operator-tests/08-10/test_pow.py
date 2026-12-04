import pytest
import torch
from common import random_binary_shapes, run_case
import numpy as np


def case_parameters():
    parameters = [
        {"shapes": [(8, 123, 135, 5), (8, 123, 135, 5)], "params": {"exp": 2}},
        {"shapes": [(8,), (8,)], "params": {"exp": 1}},
        {"shapes": [(1,), (1,)], "params": {"exp": -2}},
        {
            "shapes": [
                (
                    2,
                    3,
                ),
                (
                    2,
                    3,
                ),
            ],
            "params": {"exp": 0.5},
        },
        {
            "shapes": [
                (
                    2,
                    3,
                    4,
                ),
                (
                    2,
                    3,
                    4,
                ),
            ],
            "params": {"exp": 2},
        },
        {"shapes": [(1, 123, 135, 5), (1, 123, 135, 5)], "params": {"exp": 2}},
    ]
    return parameters


# gen the nn module
class PowOp(torch.nn.Module):
    def forward(self, x, y):
        return torch.pow(x, y)  # AtenOnesOp


def test_pow(
    parameters,
    get_default_param,
    gen_input_data,
    gen_result_data,
    compilearg,
    arch,
    tmpdir,
    compare,
    data_type,
):
    shapes, params = get_default_param(parameters)
    exp_val = params["exp"]
    data = gen_input_data(shapes[:-1], low=0.01, dtype=data_type)
    data = *data, np.full(shapes[-1], exp_val, dtype=data_type)
    model = PowOp()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_pow_random(
    parameters,
    get_default_param,
    gen_input_data,
    gen_result_data,
    compilearg,
    arch,
    tmpdir,
    compare,
    data_type,
):
    shapes, params = get_default_param({"shapes": random_binary_shapes()})
    base = gen_input_data(shapes[:1], low=0.5, high=4, dtype=data_type)
    exponent = gen_input_data(shapes[1:], low=-2, high=2, dtype=data_type)
    data = base + exponent

    model = PowOp()
    run_case(model, data, compare=compare, compilearg=compilearg)
