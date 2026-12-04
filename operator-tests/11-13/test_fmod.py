import numpy as np
import pytest
import torch
from common import random_binary_shapes, run_case


def case_parameters():
    parameters = [
        {"shapes": [(5, 5), (5, 5)]},
        {"shapes": [(2, 3, 4), (2, 3, 4)]},
        {"shapes": [(2, 3), (1, 3)]},
        {"shapes": [(2, 3), (1,)]},
    ]
    return parameters


# gen the nn module
class FmodOp(torch.nn.Module):
    def forward(self, x, y):
        return torch.fmod(x, y)  # FmodOp


def test_fmod(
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
    data = gen_input_data(shapes, low=0.01, high=1000, dtype=data_type)
    data = (data[1] + 100, data[1])

    model = FmodOp()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_fmod_random(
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
    numerator, divisor = gen_input_data(shapes, low=-10, high=10, dtype=data_type)
    # Only division by zero is excluded; signs and exact divisions remain covered.
    data = (numerator, np.where(divisor == 0, 1, divisor))

    model = FmodOp()
    run_case(model, data, compare=compare, compilearg=compilearg)
