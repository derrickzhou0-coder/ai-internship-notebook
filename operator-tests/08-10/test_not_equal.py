import numpy as np
import pytest
import torch
from common import random_binary_shapes, run_case


def case_parameters():
    parameters = [
        {
            "shapes": [(1,), (1,)],
        },
        {
            "shapes": [(5,), (5,)],
        },
        {
            "shapes": [(3, 4), (3, 4)],
        },
        {
            "shapes": [(1, 32, 32), (2, 32, 32)],
        },
        {
            "shapes": [(2, 32, 32), (1, 32, 32)],
        },
        {
            "shapes": [(1, 32, 32, 3), (2, 32, 32, 3)],
        },
        {
            "shapes": [(1, 3, 5, 7, 10), (1, 3, 5, 7, 10)],
        },
        {
            "shapes": [(32, 32), (1, 1)],
        },
    ]
    return parameters


# gen the nn module
class neModule(torch.nn.Module):
    def __init__(self):
        super(neModule, self).__init__()

    def forward(self, x, y):
        return torch.ne(x, y).to(torch.float16)


def test_not_equal(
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
    data = gen_input_data(shapes, dtype=data_type)

    model = neModule()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_not_equal_random(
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
    data = gen_input_data(shapes, low=-3, high=3, dtype=data_type)
    data = tuple(np.rint(value) for value in data)

    model = neModule()
    run_case(model, data, compare=compare, compilearg=compilearg)
