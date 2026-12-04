import numpy as np
import pytest
import torch
from common import random_binary_shapes, run_case


def case_parameters():
    parameters = [
        {
            "shapes": [(1, 3, 5, 7, 10), (1, 3, 5, 7, 10)],
        },
        {
            "shapes": [(2, 128, 11, 11), (1, 128, 11, 11)],
        },
        {
            "shapes": [(1, 224, 224, 3), (2, 224, 224, 3)],
        },
        {
            "shapes": [(1, 224, 224), (2, 224, 224)],
        },
        {
            "shapes": [(224, 224), (1, 1)],
        },
    ]
    return parameters


# gen the nn module
class greaterModule(torch.nn.Module):
    def __init__(self):
        super(greaterModule, self).__init__()

    def forward(self, x, y):
        return torch.gt(x, y).to(torch.float16)


def test_greater(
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

    model = greaterModule()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_greater_random(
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

    model = greaterModule()
    run_case(model, data, compare=compare, compilearg=compilearg)
