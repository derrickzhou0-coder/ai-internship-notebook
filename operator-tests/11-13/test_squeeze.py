import numpy as np
import pytest
import torch
from common import random_tensor_shape, run_case


def case_parameters():
    parameters = [
        {"shapes": [(2, 1, 2, 1, 2)], "params": {"dim": 1}},
        {"shapes": [(2, 1, 2, 1, 2)], "params": {"dim": [1, 2, 3]}},
        {"shapes": [(15, 128, 1, 11)], "params": {"dim": 2}},
        {"shapes": [(1, 224, 224, 3)], "params": {"dim": 0}},
        {"shapes": [(15, 1, 224)], "params": {"dim": 1}},
        {"shapes": [(224, 224, 1)], "params": {"dim": [0, 1, 2]}},
    ]
    return parameters


# gen the nn module
class SqueezeModule(torch.nn.Module):
    def __init__(self, dim):
        super(SqueezeModule, self).__init__()
        self.dim = dim

    def forward(self, x):
        return torch.squeeze(x, dim=self.dim)  # SqueezeModule


def test_squeeze(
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
    dim = params["dim"]
    data = gen_input_data(shapes, dtype=data_type)

    model = SqueezeModule(dim)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_squeeze_random(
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
    shape = list(random_tensor_shape(min_rank=2))
    dim = int(np.random.randint(0, len(shape)))
    shape[dim] = 1
    if np.random.randint(0, 2):
        dim -= len(shape)
    param = {"shapes": [tuple(shape)], "params": {"dim": dim}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, dtype=data_type)

    model = SqueezeModule(params["dim"])
    run_case(model, data, compare=compare, compilearg=compilearg)
