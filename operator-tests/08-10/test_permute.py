import numpy as np
import pytest
import torch
from common import random_tensor_shape, run_case


def case_parameters():
    parameters = [
        {"shapes": [(2,)], "params": {"dims": [0]}},
        {"shapes": [(2, 3)], "params": {"dims": [1, 0]}},
        {"shapes": [(2, 3, 4)], "params": {"dims": [2, 0, 1]}},
        {"shapes": [(1, 5, 3, 9)], "params": {"dims": [3, 1, 0, 2]}},
        {"shapes": [(8, 123, 135, 5)], "params": {"dims": [1, 3, 2, 0]}},
        {"shapes": [(8, 12, 128, 64)], "params": {"dims": [1, 0, 2, 3]}},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return torch.permute(x, self.dims)


def test_permute(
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
    dims = params["dims"]
    data = gen_input_data(shapes, dtype=data_type, low=1, high=10)

    model = TestMod(dims)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_permute_random(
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
    shape = random_tensor_shape(min_rank=2)
    dims = np.random.permutation(len(shape)).tolist()
    while dims == list(range(len(shape))):
        dims = np.random.permutation(len(shape)).tolist()
    param = {"shapes": [shape], "params": {"dims": dims}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, low=-5, high=5, dtype=data_type)

    model = TestMod(params["dims"])
    run_case(model, data, compare=compare, compilearg=compilearg)
