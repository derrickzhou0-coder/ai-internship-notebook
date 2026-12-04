import pytest
import torch
from common import random_axis, random_tensor_shape, run_case


def case_parameters():
    parameters = [
        {"shapes": [(224, 224)], "params": {"dim": 1}},
    ]
    return parameters


class TestMod(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.ops.aten.cumsum(x, self.dim)


def test_cumsum(
    parameters, get_default_param, gen_input_data, gen_result_data, compilearg, arch, tmpdir, compare, data_type
):
    shapes, params = get_default_param(parameters)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(**params)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_cumsum_random(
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
    shape = random_tensor_shape()
    dim = random_axis(shape, require_size_gt_one=True, allow_negative=False)
    param = {"shapes": [shape], "params": {"dim": dim}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, low=-1, high=1, dtype=data_type)

    model = TestMod(**params)
    run_case(model, data, compare=compare, compilearg=compilearg)
