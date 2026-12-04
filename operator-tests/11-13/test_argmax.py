import numpy as np
import pytest
import torch
from common import random_axis, random_tensor_shape, run_case


def case_parameters():
    parameters = [
        {
            "shapes": [(3, 5, 7, 10)],
            "params": {"dim": 0, "keepdim": 1},
        },
        {
            "shapes": [(128, 11, 11)],
            "params": {"dim": 1, "keepdim": 1},
        },
        {
            "shapes": [(224, 224, 3)],
            "params": {"dim": 2, "keepdim": 1},
        },
        {
            "shapes": [(1, 224, 224)],
            "params": {"dim": -1, "keepdim": 1},
        },
        {
            "shapes": [(1, 224)],
            "params": {"dim": 0, "keepdim": 1},
        },
        {"shapes": [(1456,)], "params": {"dim": 0, "keepdim": 1}},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, dim, keepdim):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        return torch.ops.aten.argmax(x, self.dim, self.keepdim)


def test_argmax(
    parameters, get_default_param, gen_input_data, gen_result_data, compilearg, arch, tmpdir, compare, data_type
):
    shapes, params = get_default_param(parameters)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(**params)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_argmax_random(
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
    dim = random_axis(shape, require_size_gt_one=True)
    keepdim = True if len(shape) == 1 else bool(np.random.randint(0, 2))
    param = {"shapes": [shape], "params": {"dim": dim, "keepdim": keepdim}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, low=-5, high=5, dtype=data_type)

    model = TestMod(**params)
    run_case(model, data, compare=compare, compilearg=compilearg)
