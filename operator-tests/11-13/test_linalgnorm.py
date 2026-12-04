import numpy as np
import pytest
import torch
from common import random_axis, random_tensor_shape, run_case


def case_parameters():
    parameters = [
        {"shapes": [(1, 3, 5, 7)], "params": {"ord": 1, "dim": 1, "keepdim": False}},
        {"shapes": [(128, 11, 11)], "params": {"ord": 3, "dim": 2, "keepdim": False}},
        {"shapes": [(1, 224, 224, 3)], "params": {"ord": 1, "dim": 1, "keepdim": True}},
        {"shapes": [(1, 224, 224)], "params": {"ord": 2, "dim": 1, "keepdim": True}},
        {"shapes": [(224, 224)], "params": {"ord": 1, "dim": 1, "keepdim": True}},
    ]
    return parameters


# gen the nn module
class LinalgnormModule(torch.nn.Module):
    def __init__(self, ord, dim, keepdim):
        super(LinalgnormModule, self).__init__()
        self.ord = ord
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        return torch.linalg.norm(x, ord=self.ord, dim=self.dim, keepdim=self.keepdim)  # LinalgnormModule


def test_linalgnorm(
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
    ord = params["ord"]
    dim = params["dim"]
    keepdim = params["keepdim"]
    data = gen_input_data(shapes, dtype=data_type)

    model = LinalgnormModule(ord, dim, keepdim)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_linalgnorm_random(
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
    param = {
        "shapes": [shape],
        "params": {
            "ord": int(np.random.choice([1, 2, 3])),
            "dim": random_axis(shape, require_size_gt_one=True),
            "keepdim": True if len(shape) == 1 else bool(np.random.randint(0, 2)),
        },
    }
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, low=-2, high=2, dtype=data_type)

    model = LinalgnormModule(**params)
    run_case(model, data, compare=compare, compilearg=compilearg)
