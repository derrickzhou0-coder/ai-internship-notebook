# #!/usr/bin/env python3
# # -*- coding:utf-8 -*-

import numpy as np
import pytest
import torch
from common import random_tensor_shape, run_case


def case_parameters():
    parameters = [
        {"shapes": [(4, 4)], "params": {"offset": 0, "dim1": -2, "dim2": -1}},
        {"shapes": [(2, 3, 4)], "params": {"offset": 0, "dim1": 1, "dim2": 2}},
        {"shapes": [(1, 3, 5, 6)], "params": {"offset": 0, "dim1": -1, "dim2": -2}},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, offset=0, dim1=-2, dim2=-1):
        super(TestMod, self).__init__()
        self.offset = offset
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return torch.diagonal(x, self.offset, self.dim1, self.dim2)


def test_diagonal(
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
    offset = params["offset"]
    dim1 = params["dim1"]
    dim2 = params["dim2"]

    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(offset, dim1, dim2)

    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_diagonal_random(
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
    dim1, dim2 = np.random.choice(len(shape), size=2, replace=False).tolist()
    min_offset = -min(shape[dim1] - 1, 2)
    max_offset = min(shape[dim2] - 1, 2)
    offset = int(np.random.randint(min_offset, max_offset + 1))
    param = {
        "shapes": [shape],
        "params": {"offset": offset, "dim1": dim1, "dim2": dim2},
    }
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(params["offset"], params["dim1"], params["dim2"])
    run_case(model, data, compare=compare, compilearg=compilearg)
