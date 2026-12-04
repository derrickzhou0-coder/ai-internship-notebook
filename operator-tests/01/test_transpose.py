#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import numpy as np
import pytest
import torch
from common import run_case
from mltc.utilities.ops.random_common import RandomCommon


def case_parameters():
    parameters = [
        {
            "shapes": [(3, 3)],
            "params": {"dim0": 0, "dim1": 1},
        },
        {"shapes": [(2, 4, 6)], "params": {"dim0": 0, "dim1": 1}},
        {"shapes": [(2, 4, 6)], "params": {"dim0": 1, "dim1": 2}},
        {"shapes": [(1, 3, 4, 5)], "params": {"dim0": 0, "dim1": 3}},
        {"shapes": [(2, 3, 4, 5, 6)], "params": {"dim0": -1, "dim1": -3}},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, dim0=0, dim1=1):
        super(TestMod, self).__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x):
        return torch.transpose(x, self.dim0, self.dim1)


def test_transpose(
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
    dim0 = params["dim0"]
    dim1 = params["dim1"]

    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(dim0, dim1)

    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_transpose_random(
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
    while True:
        shape = RandomCommon.random_shape(
            ndim=np.random.randint(2, 6),
            maxsize=64 ** 3,
        )
        non_singleton_dims = [axis for axis, size in enumerate(shape) if size > 1]
        if non_singleton_dims:
            break

    dim0 = int(np.random.choice(non_singleton_dims))
    dim1_candidates = [axis for axis in range(len(shape)) if axis != dim0]
    dim1 = int(np.random.choice(dim1_candidates))
    param = {
        "shapes": [shape],
        "params": {"dim0": dim0, "dim1": dim1},
    }
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(params["dim0"], params["dim1"])
    run_case(model, data, compare=compare)
