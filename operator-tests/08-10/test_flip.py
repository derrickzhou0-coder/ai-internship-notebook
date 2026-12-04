#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import numpy as np
import pytest
import torch
from common import random_tensor_shape, run_case


def case_parameters():
    parameters = [
        {
            "shapes": [(2,)],
            "params": {"dims": [0]},
        },
        {
            "shapes": [(2, 3)],
            "params": {"dims": [0, 1]},
        },
        {
            "shapes": [(2, 3, 4)],
            "params": {"dims": [0, 1]},
        },
        {
            "shapes": [(1, 5, 3, 9)],
            "params": {"dims": [0, 1]},
        },
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, dims=[0, 1]):
        super(TestMod, self).__init__()
        self.dims = dims

    def forward(self, x):
        return torch.flip(x, dims=self.dims)


def test_flip(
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

    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(dims)

    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_flip_random(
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
    count = int(np.random.randint(1, len(shape) + 1))
    dims = np.random.choice(len(shape), size=count, replace=False).tolist()
    param = {"shapes": [shape], "params": {"dims": dims}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(params["dims"])
    run_case(model, data, compare=compare, compilearg=compilearg)
