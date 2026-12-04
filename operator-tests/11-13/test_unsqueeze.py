#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import numpy as np
import pytest
import torch
from common import random_tensor_shape, run_case


def case_parameters():
    parameters = [
        {"shapes": [(5,)], "params": {"dim": 0}},
        {
            "shapes": [(3, 3)],
            "params": {"dim": 1},
        },
        {"shapes": [(3, 4)], "params": {"dim": -1}},
        {"shapes": [(1, 3, 224, 224)], "params": {"dim": 1}},
        {"shapes": [(1, 3, 224, 224)], "params": {"dim": -1}},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, dim=0):
        super(TestMod, self).__init__()
        self.dim = dim

    def forward(self, x):
        return torch.unsqueeze(x, self.dim)


def test_unsqueeze(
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

    model = TestMod(dim)

    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_unsqueeze_random(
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
    dim = int(np.random.randint(-len(shape) - 1, len(shape) + 1))
    param = {"shapes": [shape], "params": {"dim": dim}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(params["dim"])
    run_case(model, data, compare=compare, compilearg=compilearg)
