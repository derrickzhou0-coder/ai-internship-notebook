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
            "shapes": [(5,)],
        },
        {
            "shapes": [(32, 32)],
        },
        {
            "shapes": [(2, 5, 3)],
        },
        {
            "shapes": [(8, 32, 16, 5)],
        },
        {
            "shapes": [(1, 12, 32, 16)],
        },
        {
            "shapes": [(2, 3, 5, 7, 10)],
        },
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self):
        super(TestMod, self).__init__()

    def forward(self, x):
        return torch.sqrt(x)


def test_sqrt(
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

    data = gen_input_data(shapes, low=1, high=2048, dtype=data_type)

    model = TestMod()

    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_sqrt_random(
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
    shape = RandomCommon.random_shape(
        ndim=np.random.randint(1, 6),
    )
    shapes, params = get_default_param({"shapes": [shape]})
    data = gen_input_data(shapes, low=0.1, high=100, dtype=data_type)

    model = TestMod()
    run_case(model, data, compare=compare)
