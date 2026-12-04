#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import pytest
import torch
from common import random_reshape_shapes, run_case


def case_parameters():
    parameters = [
        {
            "shapes": [(3, 4), (12)],
        },
        {
            "shapes": [(4, 4), (2, 8)],
        },
        {
            "shapes": [(1, 224, 224), (224, 224)],
        },
        {
            "shapes": [(2, 126, 230, 6), (10, 1, 756, 46)],
        },
        {
            "shapes": [(2, 3, 4, 5, 6), (2, -1)],
        },
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, shape):
        super(TestMod, self).__init__()
        self.shape = shape

    def forward(self, x):
        m = x.view(self.shape)
        return m


def test_view(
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
    data = gen_input_data(shapes[:-1], dtype=data_type)
    shape = shapes[1]

    model = TestMod(shape)

    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_view_random(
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
    input_shape, view_shape = random_reshape_shapes()
    shapes, params = get_default_param({"shapes": [input_shape, view_shape]})
    data = gen_input_data(shapes[:1], dtype=data_type)

    model = TestMod(shapes[1])
    run_case(model, data, compare=compare, compilearg=compilearg)
