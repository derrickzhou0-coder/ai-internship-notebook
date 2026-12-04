#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import numpy as np
import pytest
import torch
from common import random_tensor_shape, run_case


def case_parameters():
    parameters = [
        {"shapes": [(3, 3)], "params": {"dim": 0, "start": 0, "length": 2}},
        {"shapes": [(3, 4, 5)], "params": {"dim": 0, "start": 1, "length": 2}},
        {"shapes": [(3, 4, 5)], "params": {"dim": 1, "start": 0, "length": 3}},
        {"shapes": [(3, 4, 5)], "params": {"dim": 2, "start": 2, "length": 2}},
        {"shapes": [(2, 3, 4, 5)], "params": {"dim": 3, "start": 1, "length": 3}},
        {"shapes": [(1, 10)], "params": {"dim": 1, "start": 5, "length": 5}},
        {"shapes": [(6,)], "params": {"dim": 0, "start": 2, "length": 3}},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, dim=0, start=0, length=2):
        super(TestMod, self).__init__()
        self.dim = dim
        self.start = start
        self.length = length

    def forward(self, x):
        return torch.narrow(x, self.dim, self.start, self.length)


def test_slicetensor(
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
    start = params["start"]
    length = params["length"]

    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(dim, start, length)

    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_slicetensor_random(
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
    candidate_dims = [dim for dim, size in enumerate(shape) if size > 1]
    dim = int(np.random.choice(candidate_dims))
    dim_size = shape[dim]
    while True:
        start = int(np.random.randint(0, dim_size))
        length = int(np.random.randint(1, dim_size - start + 1))
        if start != 0 or length != dim_size:
            break
    param = {
        "shapes": [shape],
        "params": {"dim": dim, "start": start, "length": length},
    }
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(params["dim"], params["start"], params["length"])
    run_case(model, data, compare=compare, compilearg=compilearg)
