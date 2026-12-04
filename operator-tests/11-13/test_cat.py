# #!/usr/bin/env python3
# # -*- coding:utf-8 -*-

import numpy as np
import pytest
import torch
from common import random_tensor_shape, run_case


def random_cat_shapes():
    """Generate two concat-compatible shapes and their concat axis."""
    base_shape = list(random_tensor_shape())
    axis = int(np.random.randint(0, len(base_shape)))
    lhs_shape = base_shape.copy()
    rhs_shape = base_shape.copy()
    lhs_shape[axis] = int(np.random.randint(1, base_shape[axis] + 1))
    rhs_shape[axis] = int(np.random.randint(1, base_shape[axis] + 1))
    return [tuple(lhs_shape), tuple(rhs_shape)], axis


def case_parameters():
    parameters = [
        {"shapes": [(3, 3), (3, 5)], "params": {"axis": 1}},
        {"shapes": [(1, 3), (1, 3)], "params": {"axis": 0}},
        {"shapes": [(2, 1), (3, 1)], "params": {"axis": 0}},
        {"shapes": [(1, 3), (1, 5)], "params": {"axis": 1}},
        {"shapes": [(2, 3, 4), (2, 3, 4)], "params": {"axis": 2}},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, axis):
        super(TestMod, self).__init__()
        self.axis = axis

    def forward(self, x, y):
        return torch.cat((x, y), axis=self.axis)


def test_cat(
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
    axis = params["axis"]
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(axis)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_cat_random(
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
    input_shapes, axis = random_cat_shapes()
    param = {"shapes": input_shapes, "params": {"axis": axis}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(params["axis"])
    run_case(model, data, compare=compare, compilearg=compilearg)
