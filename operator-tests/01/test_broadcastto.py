# #!/usr/bin/env python3
# # -*- coding:utf-8 -*-

import numpy as np
import pytest
import torch
from common import run_case
from mltc.utilities.ops.random_common import RandomCommon


def case_parameters():
    parameters = [
        {"shapes": [(3, 1)], "params": {"shape": [(3, 3)]}},
        {"shapes": [(1,)], "params": {"shape": [(5,)]}},
        {"shapes": [(3, 1)], "params": {"shape": [(3, 4)]}},
        {"shapes": [(1, 3, 1)], "params": {"shape": [(5, 3, 4)]}},
        {"shapes": [(1, 1, 1, 1)], "params": {"shape": [(2, 3, 4, 5)]}},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, shape):
        super(TestMod, self).__init__()
        self.shape = shape

    def forward(self, x):
        return torch.broadcast_to(x, size=self.shape)


def test_broadcastto(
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
    shape = params["shape"][0]
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(shape)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_broadcastto_random(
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
    input_shape, output_shape = RandomCommon.random_broadcast_to_shape(maxdims=np.random.randint(2, 6))
    param = {"shapes": [input_shape], "params": {"shape": [output_shape]}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(params["shape"][0])
    run_case(model, data, compare=compare)
