import numpy as np
import pytest
import torch

from common import run_case
from mltc.utilities.ops.random_common import RandomCommon


def case_parameters():
    parameters = [
        {"shapes": [(1,)]},
        {"shapes": [(7,)]},
        {"shapes": [(4, 12)]},
        {"shapes": [(8, 128, 1)]},
        {"shapes": [(1, 56, 56, 64)]},
    ]
    return parameters


class TestMod(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.ops.aten.logical_not(x)


def test_logical_not(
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

    # Generate zeros and ones so both logical_not outcomes are covered.
    data = gen_input_data(shapes, low=0, high=2, dtype="int32")

    model = TestMod()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_logical_not_random(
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
    param = {"shapes": [shape]}
    shapes, params = get_default_param(param)

    data = gen_input_data(shapes, low=0, high=2, dtype="int32")

    model = TestMod()
    run_case(model, data, compare=compare)
