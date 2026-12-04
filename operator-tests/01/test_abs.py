import numpy as np
import pytest
import torch
from common import run_case
from mltc.utilities.ops.random_common import RandomCommon


def case_parameters():
    parameters = [
        {"shapes": [(1, 3, 5, 7, 10)]},
        {"shapes": [(1, 128, 11, 11)]},
        {"shapes": [(1, 224, 224, 3)]},
        {"shapes": [(1, 224, 224)]},
        {"shapes": [(224, 224)]},
        {"shapes": [(1,)]},
        {"shapes": [(3,)]},
        {"shapes": [(1, 3, 1)]},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.abs(x)


def test_abs(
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
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_abs_random(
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
        maxsize=64 ** 3,
    )
    param = {"shapes": [shape]}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, low=-5, high=5, dtype=data_type)

    model = TestMod()
    run_case(model, data, compare=compare)
