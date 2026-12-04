import numpy as np
import pytest
import torch
from common import run_case
from mltc.utilities.ops.random_common import RandomCommon


def case_parameters():
    parameters = [
        {"shapes": [(1,)]},
        {"shapes": [(5,)]},
        {"shapes": [(5,)]},
        {"shapes": [(2, 3)]},
        {"shapes": [(3, 1, 4)]},
        {"shapes": [(8, 123, 135, 5)]},
        {"shapes": [(8, 123, 135, 5)]},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.bitwise_not(x)


def test_op(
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
    data_type = "int32"
    shapes, params = get_default_param(parameters)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_bitwisenot_random(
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
    shape = RandomCommon.random_shape(ndim=np.random.randint(1, 6), maxsize=64 ** 3)
    shapes, params = get_default_param({"shapes": [shape]})
    data = gen_input_data(shapes, low=-128, high=128, dtype="int32")

    model = TestMod()
    run_case(model, data, compare=compare)
