import numpy as np
import pytest
import torch
from common import run_case
from mltc.utilities.ops.random_common import RandomCommon


def case_parameters():
    parameters = [
        {"shapes": [(224, 224)], "params": {"y": 1}},
    ]
    return parameters


class TestMod(torch.nn.Module):
    def __init__(self, y):
        super().__init__()
        self.y = y

    def forward(self, x):
        return torch.ops.aten.__and__.Scalar(x, self.y)


def test_and_scalar(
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
    data = gen_input_data(shapes, low=0, high=10, dtype="int32")

    model = TestMod(**params)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_and_scalar_random(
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
    scalar = int(np.random.randint(-128, 129))
    shapes, params = get_default_param({"shapes": [shape], "params": {"y": scalar}})
    data = gen_input_data(shapes, low=-128, high=128, dtype="int32")

    model = TestMod(**params)
    run_case(model, data, compare=compare)
