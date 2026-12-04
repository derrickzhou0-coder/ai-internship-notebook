import pytest
import torch
from common import random_reshape_shapes, run_case


def case_parameters():
    parameters = [
        {
            "shapes": [(2, 32)],
            "params": {"new_shape": [32, 2]},
        },
        {
            "shapes": [(2, 5, 3)],
            "params": {"new_shape": [5, 3, 2]},
        },
        {
            "shapes": [(8, 123, 135, 5)],
            "params": {"new_shape": [8, 135, 123, 5]},
        },
        {
            "shapes": [(8, 12, 128, 64)],
            "params": {"new_shape": [-1, 128, 64]},
        },
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        return torch.ops.aten.reshape(x, self.new_shape)


def test_reshape(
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
    new_shape = params["new_shape"]
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(new_shape)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_reshape_random(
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
    input_shape, new_shape = random_reshape_shapes()
    param = {"shapes": [input_shape], "params": {"new_shape": new_shape}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, dtype=data_type)

    model = TestMod(params["new_shape"])
    run_case(model, data, compare=compare, compilearg=compilearg)
