import pytest
import torch
from common import random_binary_shapes, run_case


def case_parameters():
    parameters = [
        {"shapes": [(1, 3, 5, 7, 10), (1, 3, 5, 7, 10)]},
        {"shapes": [(2, 128, 11, 11), (2, 128, 11, 11)]},
        {"shapes": [(2, 224, 224, 3), (2, 224, 224, 3)]},
        {"shapes": [(2, 224, 224), (2, 224, 224)]},
        {"shapes": [(224, 224), (1, 1)]},
        {"shapes": [(1,), (1,)]},
    ]
    return parameters


# gen the nn module
class DivOp(torch.nn.Module):
    def forward(self, x, y):
        return torch.div(x, y)  # DivOp


def test_div(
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
    data = gen_input_data(shapes, low=0.01, dtype=data_type)

    model = DivOp()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_div_random(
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
    shapes, params = get_default_param({"shapes": random_binary_shapes()})
    numerator = gen_input_data(shapes[:1], low=-10, high=10, dtype=data_type)
    denominator = gen_input_data(shapes[1:], low=0.5, high=10, dtype=data_type)
    data = numerator + denominator

    model = DivOp()
    run_case(model, data, compare=compare, compilearg=compilearg)
