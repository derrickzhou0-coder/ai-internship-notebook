import numpy as np
import pytest
import torch
from common import run_case
from mltc.utilities.ops.random_common import RandomCommon


def random_binary_shapes():
    output_shape = RandomCommon.random_shape(ndim=np.random.randint(1, 6), maxsize=64 ** 3)
    rhs_shape = tuple(size if np.random.randint(0, 2) else 1 for size in output_shape)
    shapes = [output_shape, rhs_shape]
    if np.random.randint(0, 2):
        shapes.reverse()
    return shapes


def case_parameters():
    parameters = [
        {"shapes": [(1, 3, 5, 7, 10), (1, 3, 5, 7, 10)]},
        {"shapes": [(1, 128, 11, 11), (1, 128, 11, 11)]},
        {"shapes": [(1, 3, 224), (1, 3, 224)]},
        {"shapes": [(1, 224, 224), (1, 1, 1)]},
        {"shapes": [(3, 1, 4), (1, 3, 1)]},
        {"shapes": [(224, 224), (1, 1)]},
        {"shapes": [(1,), (1,)]},
        {"shapes": [(2, 3, 4, 5, 6), (1, 3, 1, 5, 1)]},
    ]
    return parameters


# gen the nn module
class AtenBitwiseXorOp(torch.nn.Module):
    def forward(self, x, y):
        return torch.bitwise_xor(x, y)  # AtenBitwiseXorOp


def test_bitwisexor(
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

    model = AtenBitwiseXorOp()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_bitwisexor_random(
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
    data = gen_input_data(shapes, low=-128, high=128, dtype="int32")

    model = AtenBitwiseXorOp()
    run_case(model, data, compare=compare)
