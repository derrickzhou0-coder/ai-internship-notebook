import numpy as np
import pytest
import torch
from common import run_case
from mltc.utilities.ops.random_common import RandomCommon


def case_parameters():
    parameters = [
        {"shapes": [(3, 1), (1, 5)]},
        {"shapes": [(5, 6), (6, 8)]},
        {"shapes": [(3, 4), (4, 3)]},
    ]
    return parameters


# gen the nn module
class AtenMMOp(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return torch.mm(x, y)


def test_mm(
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

    model = AtenMMOp()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_mm_random(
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
    lhs_shape = RandomCommon.random_shape(ndim=2)
    # Bound the matrix work while allowing the output width to exceed 64.
    max_width = max(1, min(2048, (64 ** 4) // (lhs_shape[0] * lhs_shape[1])))
    rhs_shape = (lhs_shape[1], int(np.random.randint(1, max_width + 1)))
    param = {"shapes": [lhs_shape, rhs_shape]}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, low=-1, high=1, dtype=data_type)

    model = AtenMMOp()
    run_case(model, data, compare=compare)
