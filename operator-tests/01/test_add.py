import numpy as np
import pytest
import torch
from common import run_case
from mltc.utilities.ops.random_common import RandomCommon


def case_parameters():
    parameters = [
        {
            "shapes": [(1, 3, 5, 7, 10), (1, 3, 5, 7, 10)],
        },
        {
            "shapes": [(1,), (1,)],
        },
        {
            "shapes": [(3, 1), (1, 4)],
        },
        {
            "shapes": [(1, 3, 1), (5, 1, 4)],
        },
        {
            "shapes": [(3,), (1, 3)],
        },
        {
            "shapes": [(1, 224, 224), (2, 224, 224)],
        },
        {
            "shapes": [(224, 224), (1, 1)],
        },
        {
            "shapes": [(1, 3, 1), (1, 1, 1)],
        },
        {
            "shapes": [(128,), (1,)],
        },
    ]
    return parameters


# gen the nn module
class addModule(torch.nn.Module):
    def __init__(self):
        super(addModule, self).__init__()

    def forward(self, x, y):
        return torch.add(x, y)


def test_add(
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

    model = addModule()
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_add_random(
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
    random_shapes = RandomCommon.random_elementwise_shapes(
        ndim=np.random.randint(1, 6),
        maxsize=64 ** 3,
    )
    param = {"shapes": random_shapes[:2]}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, dtype=data_type)

    model = addModule()
    run_case(model, data, compare=compare)
