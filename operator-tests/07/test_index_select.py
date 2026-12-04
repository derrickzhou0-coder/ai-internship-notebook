import numpy as np
import pytest
import torch

from common import run_case
from mltc.utilities.ops.random_common import RandomCommon


def case_parameters():
    parameters = [
        {
            "shapes": [(5,)],
            "params": {"dim": 0, "indices": [4, 0, 2, 2]},
        },
        {
            "shapes": [(4, 6)],
            "params": {"dim": 0, "indices": [3, 0, 3]},
        },
        {
            "shapes": [(2, 5, 3)],
            "params": {"dim": 1, "indices": [4, 1, 1, 0]},
        },
        {
            "shapes": [(2, 3, 4, 5)],
            "params": {"dim": 2, "indices": [3, 0, 2]},
        },
    ]
    return parameters


class TestMod(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, index):
        return torch.ops.aten.index_select(x, self.dim, index)


def test_index_select(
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
    data = gen_input_data(shapes, dtype=data_type)[0]
    index = np.asarray(params["indices"], dtype=np.int32)

    model = TestMod(params["dim"])
    run_case(model, (data, index), compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_index_select_random(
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
    while True:
        shape = RandomCommon.random_shape(
            ndim=np.random.randint(1, 6),
        )
        candidate_dims = [axis for axis, size in enumerate(shape) if size > 1]
        if candidate_dims:
            break

    # A singleton selected axis with one index is folded to an identity by
    # Torch export, so it no longer exercises aten.index_select.
    dim = int(np.random.choice(candidate_dims))
    index_size = int(np.random.randint(1, shape[dim] + 1))
    param = {
        "shapes": [shape],
        "params": {"dim": dim, "index_size": index_size},
    }
    shapes, params = get_default_param(param)

    data = gen_input_data(shapes, dtype=data_type)[0]
    index = np.random.randint(
        0,
        shapes[0][params["dim"]],
        size=(params["index_size"],),
        dtype=np.int32,
    )

    model = TestMod(params["dim"])
    run_case(model, (data, index), compare=compare)
