import torch
from common import run_case


def case_parameters():
    parameters = [
        {
            "shapes": [(6, 8, 5, 7, 10)],
            "params": {"dim": 0},
        },
        {
            "shapes": [(8, 128, 11, 11)],
            "params": {"dim": 1},
        },
        {
            "shapes": [(16, 224, 224, 3)],
            "params": {"dim": 2},
        },
        {
            "shapes": [(1, 224, 224)],
            "params": {"dim": 1},
        },
        {
            "shapes": [(224, 224)],
            "params": {"dim": -1},
        },
        {
            "shapes": [(2, 8)],
            "params": {"dim": -1, "fully_masked_rows": [1]},
        },
        {
            "shapes": [(2, 8)],
            "params": {"dim": -1, "fully_masked_rows": [0, 1]},
        },
    ]
    return parameters


class TestMod(torch.nn.Module):
    def __init__(self, dim, dtype=None):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x):
        return torch.ops.aten._safe_softmax(x, self.dim, self.dtype)


def test_safe_softmax(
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
    params = dict(params)
    fully_masked_rows = params.pop("fully_masked_rows", [])
    data = gen_input_data(shapes, dtype=data_type)
    if fully_masked_rows:
        data[0][fully_masked_rows, :] = float("-inf")

    model = TestMod(**params)
    run_case(model, data, compare=compare, compilearg=compilearg)
