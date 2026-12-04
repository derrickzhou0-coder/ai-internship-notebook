import pytest
import torch
from common import random_reduction_params, run_case


def case_parameters():
    parameters = [
        {
            "shapes": [(1, 3, 5, 7, 10)],
            "params": {"dim": 1, "keepdim": False},
        },
        {
            "shapes": [(2, 128, 11, 11)],
            "params": {"dim": (2), "keepdim": False},
        },
        {
            "shapes": [(1, 224, 224, 3)],
            "params": {"dim": (1, 2), "keepdim": True},
        },
        {
            "shapes": [(1, 224, 224)],
            "params": {"dim": 1, "keepdim": True},
        },
        {
            "shapes": [(224, 224)],
            "params": {"dim": 1, "keepdim": True},
        },
        {
            "shapes": [(2,)],
            "params": {"dim": 0, "keepdim": True},
        },
    ]
    return parameters


# gen the nn module
class MeanModule(torch.nn.Module):
    def __init__(self, dim, keepdim):
        super(MeanModule, self).__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        return torch.mean(x, dim=self.dim, keepdim=self.keepdim)  # MeanModule


def test_mean(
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
    dim = params["dim"]
    keepdim = params["keepdim"]
    data = gen_input_data(shapes, low=0.01, dtype=data_type)

    model = MeanModule(dim, keepdim)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_mean_random(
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
    shape, dim, keepdim = random_reduction_params(allow_multi_axis=True)
    param = {"shapes": [shape], "params": {"dim": dim, "keepdim": keepdim}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, low=-1, high=1, dtype=data_type)

    model = MeanModule(params["dim"], params["keepdim"])
    run_case(model, data, compare=compare, compilearg=compilearg)
