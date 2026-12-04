from functools import partial
from math import prod

import pytest
import torch
from common import random_reduction_params, run_case


def _sum_compare(compare, shape, dim, arch):
    if arch != "npu-v1":
        return compare
    if dim is None:
        axes = range(len(shape))
    elif isinstance(dim, int):
        axes = (dim,)
    else:
        axes = dim
    accumulate = prod(shape[axis] for axis in axes)
    return partial(compare, accumulate=accumulate)


def case_parameters():
    parameters = [
        {"shapes": [(1, 3, 5, 7, 10)], "params": {"dim": None, "keepdim": True}},
        {"shapes": [(1, 3, 5, 7, 10)], "params": {"dim": 1, "keepdim": False}},
        {"shapes": [(1, 128, 11, 11)], "params": {"dim": 2, "keepdim": False}},
        {"shapes": [(1, 224, 224, 3)], "params": {"dim": 1, "keepdim": True}},
        {"shapes": [(1, 224, 224)], "params": {"dim": 1, "keepdim": True}},
        {"shapes": [(224, 224)], "params": {"dim": 1, "keepdim": True}},
        {"shapes": [(5,)], "params": {"dim": 0, "keepdim": True}},
    ]
    return parameters


# gen the nn module
class SumModule(torch.nn.Module):
    def __init__(self, dim, keepdim):
        super(SumModule, self).__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        return torch.sum(x, dim=self.dim, keepdim=self.keepdim)  # SumModule


def test_sum(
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
    data = gen_input_data(shapes, dtype=data_type)

    model = SumModule(dim, keepdim)
    compare = _sum_compare(compare, shapes[0], dim, arch)
    run_case(model, data, compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_sum_random(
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
    shape, dim, keepdim = random_reduction_params(allow_none=True, allow_multi_axis=True)
    param = {"shapes": [shape], "params": {"dim": dim, "keepdim": keepdim}}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes, low=-1, high=1, dtype=data_type)

    model = SumModule(params["dim"], params["keepdim"])
    compare = _sum_compare(compare, shapes[0], params["dim"], arch)
    run_case(model, data, compare=compare, compilearg=compilearg)
