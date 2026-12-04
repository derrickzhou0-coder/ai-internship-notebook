import numpy as np
import pytest
import torch

from common import run_case
from random_utils import random_tensor_shape


def case_parameters():
    # Random tests construct their real parameters inside each test function.
    return [{"shapes": [(1,)]}]


class FmodOp(torch.nn.Module):
    def forward(self, x, y):
        return torch.fmod(x, y)


class RemainderOp(torch.nn.Module):
    def forward(self, x, y):
        return torch.remainder(x, y)


def exact_division_data(shapes, gen_input_data, data_type):
    """Build random inputs for which dividend is exactly divisible by divisor."""
    selector = gen_input_data(shapes, low=0, high=1, dtype=data_type)[0]
    divisor = np.where(selector < 0.5, 4.0, 5.0).astype(selector.dtype)
    dividend = (divisor + 100.0).astype(selector.dtype)
    return dividend, divisor


@pytest.mark.repeat(10)
@pytest.mark.random
def test_fmod_exact_division_random(
    parameters,
    get_default_param,
    gen_input_data,
    gen_result_data,
    compilearg,
    arch,
    tmpdir,
    compare,
    data_type,
    seed,
):
    np.random.seed(seed)
    shapes, params = get_default_param(
        {"shapes": [random_tensor_shape(max_dim_size=32)]}
    )
    data = exact_division_data(shapes, gen_input_data, data_type)

    run_case(FmodOp(), data, compare=compare, compilearg=compilearg)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_remainder_exact_division_random(
    parameters,
    get_default_param,
    gen_input_data,
    gen_result_data,
    compilearg,
    arch,
    tmpdir,
    compare,
    data_type,
    seed,
):
    np.random.seed(seed)
    shapes, params = get_default_param(
        {"shapes": [random_tensor_shape(max_dim_size=32)]}
    )
    data = exact_division_data(shapes, gen_input_data, data_type)

    run_case(RemainderOp(), data, compare=compare, compilearg=compilearg)
