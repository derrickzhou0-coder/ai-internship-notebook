import numpy as np
import torch

from common import run_case


def case_parameters():
    return [
        {"shapes": [(4,), (4,)], "params": {"case": "signed_exact"}},
        {"shapes": [(4,), (4,)], "params": {"case": "signed_non_exact"}},
        {"shapes": [(4,), (4,)], "params": {"case": "one_ulp"}},
        {"shapes": [(6,), (6,)], "params": {"case": "large_exact"}},
        {"shapes": [(4,), (4,)], "params": {"case": "large_non_exact"}},
    ]


class FmodOp(torch.nn.Module):
    def forward(self, x, y):
        return torch.fmod(x, y)


class RemainderOp(torch.nn.Module):
    def forward(self, x, y):
        return torch.remainder(x, y)


def boundary_data(case):
    if case == "signed_exact":
        dividend = [104.0, -104.0, 104.0, -104.0]
        divisor = [4.0, 4.0, -4.0, -4.0]
    elif case == "signed_non_exact":
        dividend = [105.0, -105.0, 105.0, -105.0]
        divisor = [4.0, 4.0, -4.0, -4.0]
    elif case == "one_ulp":
        positive = np.float16(104.0)
        negative = np.float16(-104.0)
        dividend = [
            np.nextafter(positive, np.float16(-np.inf)),
            np.nextafter(positive, np.float16(np.inf)),
            np.nextafter(negative, np.float16(-np.inf)),
            np.nextafter(negative, np.float16(np.inf)),
        ]
        divisor = [4.0, 4.0, 4.0, 4.0]
    elif case == "large_exact":
        dividend = [4092.0, 32752.0, 60000.0, -4092.0, -32752.0, -60000.0]
        divisor = [4.0, 4.0, 4.0, 4.0, 4.0, 4.0]
    elif case == "large_non_exact":
        dividend = [4092.0, 32752.0, 60000.0, -60000.0]
        divisor = [257.0, 257.0, 257.0, 257.0]
    else:
        raise ValueError(f"Unknown boundary case: {case}")

    return (
        np.asarray(dividend, dtype=np.float16),
        np.asarray(divisor, dtype=np.float16),
    )


def test_fmod_boundaries(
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
    data = boundary_data(params["case"])
    run_case(FmodOp(), data, compare=compare, compilearg=compilearg)


def test_remainder_boundaries(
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
    data = boundary_data(params["case"])
    run_case(RemainderOp(), data, compare=compare, compilearg=compilearg)
