import numpy as np
import torch
from common import run_case


def case_parameters():
    parameters = [
        {"shapes": [(5, 5), (5, 5)]},
        {"shapes": [(1, 2, 3), (1, 2, 3)]},
        {"shapes": [(1,), (1,)]},
        {"shapes": [(100,), (100,)]},
        {"shapes": [(4,), (4,)], "params": {"exact_division": True}},
    ]
    return parameters


# gen the nn module
class RemainderOp(torch.nn.Module):
    def forward(self, x, y):
        return torch.remainder(x, y)  # RemainderOp


def test_remainder(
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
    if params.get("exact_division", False):
        # float16 can represent every integer up to 2048 exactly.
        # Keep the random product below that limit so exact division survives the cast.
        quotient, divisor = gen_input_data(shapes, low=1, high=46, dtype=np.int32)
        data = ((quotient * divisor).astype(data_type), divisor.astype(data_type))
    else:
        data = gen_input_data(shapes, low=1, high=64, dtype=data_type)
        divisor = data[1] + 128
        # Cover both dividend < divisor and dividend > divisor while keeping
        # nonzero quotients away from integer boundaries.
        less_mask = np.arange(data[0].size).reshape(data[0].shape) % 2 == 0
        dividend = np.where(less_mask, data[0], divisor + data[0])
        data = (dividend, divisor)

    compilearg = compilearg.copy()
    # improve reciprocal precision around exact-division boundaries.
    if "--high-precision" not in compilearg:
        compilearg.append("--high-precision")

    model = RemainderOp()
    run_case(model, data, compare=compare, compilearg=compilearg, arch=arch)
