import numpy as np
import pytest
import torch
from common import random_index_put_shapes, run_case


def case_parameters():
    parameters = [
        {
            "shapes": [(77, 768), (1, 768)],  # data, values
        },
        {
            "shapes": [(5, 6, 7), (3, 7)],  # data, values
        },
        {
            "shapes": [(5, 6, 7, 8), (2, 8)],  # data, values
        },
    ]
    return parameters


class TestMod(torch.nn.Module):
    def __init__(self, accumulate=False, unsafe=False):
        super().__init__()
        self.accumulate = accumulate
        self.unsafe = unsafe

    def forward(self, data, indices, values):
        return torch.ops.aten._index_put_impl(data, indices, values, self.accumulate, self.unsafe)


def test_index_put_impl(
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
    data, values = gen_input_data(shapes, dtype=data_type)

    indices = []
    n_values = shapes[1][0]
    n_indices = len(shapes[0]) - len(shapes[1]) + 1
    for i in range(n_indices):
        idx = np.random.choice(shapes[0][i], n_values, replace=False).astype(np.int32)
        indices.append(idx)

    model = TestMod()
    run_case(model, (data, indices, values), compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_index_put_impl_random(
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
    input_shapes, indexed_dims = random_index_put_shapes()
    shapes, params = get_default_param({"shapes": input_shapes})
    data, values = gen_input_data(shapes, dtype=data_type)
    value_count = shapes[1][0]
    indices = [
        np.random.choice(shapes[0][dim], value_count, replace=False).astype(np.int32) for dim in range(indexed_dims)
    ]

    model = TestMod()
    run_case(model, (data, indices, values), compare=compare, compilearg=compilearg)
