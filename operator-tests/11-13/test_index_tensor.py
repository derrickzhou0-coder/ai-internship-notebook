import numpy as np
import pytest
import torch
from common import random_tensor_shape, run_case


def case_parameters():
    parameters = [
        {
            "shapes": [(1, 77, 768), (1,), (1, 768)],
        },
        {"shapes": [(4, 77, 768), (4,), (4, 768)]},
        {"shapes": [(2, 10, 32), (2,), (2, 32)]},
        {"shapes": [(1, 5, 8), (1,), (1, 8)]},
        {"shapes": [(8, 128, 1024), (8,), (8, 1024)]},
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, data, indices):
        return data[torch.arange(data.shape[0]), indices]


def test_index_tensor(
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
    data = gen_input_data(shapes[:1], dtype=data_type)[0]
    indices = torch.randint(0, shapes[0][1], shapes[1], dtype=torch.int32).numpy()

    model = TestMod()
    run_case(model, (data, indices), compare=compare)


@pytest.mark.repeat(10)
@pytest.mark.random
def test_index_tensor_random(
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
        batch, sequence, hidden = random_tensor_shape(min_rank=3, max_rank=3)
        if sequence > 1:
            break
    param = {"shapes": [(batch, sequence, hidden), (batch,)]}
    shapes, params = get_default_param(param)
    data = gen_input_data(shapes[:1], dtype=data_type)[0]
    indices = np.random.randint(0, sequence, size=shapes[1], dtype=np.int32)

    model = TestMod()
    run_case(model, (data, indices), compare=compare, compilearg=compilearg)
