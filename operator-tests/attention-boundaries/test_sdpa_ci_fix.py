import torch
import torch.nn.functional as F
from common import run_case


def case_parameters():
    parameters = [
        {
            "shapes": [
                (1, 12, 77, 64),
                (1, 12, 77, 64),
                (1, 12, 77, 64),
                (1, 12, 77, 64),
            ],
            "params": {"scale": 0.125},
        },
        {
            "shapes": [(1, 8, 32, 64), (1, 8, 32, 64), (1, 8, 32, 64), (1, 8, 32, 64)],
            "params": {"scale": 0.05},
        },
        {
            "shapes": [(2, 4, 16, 32), (2, 4, 16, 32), (2, 4, 16, 32), (2, 4, 16, 32)],
            "params": {"scale": 0.2},
        },
        {
            "shapes": [(1, 1, 8, 8), (1, 1, 8, 8), (1, 1, 8, 8), (1, 1, 8, 8)],
            "params": {"scale": 1.0},
        },
        {
            "shapes": [(1, 1, 8, 8)] * 4,
            "params": {"scale": 1.0, "fully_masked_rows": [6]},
        },
        {
            "shapes": [(1, 1, 8, 8)] * 4,
            "params": {"scale": 1.0, "fully_masked_rows": [6], "mask_dtype": "float"},
        },
        {
            "shapes": [(1, 1, 8, 8)] * 4,
            "params": {"scale": 1.0, "fully_masked_rows": list(range(8))},
        },
    ]
    return parameters


# gen the nn module
class TestMod(torch.nn.Module):
    def __init__(
        self,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
    ):
        super().__init__()
        self.attn_mask = attn_mask
        self.dropout_p = dropout_p
        self.is_causal = is_causal
        self.scale = scale
        self.enable_gqa = enable_gqa

    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=self.attn_mask,
            dropout_p=self.dropout_p,
            is_causal=self.is_causal,
            scale=self.scale,
            enable_gqa=self.enable_gqa,
        )


def test_sdpa(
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
    shapes, params = get_default_param(parameters)
    params = dict(params)
    fully_masked_rows = params.pop("fully_masked_rows", [])
    mask_dtype = params.pop("mask_dtype", "bool")
    data = gen_input_data(shapes[:-1], dtype=data_type)
    generator = torch.Generator().manual_seed(seed)
    atten_mask = torch.randint(0, 2, (shapes[0][-2], shapes[1][-2]), generator=generator).bool()
    atten_mask[fully_masked_rows, :] = False
    if mask_dtype == "float":
        atten_mask = torch.zeros(atten_mask.shape).masked_fill(~atten_mask, float("-inf"))
    params.update({"attn_mask": atten_mask})

    model = TestMod(**params)
    run_case(model, data, compare=compare, compilearg=compilearg)
