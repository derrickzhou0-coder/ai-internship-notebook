import torch
from common import run_case
from test_sdpa import TestMod as SdpaModule


def case_parameters():
    return [
        {
            "shapes": [(1, 1, 8, 8)] * 3,
            "params": {"mask_kind": mask_kind},
        }
        for mask_kind in ("control", "bool_mixed", "float_mixed", "bool_all")
    ]


def test_ci_sdpa_mask_boundary(
    parameters, get_default_param, gen_input_data, gen_result_data, compilearg, arch, tmpdir, compare, data_type
):
    shapes, params = get_default_param(parameters)
    data = gen_input_data(shapes, dtype=data_type)
    mask = torch.ones((8, 8), dtype=torch.bool)
    if params["mask_kind"] != "control":
        mask[6, :] = False
    if params["mask_kind"] == "bool_all":
        mask[:] = False
    if params["mask_kind"] == "float_mixed":
        mask = torch.zeros((8, 8)).masked_fill(~mask, float("-inf"))
    print("SDPA MASK BOUNDARY:", params["mask_kind"])
    model = SdpaModule(attn_mask=mask, scale=1.0)
    run_case(model, data, compare=compare)
