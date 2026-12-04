# 算子测试索引

按原提交批次保留模块。每个链接打开对应的 Python 源码。

## 第 01 批

[abs](01/test_abs.py) · [add](01/test_add.py) · [broadcastto](01/test_broadcastto.py) · [mm](01/test_mm.py) · [transpose](01/test_transpose.py)

## 第 02 批

[erf](02/test_erf.py) · [exp](02/test_exp.py) · [expm1](02/test_expm1.py) · [sigmoid](02/test_sigmoid.py) · [tan](02/test_tan.py)

## 第 03 批

[and_scalar](03/test_and_scalar.py) · [and_tensor](03/test_and_tensor.py) · [bitwisenot](03/test_bitwisenot.py) · [bitwiseor](03/test_bitwiseor.py) · [bitwisexor](03/test_bitwisexor.py)

## 第 04 批

[log](04/test_log.py) · [log10](04/test_log10.py) · [log1p](04/test_log1p.py) · [log2](04/test_log2.py) · [logit](04/test_logit.py)

## 第 05 批

[acos](05/test_acos.py) · [asin](05/test_asin.py) · [cos](05/test_cos.py) · [sin](05/test_sin.py) · [tanh](05/test_tanh.py)

## 第 06 批

[ceil](06/test_ceil.py) · [floor](06/test_floor.py) · [negative](06/test_negative.py) · [relu](06/test_relu.py) · [round](06/test_round.py)

## 第 07 批

[index_select](07/test_index_select.py) · [logical_not](07/test_logical_not.py) · [recip](07/test_recip.py) · [rsqrt](07/test_rsqrt.py) · [sqrt](07/test_sqrt.py)

## 第 08-10 批

[div](08-10/test_div.py) · [equal](08-10/test_equal.py) · [flip](08-10/test_flip.py) · [ge](08-10/test_ge.py) · [greater](08-10/test_greater.py) · [le](08-10/test_le.py) · [less](08-10/test_less.py) · [mul](08-10/test_mul.py) · [not_equal](08-10/test_not_equal.py) · [permute](08-10/test_permute.py) · [pow](08-10/test_pow.py) · [reshape](08-10/test_reshape.py) · [sub](08-10/test_sub.py) · [view](08-10/test_view.py) · [where](08-10/test_where.py)

## 第 11-13 批

[argmax](11-13/test_argmax.py) · [cat](11-13/test_cat.py) · [cumsum](11-13/test_cumsum.py) · [diagonal](11-13/test_diagonal.py) · [fmod](11-13/test_fmod.py) · [index_put_impl](11-13/test_index_put_impl.py) · [index_tensor](11-13/test_index_tensor.py) · [linalgnorm](11-13/test_linalgnorm.py) · [mean](11-13/test_mean.py) · [remainder](11-13/test_remainder.py) · [slicetensor](11-13/test_slicetensor.py) · [squeeze](11-13/test_squeeze.py) · [sum](11-13/test_sum.py) · [unsafe_index_put_hacked_twin](11-13/test_unsafe_index_put_hacked_twin.py) · [unsqueeze](11-13/test_unsqueeze.py)

## 较早交付的 remainder 整除回归

[remainder](regression/test_remainder.py)

## 工作区中的取模边界单测草案

[fmod_remainder_boundaries](local-boundaries/test_fmod_remainder_boundaries.py) · [fmod_remainder_exact_division](local-boundaries/test_fmod_remainder_exact_division.py)

## 注意力掩码诊断单测（独立于 65 项交付）

[ci_sdpa_mask_boundary](attention-boundaries/test_ci_sdpa_mask_boundary.py) · [safe_softmax_ci_fix](attention-boundaries/test_safe_softmax_ci_fix.py) · [sdpa_ci_fix](attention-boundaries/test_sdpa_ci_fix.py)

## 共用的随机参数函数

[common](helpers/common.py)
