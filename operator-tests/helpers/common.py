import numpy as np
from mltc.utilities.ops.random_common import RandomCommon


def random_binary_shapes(broadcast=None):
    """Generate two legal elementwise input shapes, with optional broadcasting."""
    shapes = RandomCommon.random_elementwise_shapes(
        ndim=np.random.randint(1, 6),
        broadcast=broadcast,
    )
    return shapes[:2]


def random_tensor_shape(min_rank=1, max_rank=5):
    """Generate a tensor using the shared shape range and an inclusive rank range."""
    return RandomCommon.random_shape(
        ndim=np.random.randint(min_rank, max_rank + 1),
    )


def random_reshape_shapes():
    """Generate an input shape and a non-identity reshape target."""
    input_shape = random_tensor_shape(min_rank=2)
    if len(input_shape) > 2 and np.random.randint(0, 2):
        target_shape = (input_shape[0], -1)
    else:
        target_shape = (int(np.prod(input_shape)),)
    return input_shape, target_shape


def random_axis(shape, require_size_gt_one=False, allow_negative=True):
    """Choose a valid axis, optionally requiring a non-singleton dimension."""
    candidates = list(range(len(shape)))
    if require_size_gt_one:
        candidates = [axis for axis in candidates if shape[axis] > 1]
    axis = int(np.random.choice(candidates))
    if allow_negative and np.random.randint(0, 2):
        axis -= len(shape)
    return axis


def random_reduction_params(allow_none=False, allow_multi_axis=False):
    """Generate a reduction shape, axes and keepdim flag."""
    shape = random_tensor_shape()
    keepdim = bool(np.random.randint(0, 2))
    if allow_none and np.random.randint(0, 4) == 0:
        return shape, None, True

    axis_count = 1
    if allow_multi_axis and len(shape) > 1:
        axis_count = int(np.random.randint(1, len(shape) + 1))
    axes = np.random.choice(len(shape), size=axis_count, replace=False).tolist()
    axes = [int(axis) for axis in axes]
    for index in range(len(axes)):
        if np.random.randint(0, 2):
            axes[index] -= len(shape)
    dims = axes[0] if len(axes) == 1 else tuple(axes)
    if axis_count == len(shape):
        keepdim = True
    return shape, dims, keepdim


def random_index_put_shapes():
    """Generate data/value shapes for advanced index assignment."""
    rank = int(np.random.randint(2, 5))
    data_shape = random_tensor_shape(min_rank=rank, max_rank=rank)
    indexed_dims = int(np.random.randint(1, rank))
    max_values = min(data_shape[:indexed_dims])
    value_count = int(np.random.randint(1, max_values + 1))
    values_shape = (value_count,) + data_shape[indexed_dims:]
    return [data_shape, values_shape], indexed_dims
