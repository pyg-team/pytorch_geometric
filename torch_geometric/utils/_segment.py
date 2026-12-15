import torch
from torch import Tensor

import torch_geometric.typing
from torch_geometric import is_compiling, is_in_onnx_export
from torch_geometric.index import ptr2index
from torch_geometric.typing import pyg_lib, torch_scatter
from torch_geometric.utils import scatter


def segment(src: Tensor, ptr: Tensor, reduce: str = 'sum') -> Tensor:
    r"""Reduces all values in the first dimension of the :obj:`src` tensor
    within the ranges specified in the :obj:`ptr`. See the `documentation
    <https://pytorch-scatter.readthedocs.io/en/latest/functions/
    segment_csr.html>`__ of the :obj:`torch_scatter` package for more
    information.

    Args:
        src (torch.Tensor): The source tensor.
        ptr (torch.Tensor): A monotonically increasing pointer tensor that
            refers to the boundaries of segments such that :obj:`ptr[0] = 0`
            and :obj:`ptr[-1] = src.size(0)`.
        reduce (str, optional): The reduce operation (:obj:`"sum"`,
            :obj:`"mean"`, :obj:`"min"` or :obj:`"max"`).
            (default: :obj:`"sum"`)
    """
    if is_compiling() or is_in_onnx_export():
        return _torch_segment(src, ptr, reduce)

    if (ptr.dim() == 1 and torch_geometric.typing.WITH_PT20 and src.is_cuda
            and reduce == 'mean' and src.is_floating_point()):
        return _torch_segment(src, ptr, reduce)

    if (torch_geometric.typing.WITH_PYG_SEGMENT
            and src.device.type in ['cpu', 'cuda']):
        ptr = ptr.long()
        if reduce in ['sum', 'add']:
            return pyg_lib.ops.segment_sum_csr(src, ptr)
        if reduce == 'mean' and (torch_geometric.typing.WITH_PYG_INTEGER_MEAN
                                 or src.is_floating_point()):
            return pyg_lib.ops.segment_mean_csr(src, ptr)
        if reduce in ['min', 'amin']:
            return pyg_lib.ops.segment_min_csr(src, ptr)[0]
        if reduce in ['max', 'amax']:
            return pyg_lib.ops.segment_max_csr(src, ptr)[0]

    if torch_geometric.typing.WITH_TORCH_SCATTER:
        return torch_scatter.segment_csr(src, ptr, reduce=reduce)

    return _torch_segment(src, ptr, reduce)


def _torch_segment(src: Tensor, ptr: Tensor, reduce: str = 'sum') -> Tensor:
    if not torch_geometric.typing.WITH_PT20:
        raise ImportError("'segment' requires the 'torch-scatter' package")
    if ptr.dim() > 1:
        raise ImportError("'segment' in an arbitrary dimension "
                          "requires the 'torch-scatter' or 'pyg-lib' package")

    if reduce == 'min' or reduce == 'max':
        reduce = f'a{reduce}'  # `amin` or `amax`
    initial = 0 if reduce == 'mean' else None
    out = torch._segment_reduce(src, reduce, offsets=ptr, initial=initial)
    if reduce == 'amin' or reduce == 'amax':
        out = torch.where(out.isinf(), 0, out)
    return out


def segment_logsumexp(
    src: Tensor,
    ptr: Tensor,
    dim: int,
) -> Tensor:
    r"""Returns the log summed exponentials of each row of the :obj:`src`
    tensor within the ranges specified in the :obj:`ptr`.

    Args:
        src: The source tensor.
        ptr (torch.Tensor): A monotonically increasing pointer tensor that
            refers to the boundaries of segments such that :obj:`ptr[0] = 0`
            and :obj:`ptr[-1] = src.size(0)`.
        dim: The dimension to reduce.
    """
    src = src.transpose(0, dim)  # Move reduction dimension to first dimension.

    index = ptr2index(ptr, output_size=src.size(0))
    max_src = scatter(src, index, dim_size=ptr.numel() - 1, reduce='max')
    src = src - max_src[index]

    out = src.exp()
    out = segment(out, ptr, reduce='sum')
    out = out.log().nan_to_num(neginf=0.0) + max_src

    out = out.transpose(0, dim)

    return out
