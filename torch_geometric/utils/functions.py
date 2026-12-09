import torch
from torch import Tensor

from torch_geometric import is_compiling


def cumsum(x: Tensor, dim: int = 0) -> Tensor:
    r"""Returns the cumulative sum of elements of :obj:`x`.
    In contrast to :meth:`torch.cumsum`, prepends the output with zero.

    Args:
        x (torch.Tensor): The input tensor.
        dim (int, optional): The dimension to do the operation over.
            (default: :obj:`0`)

    Example:
        >>> x = torch.tensor([2, 4, 1])
        >>> cumsum(x)
        tensor([0, 2, 6, 7])

    """
    size = x.size()[:dim] + (x.size(dim) + 1, ) + x.size()[dim + 1:]
    out = x.new_empty(size)

    out.narrow(dim, 0, 1).zero_()
    torch.cumsum(x, dim=dim, out=out.narrow(dim, 1, x.size(dim)))

    return out


def to_int(value: Tensor) -> int:
    r"""Converts a zero-dimensional integer tensor into a Python integer.

    In contrast to :obj:`int(value)`, the result stays symbolic when the
    function is traced via :meth:`torch.export.export`.
    This allows to export code in which tensor sizes depend on tensor values,
    *e.g.*, when inferring the number of examples in a mini-batch via
    :obj:`batch.max() + 1`, while :obj:`int(value)` fails with a
    :obj:`GuardOnDataDependentSymNode` error.

    Args:
        value (torch.Tensor): The zero-dimensional integer tensor.
    """
    if torch.jit.is_scripting() or not is_compiling():
        return int(value)

    # `int(value)` requires a concrete value, while `value.item()` stays
    # symbolic during compilation:
    return value.item()  # type: ignore[return-value]


def index_to_size(index: Tensor) -> int:
    r"""Returns the minimal size that is required to index into a tensor via
    :obj:`index`, *i.e.* :obj:`index.max() + 1`, or :obj:`0` in case
    :obj:`index` is empty.

    Similar to :meth:`to_int`, the result stays symbolic when the function is
    traced via :meth:`torch.export.export`.

    Args:
        index (torch.Tensor): The index tensor.
    """
    if is_compiling():
        # Avoid data-dependent control flow since the number of elements in
        # `index` may not be known at compile time:
        index = torch.cat([index.reshape(-1), index.new_full((1, ), -1)])
        return to_int(index.max()) + 1

    return int(index.max()) + 1 if index.numel() > 0 else 0
