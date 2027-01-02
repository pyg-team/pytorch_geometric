from typing import Any, List, Union

import torch
from torch import Tensor

import torch_geometric.typing
from torch_geometric.typing import TensorFrame
from torch_geometric.utils.mask import mask_select
from torch_geometric.utils.sparse import is_torch_sparse_tensor


def select(
    src: Union[Tensor, List[Any], TensorFrame],
    index_or_mask: Tensor,
    dim: int,
) -> Union[Tensor, List[Any]]:
    r"""Selects the input tensor or input list according to a given index or
    mask vector.

    Args:
        src (torch.Tensor or list): The input tensor or list.
        index_or_mask (torch.Tensor): The index or mask vector.
        dim (int): The dimension along which to select.
    """
    if isinstance(src, Tensor):
        if index_or_mask.dtype == torch.bool:
            return mask_select(src, dim, index_or_mask)
        return src.index_select(dim, index_or_mask)

    if isinstance(src, (tuple, list)):
        if dim != 0:
            raise ValueError("Cannot select along dimension other than 0")
        if index_or_mask.dtype == torch.bool:
            return [src[i] for i, m in enumerate(index_or_mask) if m]
        return [src[i] for i in index_or_mask]

    if isinstance(src, TensorFrame):
        assert dim == 0
        if index_or_mask.dtype == torch.bool:
            return mask_select(src, dim, index_or_mask)
        return src[index_or_mask]

    raise ValueError(f"Encountered invalid input type (got '{type(src)}')")


def _narrow_torch_sparse(src: Tensor, dim: int, start: int,
                         length: int) -> Tensor:
    r"""Narrow a ``torch.sparse`` tensor along ``dim`` preserving layout."""
    dim = src.dim() + dim if dim < 0 else dim
    if dim < 0 or dim >= src.dim():
        raise IndexError(f"Dimension out of range (expected to be in range of "
                         f"[{-src.dim()}, {src.dim() - 1}], but got {dim})")
    if start < 0 or length < 0 or start + length > src.size(dim):
        raise IndexError(
            f"start ({start}) + length ({length}) exceeds dimension size "
            f"({src.size(dim)})")

    layout = src.layout
    if layout == torch.sparse_coo:
        coo = src if src.is_coalesced() else src.coalesce()
        sparse_dim = coo.sparse_dim()
        indices = coo.indices()
        values = coo.values()
        size = list(src.size())
        size[dim] = length

        if dim < sparse_dim:
            coord = indices[dim]
            mask = (coord >= start) & (coord < start + length)
            new_indices = indices[:, mask]
            if new_indices.numel() > 0:
                new_indices[dim] -= start
            new_values = values[mask]
        else:
            new_indices = indices
            new_values = values.narrow(dim - sparse_dim + 1, start, length)

        if not torch_geometric.typing.WITH_PT21:
            out = torch.sparse_coo_tensor(
                indices=new_indices,
                values=new_values,
                size=size,
                dtype=src.dtype,
                device=src.device,
            )
            return out._coalesced_(True)

        return torch.sparse_coo_tensor(
            indices=new_indices,
            values=new_values,
            size=size,
            dtype=src.dtype,
            device=src.device,
            is_coalesced=True,
        )

    if ((layout == torch.sparse_csr and dim == 0)
            or (layout == torch.sparse_csc and dim == 1)):
        ptr = (src.crow_indices()
               if layout == torch.sparse_csr else src.ccol_indices())
        minor = (src.col_indices()
                 if layout == torch.sparse_csr else src.row_indices())
        if ptr.dim() == 1:
            nnz_start = int(ptr[start])
            nnz_end = int(ptr[start + length])
            new_ptr = ptr[start:start + length + 1] - ptr[start]
            new_minor = minor[nnz_start:nnz_end]
            new_val = src.values()[nnz_start:nnz_end]
            size = list(src.size())
            size[dim] = length
            if layout == torch.sparse_csr:
                return torch.sparse_csr_tensor(
                    crow_indices=new_ptr,
                    col_indices=new_minor,
                    values=new_val,
                    size=size,
                    dtype=src.dtype,
                    device=src.device,
                )
            return torch.sparse_csc_tensor(
                ccol_indices=new_ptr,
                row_indices=new_minor,
                values=new_val,
                size=size,
                dtype=src.dtype,
                device=src.device,
            )

    coo = src.to_sparse_coo()
    out_coo = _narrow_torch_sparse(coo, dim, start, length)
    return out_coo.to_sparse(layout=layout)


def narrow(src: Union[Tensor, List[Any]], dim: int, start: int,
           length: int) -> Union[Tensor, List[Any]]:
    r"""Narrows the input tensor or input list to the specified range.

    Args:
        src (torch.Tensor or list): The input tensor or list.
        dim (int): The dimension along which to narrow.
        start (int): The starting dimension.
        length (int): The distance to the ending dimension.
    """
    if isinstance(src, Tensor) and is_torch_sparse_tensor(src):
        return _narrow_torch_sparse(src, dim, start, length)

    if isinstance(src, Tensor):
        return src.narrow(dim, start, length)

    if isinstance(src, list):
        if dim != 0:
            raise ValueError("Cannot narrow along dimension other than 0")
        return src[start:start + length]

    raise ValueError(f"Encountered invalid input type (got '{type(src)}')")
