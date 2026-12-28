import torch
from torch import Tensor

from torch_geometric.index import index2ptr, ptr2index
from torch_geometric.typing import OptTensor
from torch_geometric.utils import coalesce, cumsum


@torch.no_grad()
def _periodic_radius_graph(
    x: Tensor,
    r: float,
    cell: Tensor,
    batch: OptTensor,
    ptr: OptTensor,
    loop: bool,
    max_num_neighbors: int,
    num_workers: int,
) -> Tensor:
    num_graphs = 1 if ptr is None else ptr.numel() - 1
    if x.dim() != 2 or x.size(1) != 3:
        raise ValueError("Periodic positions must have shape [N, 3]")
    if cell.size() not in [(3, 3), (num_graphs, 3, 3)]:
        raise ValueError("Expected 'cell' of shape [3, 3] or [B, 3, 3]")
    if x.size(0) == 0 or r <= 0 or max_num_neighbors <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)

    if x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    cell = cell.to(x)
    inv = torch.linalg.inv(cell)
    if cell.dim() == 3:
        idx = 0 if batch is None else batch
        inv, cell = inv[idx], cell[idx]

    # Wrap points into the primary cell, retaining Cartesian precision.
    frac = (x.unsqueeze(1) @ inv).squeeze(1)
    wrap = frac.floor()
    x = x - (wrap.unsqueeze(1) @ cell).squeeze(1)
    frac = frac - wrap

    # A displacement of length r changes fractional coordinate i by at
    # most r times the norm of column i of the inverse cell. Only query
    # images inside these expanded face bounds, including for skew cells.
    margin = r * inv.norm(dim=-2)
    lower = (-margin - frac).ceil().long()
    upper = (1 + margin - frac).floor().long()
    sizes = upper - lower + 1
    image_ptr = cumsum(sizes.prod(dim=-1))
    owner = ptr2index(image_ptr)

    # Enumerate each point's Cartesian product of integer shifts.
    offset = torch.arange(owner.numel(), device=x.device) - image_ptr[owner]
    shifts = []
    for size in sizes[owner].unbind(dim=-1):
        shifts.append(offset % size)
        offset = offset // size
    shift = (lower[owner] + torch.stack(shifts, dim=-1)).to(x.dtype)
    basis = cell if cell.dim() == 2 else cell[owner]
    query = x[owner] + (shift.unsqueeze(1) @ basis).squeeze(1)

    # Query against original sites so copies of one site cannot exhaust a
    # query's budget. Reserve a slot for the potential self-match.
    query_ptr = None if ptr is None else image_ptr[ptr]
    limit = max_num_neighbors + int(not loop)
    row, col = torch.ops.pyg.radius(x, query, ptr, query_ptr, r, limit,
                                    num_workers, False)
    row = owner[row]
    if not loop:
        keep = row != col
        row, col = row[keep], col[keep]

    # Collapse multiple images before applying the cap per original point.
    edge_index = coalesce(torch.stack([row, col]), num_nodes=x.size(0))
    row = edge_index[0]
    start = index2ptr(row, x.size(0))[row]
    rank = torch.arange(row.numel(), device=x.device) - start
    return edge_index[:, rank < max_num_neighbors]
