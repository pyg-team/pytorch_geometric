from typing import Optional

import torch
from torch import Tensor

from torch_geometric.utils.num_nodes import maybe_num_nodes


def rewire_edges(
    edge_index: Tensor,
    num_swaps: Optional[int] = None,
    num_nodes: Optional[int] = None,
    max_rounds: int = 10,
) -> Tensor:
    r"""Randomizes an undirected graph while preserving every node's degree.

    Each round pairs edges at random and swaps their endpoints. The graph
    may become disconnected. Dense graphs may admit fewer swaps than
    requested, and sampling is not guaranteed to be uniform.

    Args:
        edge_index (torch.Tensor): Edges of a simple undirected graph, with
            both directions present and no self-loops or duplicate edges.
        num_swaps (int, optional): Target number of swaps. Defaults to the
            number of undirected edges.
        num_nodes (int, optional): Number of nodes. Inferred if omitted.
        max_rounds (int, optional): Maximum number of rounds. (default: 10)
    """
    n = maybe_num_nodes(edge_index, num_nodes)
    row, col = edge_index[:, edge_index[0] < edge_index[1]].long()
    size = row.numel()
    remaining = size if num_swaps is None else num_swaps
    if remaining < 0 or max_rounds < 0:
        raise ValueError('Expected non-negative num_swaps and max_rounds')

    for _ in range(max_rounds):
        if remaining == 0 or size < 2:
            break
        perm = torch.randperm(size, device=row.device)
        i, j = perm[:2 * (size // 2)].view(2, -1)
        flip = torch.rand(i.numel(), device=row.device) < 0.5
        a, b = row[i], col[i]
        c = torch.where(flip, col[j], row[j])
        d = torch.where(flip, row[j], col[j])

        # Count collisions with existing edges and other proposals together.
        src = torch.stack([a.minimum(c), b.minimum(d)])
        dst = torch.stack([a.maximum(c), b.maximum(d)])
        keys = torch.cat([row * n + col, (src * n + dst).flatten()])
        _, index, count = keys.unique(return_inverse=True, return_counts=True)
        unique = count[index[size:]].view_as(src) == 1
        valid = (unique & (src != dst)).all(dim=0)
        take = valid.nonzero().view(-1)[:remaining]
        idx = torch.stack([i[take], j[take]])
        row[idx], col[idx] = src[:, take], dst[:, take]
        remaining -= take.numel()

    edges = torch.stack([row, col]).to(edge_index.dtype)
    return torch.cat([edges, edges.flip(0)], dim=1)
