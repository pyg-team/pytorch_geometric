from typing import NamedTuple, Optional

import torch
from torch import Tensor
from torch.nn import Parameter

from torch_geometric.index import index2ptr
from torch_geometric.nn.models.mlp import MLP
from torch_geometric.utils import (
    coalesce,
    remove_self_loops,
    scatter,
    to_undirected,
)

# A row is shorter than ``num_nodes``. ``coalesce`` rejects a graph whose
# squared node count exceeds int64, so every row width has bit length <= 32.
# The trip count stays constant for ``torch.compile``.
_SEARCH_STEPS = 32


class CommonNeighborAdj(NamedTuple):
    r"""Sorted CSR of an undirected graph with self-loops removed.

    A hand-built CSR must already be coalesced and sorted.
    """
    rowptr: Tensor
    col: Tensor


def _hits_in_sorted_slices(
    col: Tensor,
    values: Tensor,
    starts: Tensor,
    ends: Tensor,
) -> Tensor:
    r"""Return which values occur in sorted slices of :obj:`col`.

    Slice ``k`` is :obj:`col[starts[k]:ends[k]]` and is sorted. A hit requires
    an equal column index inside that slice. Finished slices keep
    :obj:`lo == hi` and do not move.
    """
    if values.numel() == 0 or col.numel() == 0:
        return torch.zeros(
            values.shape,
            dtype=torch.bool,
            device=values.device,
        )

    lo = starts
    hi = ends
    for _ in range(_SEARCH_STEPS):
        in_slice = lo < hi
        mid = (lo + hi) >> 1
        # Finished lanes must not read past `col`.
        safe = torch.where(in_slice, mid, mid.new_zeros(mid.shape))
        go_high = col[safe] < values
        lo = torch.where(in_slice & go_high, mid + 1, lo)
        hi = torch.where(in_slice & ~go_high, mid, hi)

    in_range = lo < ends
    safe = torch.where(in_range, lo, lo.new_zeros(lo.shape))
    return in_range & (col[safe] == values)


def common_neighbor_adj(
    edge_index: Tensor,
    num_nodes: int,
) -> CommonNeighborAdj:
    r"""Build the undirected CSR used by :func:`common_neighbor_pool`.

    Symmetrize, drop self-loops, and coalesce once. Reuse the result across
    pair batches on the same graph.

    Args:
        edge_index (torch.Tensor): Graph connectivity in COO format.
        num_nodes (int): Number of nodes.

    Returns:
        CommonNeighborAdj: Row pointer and sorted neighbor columns.
    """
    if edge_index.numel() == 0:
        rowptr = edge_index.new_zeros(num_nodes + 1)
        col = edge_index.new_empty(0)
        return CommonNeighborAdj(rowptr, col.long())

    undirected = to_undirected(edge_index, num_nodes=num_nodes)
    undirected, _ = remove_self_loops(undirected)
    undirected = coalesce(undirected, num_nodes=num_nodes)
    if undirected.numel() == 0:
        rowptr = undirected.new_zeros(num_nodes + 1)
        col = undirected.new_empty(0)
        return CommonNeighborAdj(rowptr, col.long())

    row = undirected[0].long()
    col = undirected[1].long()
    return CommonNeighborAdj(index2ptr(row, size=num_nodes), col)


def common_neighbor_pool(
    x: Tensor,
    edge_index: Tensor,
    edge_label_index: Tensor,
    adj: Optional[CommonNeighborAdj] = None,
) -> Tensor:
    r"""Sums embeddings over the first-order common neighbors of each pair.

    :obj:`edge_index` may store each undirected edge in one direction. The
    pool symmetrizes it, drops self-loops, and ignores edge weights. Neither
    endpoint is a common neighbor of its pair. A pair :obj:`(i, i)` sums
    :math:`N(i)`.

    Pass :obj:`adj` from :func:`common_neighbor_adj` to reuse one CSR across
    pair batches. Otherwise the CSR is built on this call. One index is
    materialized per neighbor of the endpoint with the smaller degree.
    Batch :obj:`edge_label_index` on a large graph.

    Args:
        x (torch.Tensor): Node embeddings
            :math:`\mathbf{X} \in \mathbb{R}^{N \times F}`.
        edge_index (torch.Tensor): Graph connectivity in COO format.
            Ignored when :obj:`adj` is set.
        edge_label_index (torch.Tensor): Node pairs to score, of shape
            :obj:`[2, num_pairs]`.
        adj (CommonNeighborAdj, optional): Prepared undirected CSR.
            A hand-built CSR must already be coalesced and sorted.
            (default: :obj:`None`)

    Returns:
        torch.Tensor: Pooled embeddings of shape :obj:`[num_pairs, F]`.
        An empty intersection is a zero row.
    """
    num_nodes = x.size(0)
    channels = x.size(-1)
    num_pairs = edge_label_index.size(1)

    out = x.new_zeros(num_pairs, channels)
    if num_pairs == 0:
        return out

    edge_label_index = edge_label_index.to(x.device)
    if adj is None:
        if edge_index.numel() == 0:
            return out
        adj = common_neighbor_adj(edge_index.to(x.device), num_nodes)
    rowptr = adj.rowptr.to(x.device)
    col = adj.col.to(x.device)
    if col.numel() == 0:
        return out

    src = edge_label_index[0].long()
    dst = edge_label_index[1].long()

    # ``coalesce`` sorts each row, so a row is a sorted neighbor list.
    deg = rowptr[1:] - rowptr[:-1]
    src_deg = deg[src]
    dst_deg = deg[dst]
    src_is_smaller = src_deg <= dst_deg
    expand = torch.where(src_is_smaller, src, dst)
    search = torch.where(src_is_smaller, dst, src)
    expand_deg = torch.where(src_is_smaller, src_deg, dst_deg)
    total = int(expand_deg.sum())
    if total == 0:
        return out

    pair_idx = torch.arange(num_pairs, device=x.device)
    pair_idx = pair_idx.repeat_interleave(expand_deg, output_size=total)
    exclusive = torch.cumsum(expand_deg, dim=0) - expand_deg
    offsets = torch.arange(total, device=x.device)
    offsets = offsets - exclusive.repeat_interleave(
        expand_deg, output_size=total)
    neighbors = col[rowptr[expand].repeat_interleave(expand_deg,
                                                     output_size=total) +
                    offsets]
    matched = _hits_in_sorted_slices(
        col,
        neighbors,
        rowptr[search].repeat_interleave(expand_deg, output_size=total),
        rowptr[search + 1].repeat_interleave(expand_deg, output_size=total),
    )
    # ``0 * NaN`` is ``NaN``. Drop unmatched rows instead of scaling them.
    gathered = x[neighbors]
    selected = torch.where(
        matched.unsqueeze(-1),
        gathered,
        torch.zeros_like(gathered),
    )
    return scatter(
        selected,
        pair_idx,
        dim=0,
        dim_size=num_pairs,
        reduce='sum',
    )


class NCNLinkPredictor(torch.nn.Module):
    r"""The Neural Common Neighbor (NCN) link predictor from the
    `"Neural Common Neighbor with Completion for Link Prediction"
    <https://arxiv.org/abs/2302.00890>`_ paper.

    Scores a pair :math:`(i, j)` from embeddings of one MPNN run.
    The score is the released :obj:`cn1` head. Official
    :obj:`CNLinkPredictor` lives in the
    `NeuralCommonNeighbor <https://github.com/GraphPKU/NeuralCommonNeighbor>`_
    repository:

    .. math::

        \mathrm{MLP}\bigl(\beta \cdot \mathrm{MLP}(
        \textstyle\sum_{u \in N(i) \cap N(j)} \mathbf{x}_u)
        + \mathrm{MLP}(\mathbf{x}_i \odot \mathbf{x}_j)\bigr).

    :obj:`beta` is a scalar parameter initialized to :obj:`1`. Each MLP has
    two layers. Equation 9 concatenates the raw product and the raw sum.
    This head projects each term, scales the sum by :obj:`beta`, adds, and
    projects. The tables also train a node residual, layer norm, and a tail
    activation.

    Pass embeddings computed on the target-masked graph, for example from
    :class:`~torch_geometric.transforms.RandomLinkSplit` with
    :obj:`disjoint_train_ratio` greater than :obj:`0`, and pass that same
    :obj:`edge_index` or its :func:`common_neighbor_adj`. Build that
    adjacency once per split. A neighbor-sampled :obj:`edge_index` includes
    only common neighbors that remain in the subgraph. An empty intersection
    pools to the zero vector. :obj:`cn_mlp` still runs on that vector, so
    its bias can remain in the score. Keep :obj:`norm` at :obj:`None` so
    scores do not depend on batch statistics of the pair batch. The module
    scores undirected homogeneous graphs and ignores edge weights. Training
    negatives must exclude the message-passing edges and every positive from
    the train, validation, and test splits, in both directions. The Cora
    example builds that exclusion graph.

    Args:
        in_channels (int): Size of each input embedding.
        hidden_channels (int): Size of each hidden embedding.
        out_channels (int, optional): Size of each output.
            (default: :obj:`1`)
        dropout (float, optional): Dropout probability.
            (default: :obj:`0.0`)
        norm (str, optional): Normalization passed to each MLP.
            (default: :obj:`None`)
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int = 1,
        dropout: float = 0.0,
        norm: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels

        self.cn_mlp = MLP(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=hidden_channels,
            num_layers=2,
            dropout=dropout,
            norm=norm,
            plain_last=True,
        )
        self.pair_mlp = MLP(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=hidden_channels,
            num_layers=2,
            dropout=dropout,
            norm=norm,
            plain_last=True,
        )
        self.out_mlp = MLP(
            in_channels=hidden_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=2,
            dropout=dropout,
            norm=norm,
            plain_last=True,
        )
        self.beta = Parameter(torch.ones(1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        r"""Resets all learnable parameters of the module."""
        self.cn_mlp.reset_parameters()
        self.pair_mlp.reset_parameters()
        self.out_mlp.reset_parameters()
        self.beta.data.fill_(1)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_label_index: Tensor,
        adj: Optional[CommonNeighborAdj] = None,
    ) -> Tensor:
        r"""Scores each pair in :obj:`edge_label_index`.

        Args:
            x (torch.Tensor): Node embeddings from one MPNN run.
            edge_index (torch.Tensor): Target-masked graph connectivity.
                Ignored when :obj:`adj` is set.
            edge_label_index (torch.Tensor): Pairs to score.
            adj (CommonNeighborAdj, optional): Prepared undirected CSR.
                A hand-built CSR must already be coalesced and sorted.
                (default: :obj:`None`)

        Returns:
            torch.Tensor: Logits of shape :obj:`[num_pairs]` when
            :obj:`out_channels` is :obj:`1`, otherwise
            :obj:`[num_pairs, out_channels]`.
        """
        pool = common_neighbor_pool(
            x,
            edge_index,
            edge_label_index,
            adj=adj,
        )
        src, dst = edge_label_index[0], edge_label_index[1]
        pair = self.pair_mlp(x[src] * x[dst])
        structural = self.cn_mlp(pool)
        out = self.out_mlp(self.beta * structural + pair)
        if self.out_channels == 1:
            return out.view(-1)
        return out

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.hidden_channels}, out_channels={self.out_channels})')
