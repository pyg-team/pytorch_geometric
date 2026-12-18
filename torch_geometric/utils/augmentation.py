from itertools import repeat
from typing import Iterable, List, Optional, Set, Tuple, Union

import torch
from torch import Tensor

from torch_geometric.utils import (
    cumsum,
    is_undirected,
    negative_sampling,
    scatter,
    sort_edge_index,
)
from torch_geometric.utils.num_nodes import maybe_num_nodes


def shuffle_node(
    x: Tensor,
    batch: Optional[Tensor] = None,
    training: bool = True,
) -> Tuple[Tensor, Tensor]:
    r"""Randomly shuffle the feature matrix :obj:`x` along the
    first dimension.

    The method returns (1) the shuffled :obj:`x`, (2) the permutation
    indicating the orders of original nodes after shuffling.

    Args:
        x (FloatTensor): The feature matrix.
        batch (LongTensor, optional): Batch vector
            :math:`\mathbf{b} \in {\{ 0, \ldots, B-1\}}^N`, which assigns each
            node to a specific example. Must be ordered. (default: :obj:`None`)
        training (bool, optional): If set to :obj:`False`, this operation is a
            no-op. (default: :obj:`True`)

    :rtype: (:class:`FloatTensor`, :class:`LongTensor`)

    Example:
        >>> # Standard case
        >>> x = torch.tensor([[0, 1, 2],
        ...                   [3, 4, 5],
        ...                   [6, 7, 8],
        ...                   [9, 10, 11]], dtype=torch.float)
        >>> x, node_perm = shuffle_node(x)
        >>> x
        tensor([[ 3.,  4.,  5.],
                [ 9., 10., 11.],
                [ 0.,  1.,  2.],
                [ 6.,  7.,  8.]])
        >>> node_perm
        tensor([1, 3, 0, 2])

        >>> # For batched graphs as inputs
        >>> batch = torch.tensor([0, 0, 1, 1])
        >>> x, node_perm = shuffle_node(x, batch)
        >>> x
        tensor([[ 3.,  4.,  5.],
                [ 0.,  1.,  2.],
                [ 9., 10., 11.],
                [ 6.,  7.,  8.]])
        >>> node_perm
        tensor([1, 0, 3, 2])
    """
    if not training:
        perm = torch.arange(x.size(0), device=x.device)
        return x, perm
    if batch is None:
        perm = torch.randperm(x.size(0), device=x.device)
        return x[perm], perm
    num_nodes = scatter(batch.new_ones(x.size(0)), batch, dim=0, reduce='sum')
    ptr = cumsum(num_nodes)
    perm = torch.cat([
        torch.randperm(n, device=x.device) + offset
        for offset, n in zip(ptr[:-1], num_nodes)
    ])
    return x[perm], perm


def mask_feature(
    x: Tensor,
    p: float = 0.5,
    mode: str = 'col',
    fill_value: float = 0.,
    training: bool = True,
) -> Tuple[Tensor, Tensor]:
    r"""Randomly masks feature from the feature matrix
    :obj:`x` with probability :obj:`p` using samples from
    a Bernoulli distribution.

    The method returns (1) the retained :obj:`x`, (2) the feature
    mask broadcastable with :obj:`x` (:obj:`mode='row'` and :obj:`mode='col'`)
    or with the same shape as :obj:`x` (:obj:`mode='all'`),
    indicating where features are retained.

    Args:
        x (FloatTensor): The feature matrix.
        p (float, optional): The masking ratio. (default: :obj:`0.5`)
        mode (str, optional): The masked scheme to use for feature masking.
            (:obj:`"row"`, :obj:`"col"` or :obj:`"all"`).
            If :obj:`mode='col'`, will mask entire features of all nodes
            from the feature matrix. If :obj:`mode='row'`, will mask entire
            nodes from the feature matrix. If :obj:`mode='all'`, will mask
            individual features across all nodes. (default: :obj:`'col'`)
        fill_value (float, optional): The value for masked features in the
            output tensor. (default: :obj:`0`)
        training (bool, optional): If set to :obj:`False`, this operation is a
            no-op. (default: :obj:`True`)

    :rtype: (:class:`FloatTensor`, :class:`BoolTensor`)

    Examples:
        >>> # Masked features are column-wise sampled
        >>> x = torch.tensor([[1, 2, 3],
        ...                   [4, 5, 6],
        ...                   [7, 8, 9]], dtype=torch.float)
        >>> x, feat_mask = mask_feature(x)
        >>> x
        tensor([[1., 0., 3.],
                [4., 0., 6.],
                [7., 0., 9.]]),
        >>> feat_mask
        tensor([[True, False, True]])

        >>> # Masked features are row-wise sampled
        >>> x, feat_mask = mask_feature(x, mode='row')
        >>> x
        tensor([[1., 2., 3.],
                [0., 0., 0.],
                [7., 8., 9.]]),
        >>> feat_mask
        tensor([[True], [False], [True]])

        >>> # Masked features are uniformly sampled
        >>> x, feat_mask = mask_feature(x, mode='all')
        >>> x
        tensor([[0., 0., 0.],
                [4., 0., 6.],
                [0., 0., 9.]])
        >>> feat_mask
        tensor([[False, False, False],
                [True, False,  True],
                [False, False,  True]])
    """
    if p < 0. or p > 1.:
        raise ValueError(f'Masking ratio has to be between 0 and 1 '
                         f'(got {p}')
    if not training or p == 0.0:
        return x, torch.ones_like(x, dtype=torch.bool)
    assert mode in ['row', 'col', 'all']

    if mode == 'row':
        mask = torch.rand(x.size(0), device=x.device) >= p
        mask = mask.view(-1, 1)
    elif mode == 'col':
        mask = torch.rand(x.size(1), device=x.device) >= p
        mask = mask.view(1, -1)
    else:
        mask = torch.rand_like(x) >= p

    x = x.masked_fill(~mask, fill_value)
    return x, mask


def add_random_edge(
    edge_index: Tensor,
    p: float = 0.5,
    force_undirected: bool = False,
    num_nodes: Optional[Union[int, Tuple[int, int]]] = None,
    training: bool = True,
) -> Tuple[Tensor, Tensor]:
    r"""Randomly adds edges to :obj:`edge_index`.

    The method returns (1) the retained :obj:`edge_index`, (2) the added
    edge indices.

    Args:
        edge_index (LongTensor): The edge indices.
        p (float): Ratio of added edges to the existing edges.
            (default: :obj:`0.5`)
        force_undirected (bool, optional): If set to :obj:`True`,
            added edges will be undirected.
            (default: :obj:`False`)
        num_nodes (int, Tuple[int], optional): The overall number of nodes,
            *i.e.* :obj:`max_val + 1`, or the number of source and
            destination nodes, *i.e.* :obj:`(max_src_val + 1, max_dst_val + 1)`
            of :attr:`edge_index`. (default: :obj:`None`)
        training (bool, optional): If set to :obj:`False`, this operation is a
            no-op. (default: :obj:`True`)

    :rtype: (:class:`LongTensor`, :class:`LongTensor`)

    Examples:
        >>> # Standard case
        >>> edge_index = torch.tensor([[0, 1, 1, 2, 2, 3],
        ...                            [1, 0, 2, 1, 3, 2]])
        >>> edge_index, added_edges = add_random_edge(edge_index, p=0.5)
        >>> edge_index
        tensor([[0, 1, 1, 2, 2, 3, 2, 1, 3],
                [1, 0, 2, 1, 3, 2, 0, 2, 1]])
        >>> added_edges
        tensor([[2, 1, 3],
                [0, 2, 1]])

        >>> # The returned graph is kept undirected
        >>> edge_index, added_edges = add_random_edge(edge_index, p=0.5,
        ...                                           force_undirected=True)
        >>> edge_index
        tensor([[0, 1, 1, 2, 2, 3, 2, 1, 3, 0, 2, 1],
                [1, 0, 2, 1, 3, 2, 0, 2, 1, 2, 1, 3]])
        >>> added_edges
        tensor([[2, 1, 3, 0, 2, 1],
                [0, 2, 1, 2, 1, 3]])

        >>> # For bipartite graphs
        >>> edge_index = torch.tensor([[0, 1, 2, 3, 4, 5],
        ...                            [2, 3, 1, 4, 2, 1]])
        >>> edge_index, added_edges = add_random_edge(edge_index, p=0.5,
        ...                                           num_nodes=(6, 5))
        >>> edge_index
        tensor([[0, 1, 2, 3, 4, 5, 3, 4, 1],
                [2, 3, 1, 4, 2, 1, 1, 3, 2]])
        >>> added_edges
        tensor([[3, 4, 1],
                [1, 3, 2]])
    """
    if p < 0. or p > 1.:
        raise ValueError(f"Ratio of added edges has to be between 0 and 1 "
                         f"(got '{p}')")
    if force_undirected and isinstance(num_nodes, (tuple, list)):
        raise RuntimeError("'force_undirected' is not supported for "
                           "bipartite graphs")

    device = edge_index.device
    if not training or p == 0.0:
        edge_index_to_add = torch.tensor([[], []], device=device)
        return edge_index, edge_index_to_add

    edge_index_to_add = negative_sampling(
        edge_index=edge_index,
        num_nodes=num_nodes,
        num_neg_samples=round(edge_index.size(1) * p),
        force_undirected=force_undirected,
    )

    edge_index = torch.cat([edge_index, edge_index_to_add], dim=1)

    return edge_index, edge_index_to_add


def degree_preserving_rewire(
    edge_index: Tensor,
    num_attempts: Optional[int] = None,
    undirected: Optional[bool] = None,
    forbidden_edge_index: Optional[Tensor] = None,
    num_nodes: Optional[int] = None,
) -> Tensor:
    r"""Randomly rewires edges to keep every node's degree or, in a directed
    graph, its in-degree and out-degree.

    Each step independently picks two edges and tries a double-edge swap
    (Maslov and Sneppen, 2002, `"Specificity and Stability in Topology of
    Protein Networks" <https://arxiv.org/abs/cond-mat/0205380>`_). For
    undirected edges, the two possible pairings are equally likely. If the same
    edge is picked twice or the swap would make a self-loop, duplicate edge or
    forbidden edge, the graph stays the same. Counting these steps gives the
    chain a uniform stationary distribution over the graphs it can reach
    (Fosdick et al., 2018, `"Configuring Random Graph Models with Fixed Degree
    Sequences" <https://arxiv.org/abs/1608.00607>`_). A finite run does not
    have to be uniform.

    The input must have no duplicate edges. Graphs with fewer than two non-loop
    edges (counting each undirected pair once) are returned unchanged. Existing
    self-loops are left intact. Swaps run on CPU and use PyTorch's global
    random number generator. The returned edges are sorted and on the same
    device as the input. Edge attributes are not carried over. In directed
    graphs, some
    graphs with the same in- and out-degree sequence may not be reachable by
    these swaps.

    .. note::

        Lower accuracy after training on rewired edges mixes what the real
        edges give with what the random edges take away. Training the same
        model without edges separates the two (Duggireddy, 2026, `"Dependence
        Is Not Advantage: What Edge Randomization Measures in GNNs"
        <https://doi.org/10.83249/qxmf-k129>`_).

    .. warning::

        The default is a heuristic: it does not guarantee a uniform sample.
        When many edges are forced by the degrees, most proposals can leave
        the graph unchanged. For null-model comparisons, check whether the
        statistic of interest moves as you increase :obj:`num_attempts`.

    Args:
        edge_index (LongTensor): The edge indices.
        num_attempts (int, optional): The non-negative number of attempted
            swaps, including rejected proposals. If not supplied, it attempts
            ten swaps per non-loop edge, counting each undirected pair once.
            (default: :obj:`None`)
        undirected (bool, optional): If :obj:`True`, the input and output
            contain both directions of each undirected edge. If :obj:`None`,
            detects this automatically with
            :meth:`~torch_geometric.utils.is_undirected`.
            (default: :obj:`None`)
        forbidden_edge_index (LongTensor, optional): Pairs that must not be
            edges. In undirected mode, either orientation rules out the pair.
            Must not contain a non-loop edge present in :attr:`edge_index`.
            (default: :obj:`None`)
        num_nodes (int, optional): The number of nodes, *i.e.*
            :obj:`max_val + 1` of :attr:`edge_index` if not given.
            (default: :obj:`None`)

    :rtype: :class:`LongTensor`

    Examples:
        >>> edge_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
        >>> out = degree_preserving_rewire(edge_index)
        >>> torch.equal(out[0].bincount(), edge_index[0].bincount())
        True
    """
    device = edge_index.device
    edge_index = edge_index.to(device='cpu', dtype=torch.long)
    inferred_num_nodes = maybe_num_nodes(edge_index)
    if num_nodes is None:
        num_nodes = inferred_num_nodes
    elif num_nodes < inferred_num_nodes:
        raise ValueError("'num_nodes' is smaller than the number of nodes in "
                         "'edge_index'")

    pairs = list(zip(*edge_index.tolist()))
    if len(set(pairs)) != len(pairs):
        raise ValueError("'edge_index' contains duplicate edges; use "
                         "'coalesce' to remove them")

    if undirected is None:
        undirected = is_undirected(edge_index, num_nodes=num_nodes)
    elif undirected and not is_undirected(edge_index, num_nodes=num_nodes):
        raise ValueError("'edge_index' must be undirected when 'undirected' "
                         "is True")

    edges = [(a, b) for a, b in pairs if a != b and (not undirected or a < b)]
    num_edges = len(edges)
    if num_attempts is None:
        num_attempts = 10 * num_edges
    elif num_attempts < 0:
        raise ValueError("'num_attempts' must be non-negative")

    forbidden = set()
    if forbidden_edge_index is not None:
        for a, b in zip(*forbidden_edge_index.tolist()):
            if a == b or not (0 <= a < num_nodes and 0 <= b < num_nodes):
                continue
            if undirected and b < a:
                a, b = b, a
            forbidden.add(a * num_nodes + b)

    _swap_edges(edges, num_attempts, undirected, forbidden, num_nodes)

    if undirected:
        edges += [(b, a) for a, b in edges]
    edges += [(a, b) for a, b in pairs if a == b]
    out = torch.tensor(edges, dtype=torch.long, device='cpu').reshape(-1,
                                                                      2).t()
    return sort_edge_index(out, num_nodes=num_nodes).to(device)


def _swap_edges(
    edges: List[Tuple[int, int]],
    num_attempts: int,
    undirected: bool,
    forbidden: Set[int],
    num_nodes: int,
) -> None:
    present = {a * num_nodes + b for a, b in edges}
    if not present.isdisjoint(forbidden):
        raise ValueError("'forbidden_edge_index' contains a non-loop edge "
                         "from 'edge_index'")

    num_edges = len(edges)
    if num_edges < 2:
        return

    # Draw proposals in chunks, but check each proposal against the current
    # graph.
    chunk_size = 2**16
    for start in range(0, num_attempts, chunk_size):
        steps = min(chunk_size, num_attempts - start)
        left, right = torch.randint(num_edges, (2, steps),
                                    device='cpu').tolist()
        flips: Iterable[int]
        if undirected:
            flips = torch.randint(2, (steps, ), device='cpu').tolist()
        else:
            flips = repeat(0, steps)

        for i, j, flip in zip(left, right, flips):
            if i == j:
                continue
            a, b = edges[i]
            c, d = edges[j]
            # Reverse the second edge to propose the other undirected pairing.
            p, q = (c, d) if flip else (d, c)
            if a == p or q == b:
                continue
            u, v = (p, a) if undirected and p < a else (a, p)
            w, x = (b, q) if undirected and b < q else (q, b)
            first, second = u * num_nodes + v, w * num_nodes + x
            if (first in present or second in present or first in forbidden
                    or second in forbidden):
                continue

            present.remove(a * num_nodes + b)
            present.remove(c * num_nodes + d)
            present.add(first)
            present.add(second)
            edges[i], edges[j] = (u, v), (w, x)
