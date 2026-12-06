# Parts of this file are adapted from the official RelGNN implementation
# (https://github.com/snap-stanford/RelGNN, files `examples/atomic_routes.py`,
# `examples/relgnn_conv.py`, `examples/relgnn_hetero_conv.py` and
# `examples/relgnn_nn.py`), which is released under the MIT License:
#
# Copyright (c) 2023 RelBench Team
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to
# deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
# sell copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
# IN THE SOFTWARE.
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from torch_geometric.nn.conv import SAGEConv, TransformerConv
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.module_dict import ModuleDict
from torch_geometric.nn.norm import LayerNorm
from torch_geometric.typing import EdgeType, Metadata, NodeType

# An atomic route is given by the edge types it traverses: `((src, rel, dst),)`
# for a single foreign key, and `((src, rel_1, mid), (mid, rel_2, dst))`
# through a table `mid` with multiple foreign keys.
AtomicRoute = Tuple[EdgeType, ...]


def _infer_foreign_keys(
        edge_types: List[EdgeType]) -> Dict[EdgeType, EdgeType]:
    r"""Maps every foreign key edge type :obj:`(fkey_table, "f2p_<col>",
    pkey_table)` to its reverse :obj:`(pkey_table, "rev_f2p_<col>",
    fkey_table)`, following the naming convention of RelBench. Every edge type
    needs to be one of the two.
    """
    foreign_keys: Dict[EdgeType, EdgeType] = {}
    for edge_type in edge_types:
        fkey_table, rel, pkey_table = edge_type
        if not rel.startswith('f2p_'):
            continue
        rev_edge_type = (pkey_table, f'rev_{rel}', fkey_table)
        if rev_edge_type not in edge_types:
            raise ValueError(f"The foreign key edge type {edge_type} has no "
                             f"reverse edge type {rev_edge_type} in "
                             f"'metadata'. RelGNN passes messages in both "
                             f"directions of every foreign key")
        foreign_keys[edge_type] = rev_edge_type

    if len(foreign_keys) == 0:
        raise ValueError("Could not infer any foreign key from 'metadata' "
                         "since no relation follows the RelBench naming "
                         "convention 'f2p_<col>'")

    covered = set(foreign_keys) | set(foreign_keys.values())
    uncovered = [e for e in edge_types if e not in covered]
    if len(uncovered) > 0:
        raise ValueError(f"The edge types {uncovered} of 'metadata' are "
                         f"neither a foreign key nor the reverse of one")
    return foreign_keys


def _get_atomic_routes(
        foreign_keys: Dict[EdgeType, EdgeType]) -> List[AtomicRoute]:
    r"""Derives the atomic routes from the foreign keys, in the order of the
    official implementation, which fixes the order in which parameters are
    initialized and messages are summed up.
    """
    # A self-reference gets its own route in each direction, even when the
    # same table has other foreign keys.
    groups: Dict[Tuple[str, ...], List[Tuple[EdgeType, EdgeType]]] = {}
    for fkey_edge_type, rev_edge_type in foreign_keys.items():
        fkey_table, rel, pkey_table = fkey_edge_type
        key = (fkey_table, rel) if fkey_table == pkey_table else (fkey_table, )
        groups.setdefault(key, []).append((fkey_edge_type, rev_edge_type))

    routes: List[AtomicRoute] = []
    for group in groups.values():
        if len(group) == 1:  # Single foreign key: `f -> p` and `p -> f`.
            fkey_edge_type, rev_edge_type = group[0]
            routes.append((fkey_edge_type, ))
            routes.append((rev_edge_type, ))
        else:  # Multiple foreign keys: `s -> m -> d` per ordered pair.
            for mid_to_dst, _ in group:
                for mid_to_src, src_to_mid in group:
                    if mid_to_src != mid_to_dst:
                        routes.append((src_to_mid, mid_to_dst))
    return routes


def _route_key(route: AtomicRoute) -> Tuple[str, ...]:
    r"""Flattens a route into the key of its module, which names its
    parameters in the :obj:`state_dict`.
    """
    if len(route) == 1:
        return route[0]
    (src, rel_1, mid), (_, rel_2, dst) = route
    return (src, rel_1, mid, rel_2, dst)


class _RouteConv(torch.nn.Module):
    r"""Attention along a route :obj:`src -> dst` of a single foreign key
    (:obj:`"dim-dim"` in the official implementation).
    """
    def __init__(self, in_channels: int, out_channels: int, heads: int):
        super().__init__()
        # Each head produces out_channels features. The route projects them
        # back to the width shared by all routes.
        self.attn = TransformerConv(in_channels, out_channels, heads=heads)
        self.lin = Linear(heads * out_channels, out_channels)

    def reset_parameters(self):
        self.attn.reset_parameters()
        self.lin.reset_parameters()

    def forward(self, x_src: Tensor, x_dst: Tensor,
                edge_index: Tensor) -> Tensor:
        return self.lin(self.attn((x_src, x_dst), edge_index))


class _CompositeRouteConv(torch.nn.Module):
    r"""Composite message passing along a route :obj:`src -> mid -> dst`
    (:obj:`"dim-fact-dim"` in the official implementation). Returns the
    messages to :obj:`dst` and the fused features of :obj:`mid`.
    """
    def __init__(self, in_channels: int, out_channels: int, heads: int):
        super().__init__()
        # `SAGEConv` with sum aggregation implements the fusion: since every
        # `mid` row references at most one `src` row, it computes
        # `W_1 h_mid + W_2 h_src + b`, or `W_1 h_mid + b` if the referenced
        # row is missing from the subgraph. `W_1` is in `lin_r`, and `W_2` and
        # `b` are in `lin_l`. `attn` and `lin` are as in `_RouteConv`:
        self.fuse = SAGEConv(in_channels, out_channels, aggr='sum')
        self.attn = TransformerConv((out_channels, in_channels), out_channels,
                                    heads=heads)
        self.lin = Linear(heads * out_channels, out_channels)

    def reset_parameters(self):
        self.fuse.reset_parameters()
        self.attn.reset_parameters()
        self.lin.reset_parameters()

    def forward(
        self,
        x_src: Tensor,
        x_mid: Tensor,
        x_dst: Tensor,
        edge_index_src_mid: Tensor,
        edge_index_mid_dst: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        x_fuse = self.fuse((x_src, x_mid), edge_index_src_mid)
        out = self.lin(self.attn((x_fuse, x_dst), edge_index_mid_dst))
        return out, x_fuse


class _RelGNNLayer(torch.nn.Module):
    r"""Passes messages along every atomic route and sums them up per node
    type.
    """
    def __init__(
        self,
        routes: List[AtomicRoute],
        in_channels: int,
        out_channels: int,
        heads: int,
    ):
        super().__init__()
        self.routes = routes

        convs: Dict[Tuple[str, ...], torch.nn.Module] = {}
        for route in routes:
            conv_cls = _RouteConv if len(route) == 1 else _CompositeRouteConv
            convs[_route_key(route)] = conv_cls(in_channels, out_channels,
                                                heads)
        self.convs = ModuleDict(convs)

    def reset_parameters(self):
        for conv in self.convs.values():
            conv.reset_parameters()

    def forward(
        self,
        x_dict: Dict[NodeType, Tensor],
        edge_index_dict: Dict[EdgeType, Tensor],
    ) -> Dict[NodeType, Tensor]:
        out_dict: Dict[NodeType, List[Tensor]] = {}
        for route in self.routes:
            conv = self.convs[_route_key(route)]
            if len(route) == 1:
                src, _, dst = route[0]
                out = conv(x_dict[src], x_dict[dst], edge_index_dict[route[0]])
                out_dict.setdefault(dst, []).append(out)
            else:
                (src, _, mid), (_, _, dst) = route
                out, x_fuse = conv(x_dict[src], x_dict[mid], x_dict[dst],
                                   edge_index_dict[route[0]],
                                   edge_index_dict[route[1]])
                out_dict.setdefault(dst, []).append(out)
                # The official model also carries the fused rows into the
                # next layer as features of the intermediate table.
                out_dict.setdefault(mid, []).append(x_fuse)

        return {
            node_type: torch.stack(outs, dim=0).sum(dim=0)
            for node_type, outs in out_dict.items()
        }


class RelGNN(torch.nn.Module):
    r"""The RelGNN model from the `"RelGNN: Composite Message Passing for
    Relational Deep Learning" <https://arxiv.org/abs/2502.06784>`_ paper for
    predictions on relational entity graphs, *i.e.* heterogeneous graphs in
    which node types are database tables, nodes are rows, and edge types are
    primary-foreign key links.

    RelGNN passes messages along *atomic routes*, which are derived from the
    foreign keys of the database schema:

    1. A table :obj:`f` with a single foreign key into another table
       :obj:`p` induces the routes :obj:`f -> p` and :obj:`p -> f`.
    2. A table :obj:`m` with multiple foreign keys into other tables induces
       a route :obj:`s -> m -> d` for every ordered pair of two distinct such
       foreign keys, into tables :obj:`s` and :obj:`d` (which may be the
       same table). It connects the two rows that a row of :obj:`m`
       references in a single step.
    3. Every self-referencing foreign key of a table :obj:`t` induces the
       routes :obj:`t -> t` along the foreign key and along its reverse.

    Along a route :math:`r = (s \to m \to d)`, every row :math:`u` of
    :math:`m` first fuses its features with those of the row of :math:`s` it
    references via the foreign key of :math:`r`,

    .. math::
        \mathbf{h}^{r}_{u} = \mathbf{W}^{r}_1 \mathbf{h}_u +
        \mathbf{W}^{r}_2 \sum_{v \in \mathcal{N}^{r}_s(u)} \mathbf{h}_v,

    and every row :math:`i` of :math:`d` then attends over all rows
    :math:`u \in \mathcal{N}^{r}_m(i)` of :math:`m` that reference it via
    the foreign key of :math:`r`,

    .. math::
        \mathbf{m}^{r}_i = \mathbf{W}^{r}_{\textrm{out}} \left(
        \mathbf{W}^{r}_{\textrm{skip}} \mathbf{h}_i + \Big\Vert_{k=1}^{H}
        \sum_{u \in \mathcal{N}^{r}_m(i)} \alpha^{r,k}_{i,u}
        \mathbf{W}^{r,k}_V \mathbf{h}^{r}_u \right),
        \quad
        \alpha^{r,k}_{i,u} =
        \underset{u \in \mathcal{N}^{r}_m(i)}{\mathrm{softmax}}
        \left( \frac{(\mathbf{W}^{r,k}_Q \mathbf{h}_i)^{\top}
        \mathbf{W}^{r,k}_K \mathbf{h}^{r}_u}{\sqrt{C}} \right),

    with bias terms omitted, :math:`H` heads and :math:`C` hidden channels
    per head. Neighborhoods are read from the given edge indices, and every
    edge counts as a separate neighbor. Along a route :math:`r = (s \to d)`,
    the fused features :math:`\mathbf{h}^{r}_u` are replaced by the features
    of the rows :math:`u \in \mathcal{N}^{r}_s(i)` of :math:`s` that are
    linked to :math:`i` by :math:`r`. Finally, every row :math:`i` of a table
    :math:`t` sums up the messages of all routes ending in :math:`t` and its
    fused features of all routes passing through :math:`t`:

    .. math::
        \mathbf{h}'_i = \mathrm{ReLU} \left( \mathrm{LayerNorm}_t \left(
        \sum_{r \, : \, \mathrm{dst}(r) = t} \mathbf{m}^{r}_i +
        \sum_{r \, : \, \mathrm{mid}(r) = t} \mathbf{h}^{r}_i \right) \right).

    Here, :math:`\mathrm{LayerNorm}_t` normalizes every row over its
    channels, with learnable affine parameters per layer and table. Every
    route has its own weights in every layer. After :obj:`num_layers` layers,
    a linear head maps the embeddings of :obj:`target_node_type` to
    predictions.

    .. note::

        Foreign keys are inferred from the edge types, which need to follow
        the naming of RelBench's :meth:`make_pkey_fkey_graph` and
        :meth:`~torch_geometric.contrib.utils.from_relbench`, *i.e.*
        :obj:`(fkey_table, "f2p_<col>", pkey_table)` and its reverse
        :obj:`(pkey_table, "rev_f2p_<col>", fkey_table)`.

    .. note::

        RelGNN is agnostic to time. For temporal tasks, sample subgraphs via
        :class:`~torch_geometric.loader.NeighborLoader` with
        :obj:`time_attr` and :obj:`input_time`, and add relative time
        encodings to the input features. See
        `examples/contrib/relgnn_relbench.py <https://github.com/pyg-team/
        pytorch_geometric/blob/master/examples/contrib/relgnn_relbench.py>`_
        for an example on RelBench.

    .. note::

        This model computes the same function as the message passing layers
        and prediction head of the `official implementation
        <https://github.com/snap-stanford/RelGNN>`_ with :obj:`aggr="sum"`,
        without :obj:`simplified_MP` and with :obj:`in_channels ==
        hidden_channels`. As in the official implementation, and unlike the
        equations of the paper, every route projects its attention heads with
        :math:`\mathbf{W}^{r}_{\textrm{out}}`, intermediate tables are
        updated with their fused features, and layer normalization and ReLU
        follow every layer.

    Args:
        in_channels (int): Size of each input sample.
        hidden_channels (int): Size of each hidden sample and of each
            attention head.
        out_channels (int): Size of each output sample.
        num_layers (int): Number of message passing layers. With zero layers,
            the prediction head acts directly on the target table's features.
        metadata (Tuple[List[str], List[Tuple[str, str, str]]]): The metadata
            of the graph, *i.e.* its node and edge types. See
            :meth:`torch_geometric.data.HeteroData.metadata` for more
            information. Every edge type needs to be a foreign key or the
            reverse of one.
        target_node_type (str): The node type to make predictions for.
        heads (int, optional): Number of attention heads per route. Must be
            positive. (default: :obj:`1`)

    Examples:
        Each result row references one driver and one race. This gives two
        composite routes, one in each direction through the results table.

        >>> import torch
        >>> from torch_geometric.data import HeteroData
        >>> from torch_geometric.contrib.nn.models import RelGNN
        >>> data = HeteroData()
        >>> data['drivers'].x = torch.randn(2, 4)
        >>> data['races'].x = torch.randn(1, 4)
        >>> data['results'].x = torch.randn(2, 4)
        >>> for table, key, ids in [('drivers', 'driverId', [0, 1]),
        ...                         ('races', 'raceId', [0, 0])]:
        ...     edges = torch.tensor([[0, 1], ids])
        ...     data['results', f'f2p_{key}', table].edge_index = edges
        ...     reverse = (table, f'rev_f2p_{key}', 'results')
        ...     data[reverse].edge_index = edges.flip(0)
        >>> model = RelGNN(4, 8, 1, 1, data.metadata(),
        ...                target_node_type='drivers')
        >>> model(data.x_dict, data.edge_index_dict).shape
        torch.Size([2, 1])
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        metadata: Metadata,
        *,
        target_node_type: NodeType,
        heads: int = 1,
    ):
        super().__init__()

        if num_layers < 0:
            raise ValueError("'num_layers' must be non-negative")
        if heads < 1:
            raise ValueError("'heads' must be positive")

        node_types, edge_types = metadata
        self.atomic_routes = _get_atomic_routes(
            _infer_foreign_keys(edge_types))

        # Isolated tables receive no messages and need no normalization.
        updated = {dst for route in self.atomic_routes for _, _, dst in route}
        node_types = [t for t in node_types if t in updated]
        if target_node_type not in node_types:
            raise ValueError(f"'target_node_type' {target_node_type!r} does "
                             f"not take part in any foreign key")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.target_node_type = target_node_type
        self.heads = heads

        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        for i in range(num_layers):
            channels = in_channels if i == 0 else hidden_channels
            self.convs.append(
                _RelGNNLayer(self.atomic_routes, channels, hidden_channels,
                             heads))
            self.norms.append(
                ModuleDict({
                    t: LayerNorm(hidden_channels, mode='node')
                    for t in node_types
                }))
        self.head = Linear(in_channels if num_layers == 0 else hidden_channels,
                           out_channels)

        self.reset_parameters()

    def reset_parameters(self):
        r"""Resets all learnable parameters of the module."""
        for conv in self.convs:
            conv.reset_parameters()
        for norm_dict in self.norms:
            for norm in norm_dict.values():
                norm.reset_parameters()
        self.head.reset_parameters()

    def forward(
        self,
        x_dict: Dict[NodeType, Tensor],
        edge_index_dict: Dict[EdgeType, Tensor],
    ) -> Tensor:
        r"""Predicts one output vector per row of the target table.

        Args:
            x_dict (Dict[str, torch.Tensor]): The node features of every node
                type that takes part in a foreign key. Each tensor has shape
                :obj:`[num_nodes, in_channels]`.
            edge_index_dict (Dict[Tuple[str, str, str], torch.Tensor]): The
                edge indices of every foreign key and reverse edge type. Use
                a tensor of shape :obj:`[2, 0]` for a relation with no edges.

        Returns:
            torch.Tensor: Raw predictions of shape
            :obj:`[num_target_nodes, out_channels]`, in the order of
            :obj:`x_dict[target_node_type]`. In mini-batches of
            :class:`~torch_geometric.loader.NeighborLoader`, the first
            :obj:`batch[target_node_type].batch_size` rows belong to the seed
            nodes.
        """
        for conv, norm_dict in zip(self.convs, self.norms):
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {
                node_type: norm_dict[node_type](x).relu()
                for node_type, x in x_dict.items()
            }
        return self.head(x_dict[self.target_node_type])

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, num_layers={self.num_layers}, '
                f'num_routes={len(self.atomic_routes)}, heads={self.heads}, '
                f'target_node_type={self.target_node_type!r})')
