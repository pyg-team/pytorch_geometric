from typing import Union

import torch
from torch import Tensor

from torch_geometric.data import Batch, Data, HeteroData
from torch_geometric.data.datapipes import functional_transform
from torch_geometric.data.storage import AttrType
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import to_undirected


@functional_transform('to_undirected')
class ToUndirected(BaseTransform):
    r"""Converts a homogeneous or heterogeneous graph to an undirected graph
    such that :math:`(j,i) \in \mathcal{E}` for every edge
    :math:`(i,j) \in \mathcal{E}` (functional name: :obj:`to_undirected`).
    In heterogeneous graphs, will add "reverse" connections for *all* existing
    edge types.

    :obj:`Data.y` is a graph or node target unless it was imported as an edge
    attribute. Use :obj:`edge_label` for labels aligned with the edges of a
    manually constructed graph. For custom graph targets, a subclass of
    :class:`~torch_geometric.data.Data` can return :obj:`None` from
    :meth:`~torch_geometric.data.Data.__cat_dim__` to stack them along a new
    batch dimension.

    Args:
        reduce (str, optional): The reduce operation to use for merging edge
            features (:obj:`"add"`, :obj:`"mean"`, :obj:`"min"`, :obj:`"max"`,
            :obj:`"mul"`). (default: :obj:`"add"`)
        merge (bool, optional): If set to :obj:`False`, will create reverse
            edge types for connections pointing to the same source and target
            node type.
            If set to :obj:`True`, reverse edges will be merged into the
            original relation.
            This option only has effects in
            :class:`~torch_geometric.data.HeteroData` graph data.
            (default: :obj:`True`)
    """
    def __init__(self, reduce: str = "add", merge: bool = True):
        self.reduce = reduce
        self.merge = merge

    def forward(
        self,
        data: Union[Data, HeteroData],
    ) -> Union[Data, HeteroData]:
        is_batch = (isinstance(data, Batch) and isinstance(data, Data)
                    and hasattr(data, '_slice_dict') and 'ptr' in data)
        skip = {'edge_index'}
        if is_batch:
            follow_batch = [
                k for k in data._slice_dict
                if f'{k}_batch' in data and f'{k}_ptr' in data
            ]
            # Only split a batch when a field has different roles across
            # graphs and cannot be reduced as a single edge tensor.
            hints = data._store._attr_hints
            if any(isinstance(v, tuple) for v in hints.values()):
                graphs = [self(g) for g in data.to_data_list()]
                out = Batch.from_data_list(graphs, follow_batch=follow_batch)
                for key in set(data.keys()) - set(out.keys()):
                    out[key] = data[key]
                return out
            skip.update(['batch', 'ptr'])
            for key in follow_batch:
                skip.update([f'{key}_batch', f'{key}_ptr'])

        for store in data.edge_stores:
            if 'edge_index' not in store:
                continue

            nnz = store.edge_index.size(1)

            if isinstance(data, HeteroData) and (store.is_bipartite()
                                                 or not self.merge):
                src, rel, dst = store._key

                # Just reverse the connectivity and add edge attributes:
                row, col = store.edge_index
                rev_edge_index = torch.stack([col, row], dim=0)

                inv_store = data[dst, f'rev_{rel}', src]
                inv_store.edge_index = rev_edge_index
                for key, value in store.items():
                    if key == 'edge_index':
                        continue
                    if isinstance(value, Tensor) and value.size(0) == nnz:
                        inv_store[key] = value

            else:
                # An ordinary Data.y can align with nodes or belong to the
                # graph. Keep this rule when the edge count changes.
                if isinstance(data, Data):
                    data._store._set_default_attr_hint('y', AttrType.NODE)

                keys, values = [], []
                for key, value in store.items():
                    if key in skip:
                        continue

                    if store.is_edge_attr(key):
                        keys.append(key)
                        values.append(value)

                store.edge_index, values = to_undirected(
                    store.edge_index, values, reduce=self.reduce)

                for key, value in zip(keys, values):
                    store[key] = value

                if is_batch:
                    # Edges are sorted by source node after coalescing.
                    # Recompute their boundaries without changing the input.
                    row = store.edge_index[0]
                    ptr = torch.searchsorted(row, data.ptr)
                    slices = ptr.cpu()
                    data._slice_dict = data._slice_dict.copy()
                    for key in ['edge_index'] + keys:
                        if key in data._slice_dict:
                            data._slice_dict[key] = slices
                        if key in follow_batch:
                            data[f'{key}_batch'] = data.batch[row]
                            data[f'{key}_ptr'] = ptr

        return data
