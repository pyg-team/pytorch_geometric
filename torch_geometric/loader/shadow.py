import copy
from typing import Optional

import torch
from torch import Tensor

from torch_geometric import EdgeIndex
from torch_geometric.data import Batch, Data
from torch_geometric.index import index2ptr, ptr2index
from torch_geometric.typing import (
    WITH_PYG_EGO_SAMPLE,
    WITH_TORCH_SPARSE,
    SparseTensor,
    pyg_lib,
)
from torch_geometric.utils import sort_edge_index


class ShaDowKHopSampler(torch.utils.data.DataLoader):
    r"""The ShaDow :math:`k`-hop sampler from the `"Decoupling the Depth and
    Scope of Graph Neural Networks" <https://arxiv.org/abs/2201.07858>`_ paper.
    Given a graph in a :obj:`data` object, the sampler will create shallow,
    localized subgraphs.
    A deep GNN on this local graph then smooths the informative local signals.

    .. note::

        For an example of using :class:`ShaDowKHopSampler`, see
        `examples/shadow.py <https://github.com/pyg-team/
        pytorch_geometric/blob/master/examples/shadow.py>`_.

    Args:
        data (torch_geometric.data.Data): The graph data object.
        depth (int): The depth/number of hops of the localized subgraph.
        num_neighbors (int): The number of neighbors to sample for each node in
            each hop.
        node_idx (LongTensor or BoolTensor, optional): The nodes that should be
            considered for creating mini-batches.
            If set to :obj:`None`, all nodes will be
            considered.
        replace (bool, optional): If set to :obj:`True`, will sample neighbors
            with replacement. (default: :obj:`False`)
        **kwargs (optional): Additional arguments of
            :class:`torch.utils.data.DataLoader`, such as :obj:`batch_size` or
            :obj:`num_workers`.
    """
    def __init__(self, data: Data, depth: int, num_neighbors: int,
                 node_idx: Optional[Tensor] = None, replace: bool = False,
                 **kwargs):

        if not WITH_PYG_EGO_SAMPLE and not WITH_TORCH_SPARSE:
            raise ImportError(
                f"'{self.__class__.__name__}' requires either 'pyg-lib' "
                "or 'torch-sparse'")

        self.data = copy.copy(data)
        self.depth = depth
        self.num_neighbors = num_neighbors
        self.replace = replace

        self.is_sparse_tensor = data.edge_index is None
        if not self.is_sparse_tensor:
            # Sample incoming edges and remember their original positions.
            edge_index = data.edge_index
            if isinstance(edge_index, EdgeIndex):
                edge_index = edge_index.as_tensor()
            (self.col, row), self.value = sort_edge_index(
                edge_index.cpu().long(),
                torch.arange(edge_index.size(1)),
                num_nodes=data.num_nodes,
                sort_by_row=False,
            )
            self.rowptr = index2ptr(row, data.num_nodes)
        else:
            adj_t = data.adj_t.cpu()
            if isinstance(adj_t, Tensor):
                if adj_t.layout != torch.sparse_csr:
                    raise ValueError("Expected 'adj_t' in sparse CSR format")
                self.rowptr = adj_t.crow_indices().long()
                self.col = adj_t.col_indices().long()
                self.value = adj_t.values()
            else:
                self.rowptr, self.col, self.value = adj_t.csr()

        if node_idx is None:
            node_idx = torch.arange(self.rowptr.numel() - 1)
        elif node_idx.dtype == torch.bool:
            node_idx = node_idx.nonzero(as_tuple=False).view(-1)
        self.node_idx = node_idx

        super().__init__(node_idx.tolist(), collate_fn=self.__collate__,
                         **kwargs)

    def __collate__(self, n_id):
        n_id = torch.tensor(n_id)

        if WITH_PYG_EGO_SAMPLE:
            sample = pyg_lib.sampler.ego_k_hop_sample_adj
        else:
            sample = torch.ops.torch_sparse.ego_k_hop_sample_adj
        out = sample(self.rowptr, self.col, n_id, self.depth,
                     self.num_neighbors, self.replace)
        rowptr, col, n_id, e_id, ptr, root_n_id = out

        batch = Batch(batch=ptr2index(ptr, n_id.numel()), ptr=ptr)
        batch.root_n_id = root_n_id

        if self.is_sparse_tensor and isinstance(self.data.adj_t, Tensor):
            batch.adj_t = torch.sparse_csr_tensor(
                rowptr, col, self.value[e_id],
                size=(n_id.numel(), n_id.numel()) + self.value.shape[1:])
        elif self.is_sparse_tensor:
            batch.adj_t = SparseTensor(
                rowptr=rowptr, col=col,
                value=self.value[e_id] if self.value is not None else None,
                sparse_sizes=(n_id.numel(), n_id.numel()), is_sorted=True,
                trust_data=True)
        else:
            row = ptr2index(rowptr, col.numel())
            batch.edge_index, e_id = sort_edge_index(
                torch.stack([col, row]),
                self.value[e_id],
                num_nodes=n_id.numel(),
            )

        for k, v in self.data:
            if k in ['edge_index', 'adj_t', 'num_nodes', 'batch', 'ptr']:
                continue
            if k == 'y' and v.size(0) == self.data.num_nodes:
                batch[k] = v[n_id][root_n_id]
            elif isinstance(v, Tensor) and self.data.is_node_attr(k):
                batch[k] = v[n_id]
            elif isinstance(v, Tensor) and self.data.is_edge_attr(k):
                batch[k] = v[e_id]
            else:
                batch[k] = v

        return batch
