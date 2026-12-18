from typing import List, Optional

import pytest
import torch
from torch import Tensor

from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GraphConv
from torch_geometric.testing import withPackage
from torch_geometric.transforms import ToSparseTensor
from torch_geometric.utils import (
    to_edge_index,
    to_torch_sparse_tensor,
    trim_to_layer,
)
from torch_geometric.utils._trim_to_layer import trim_sparse_tensor


@pytest.mark.parametrize('layout', [torch.sparse_csr, torch.sparse_coo])
def test_trim_sparse_tensor(layout):
    edge_index = torch.tensor([[0, 0, 1, 2], [1, 2, 3, 4]])
    value = torch.arange(8).view(4, 2)
    adj = to_torch_sparse_tensor(edge_index, value, size=(5, 5), layout=layout)

    out = trim_sparse_tensor(adj, size=(3, 3), num_seed_nodes=1)
    assert out.layout == layout
    assert out.size() == (3, 3, 2)
    coords, attr = to_edge_index(out)
    assert torch.equal(coords, edge_index[:, :2])
    assert torch.equal(attr, value[:2])
    assert torch.equal(to_edge_index(adj)[0], edge_index)


@pytest.mark.parametrize('layout',
                         [torch.strided, torch.sparse_csr, torch.sparse_coo])
def test_trim_to_layer_basic(layout):
    x = torch.arange(4)
    edge_index = torch.tensor([[1, 2, 3], [0, 1, 2]])
    edge_weight = torch.arange(3)
    if layout != torch.strided:
        edge_index = to_torch_sparse_tensor(edge_index.flip(0), edge_weight,
                                            size=(4, 4), layout=layout)

    for layer in range(3):
        x, edge_index, edge_weight = trim_to_layer(
            layer=layer,
            num_sampled_nodes_per_hop=[1, 1, 1, 1],
            num_sampled_edges_per_hop=[1, 1, 1],
            x=x,
            edge_index=edge_index,
            edge_attr=edge_weight,
        )

        num_nodes = 4 - layer
        assert torch.equal(x, torch.arange(num_nodes))
        assert torch.equal(edge_weight, torch.arange(num_nodes - 1))
        assert edge_index.layout == layout
        if layout == torch.strided:
            row, col = edge_index
        else:
            assert edge_index.size() == (num_nodes, num_nodes)
            (col, row), value = to_edge_index(edge_index)
            assert torch.equal(value, edge_weight)
        assert torch.equal(row, torch.arange(1, num_nodes))
        assert torch.equal(col, torch.arange(num_nodes - 1))


def test_trim_to_layer_bipartite():
    key = ('src', 'to', 'dst')
    adj_t = to_torch_sparse_tensor(torch.tensor([[0, 0, 1], [0, 1, 2]]),
                                   size=(3, 5), layout=torch.sparse_csr)
    x, edges, _ = trim_to_layer(
        layer=1,
        num_sampled_nodes_per_hop={
            'src': [0, 3, 2],
            'dst': [1, 1, 1]
        },
        num_sampled_edges_per_hop={key: [2, 1]},
        x={
            'src': torch.arange(5),
            'dst': torch.arange(3)
        },
        edge_index={key: adj_t},
    )
    assert edges[key].size() == (x['dst'].numel(), x['src'].numel())
    assert edges[key].crow_indices().tolist() == [0, 2, 2]
    assert edges[key].col_indices().tolist() == [0, 1]


def test_trim_to_layer_repeated_edges():
    adj_t = torch.sparse_coo_tensor(torch.tensor([[0, 0, 1], [1, 1, 2]]),
                                    torch.tensor([1., 2., 3.]), (3, 3))
    out = trim_sparse_tensor(adj_t, (2, 2), num_seed_nodes=1)
    assert not out.is_coalesced()
    assert out._values().tolist() == [1., 2.]
    assert out._indices().tolist() == [[0, 0], [1, 1]]


def test_trim_to_layer_hetero():
    x = {'v': torch.arange(4)}
    edge_index = {('v', 'to', 'v'): torch.tensor([[1, 2, 3], [0, 1, 2]])}
    edge_weight = {('v', 'to', 'v'): torch.arange(3)}

    num_sampled_nodes_per_hop = {'v': [1, 1, 1, 1]}
    num_sampled_edges_per_hop = {('v', 'to', 'v'): [1, 1, 1]}

    x, edge_index, edge_weight = trim_to_layer(
        layer=1,
        num_sampled_nodes_per_hop=num_sampled_nodes_per_hop,
        num_sampled_edges_per_hop=num_sampled_edges_per_hop,
        x=x,
        edge_index=edge_index,
        edge_attr=edge_weight,
    )
    assert torch.equal(x['v'], torch.arange(3))
    assert edge_index['v', 'to', 'v'].tolist() == [[1, 2], [0, 1]]
    assert torch.equal(edge_weight['v', 'to', 'v'], torch.arange(2))


class GNN(torch.nn.Module):
    def __init__(self, num_layers: int):
        super().__init__()

        self.convs = torch.nn.ModuleList(
            GraphConv(16, 16) for _ in range(num_layers))

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor],
        num_sampled_nodes: Optional[List[int]] = None,
        num_sampled_edges: Optional[List[int]] = None,
    ) -> Tensor:
        for i, conv in enumerate(self.convs):
            if num_sampled_nodes is not None:
                x, edge_index, edge_weight = trim_to_layer(
                    i, num_sampled_nodes, num_sampled_edges, x, edge_index,
                    edge_weight)
            x = conv(x, edge_index, edge_weight)
        return x


@withPackage('pyg_lib')
@pytest.mark.parametrize('sparse', [False, True])
def test_trim_to_layer_with_neighbor_loader(sparse):
    x = torch.randn(14, 16)
    edge_index = torch.tensor([
        [2, 3, 4, 5, 7, 7, 10, 11, 12, 13],
        [0, 1, 2, 3, 2, 3, 7, 7, 7, 7],
    ])
    edge_weight = torch.rand(edge_index.size(1))
    data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight)

    if sparse:
        data = ToSparseTensor()(data)
    loader = NeighborLoader(
        data,
        num_neighbors=[1, 2, 4],
        batch_size=2,
        shuffle=False,
    )
    batch = next(iter(loader))

    model = GNN(num_layers=3)
    edges = batch.adj_t if sparse else batch.edge_index
    out1 = model(batch.x, edges, batch.edge_weight)[:2]
    assert out1.size() == (2, 16)

    out2 = model(batch.x, edges, batch.edge_weight, batch.num_sampled_nodes,
                 batch.num_sampled_edges)[:2]
    assert out2.size() == (2, 16)

    assert torch.allclose(out1, out2, atol=1e-6)
