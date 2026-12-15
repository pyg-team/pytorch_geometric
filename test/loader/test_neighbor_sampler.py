import numpy as np
import pytest
import torch

from torch_geometric import EdgeIndex
from torch_geometric.loader import NeighborSampler
from torch_geometric.nn.conv import GATConv, SAGEConv
from torch_geometric.typing import WITH_PYG_SAMPLE_ADJ
from torch_geometric.utils import erdos_renyi_graph, to_torch_csr_tensor

pytestmark = pytest.mark.skipif(not WITH_PYG_SAMPLE_ADJ,
                                reason="Requires 'pyg-lib'")


def test_neighbor_sampler_basic():
    edge_index = erdos_renyi_graph(num_nodes=10, edge_prob=0.5)
    E = edge_index.size(1)

    loader = NeighborSampler(edge_index, sizes=[2, 4], batch_size=2,
                             num_nodes=10)
    assert str(loader) == 'NeighborSampler(sizes=[2, 4])'
    assert len(loader) == 5

    for batch_size, n_id, adjs in loader:
        assert batch_size == 2
        assert all(np.isin(n_id, torch.arange(10)).tolist())
        assert n_id.unique().size(0) == n_id.size(0)
        for (local, e_id, size) in adjs:
            assert (local[0] < size[0]).all()
            assert (local[1] < size[1]).all()
            assert all(np.isin(e_id, torch.arange(E)).tolist())
            assert e_id.unique().size(0) == e_id.size(0)
            assert size[0] >= size[1]

    out = loader.sample([1, 2])
    assert len(out) == 3

    adj_t = to_torch_csr_tensor(edge_index.flip(0), size=10)
    loader = NeighborSampler(adj_t, sizes=[2, 4], batch_size=2)

    for _, _, adjs in loader:
        for adj_t, _, size in adjs:
            assert adj_t.size(0) == size[1]
            assert adj_t.size(1) == size[0]


def test_neighbor_sampler_invalid_kwargs():
    # Ignore `collate_fn` and `dataset` arguments:
    edge_index = torch.tensor([[0, 1], [1, 0]])
    NeighborSampler(edge_index, sizes=[-1], collate_fn=None, dataset=None)


@pytest.mark.parametrize('return_e_id', [True, False])
@pytest.mark.parametrize('as_edge_index', [True, False])
def test_neighbor_sampler_unsorted_edges(return_e_id, as_edge_index):
    edge_index = torch.tensor([[3, 1, 2, 0, 3], [1, 0, 0, 1, 2]],
                              dtype=torch.int32)
    if as_edge_index:
        edge_index = EdgeIndex(edge_index)
    mask = torch.tensor([True, False, False, False, True])
    loader = NeighborSampler(edge_index, sizes=[-1, -1], node_idx=mask,
                             batch_size=2, return_e_id=return_e_id)
    batch_size, n_id, (outer, inner) = next(iter(loader))

    assert batch_size == 2
    assert n_id.tolist() == [0, 4, 1, 2, 3]
    assert inner.size == (4, 2)
    assert outer.size == (5, 4)
    assert inner.edge_index.tolist() == [[2, 3], [0, 0]]
    for adj in [inner, outer]:
        if return_e_id:
            assert torch.equal(n_id[adj.edge_index], edge_index[:, adj.e_id])
        else:
            assert adj.e_id is None


@pytest.mark.parametrize('return_e_id', [True, False])
def test_neighbor_sampler_csr(return_e_id):
    adj_t = torch.sparse_csr_tensor(
        torch.tensor([0, 2, 4, 5, 5, 5], dtype=torch.int32),
        torch.tensor([1, 2, 0, 3, 3], dtype=torch.int32),
        torch.arange(5) + 10,
        size=(5, 5),
    )
    loader = NeighborSampler(adj_t, sizes=[-1,
                                           -1], node_idx=torch.tensor([0, 4]),
                             batch_size=2, return_e_id=return_e_id)
    batch_size, n_id, (outer, inner) = next(iter(loader))

    assert batch_size == 2
    assert n_id.tolist() == [0, 4, 1, 2, 3]
    assert inner.size == (4, 2)
    assert outer.size == (5, 4)
    assert inner.adj_t.crow_indices().tolist() == [0, 2, 2]
    assert inner.adj_t.col_indices().tolist() == [2, 3]
    for adj in [inner, outer]:
        assert adj.adj_t.size() == adj.size[::-1]
        if return_e_id:
            assert torch.equal(adj.adj_t.values(), adj_t.values()[adj.e_id])
        else:
            assert adj.e_id is None
    assert outer.adj_t.values().tolist() == [10, 11, 12, 13, 14]


@pytest.mark.dataset
def test_neighbor_sampler_on_cora(get_dataset):
    dataset = get_dataset(name='Cora')
    data = dataset[0]

    batch = torch.arange(10)
    loader = NeighborSampler(data.edge_index, sizes=[-1, -1, -1],
                             node_idx=batch, batch_size=10)

    class SAGE(torch.nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()

            self.convs = torch.nn.ModuleList()
            self.convs.append(SAGEConv(in_channels, 16))
            self.convs.append(SAGEConv(16, 16))
            self.convs.append(SAGEConv(16, out_channels))

        def batch(self, x, adjs):
            for i, (edge_index, _, size) in enumerate(adjs):
                x_target = x[:size[1]]  # Target nodes are always placed first.
                x = self.convs[i]((x, x_target), edge_index)
            return x

        def full(self, x, edge_index):
            for conv in self.convs:
                x = conv(x, edge_index)
            return x

    model = SAGE(dataset.num_features, dataset.num_classes)

    _, n_id, adjs = next(iter(loader))
    out1 = model.batch(data.x[n_id], adjs)
    out2 = model.full(data.x, data.edge_index)[batch]
    assert torch.allclose(out1, out2, atol=1e-7)

    class GAT(torch.nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()

            self.convs = torch.nn.ModuleList()
            self.convs.append(GATConv(in_channels, 16, heads=2))
            self.convs.append(GATConv(32, 16, heads=2))
            self.convs.append(GATConv(32, out_channels, heads=2, concat=False))

        def batch(self, x, adjs):
            for i, (edge_index, _, size) in enumerate(adjs):
                x_target = x[:size[1]]  # Target nodes are always placed first.
                x = self.convs[i]((x, x_target), edge_index)
            return x

        def full(self, x, edge_index):
            for conv in self.convs:
                x = conv(x, edge_index)
            return x

    _, n_id, adjs = next(iter(loader))
    out1 = model.batch(data.x[n_id], adjs)
    out2 = model.full(data.x, data.edge_index)[batch]
    assert torch.allclose(out1, out2, atol=1e-7)
