import pytest
import torch

from torch_geometric.data import Data, HeteroData
from torch_geometric.loader import NeighborLoader
from torch_geometric.loader.utils import index_select
from torch_geometric.sampler import NeighborSampler
from torch_geometric.sampler.utils import to_csc
from torch_geometric.testing import onlyNeighborSampler
from torch_geometric.transforms import ToSparseTensor
from torch_geometric.utils import to_edge_index


def test_index_select():
    x = torch.randn(3, 5)
    index = torch.tensor([0, 2])
    assert torch.equal(index_select(x, index), x[index])
    assert torch.equal(index_select(x, index, dim=-1), x[..., index])


def test_index_select_out_of_range():
    with pytest.raises(IndexError, match="out of range"):
        index_select(torch.randn(3, 5), torch.tensor([0, 2, 3]))


@onlyNeighborSampler
@pytest.mark.parametrize('layout', [torch.sparse_csr, torch.sparse_coo])
@pytest.mark.parametrize('direction', ['forward', 'backward'])
def test_sparse_neighbor_loader(layout, direction):
    data = Data(
        edge_index=torch.tensor([[2, 0, 1, 3, 0], [1, 1, 2, 2, 2]]),
        edge_weight=torch.tensor([10., 20., 30., 40., 50.]),
        edge_attr=torch.arange(5),
        num_nodes=5,
    )
    data = ToSparseTensor(layout=layout)(data)
    sampler = NeighborSampler(data, [-1], sample_direction=direction)
    loader = NeighborLoader(data, [-1], neighbor_sampler=sampler,
                            input_nodes=torch.tensor([2, 0, 4]), batch_size=3)
    batch = next(iter(loader))
    assert batch.adj_t.layout == layout
    assert batch.adj_t.size() == (batch.n_id.numel(), ) * 2
    coords, weights = to_edge_index(batch.adj_t)
    orig, _ = to_edge_index(data.adj_t)
    assert torch.equal(batch.n_id[coords], orig[:, batch.e_id])
    assert torch.equal(weights, data.adj_t.values()[batch.e_id])
    assert torch.equal(batch.edge_attr, data.edge_attr[batch.e_id])
    assert batch.e_id.numel() == 3


@onlyNeighborSampler
@pytest.mark.parametrize('direction', ['forward', 'backward'])
def test_sparse_hetero_neighbor_loader(direction):
    data = HeteroData()
    data['src'].num_nodes = 5
    data['dst'].num_nodes = 3
    store = data['src', 'to', 'dst']
    store.edge_index = torch.tensor([[2, 1, 4, 3], [1, 2, 1, 2]])
    store.edge_weight = torch.arange(8).view(4, 2).float()
    data = ToSparseTensor(layout=torch.sparse_coo)(data)
    sampler = NeighborSampler(data, [-1], sample_direction=direction)
    seed_type = 'dst' if direction == 'forward' else 'src'
    loader = NeighborLoader(data, [-1], neighbor_sampler=sampler,
                            input_nodes=(seed_type, torch.tensor([1])),
                            batch_size=1)
    batch = next(iter(loader))
    edges = batch['src', 'to', 'dst']
    if direction == 'forward':
        assert edges.adj_t.size() == (1, 2, 2)
        assert edges.adj_t.values().tolist() == [[0., 1.], [4., 5.]]
        assert edges.e_id.tolist() == [0, 1]
    else:
        assert edges.adj_t.size() == (1, 1, 2)
        assert edges.adj_t.values().tolist() == [[2., 3.]]
        assert edges.e_id.tolist() == [2]


@onlyNeighborSampler
def test_sparse_neighbor_loader_with_replacement():
    data = Data(edge_index=torch.tensor([[0], [1]]),
                edge_weight=torch.tensor([2.]), num_nodes=2)
    data = ToSparseTensor()(data)
    loader = NeighborLoader(data, [3], replace=True,
                            input_nodes=torch.tensor([1]), batch_size=1)
    batch = next(iter(loader))
    assert batch.e_id.tolist() == [0, 0, 0]
    assert batch.adj_t._nnz() == 3
    assert batch.adj_t.to_dense().sum() == 6.


@pytest.mark.parametrize('layout', [torch.sparse_csr, torch.sparse_coo])
def test_sparse_temporal_csc(layout):
    data = Data(edge_index=torch.tensor([[0, 1, 2], [2, 2, 2]]), num_nodes=3)
    data = ToSparseTensor(layout=layout)(data)
    ptr, row, perm = to_csc(data, edge_time=torch.tensor([3, 2, 1]))
    assert ptr.tolist() == [0, 0, 0, 3]
    assert row.tolist() == [2, 1, 0]
    assert perm.tolist() == [2, 1, 0]


@onlyNeighborSampler
def test_sparse_neighbor_loader_parallel_edges():
    # Preserve uncoalesced COO edges and their original IDs, including
    # when both orientations are cached and num_nodes is inferred.
    adj_t = torch.sparse_coo_tensor(torch.tensor([[2, 0, 2], [1, 1, 1]]),
                                    torch.tensor([2., 4., 5.]), (4, 4))
    data = Data(adj_t=adj_t, adj=adj_t.t(), edge_attr=torch.tensor([2, 4, 5]))
    loader = NeighborLoader(data, [-1], input_nodes=torch.tensor([2]),
                            batch_size=1)
    batch = next(iter(loader))
    assert batch.num_nodes == 2
    assert batch.adj_t.size() == batch.adj.size() == (2, 2)
    assert torch.equal(batch.adj.to_dense(), batch.adj_t.to_dense().t())
    assert batch.e_id.sort().values.tolist() == [0, 2]
    assert torch.equal(batch.adj_t._values(), adj_t._values()[batch.e_id])
    assert torch.equal(batch.edge_attr, data.edge_attr[batch.e_id])


@onlyNeighborSampler
@pytest.mark.parametrize('layout', ['csr', 'csc'])
def test_sparse_neighbor_loader_cached_adjacency(layout):
    data = Data(
        edge_index=torch.tensor([[1, 0, 0], [2, 2, 1]]),
        edge_attr=torch.tensor([12., 2., 1.]),
        num_nodes=3,
    )
    getattr(data, layout)(store=True)
    loader = NeighborLoader(data, [-1], input_nodes=torch.tensor([1, 2]),
                            batch_size=2)
    batch = next(iter(loader))
    assert torch.equal(batch.n_id[batch.edge_index],
                       data.edge_index[:, batch.e_id])
    assert torch.equal(batch.edge_attr, data.edge_attr[batch.e_id])
