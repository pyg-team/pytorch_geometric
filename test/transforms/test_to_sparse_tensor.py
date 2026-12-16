import pytest
import torch

from torch_geometric.data import Batch, Data, HeteroData
from torch_geometric.transforms import ToSparseTensor
from torch_geometric.utils import to_edge_index


@pytest.mark.parametrize('layout', [None, torch.sparse_coo, torch.sparse_csr])
def test_to_sparse_tensor_basic(layout):
    transform = ToSparseTensor(layout=layout)
    assert str(transform) == (f'ToSparseTensor(attr=edge_weight, '
                              f'layout={layout})')

    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    edge_weight = torch.randn(edge_index.size(1))
    edge_attr = torch.randn(edge_index.size(1), 8)

    perm = torch.tensor([1, 0, 3, 2])

    data = Data(edge_index=edge_index, edge_weight=edge_weight,
                edge_attr=edge_attr, num_nodes=3)
    data = transform(data)

    assert len(data) == 3
    assert data.num_nodes == 3
    assert torch.equal(data.edge_attr, edge_attr[perm])
    assert 'adj_t' in data

    adj_t = data.adj_t
    assert adj_t.layout == (layout or torch.sparse_csr)
    if layout != torch.sparse_coo:
        adj_t = adj_t.to_sparse_coo()
    assert adj_t.coalesce().indices().tolist() == [
        [0, 1, 1, 2],
        [1, 0, 2, 1],
    ]
    assert torch.equal(adj_t.coalesce().values(), edge_weight[perm])


def test_to_sparse_tensor_and_keep_edge_index():
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    edge_weight = torch.randn(edge_index.size(1))
    edge_attr = torch.randn(edge_index.size(1), 8)

    perm = torch.tensor([1, 0, 3, 2])

    data = Data(edge_index=edge_index, edge_weight=edge_weight,
                edge_attr=edge_attr, num_nodes=3)
    data = ToSparseTensor(remove_edge_index=False)(data)

    assert len(data) == 5
    assert torch.equal(data.edge_index, edge_index[:, perm])
    assert torch.equal(data.edge_weight, edge_weight[perm])
    assert torch.equal(data.edge_attr, edge_attr[perm])


@pytest.mark.parametrize('layout', [None, torch.sparse_coo, torch.sparse_csr])
def test_hetero_to_sparse_tensor(layout):
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

    data = HeteroData()
    data['v'].num_nodes = 3
    data['w'].num_nodes = 3
    data['v', 'v'].edge_index = edge_index
    data['v', 'w'].edge_index = edge_index

    data = ToSparseTensor(layout=layout)(data)

    adj_t = data['v', 'v'].adj_t
    assert adj_t.layout == (layout or torch.sparse_csr)
    if layout != torch.sparse_coo:
        adj_t = adj_t.to_sparse_coo()
    assert adj_t.coalesce().indices().tolist() == [
        [0, 1, 1, 2],
        [1, 0, 2, 1],
    ]
    assert adj_t.coalesce().values().tolist() == [1., 1., 1., 1.]

    adj_t = data['v', 'w'].adj_t
    assert adj_t.layout == (layout or torch.sparse_csr)
    if layout != torch.sparse_coo:
        adj_t = adj_t.to_sparse_coo()
    assert adj_t.coalesce().indices().tolist() == [
        [0, 1, 1, 2],
        [1, 0, 2, 1],
    ]
    assert adj_t.coalesce().values().tolist() == [1., 1., 1., 1.]


def test_to_sparse_tensor_num_nodes_equals_num_edges():
    x = torch.arange(4)
    y = torch.arange(4)
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    edge_weight = torch.randn(edge_index.size(1))
    edge_attr = torch.randn(edge_index.size(1), 8)

    perm = torch.tensor([1, 0, 3, 2])

    data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight,
                edge_attr=edge_attr, y=y)
    data = ToSparseTensor()(data)

    assert len(data) == 4
    assert torch.equal(data.x, x)
    assert torch.equal(data.y, y)
    assert torch.equal(data.edge_attr, edge_attr[perm])


@pytest.mark.parametrize('remove_edge_index', [True, False])
def test_to_sparse_tensor_parallel_edges(remove_edge_index):
    transform = ToSparseTensor(remove_edge_index=remove_edge_index)
    data = Data(
        edge_index=torch.tensor([[1, 0, 0], [2, 2, 2]]),
        edge_weight=torch.tensor([3., 1., 2.]),
        edge_attr=torch.tensor([30, 10, 20]),
        num_nodes=4,
    )
    with torch.sparse.check_sparse_tensor_invariants():
        data = transform(data)

    assert data.num_edges == data.adj_t._nnz() == 3
    assert data.adj_t.layout == torch.sparse_coo
    index, weight = to_edge_index(data.adj_t)
    assert not data.adj_t.is_coalesced()
    assert index.tolist() == [[2, 2, 2], [0, 0, 1]]
    assert torch.equal(weight * 10, data.edge_attr)
    if not remove_edge_index:
        assert torch.equal(index, data.edge_index.flip(0))
        assert torch.equal(weight, data.edge_weight)


def test_to_sparse_tensor_batch_with_parallel_edges():
    transform = ToSparseTensor()
    a = transform(Data(edge_index=torch.tensor([[0], [1]]), num_nodes=2))
    b = transform(Data(edge_index=torch.tensor([[0, 0], [1, 1]]), num_nodes=2))
    assert a.adj_t.layout == torch.sparse_csr
    assert b.adj_t.layout == torch.sparse_coo

    for graphs in [[a, b], [b, a]]:
        batch = Batch.from_data_list(graphs)
        assert batch.adj_t._nnz() == 3
        assert not batch.adj_t.is_coalesced()
        expected = torch.block_diag(*(g.adj_t.to_dense() for g in graphs))
        assert torch.equal(batch.adj_t.to_dense(), expected)
