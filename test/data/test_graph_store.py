import pytest
import torch

from torch_geometric.data import Data, HeteroData
from torch_geometric.data.graph_store import EdgeAttr, EdgeLayout
from torch_geometric.testing import MyGraphStore, get_random_edge_index
from torch_geometric.utils import (
    to_torch_coo_tensor,
    to_torch_csc_tensor,
    to_torch_csr_tensor,
)


def test_graph_store():
    graph_store = MyGraphStore()

    assert str(graph_store) == 'MyGraphStore()'

    coo = torch.tensor([0, 1]), torch.tensor([1, 2])
    csr = torch.tensor([0, 1, 2]), torch.tensor([1, 2])
    csc = torch.tensor([0, 1]), torch.tensor([0, 0, 1, 2])

    graph_store['edge_type', 'coo'] = coo
    graph_store['edge_type', 'csr'] = csr
    graph_store['edge_type', 'csc'] = csc

    assert torch.equal(graph_store['edge_type', 'coo'][0], coo[0])
    assert torch.equal(graph_store['edge_type', 'coo'][1], coo[1])
    assert torch.equal(graph_store['edge_type', 'csr'][0], csr[0])
    assert torch.equal(graph_store['edge_type', 'csr'][1], csr[1])
    assert torch.equal(graph_store['edge_type', 'csc'][0], csc[0])
    assert torch.equal(graph_store['edge_type', 'csc'][1], csc[1])

    assert len(graph_store.get_all_edge_attrs()) == 3

    del graph_store['edge_type', 'coo']
    with pytest.raises(KeyError):
        graph_store['edge_type', 'coo']

    with pytest.raises(KeyError):
        graph_store['edge_type_2', 'coo']


def test_graph_store_conversion():
    graph_store = MyGraphStore()

    edge_index = get_random_edge_index(100, 100, 300)
    adj = to_torch_coo_tensor(edge_index, size=(100, 100))
    coo = (adj.indices()[0], adj.indices()[1])
    adj = to_torch_csr_tensor(edge_index, size=(100, 100))
    csr = (adj.crow_indices(), adj.col_indices())
    adj = to_torch_csc_tensor(edge_index, size=(100, 100))
    csc = (adj.row_indices(), adj.ccol_indices())

    graph_store.put_edge_index(coo, ('v', '1', 'v'), 'coo', size=(100, 100))
    graph_store.put_edge_index(csr, ('v', '2', 'v'), 'csr', size=(100, 100))
    graph_store.put_edge_index(csc, ('v', '3', 'v'), 'csc', size=(100, 100))

    # Convert to COO:
    row_dict, col_dict, perm_dict = graph_store.coo()
    assert len(row_dict) == len(col_dict) == len(perm_dict) == 3
    for row, col, perm in zip(row_dict.values(), col_dict.values(),
                              perm_dict.values()):
        assert torch.equal(row.sort()[0], coo[0].sort()[0])
        assert torch.equal(col.sort()[0], coo[1].sort()[0])
        assert perm is None

    # Convert to CSR:
    row_dict, col_dict, perm_dict = graph_store.csr()
    assert len(row_dict) == len(col_dict) == len(perm_dict) == 3
    for row, col in zip(row_dict.values(), col_dict.values()):
        assert torch.equal(row, csr[0])
        assert torch.equal(col.sort()[0], csr[1].sort()[0])

    # Convert to CSC:
    row_dict, col_dict, perm_dict = graph_store.csc()
    assert len(row_dict) == len(col_dict) == len(perm_dict) == 3
    for row, col in zip(row_dict.values(), col_dict.values()):
        assert torch.equal(row.sort()[0], csc[0].sort()[0])
        assert torch.equal(col, csc[1])

    # Ensure that 'edge_types' parameters work as intended:
    out = graph_store.coo([('v', '1', 'v')])
    assert torch.equal(list(out[0].values())[0], coo[0])
    assert torch.equal(list(out[1].values())[0], coo[1])

    # Ensure that 'store' parameter works as intended:
    key = EdgeAttr(edge_type=('v', '1', 'v'), layout=EdgeLayout.CSR,
                   is_sorted=False, size=(100, 100))
    with pytest.raises(KeyError):
        graph_store[key]

    out = graph_store.csr([('v', '1', 'v')], store=True)
    assert torch.equal(list(out[0].values())[0], csr[0])
    assert torch.equal(list(out[1].values())[0].sort()[0], csr[1].sort()[0])

    out = graph_store[key]
    assert torch.equal(out[0], csr[0])
    assert torch.equal(out[1].sort()[0], csr[1].sort()[0])


@pytest.mark.parametrize('layout', ['csr', 'csc'])
@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_graph_store_native_adjacency(layout, dtype):
    data = HeteroData()
    key = ('a', 'to', 'b')
    size = (3, 4)
    if layout == 'csr':
        index = (torch.tensor([0, 1, 2, 2]), torch.tensor([1, 2]))
    else:
        index = (torch.tensor([0, 1]), torch.tensor([0, 0, 1, 2, 2]))
    index = tuple(t.to(dtype) for t in index)

    with torch.sparse.check_sparse_tensor_invariants():
        data.put_edge_index(index, key, layout, size=size)

    store = data[key]
    adj = store.adj if layout == 'csr' else store.adj_t
    assert adj.layout == torch.sparse_csr
    assert adj.shape == (size if layout == 'csr' else size[::-1])
    assert store.num_edges == 2
    assert torch.equal(store.edge_index, torch.tensor([[0, 1], [1, 2]]))
    assert store.edge_attrs() == []
    for t, expected in zip(data.get_edge_index(key, layout), index):
        assert t.dtype == dtype and torch.equal(t, expected)

    # The conversion must retain trailing isolated nodes of either type.
    data.csr(store=True)
    data.csc(store=True)
    assert store.adj.shape == size
    assert store.adj_t.shape == size[::-1]
    assert all(a.size == size for a in data.get_all_edge_attrs())


@pytest.mark.parametrize('layout', ['csr', 'csc'])
def test_graph_store_parallel_edges(layout):
    data = Data()
    ptr = torch.tensor([0, 3, 3, 4])
    col = torch.tensor([2, 1, 2, 0])
    index = (ptr, col) if layout == 'csr' else (col, ptr)
    with torch.sparse.check_sparse_tensor_invariants():
        data.put_edge_index(index, layout=layout)
    assert data.num_nodes == 3
    assert data.num_edges == 4
    assert not data.is_coalesced()
    assert not data.has_self_loops()
    assert not data.is_undirected()
    for t, expected in zip(data.get_edge_index(layout), index):
        assert torch.equal(t, expected)
    out = data.coalesce()
    assert out.is_coalesced()
    assert out.num_edges == 3
    assert data.num_edges == 4
    assert not data.is_coalesced()


@pytest.mark.parametrize(
    'layout', [torch.sparse_coo, torch.sparse_csr, torch.sparse_csc])
def test_graph_store_discover_native_adjacency(layout):
    adj = torch.tensor([[0., 1., 0.], [0., 0., 1.]]).to_sparse(layout=layout)
    data = Data(adj_t=adj)
    attr, = data.get_all_edge_attrs()
    assert attr.layout == EdgeLayout.CSC
    assert attr.size == (3, 2)
    row, colptr = data.get_edge_index('csc')
    assert row.tolist() == [1, 2]
    assert colptr.tolist() == [0, 1, 2]


@pytest.mark.parametrize('empty', [False, True])
def test_graph_store_cache_conversion(empty):
    edge_index = torch.tensor([[1, 0, 2], [2, 1, 0]])
    if empty:
        edge_index = edge_index[:, :0]
    data = Data(edge_index=edge_index, num_nodes=4)
    ptr, col, _ = data.csr(store=True)
    row, ptr_t, _ = data.csc(store=True)
    assert data.adj.size() == data.adj_t.size() == (4, 4)
    assert data.csr()[2] is None
    assert data.csc()[2] is None
    assert torch.equal(data.get_edge_index('csr')[0], ptr)
    assert torch.equal(data.get_edge_index('csr')[1], col)
    assert torch.equal(data.get_edge_index('csc')[0], row)
    assert torch.equal(data.get_edge_index('csc')[1], ptr_t)
    assert torch.equal(data.adj.to_dense().t(), data.adj_t.to_dense())
