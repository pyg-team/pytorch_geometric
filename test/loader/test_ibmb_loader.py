import pytest
import torch

from torch_geometric import EdgeIndex
from torch_geometric.data import Data
from torch_geometric.datasets import KarateClub
from torch_geometric.loader.ibmb_loader import (
    IBMBBatchLoader,
    IBMBNodeLoader,
    get_partitions,
)
from torch_geometric.testing import withMETIS, withPackage


@withMETIS
@withPackage('python_tsp')
@pytest.mark.parametrize('use_sparse_tensor', [False, True])
@pytest.mark.parametrize('kwargs', [
    dict(num_partitions=4, batch_size=1),
    dict(num_partitions=8, batch_size=2),
])
def test_ibmb_batch_loader(use_sparse_tensor, kwargs):
    data = KarateClub()[0]

    loader = IBMBBatchLoader(
        data,
        batch_order='order',
        input_nodes=torch.arange(data.num_nodes),
        return_edge_index_type='adj' if use_sparse_tensor else 'edge_index',
        **kwargs,
    )
    assert str(loader) == 'IBMBBatchLoader()'
    assert len(loader) == 4
    count = sum(batch.output_node_mask.sum() for batch in loader)
    assert count == data.num_nodes

    for batch in loader:
        if use_sparse_tensor:
            assert batch.edge_index.layout == torch.sparse_coo
        else:
            assert batch.edge_index.layout == torch.strided


@withPackage('python_tsp', 'numba')
@pytest.mark.parametrize('use_sparse_tensor', [False, True])
@pytest.mark.parametrize('kwargs', [
    dict(num_nodes_per_batch=4, batch_size=1),
    dict(num_nodes_per_batch=2, batch_size=2),
])
def test_ibmb_node_loader(use_sparse_tensor, kwargs):
    data = KarateClub()[0]

    loader = IBMBNodeLoader(
        data,
        batch_order='order',
        input_nodes=torch.arange(20).flip(0),
        num_auxiliary_nodes=4,
        return_edge_index_type='adj' if use_sparse_tensor else 'edge_index',
        **kwargs,
    )
    assert str(loader) == 'IBMBNodeLoader()'
    assert len(loader) == 5
    assert sum([batch.output_node_mask.sum() for batch in loader]) == 20

    for batch in loader:
        if use_sparse_tensor:
            assert batch.edge_index.layout == torch.sparse_coo
        else:
            assert batch.edge_index.layout == torch.strided


@pytest.mark.parametrize('batch_size', [1, 2])
def test_ibmb_native_adjacency(batch_size):
    # Preserve repeated edges in the normalized adjacency. A self-loop on
    # the disconnected node must not enter the selected subgraph.
    edge_index = EdgeIndex([[1, 0, 0, 1, 1, 2, 3], [0, 1, 1, 0, 2, 1, 3]],
                           dtype=torch.int32)
    data = Data(x=torch.arange(4), y=torch.arange(4), edge_index=edge_index)
    loader = IBMBBatchLoader(data, batch_order='rand', num_partitions=1,
                             input_nodes=torch.tensor([0]),
                             batch_size=batch_size,
                             return_edge_index_type='adj')
    batch = next(iter(loader))
    assert batch.x.tolist() == [0, 1, 2]
    assert batch.output_node_mask.tolist() == [True, False, False]
    assert batch.edge_index.layout == torch.sparse_coo
    expected = torch.tensor([[0., 1., 0.], [2 / 3, 0., 1 / 3], [0., 1., 0.]])
    assert torch.allclose(batch.edge_index.to_dense(), expected)


@withMETIS
def test_ibmb_metis_input(monkeypatch):
    from torch_geometric.typing import pyg_lib

    def metis(rowptr, col, num_partitions, node_weight):
        assert rowptr.tolist() == [0, 1, 3, 4, 4]
        assert col.tolist() == [1, 0, 2, 1]
        assert node_weight.tolist() == [2, 3, 2, 3]
        return torch.tensor([1, 0, 1, 0])

    monkeypatch.setattr(pyg_lib.partition, 'metis', metis)
    edge_index = torch.tensor([[1, 0, 0, 1, 1, 2, 3], [0, 1, 1, 0, 2, 1, 3]])
    parts = get_partitions(edge_index, 2, torch.tensor([1, 3]), 4, 1.5)
    assert [part.sort().values.tolist() for part in parts] == [[1, 3], [0, 2]]
