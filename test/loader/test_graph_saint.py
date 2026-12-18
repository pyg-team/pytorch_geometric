import pytest
import torch

from torch_geometric import EdgeIndex
from torch_geometric.data import Data
from torch_geometric.loader import (
    GraphSAINTEdgeSampler,
    GraphSAINTNodeSampler,
    GraphSAINTRandomWalkSampler,
)
from torch_geometric.testing import withPackage


def test_graph_saint_requires_pyg_lib(monkeypatch):
    monkeypatch.setattr('torch_geometric.loader.graph_saint.WITH_PYG_LIB',
                        False)
    data = Data(edge_index=torch.tensor([[0, 1], [1, 0]]), num_nodes=2)
    with pytest.raises(ImportError, match="requires 'pyg-lib>=0.11.0'"):
        GraphSAINTNodeSampler(data, batch_size=1)


@withPackage('pyg_lib')
def test_graph_saint():
    adj = torch.tensor([
        [+1, +2, +3, +0, +4, +0],
        [+5, +6, +0, +7, +0, +8],
        [+9, +0, 10, +0, 11, +0],
        [+0, 12, +0, 13, +0, 14],
        [15, +0, 16, +0, 17, +0],
        [+0, 18, +0, 19, +0, 20],
    ])

    edge_index = adj.nonzero(as_tuple=False).t()
    edge_id = adj[edge_index[0], edge_index[1]]
    x = torch.tensor([
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [3.0, 3.0],
        [4.0, 4.0],
        [5.0, 5.0],
    ])
    n_id = torch.arange(6)
    data = Data(edge_index=edge_index, x=x, n_id=n_id, edge_id=edge_id,
                num_nodes=6)

    loader = GraphSAINTNodeSampler(data, batch_size=3, num_steps=4,
                                   sample_coverage=10, log=False)

    assert len(loader) == 4
    for sample in loader:
        assert sample.num_nodes <= data.num_nodes
        assert sample.n_id.min() >= 0 and sample.n_id.max() < 6
        assert sample.num_nodes == sample.n_id.numel()
        assert sample.x.tolist() == x[sample.n_id].tolist()
        assert sample.edge_index.min() >= 0
        assert sample.edge_index.max() < sample.num_nodes
        assert sample.edge_id.min() >= 1 and sample.edge_id.max() <= 21
        assert sample.edge_id.numel() == sample.num_edges
        assert sample.node_norm.numel() == sample.num_nodes
        assert sample.edge_norm.numel() == sample.num_edges

    loader = GraphSAINTEdgeSampler(data, batch_size=2, num_steps=4,
                                   sample_coverage=10, log=False)

    assert len(loader) == 4
    for sample in loader:
        assert sample.num_nodes <= data.num_nodes
        assert sample.n_id.min() >= 0 and sample.n_id.max() < 6
        assert sample.num_nodes == sample.n_id.numel()
        assert sample.x.tolist() == x[sample.n_id].tolist()
        assert sample.edge_index.min() >= 0
        assert sample.edge_index.max() < sample.num_nodes
        assert sample.edge_id.min() >= 1 and sample.edge_id.max() <= 21
        assert sample.edge_id.numel() == sample.num_edges
        assert sample.node_norm.numel() == sample.num_nodes
        assert sample.edge_norm.numel() == sample.num_edges

    loader = GraphSAINTRandomWalkSampler(data, batch_size=2, walk_length=1,
                                         num_steps=4, sample_coverage=10,
                                         log=False)

    assert len(loader) == 4
    for sample in loader:
        assert sample.num_nodes <= data.num_nodes
        assert sample.n_id.min() >= 0 and sample.n_id.max() < 6
        assert sample.num_nodes == sample.n_id.numel()
        assert sample.x.tolist() == x[sample.n_id].tolist()
        assert sample.edge_index.min() >= 0
        assert sample.edge_index.max() < sample.num_nodes
        assert sample.edge_id.min() >= 1 and sample.edge_id.max() <= 21
        assert sample.edge_id.numel() == sample.num_edges
        assert sample.node_norm.numel() == sample.num_nodes
        assert sample.edge_norm.numel() == sample.num_edges


@withPackage('pyg_lib')
@pytest.mark.parametrize('as_edge_index', [False, True])
def test_graph_saint_unsorted_edges(monkeypatch, as_edge_index):
    # Include parallel edges, a filtered node, and an isolated node.
    edge_index = torch.tensor([[2, 0, 2, 1], [0, 2, 0, 2]], dtype=torch.int32)
    if as_edge_index:
        edge_index = EdgeIndex(edge_index)
    data = Data(edge_index=edge_index, x=torch.arange(4),
                edge_attr=torch.tensor([10, 20, 30, 40]))
    monkeypatch.setattr(GraphSAINTNodeSampler, '_sample_nodes',
                        lambda self, size: torch.tensor([3, 2, 0]))
    loader = GraphSAINTNodeSampler(data, batch_size=3, num_steps=1,
                                   sample_coverage=1, log=False)
    batch = next(iter(loader))
    assert batch.x.tolist() == [0, 2, 3]
    assert batch.edge_index.tolist() == [[0, 1, 1], [1, 0, 0]]
    assert batch.edge_attr[0].item() == 20
    assert sorted(batch.edge_attr[1:].tolist()) == [10, 30]
    assert batch.edge_norm.tolist() == [1., 1., 1.]
    assert loader.edge_norm.tolist() == [1., 1., 1., pytest.approx(0.1)]
