import pytest
import torch

from torch_geometric import EdgeIndex
from torch_geometric.data import Data
from torch_geometric.loader import ShaDowKHopSampler
from torch_geometric.transforms import ToSparseTensor
from torch_geometric.typing import WITH_PYG_EGO_SAMPLE
from torch_geometric.utils import to_torch_csr_tensor

pytestmark = pytest.mark.skipif(not WITH_PYG_EGO_SAMPLE,
                                reason="Requires 'pyg-lib'")


def test_shadow_k_hop_sampler():
    row = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 4, 4, 5, 5])
    col = torch.tensor([1, 2, 3, 0, 2, 0, 1, 4, 5, 0, 2, 5, 2, 4])
    edge_index = torch.stack([row, col], dim=0)
    edge_weight = torch.arange(row.size(0))
    x = torch.randn(6, 16)
    y = torch.randint(3, (6, ), dtype=torch.long)
    data = Data(edge_index=edge_index, edge_weight=edge_weight, x=x, y=y)

    train_mask = torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.bool)
    loader = ShaDowKHopSampler(data, depth=1, num_neighbors=3,
                               node_idx=train_mask, batch_size=2)
    assert len(loader) == 1

    batch1 = next(iter(loader))
    assert batch1.num_graphs == len(batch1) == 2

    assert batch1.batch.tolist() == [0, 0, 0, 0, 1, 1, 1]
    assert batch1.ptr.tolist() == [0, 4, 7]
    assert batch1.root_n_id.tolist() == [0, 5]
    assert batch1.x.tolist() == x[torch.tensor([0, 1, 2, 3, 0, 1, 2])].tolist()
    assert batch1.y.tolist() == y[train_mask].tolist()
    row, col = batch1.edge_index
    assert row.tolist() == [0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6]
    assert col.tolist() == [1, 2, 3, 0, 2, 0, 1, 0, 5, 6, 4, 6, 4, 5]
    e_id = torch.tensor([0, 1, 2, 3, 4, 5, 6, 9, 0, 1, 3, 4, 5, 6])
    assert batch1.edge_weight.tolist() == edge_weight[e_id].tolist()

    adj_t = to_torch_csr_tensor(edge_index.flip(0), edge_weight, size=6)
    data = Data(adj_t=adj_t, x=x, y=y)

    loader = ShaDowKHopSampler(data, depth=1, num_neighbors=3,
                               node_idx=train_mask, batch_size=2)
    assert len(loader) == 1

    batch2 = next(iter(loader))
    assert batch2.num_graphs == len(batch2) == 2

    assert batch1.batch.tolist() == batch2.batch.tolist()
    assert batch1.ptr.tolist() == batch2.ptr.tolist()
    assert batch1.root_n_id.tolist() == batch2.root_n_id.tolist()
    assert batch1.x.tolist() == batch2.x.tolist()
    assert batch1.y.tolist() == batch2.y.tolist()
    expected = to_torch_csr_tensor(batch1.edge_index.flip(0),
                                   batch1.edge_weight, size=batch1.num_nodes)
    torch.testing.assert_close(batch2.adj_t, expected)


@pytest.mark.parametrize('input_format', ['tensor', 'edge_index', 'csr'])
def test_shadow_unsorted_edges(input_format):
    edge_index = torch.tensor([[3, 2, 1, 2, 1], [1, 0, 0, 1, 3]],
                              dtype=torch.int32)
    if input_format == 'edge_index':
        edge_index = EdgeIndex(edge_index)
    data = Data(edge_index=edge_index, edge_weight=torch.arange(5),
                x=torch.arange(5))
    if input_format == 'csr':
        data = ToSparseTensor(layout=torch.sparse_csr)(data)
    loader = ShaDowKHopSampler(data, depth=1, num_neighbors=-1,
                               node_idx=torch.tensor([0, 4]), batch_size=2)
    batch = next(iter(loader))

    assert batch.ptr.tolist() == [0, 3, 4]
    assert batch.root_n_id.tolist() == [0, 3]
    assert batch.x.tolist() == [0, 1, 2, 4]
    if input_format == 'csr':
        assert batch.adj_t.layout == torch.sparse_csr
        assert batch.adj_t.size() == (4, 4)
        assert batch.adj_t.crow_indices().tolist() == [0, 2, 3, 3, 3]
        assert batch.adj_t.col_indices().tolist() == [1, 2, 2]
        assert batch.adj_t.values().tolist() == [2, 1, 3]
    else:
        assert batch.edge_index.tolist() == [[1, 2, 2], [0, 0, 1]]
        assert batch.edge_weight.tolist() == [2, 1, 3]
