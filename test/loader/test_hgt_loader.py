import pytest
import torch

from torch_geometric.data import HeteroData
from torch_geometric.loader import HGTLoader
from torch_geometric.nn import GraphConv, to_hetero
from torch_geometric.testing import get_random_edge_index
from torch_geometric.typing import WITH_PYG_HGT_SAMPLE, WITH_TORCH_SPARSE
from torch_geometric.utils import k_hop_subgraph

pytestmark = pytest.mark.skipif(
    not WITH_PYG_HGT_SAMPLE and not WITH_TORCH_SPARSE,
    reason="No HGT sampler installed",
)


def test_hgt_loader():
    torch.manual_seed(12345)

    data = HeteroData()

    data['paper'].x = torch.arange(100)
    data['author'].x = torch.arange(100, 300)

    data['paper', 'paper'].edge_index = get_random_edge_index(100, 100, 500)
    data['paper', 'paper'].edge_attr = torch.arange(500)
    data['paper', 'author'].edge_index = get_random_edge_index(100, 200, 1000)
    data['paper', 'author'].edge_attr = torch.arange(500, 1500)
    data['author', 'paper'].edge_index = get_random_edge_index(200, 100, 1000)
    data['author', 'paper'].edge_attr = torch.arange(1500, 2500)

    batch_size = 20
    loader = HGTLoader(data, num_samples=[5] * 4, batch_size=batch_size,
                       input_nodes='paper')
    assert str(loader) == 'HGTLoader()'
    assert len(loader) == (100 + batch_size - 1) // batch_size

    for batch in loader:
        assert isinstance(batch, HeteroData)

        # Test node and types:
        assert set(batch.node_types) == {'paper', 'author'}
        assert set(batch.edge_types) == set(data.edge_types)

        assert len(batch['paper']) == 4
        assert batch['paper'].n_id.size() == (batch['paper'].num_nodes, )
        assert batch['paper'].x.size() == (40, )  # 20 + 4 * 5
        assert batch['paper'].input_id.numel() == batch_size
        assert batch['paper'].batch_size == batch_size
        assert batch['paper'].x.min() >= 0 and batch['paper'].x.max() < 100

        assert len(batch['author']) == 2
        assert batch['author'].n_id.size() == (batch['author'].num_nodes, )
        assert batch['author'].x.size() == (20, )  # 4 * 5
        assert batch['author'].x.min() >= 100 and batch['author'].x.max() < 300

        # Test edge type selection:
        assert set(batch.edge_types) == {('paper', 'to', 'paper'),
                                         ('paper', 'to', 'author'),
                                         ('author', 'to', 'paper')}

        endpoints = {key: [] for key in batch.node_types}
        for edge_type in data.edge_types:
            src, _, dst = edge_type
            src_id, dst_id = batch[src].n_id, batch[dst].n_id
            edges = batch[edge_type]
            row, col = edges.edge_index
            assert len(edges) == 3
            assert row.min() >= 0 and row.max() < src_id.numel()
            assert col.min() >= 0 and col.max() < dst_id.numel()
            assert edges.e_id.size() == (row.numel(), )
            endpoints[src].append(row)
            endpoints[dst].append(col)

            # Every original edge between sampled nodes must be present.
            src_row, dst_col = data[edge_type].edge_index
            mask = torch.isin(src_row, src_id) & torch.isin(dst_col, dst_id)
            expected = mask.nonzero().view(-1)
            assert torch.equal(edges.e_id.sort().values, expected)
            assert torch.equal(src_id[row], src_row[edges.e_id])
            assert torch.equal(dst_id[col], dst_col[edges.e_id])
            assert torch.equal(edges.edge_attr,
                               data[edge_type].edge_attr[edges.e_id])

        # Check that at most one of the 60 sampled nodes is isolated.
        assert sum(
            torch.cat(ids).unique().numel()
            for ids in endpoints.values()) >= 59


@pytest.mark.dataset
def test_hgt_loader_on_cora(get_dataset):
    dataset = get_dataset(name='Cora')
    data = dataset[0]
    data.edge_weight = torch.rand(data.num_edges)

    hetero_data = HeteroData()
    hetero_data['paper'].x = data.x
    hetero_data['paper'].n_id = torch.arange(data.num_nodes)
    hetero_data['paper', 'paper'].edge_index = data.edge_index
    hetero_data['paper', 'paper'].edge_weight = data.edge_weight

    split_idx = torch.arange(5, 8)

    # Sample the complete two-hop neighborhood:
    loader = HGTLoader(hetero_data, num_samples=[data.num_nodes] * 2,
                       batch_size=split_idx.numel(),
                       input_nodes=('paper', split_idx))
    assert len(loader) == 1

    hetero_batch = next(iter(loader))
    batch_size = hetero_batch['paper'].batch_size

    n_id, _, _, e_mask = k_hop_subgraph(split_idx, num_hops=2,
                                        edge_index=data.edge_index,
                                        num_nodes=data.num_nodes)

    n_id = n_id.sort()[0]
    assert n_id.tolist() == hetero_batch['paper'].n_id.sort()[0].tolist()
    assert hetero_batch['paper', 'paper'].num_edges == int(e_mask.sum())

    class GNN(torch.nn.Module):
        def __init__(self, in_channels, hidden_channels, out_channels):
            super().__init__()
            self.conv1 = GraphConv(in_channels, hidden_channels)
            self.conv2 = GraphConv(hidden_channels, out_channels)

        def forward(self, x, edge_index, edge_weight):
            x = self.conv1(x, edge_index, edge_weight).relu()
            x = self.conv2(x, edge_index, edge_weight).relu()
            return x

    model = GNN(dataset.num_features, 16, dataset.num_classes)
    hetero_model = to_hetero(model, hetero_data.metadata())

    out1 = model(data.x, data.edge_index, data.edge_weight)[split_idx]
    out2 = hetero_model(hetero_batch.x_dict, hetero_batch.edge_index_dict,
                        hetero_batch.edge_weight_dict)['paper'][:batch_size]
    assert torch.allclose(out1, out2, atol=1e-6)


def test_hgt_loader_disconnected():
    data = HeteroData()

    data['paper'].x = torch.randn(10, 16)
    data['author'].x = torch.randn(10, 16)

    # Paper nodes are disconnected from author nodes:
    data['paper', 'paper'].edge_index = get_random_edge_index(10, 10, 15)
    data['paper', 'paper'].edge_attr = torch.randn(15, 8)
    data['author', 'author'].edge_index = get_random_edge_index(10, 10, 15)
    data['author', 'author'].edge_attr = torch.randn(15, 8)

    loader = HGTLoader(data, num_samples=[2], batch_size=2,
                       input_nodes='paper')

    for batch in loader:
        assert isinstance(batch, HeteroData)

        # Test node and edge types:
        assert set(batch.node_types) == set(data.node_types)
        assert set(batch.edge_types) == set(data.edge_types)

        assert batch['author'].num_nodes == 0
        assert batch['author'].x.size() == (0, 16)
        assert batch['author', 'author'].num_edges == 0
        assert batch['author', 'author'].edge_index.size() == (2, 0)
        assert batch['author', 'author'].edge_attr.size() == (0, 8)


@pytest.mark.skipif(not WITH_PYG_HGT_SAMPLE, reason="Requires pyg-lib HGT")
def test_hgt_loader_edge_ids():
    data = HeteroData()
    data['author'].num_nodes = 3
    data['paper'].num_nodes = 2
    edge_index = torch.tensor([[0, 1, 2], [1, 0, 1]], dtype=torch.int32)
    data['author', 'paper'].edge_index = edge_index
    data['author', 'paper'].edge_attr = torch.tensor([10, 20, 30])

    loader = HGTLoader(data, num_samples=[3],
                       input_nodes=('paper', torch.tensor([1])))
    batch = next(iter(loader))
    assert batch['paper'].n_id.tolist() == [1]
    assert batch['author'].n_id.sort().values.tolist() == [0, 2]
    edges = batch['author', 'paper']
    assert edges.e_id.sort().values.tolist() == [0, 2]
    assert torch.equal(batch['author'].n_id[edges.edge_index[0]],
                       edge_index[0, edges.e_id])
    expected_attr = data['author', 'paper'].edge_attr[edges.e_id]
    assert torch.equal(edges.edge_attr, expected_attr)
