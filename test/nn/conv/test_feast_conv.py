import torch

import torch_geometric.typing
from torch_geometric.nn import FeaStConv
from torch_geometric.typing import SparseTensor
from torch_geometric.utils import to_torch_csc_tensor


def test_feast_conv():
    x1 = torch.randn(4, 16)
    x2 = torch.randn(2, 16)
    edge_index = torch.tensor([[0, 1, 2, 3], [0, 0, 1, 1]])
    adj1 = to_torch_csc_tensor(edge_index, size=(4, 4))

    conv = FeaStConv(16, 32, heads=2)
    assert str(conv) == 'FeaStConv(16, 32, heads=2)'

    out = conv(x1, edge_index)
    assert out.size() == (4, 32)
    assert torch.allclose(conv(x1, adj1.t()), out, atol=1e-6)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        adj2 = SparseTensor.from_edge_index(edge_index, sparse_sizes=(4, 4))
        assert torch.allclose(conv(x1, adj2.t()), out, atol=1e-6)

    # Test bipartite message passing:
    adj1 = to_torch_csc_tensor(edge_index, size=(4, 2))

    out = conv((x1, x2), edge_index)
    assert out.size() == (2, 32)
    assert torch.allclose(conv((x1, x2), adj1.t()), out, atol=1e-6)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        adj2 = SparseTensor.from_edge_index(edge_index, sparse_sizes=(4, 2))
        assert torch.allclose(conv((x1, x2), adj2.t()), out, atol=1e-6)


def test_feast_conv_bipartite_more_dst_nodes():
    x_src = torch.randn(4, 16)
    x_dst = torch.randn(6, 16)
    edge_index = torch.tensor([[0, 1, 2], [0, 1, 2]])

    conv = FeaStConv(16, 32, heads=2, add_self_loops=True)
    out = conv((x_src, x_dst), edge_index)
    assert out.size() == (6, 32)


def test_feast_conv_empty_edges():
    x = torch.randn(4, 16)
    edge_index = torch.empty(2, 0, dtype=torch.long)

    conv = FeaStConv(16, 32, heads=2, add_self_loops=False)
    out = conv(x, edge_index)
    assert out.size() == (4, 32)
