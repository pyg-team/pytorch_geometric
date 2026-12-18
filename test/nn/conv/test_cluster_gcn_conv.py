import pytest
import torch

import torch_geometric.typing
from torch_geometric.nn import ClusterGCNConv
from torch_geometric.testing import is_full_test
from torch_geometric.typing import SparseTensor
from torch_geometric.utils import to_torch_csc_tensor


def test_cluster_gcn_conv():
    x = torch.randn(4, 16)
    edge_index = torch.tensor([[0, 1, 2, 3], [0, 0, 1, 1]])
    adj1 = to_torch_csc_tensor(edge_index, size=(4, 4))

    conv = ClusterGCNConv(16, 32, diag_lambda=1.)
    assert str(conv) == 'ClusterGCNConv(16, 32, diag_lambda=1.0)'
    out = conv(x, edge_index)
    assert out.size() == (4, 32)
    assert torch.allclose(conv(x, adj1.t()), out, atol=1e-5)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        adj2 = SparseTensor.from_edge_index(edge_index, sparse_sizes=(4, 4))
        assert torch.allclose(conv(x, adj2.t()), out, atol=1e-5)

    if is_full_test():
        jit = torch.jit.script(conv)
        assert torch.allclose(jit(x, edge_index), out)

        if torch_geometric.typing.WITH_TORCH_SPARSE:
            assert torch.allclose(jit(x, adj2.t()), out, atol=1e-5)


@pytest.mark.parametrize(
    'edge_index',
    [
        # Self-loops on some nodes only:
        torch.tensor([[1, 2, 0, 3, 0], [0, 2, 1, 1, 0]]),
        # Self-loops on all nodes, not in node order:
        torch.tensor([[2, 1, 0, 3, 1, 0], [2, 0, 0, 3, 1, 1]]),
    ])
def test_cluster_gcn_conv_without_adding_self_loops(edge_index):
    x = torch.randn(4, 16)
    conv = ClusterGCNConv(16, 32, diag_lambda=0.5, add_self_loops=False)

    adj = torch.zeros(4, 4)
    adj[edge_index[1], edge_index[0]] = 1.
    adj = adj / adj.sum(dim=1, keepdim=True).clamp(min=1.)
    adj = adj + 0.5 * torch.diag(torch.diagonal(adj))
    expected = conv.lin_out(adj @ x) + conv.lin_root(x)

    out = conv(x, edge_index)
    assert torch.allclose(out, expected, atol=1e-5)

    adj1 = to_torch_csc_tensor(edge_index, size=(4, 4))
    assert torch.allclose(conv(x, adj1.t()), expected, atol=1e-5)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        adj2 = SparseTensor.from_edge_index(edge_index, sparse_sizes=(4, 4))
        assert torch.allclose(conv(x, adj2.t()), expected, atol=1e-5)
