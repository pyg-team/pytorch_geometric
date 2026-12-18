import torch

from torch_geometric import EdgeIndex
from torch_geometric.nn import PANConv
from torch_geometric.testing import is_full_test, withCUDA
from torch_geometric.utils import to_torch_csc_tensor


@withCUDA
def test_pan_conv(device):
    x = torch.randn(4, 16, device=device)
    edge_index = torch.tensor([[0, 0, 0, 1, 2, 3], [1, 2, 3, 0, 0, 0]],
                              device=device)
    adj_t = to_torch_csc_tensor(edge_index, size=(4, 4)).t()

    conv = PANConv(16, 32, filter_size=2).to(device)
    assert str(conv) == 'PANConv(16, 32, filter_size=2)'
    out1, M1 = conv(x, edge_index)
    assert out1.size() == (4, 32)
    assert M1.layout == torch.sparse_coo and M1.is_coalesced()

    for adj in [EdgeIndex(edge_index), adj_t, adj_t.to_sparse_coo()]:
        out2, M2 = conv(x, adj)
        assert torch.allclose(out1, out2, atol=1e-6)
        assert torch.allclose(M1.to_dense(), M2.to_dense())

    if is_full_test():
        jit = torch.jit.script(conv)
        out, M = jit(x, edge_index)
        assert torch.allclose(out1, out)
        assert torch.allclose(M1.to_dense(), M.to_dense())


@withCUDA
def test_pan_conv_gradients(device):
    # Directed graph with parallel edges and an isolated node.
    edge_index = torch.tensor([[0, 1, 0, 1], [1, 2, 1, 0]], device=device)
    x = torch.randn(4, 3, device=device, requires_grad=True)
    conv = PANConv(3, 2, filter_size=2).to(device)
    out, M = conv(x, edge_index)

    adj_t = x.new_tensor([[0, 1, 0, 0], [2, 0, 0, 0], [0, 1, 0, 0],
                          [0, 0, 0, 0]])
    w = conv.weight
    expected = w[0] * (torch.eye(4, device=device) + w[1] * adj_t +
                       w[1] * w[2] * (adj_t @ adj_t))
    norm = expected.ne(0).sum(1).rsqrt()
    expected = norm[:, None] * expected * norm[None, :]
    assert torch.allclose(M.to_dense(), expected)
    ref = conv.lin(expected @ x)
    assert torch.allclose(out, ref, atol=1e-6)

    grads = torch.autograd.grad(out.sum(), (x, w))
    ref_grads = torch.autograd.grad(ref.sum(), (x, w))
    for grad, ref_grad in zip(grads, ref_grads):
        assert torch.allclose(grad, ref_grad, atol=1e-6)
