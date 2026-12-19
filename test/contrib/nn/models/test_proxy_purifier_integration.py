import pytest
import torch

from torch_geometric.contrib.nn import KnowledgeCompressionLoss, ProxyPurifier


def make_inputs(num_nodes=32, graph_dim=8, text_dim=12, seed=0):
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(num_nodes, graph_dim, generator=gen)
    t = torch.randn(num_nodes, text_dim, generator=gen)
    return z, t


def test_purified_output_feeds_loss():
    z, t = make_inputs()
    model = ProxyPurifier(graph_dim=8, text_dim=12, hidden_dim=16)
    loss_fn = KnowledgeCompressionLoss(lambda_kl=1.0)
    p = model(z)
    assert p.shape == t.shape
    total, inst, kl = loss_fn(p, t, return_parts=True)
    assert total.dim() == 0
    assert torch.isfinite(total) and torch.isfinite(inst) and torch.isfinite(
        kl)


def test_gradients_flow_through_purifier_and_into_gnn_embeddings():
    z, t = make_inputs()
    z.requires_grad_(True)
    model = ProxyPurifier(graph_dim=8, text_dim=12, hidden_dim=16)
    model.eval()
    index = torch.arange(0, 32, 2)
    loss = KnowledgeCompressionLoss(lambda_kl=1.0)(model(z), t, index=index)
    loss.backward()
    for parameter in [z, *model.parameters()]:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    # Only nodes in the alignment set receive gradient.
    assert z.grad[index].abs().sum() > 0
    assert z.grad[1::2].abs().sum() == 0


def test_dim_mismatch_is_rejected():
    z, _ = make_inputs()
    model = ProxyPurifier(graph_dim=8, text_dim=12, hidden_dim=16)
    with pytest.raises(ValueError, match="same shape"):
        KnowledgeCompressionLoss()(model(z), torch.randn(32, 10))


def test_optimization_reduces_alignment_loss():
    torch.manual_seed(0)
    z, t = make_inputs(num_nodes=64)
    model = ProxyPurifier(graph_dim=8, text_dim=12, hidden_dim=32, dropout=0.0)
    loss_fn = KnowledgeCompressionLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    initial = loss_fn(model(z), t).item()
    for _ in range(100):
        optimizer.zero_grad()
        loss_fn(model(z), t).backward()
        optimizer.step()
    assert loss_fn(model(z), t).item() < initial
