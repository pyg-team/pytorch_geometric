import pytest
import torch

from torch_geometric.contrib.nn import ProxyPurifier


def test_repr():
    model = ProxyPurifier(4, 6, hidden_dim=8, dropout=0.1)
    assert repr(model).startswith(
        "ProxyPurifier(\n  graph_dim=4, text_dim=6, hidden_dim=8, "
        "dropout=0.1\n"
    )
    assert "(purifier): Sequential" in repr(model)


def test_forward_equation_and_gradients():
    torch.manual_seed(7)
    model = ProxyPurifier(4, 6, hidden_dim=8, dropout=0.1)
    model.eval()
    z = torch.randn(3, 4, requires_grad=True)
    # Distinct scales ensure the implementation scales each output feature.
    with torch.no_grad():
        model.residual_scale.copy_(torch.linspace(0.2, 1.2, 6))
    proxy = model.proxy(z)
    hidden = torch.relu(model.purifier[0](torch.cat((z, proxy), dim=-1)))
    expected = proxy + model.residual_scale * model.purifier[3](hidden)
    output = model(z)
    assert output.shape == (3, 6)
    torch.testing.assert_close(output, expected)

    output.square().mean().backward()
    for parameter in [z, *model.parameters()]:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum().item() > 0


def test_zero_scale_recovers_proxy():
    model = ProxyPurifier(4, 6, hidden_dim=8, residual_scale_init=0.0)
    z = torch.randn(2, 3, 4)
    torch.testing.assert_close(model(z), model.proxy(z))


def test_full_dropout_leaves_output_bias():
    # With dropout=1.0 in training mode the hidden activations are zeroed, so
    # the purifier contributes only its final bias.
    model = ProxyPurifier(4, 6, hidden_dim=8, dropout=1.0)
    model.train()
    z = torch.randn(3, 4)
    expected = model.proxy(z) + model.residual_scale * model.purifier[3].bias
    torch.testing.assert_close(model(z), expected)


def test_input_validation():
    model = ProxyPurifier(4, 6, hidden_dim=8)
    with pytest.raises(ValueError, match="shape"):
        model(torch.randn(3, 5))
    with pytest.raises(ValueError, match="graph_dim"):
        ProxyPurifier(graph_dim=0, text_dim=6)
    with pytest.raises(ValueError, match="hidden_dim"):
        ProxyPurifier(graph_dim=4, text_dim=6, hidden_dim=-1)
    with pytest.raises(ValueError, match="dropout"):
        ProxyPurifier(graph_dim=4, text_dim=6, dropout=1.1)
    with pytest.raises(ValueError, match="residual_scale_init"):
        ProxyPurifier(graph_dim=4, text_dim=6,
                      residual_scale_init=float("inf"))
