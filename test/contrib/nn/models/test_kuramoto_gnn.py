import io
import math

import pytest
import torch

from torch_geometric.contrib.nn.models import KuramotoGNN
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_torch_csc_tensor


@pytest.mark.parametrize('clamp', [False, True])
def test_kuramoto_gnn(clamp):
    x = torch.randn(6, 16)
    edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 0, 5],
        [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 5, 0],
    ])
    adj = to_torch_csc_tensor(edge_index, size=(6, 6))
    # The transposed adjacency matrix in CSC layout (`adj.t()` is in CSR):
    adj_csc = to_torch_csc_tensor(edge_index.flip([0]), size=(6, 6))
    assert adj.t().layout == torch.sparse_csr
    assert adj_csc.layout == torch.sparse_csc

    model = KuramotoGNN(16, 8, 3, coupling=0.5, time=2.0, input_dropout=0.5,
                        dropout=0.1, clamp=clamp, heads=2)
    assert str(model) == ('KuramotoGNN(16, 8, 3, conv=KuramotoConv(8, '
                          "coupling=0.5, time=2.0, method='rk4', heads=2))")

    model.eval()
    out = model(x, edge_index)
    assert out.size() == (6, 3)
    assert torch.allclose(model(x, adj.t()), out, atol=1e-6)
    assert torch.allclose(model(x, adj_csc), out, atol=1e-6)

    model.train()
    model(x, edge_index).sum().backward()
    for param in model.parameters():
        assert param.grad is not None

    model.reset_parameters()
    assert not torch.allclose(model.eval()(x, edge_index), out)


def test_kuramoto_gnn_repr():
    # The repr of the operator lists options that differ from their defaults:
    model = KuramotoGNN(16, 8, 3, attention=False, step_size=0.5,
                        mean_field=True)
    assert str(model) == ('KuramotoGNN(16, 8, 3, conv=KuramotoConv(8, '
                          "coupling=1.0, time=1.0, method='rk4', "
                          'attention=False, step_size=0.5, mean_field=True))')

    # A non-default `attention_channels` is shown (with attention only):
    model = KuramotoGNN(16, 16, 3, heads=8, attention_channels=128,
                        normalization='squareplus')
    assert str(model) == ('KuramotoGNN(16, 16, 3, conv=KuramotoConv(16, '
                          "coupling=1.0, time=1.0, method='rk4', heads=8, "
                          "attention_channels=128, "
                          "normalization='squareplus'))")


def test_kuramoto_gnn_reset_parameters():
    # Learnable activations are reset as well:
    model = KuramotoGNN(16, 8, 3, act='prelu')
    assert isinstance(model.act, torch.nn.PReLU)
    with torch.no_grad():
        model.act.weight.fill_(9.0)
    model.reset_parameters()
    assert torch.allclose(model.act.weight, torch.tensor([0.25]))


def test_kuramoto_gnn_clamp():
    x = torch.randn(6, 16)
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])

    model = KuramotoGNN(16, 8, 3, clamp=True)
    phases = []
    model.conv.register_forward_pre_hook(
        lambda module, inputs: phases.append(inputs[0]))
    model(x, edge_index)
    assert phases[0].min() >= 0.0 and phases[0].max() <= math.pi


def test_kuramoto_gnn_omega():
    x = torch.randn(6, 16)
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])

    model = KuramotoGNN(16, 8, 3, time=1.0, step_size=0.5, heads=2)
    model.eval()
    phases = []
    model.conv.register_forward_pre_hook(
        lambda module, inputs: phases.append(inputs[0].detach()))
    expected = model(x, edge_index)

    # The initial phases are the default natural frequencies:
    out = model(x, edge_index, omega=phases[0])
    assert torch.allclose(out, expected, atol=1e-6)

    # Other natural frequencies are passed to the operator:
    omega = torch.randn(6, 8)
    out = model(x, edge_index, omega=omega)
    assert out.size() == (6, 3)
    assert not torch.allclose(out, expected)
    assert torch.equal(model(x, edge_index, omega=omega), out)

    # Natural frequencies are keyword-only and match the initial phase shape:
    with pytest.raises(TypeError):
        model(x, edge_index, None, None, omega)
    with pytest.raises(ValueError, match="'omega' must have the same shape"):
        model(x, edge_index, omega=torch.randn(6, 16))


def test_kuramoto_gnn_invalid_arguments():
    for in_channels in [0, -2]:
        with pytest.raises(ValueError,
                           match="'in_channels' must be positive or -1"):
            KuramotoGNN(in_channels, 8, 3)
    for hidden_channels in [0, -1]:
        with pytest.raises(ValueError,
                           match="'hidden_channels' must be positive"):
            KuramotoGNN(16, hidden_channels, 3)
    for out_channels in [0, -1]:
        with pytest.raises(ValueError,
                           match="'out_channels' must be positive"):
            KuramotoGNN(16, 8, out_channels)
    for p in [-0.1, 1.5, float('nan')]:
        with pytest.raises(ValueError,
                           match=r"'input_dropout' must be in \[0, 1\]"):
            KuramotoGNN(16, 8, 3, input_dropout=p)
        with pytest.raises(ValueError, match=r"'dropout' must be in \[0, 1\]"):
            KuramotoGNN(16, 8, 3, dropout=p)

    # The boundaries of the valid ranges are accepted:
    model = KuramotoGNN(-1, 1, 1, input_dropout=0.0, dropout=1.0)
    assert model.in_channels == -1
    model = KuramotoGNN(1, 1, 1, input_dropout=1.0, dropout=0.0)
    assert model.in_channels == 1


def test_kuramoto_gnn_edge_weight():
    x = torch.randn(6, 16)
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    edge_weight = torch.rand(edge_index.size(1))

    model = KuramotoGNN(16, 8, 3, attention=False)
    out1 = model(x, edge_index)
    out2 = model(x, edge_index, edge_weight)
    assert out1.size() == out2.size() == (6, 3)
    assert not torch.allclose(out1, out2)


def test_kuramoto_gnn_lazy():
    x = torch.randn(6, 8)
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])

    model = KuramotoGNN(-1, 16, 3, heads=2)
    assert repr(model).startswith('KuramotoGNN(-1, 16, 3')

    out = model(x, edge_index)
    assert out.size() == (6, 3)
    assert model.in_channels == 8
    assert repr(model).startswith('KuramotoGNN(8, 16, 3')


@pytest.mark.parametrize('normalize_over', ['target', 'source'])
def test_kuramoto_gnn_squareplus_batch(normalize_over):
    torch.manual_seed(0)
    x1 = torch.randn(4, 16)
    edge_index1 = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    x2 = torch.randn(5, 16) * 10.0
    edge_index2 = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]])

    model = KuramotoGNN(16, 8, 3, time=1.0, step_size=0.5, heads=2,
                        normalization='squareplus',
                        normalize_over=normalize_over)
    model.eval()
    out1 = model(x1, edge_index1)
    out2 = model(x2, edge_index2)
    expected = torch.cat([out1, out2], dim=0)

    x = torch.cat([x1, x2], dim=0)
    edge_index = torch.cat([edge_index1, edge_index2 + x1.size(0)], dim=1)
    batch = torch.cat([
        torch.zeros(x1.size(0), dtype=torch.long),
        torch.ones(x2.size(0), dtype=torch.long),
    ])

    out = model(x, edge_index, batch=batch)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(model(x, edge_index)[:x1.size(0)], out1)

    with pytest.raises(ValueError, match=r"'batch' must have shape \[9\]"):
        model(x, edge_index, batch=torch.zeros(4, dtype=torch.long))


def test_kuramoto_gnn_checkpoint():
    # Saving and loading the weights of a lazily initialized model with a
    # learnable activation reproduces its outputs in a model rebuilt from the
    # same configuration:
    x = torch.randn(6, 8)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]])
    config = dict(in_channels=-1, hidden_channels=16, out_channels=3, time=1.5,
                  step_size=0.5, heads=2, act='prelu', dropout=0.5)

    model = KuramotoGNN(**config)
    model(x, edge_index)  # Initializes the lazy encoder.
    with torch.no_grad():
        model.act.weight.fill_(0.3)  # A non-default activation parameter.
    model.eval()
    expected = model(x, edge_index)

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)

    loaded = KuramotoGNN(**config)
    loaded(x, edge_index)  # Initializes the lazy encoder before loading.
    loaded.load_state_dict(torch.load(buffer, weights_only=True))
    loaded.eval()
    assert loaded.in_channels == 8
    assert torch.equal(loaded(x, edge_index), expected)


def test_kuramoto_gnn_act_none():
    x = torch.randn(6, 16)
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])

    model = KuramotoGNN(16, 8, 3, act=None)
    assert model.act is None
    out = model(x, edge_index)
    assert out.size() == (6, 3)
    out.sum().backward()
    for param in model.parameters():
        assert param.grad is not None


@pytest.mark.parametrize('normalization', ['softmax', 'squareplus'])
def test_kuramoto_gnn_pyg_batch(normalization):
    torch.manual_seed(0)
    # In float64, the batched and the per-graph gradients agree up to
    # rounding (in float32, their different summation orders differ by up
    # to ~1e-5 relative):
    data_list = [
        Data(x=torch.randn(4, 16, dtype=torch.double),
             edge_index=torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 2]])),
        Data(x=torch.randn(3, 16, dtype=torch.double),
             edge_index=torch.empty(2, 0, dtype=torch.long)),
        Data(x=torch.randn(5, 16, dtype=torch.double) * 10.0,
             edge_index=torch.tensor([[0, 1, 2, 3, 4, 1], [1, 2, 3, 4, 0,
                                                           3]])),
    ]
    model = KuramotoGNN(16, 8, 3, time=1.0, step_size=0.5, heads=2,
                        normalization=normalization).double()
    model.eval()

    per_out, per_grads = [], []
    for d in data_list:
        model.zero_grad()
        out_i = model(d.x, d.edge_index)
        out_i.square().sum().backward()
        per_out.append(out_i.detach())
        per_grads.append([p.grad.detach().clone() for p in model.parameters()])
    expected_out = torch.cat(per_out, dim=0)
    expected_grads = [sum(gs) for gs in zip(*per_grads)]

    for batch in [
            Batch.from_data_list(data_list),
            next(iter(DataLoader(data_list, batch_size=len(data_list)))),
    ]:
        model.zero_grad()
        out = model(batch.x, batch.edge_index, batch=batch.batch)
        out.square().sum().backward()
        torch.testing.assert_close(out, expected_out, rtol=1e-5, atol=1e-6)
        for p, expected_g in zip(model.parameters(), expected_grads):
            torch.testing.assert_close(p.grad, expected_g, rtol=1e-5,
                                       atol=1e-6)
