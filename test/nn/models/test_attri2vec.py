import math

import pytest
import torch

from torch_geometric.nn import Attri2Vec
from torch_geometric.testing import has_package, withDevice
from torch_geometric.typing import WITH_PYG_LIB


@withDevice
@pytest.mark.parametrize('activation', ['linear', 'relu', 'kernel', 'sigmoid'])
@pytest.mark.parametrize('bias', [False, True])
@pytest.mark.parametrize('normalize', [None, 'l2'])
def test_attri2vec(device, activation, bias, normalize):
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], device=device)
    x = torch.randn(3, 8, device=device)

    model = Attri2Vec(
        edge_index=edge_index,
        in_channels=8,
        embedding_dim=16,
        walk_length=2,
        context_size=2,
        walks_per_node=2,
        num_negative_samples=2,
        activation=activation,
        bias=bias,
        normalize=normalize,
    ).to(device)
    assert str(model) == 'Attri2Vec(3, 8, 16)'
    assert torch.all(model.context_embedding.weight == 0)

    out = model(x)
    assert out.size() == (3, 16)
    assert model(x, torch.arange(2, device=device)).size() == (2, 16)
    if normalize == 'l2':
        norms = out.norm(p=2, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Inductive / out-of-sample inference with a different number of nodes.
    new_x = torch.randn(5, 8, device=device)
    assert model(new_x).size() == (5, 16)

    pos_rw, neg_rw = model.sample(torch.arange(3))
    loss = model.loss(pos_rw.to(device), neg_rw.to(device), x)
    assert float(loss) >= 0

    if has_package('sklearn'):
        acc = model.test(torch.ones(20, 16), torch.randint(10, (20, )),
                         torch.ones(20, 16), torch.randint(10, (20, )))
        assert 0 <= acc <= 1


def test_attri2vec_kernel_formula():
    torch.manual_seed(0)
    edge_index = torch.tensor([[0, 1], [1, 0]])
    x = torch.randn(4, 6)
    model = Attri2Vec(
        edge_index=edge_index,
        in_channels=6,
        embedding_dim=8,
        walk_length=2,
        context_size=2,
        num_nodes=4,
        activation='kernel',
        bias=False,
    )
    proj = model.lin(x)
    expected = (1.0 / math.sqrt(6)) * torch.cat(
        [torch.cos(proj), torch.sin(proj)], dim=-1)
    assert torch.allclose(model(x), expected)


def test_attri2vec_training_updates_both_weights_and_reduces_loss():
    torch.manual_seed(42)
    # Two disconnected triangles with distinguishable node features.
    edge_index = torch.tensor([
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        [1, 2, 0, 2, 0, 1, 4, 5, 3, 5, 3, 4],
    ])
    x = torch.tensor([
        [1.0, 0.0, 0.1, 0.0],
        [0.9, 0.1, 0.0, 0.1],
        [1.1, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.1],
        [0.1, 0.9, 0.1, 0.0],
        [0.0, 1.1, 0.0, 0.0],
    ])
    model = Attri2Vec(
        edge_index=edge_index,
        in_channels=4,
        embedding_dim=8,
        walk_length=3,
        context_size=2,
        walks_per_node=2,
        num_negative_samples=2,
        activation='linear',
    )
    loader = model.loader(batch_size=6, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    pos_rw, neg_rw = next(iter(loader))
    initial_loss = float(model.loss(pos_rw, neg_rw, x).item())
    for _ in range(30):
        optimizer.zero_grad()
        loss = model.loss(pos_rw, neg_rw, x)
        loss.backward()
        optimizer.step()
    final_loss = float(model.loss(pos_rw, neg_rw, x).item())

    assert model.lin.weight.grad is not None
    assert model.context_embedding.weight.grad is not None
    assert final_loss < initial_loss

    model.reset_parameters()
    assert torch.all(model.context_embedding.weight == 0)


def test_attri2vec_isolated_nodes_and_validation():
    # Node 2 is isolated.
    edge_index = torch.tensor([[0, 1], [1, 0]])
    model = Attri2Vec(
        edge_index=edge_index,
        in_channels=4,
        embedding_dim=6,
        walk_length=3,
        context_size=2,
        num_nodes=3,
    )
    pos_rw, neg_rw = model.sample(torch.tensor([0, 1, 2]))
    assert pos_rw.size(1) == 2
    assert neg_rw.size(1) == 2
    assert int(pos_rw.min()) >= 0 and int(pos_rw.max()) < 3
    assert int(neg_rw.min()) >= 0 and int(neg_rw.max()) < 3

    with pytest.raises(ValueError, match='activation'):
        Attri2Vec(edge_index, 4, 6, 2, 2, num_nodes=3, activation='tanh')

    with pytest.raises(ValueError, match='even'):
        Attri2Vec(edge_index, 4, 5, 2, 2, num_nodes=3, activation='kernel')

    with pytest.raises(ValueError, match='normalize'):
        Attri2Vec(edge_index, 4, 6, 2, 2, num_nodes=3, normalize='l1')

    with pytest.raises(AssertionError):
        Attri2Vec(edge_index, 4, 6, walk_length=1, context_size=2, num_nodes=3)

    if not WITH_PYG_LIB:
        with pytest.raises(ImportError, match='pyg-lib'):
            Attri2Vec(edge_index, 4, 6, 2, 2, p=0.5, num_nodes=3)
