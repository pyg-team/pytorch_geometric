import pytest
import torch

from torch_geometric.nn import Node2Vec
from torch_geometric.testing import has_package, withDevice, withPackage


@withDevice
@withPackage('pyg_lib')
@pytest.mark.parametrize('p', [1.0])
@pytest.mark.parametrize('q', [1.0])
def test_node2vec(device, p, q):
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], device=device)
    kwargs = dict(embedding_dim=16, walk_length=2, context_size=2, p=p, q=q)

    model = Node2Vec(edge_index, **kwargs).to(device)
    assert str(model) == 'Node2Vec(3, 16)'

    assert model(torch.arange(3, device=device)).size() == (3, 16)

    pos_rw, neg_rw = model.sample(torch.arange(3))
    assert float(model.loss(pos_rw.to(device), neg_rw.to(device))) >= 0

    if has_package('sklearn'):
        acc = model.test(torch.ones(20, 16), torch.randint(10, (20, )),
                         torch.ones(20, 16), torch.randint(10, (20, )))
        assert 0 <= acc and acc <= 1


@withDevice
@withPackage('pyg_lib')
def test_node2vec_negative_sampling_power(device):
    # An undirected graph stored with both directions, in which node 0 acts
    # as a hub of degree 4, nodes 1 to 6 have degree 1, and node 7 is
    # isolated:
    row = [0, 0, 0, 0, 5, 1, 2, 3, 4, 6]
    col = [1, 2, 3, 4, 6, 0, 0, 0, 0, 5]
    edge_index = torch.tensor([row, col], device=device)
    num_nodes, degree = 8, [4, 1, 1, 1, 1, 1, 1, 0]

    kwargs = dict(embedding_dim=16, walk_length=4, context_size=2,
                  num_nodes=num_nodes)

    # Negative nodes are drawn uniformly by default and leave no trace in
    # the state dictionary:
    model = Node2Vec(edge_index, **kwargs).to(device)
    assert model.neg_cumsum is None
    assert 'neg_cumsum' not in model.state_dict()

    rw = model.neg_sample(torch.arange(num_nodes, device=device).repeat(500))
    freq = torch.bincount(rw[:, 1:].flatten(),
                          minlength=num_nodes).float() / rw[:, 1:].numel()
    assert abs(float(freq[0]) - 1. / num_nodes) < 0.02

    # Negative nodes are now drawn from P(v) ~ deg(v)**0.75, so that the hub
    # dominates and the isolated node is never sampled:
    model = Node2Vec(edge_index, negative_sampling_power=0.75,
                     **kwargs).to(device)
    assert model.neg_cumsum is not None
    assert 'neg_cumsum' not in model.state_dict()

    rw = model.neg_sample(torch.arange(num_nodes, device=device).repeat(500))
    freq = torch.bincount(rw[:, 1:].flatten(),
                          minlength=num_nodes).float() / rw[:, 1:].numel()

    expected = torch.tensor(degree, device=device).pow(0.75)
    expected = expected / expected.sum()
    assert torch.allclose(freq, expected, atol=0.02)
    assert float(freq[7]) == 0.0
    assert float(freq[0]) > float(freq[1])

    pos_rw, neg_rw = model.sample(torch.arange(num_nodes, device=device))
    assert torch.isfinite(model.loss(pos_rw, neg_rw))


@withPackage('pyg_lib')
def test_node2vec_negative_sampling_power_without_edges():
    # A graph without any edge carries no degree information at all, so we
    # rather fall back to uniform sampling than dividing by zero:
    edge_index = torch.empty((2, 0), dtype=torch.long)
    model = Node2Vec(edge_index, embedding_dim=16, walk_length=4,
                     context_size=2, num_nodes=8, negative_sampling_power=0.75)

    assert torch.isfinite(model.neg_cumsum).all()

    rw = model.neg_sample(torch.arange(8).repeat(100))
    assert rw[:, 1:].max() < 8
