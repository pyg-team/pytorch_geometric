import pytest
import torch

from torch_geometric.nn import Node2Vec
from torch_geometric.testing import (
    has_package,
    is_full_test,
    withDevice,
    withPackage,
)
from torch_geometric.typing import WITH_PYG_WALK_EDGES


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

    if is_full_test():
        jit = torch.jit.script(model)

        assert jit(torch.arange(3, device=device)).size() == (3, 16)

        pos_rw, neg_rw = jit.sample(torch.arange(3))
        assert float(jit.loss(pos_rw.to(device), neg_rw.to(device))) >= 0


@pytest.mark.skipif(not WITH_PYG_WALK_EDGES, reason="Requires biased walks")
def test_node2vec_biased():
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.int32)
    model = Node2Vec(edge_index, embedding_dim=4, walk_length=3,
                     context_size=3, p=0.25, q=2.0, walks_per_node=512)
    torch.manual_seed(42)
    walks = model.pos_sample(torch.tensor([0]))
    assert walks.shape == (512, 3)
    assert (walks[:, 2] == 0).float().mean() > 0.8
