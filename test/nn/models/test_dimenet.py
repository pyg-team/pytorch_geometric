import pytest
import torch
import torch.nn.functional as F

from torch_geometric.nn import DimeNet, DimeNetPlusPlus
from torch_geometric.nn.models.dimenet import (
    BesselBasisLayer,
    Envelope,
    ResidualLayer,
    triplets,
)
from torch_geometric.testing import is_full_test, withDevice, withPackage


def test_dimenet_modules():
    env = Envelope(exponent=5)
    x = torch.randn(10, 3)
    assert env(x).size() == (10, 3)  # Isotonic layer.

    bbl = BesselBasisLayer(5)
    x = torch.randn(10, 3)
    assert bbl(x).size() == (10, 3, 5)  # Non-isotonic layer.

    rl = ResidualLayer(128, torch.nn.functional.relu)
    x = torch.randn(128, 128)
    assert rl(x).size() == (128, 128)  # Isotonic layer.


@withDevice
def test_triplets(device):
    # Unsorted edges, parallel edges, reverse edges, and an isolated node.
    edges = torch.tensor([[1, 3, 0, 2, 0, 2], [2, 1, 1, 1, 1, 0]],
                         device=device)
    i, j, idx_i, idx_j, idx_k, idx_kj, idx_ji = triplets(edges, num_nodes=5)
    assert torch.equal(i, edges[1])
    assert torch.equal(j, edges[0])
    assert idx_i.tolist() == [2, 2, 2, 1, 1, 0]
    assert idx_j.tolist() == [1, 1, 1, 0, 0, 2]
    assert idx_k.tolist() == [0, 0, 3, 2, 2, 1]
    assert idx_kj.tolist() == [2, 4, 1, 5, 5, 0]
    assert idx_ji.tolist() == [0, 0, 0, 2, 4, 5]

    empty = edges[:, :0]
    for index in triplets(empty, num_nodes=5):
        assert index.shape == (0, )
        assert index.device == edges.device


@withPackage('sympy', 'scipy', 'pyg_lib')
@pytest.mark.parametrize('Model', [DimeNet, DimeNetPlusPlus])
def test_dimenet(Model):
    z = torch.randint(1, 10, (20, ))
    pos = torch.randn(20, 3)

    if Model == DimeNet:
        kwargs = dict(num_bilinear=3)
    else:
        kwargs = dict(out_emb_channels=3, int_emb_size=5, basis_emb_size=5)

    model = Model(
        hidden_channels=5,
        out_channels=1,
        num_blocks=5,
        num_spherical=5,
        num_radial=5,
        **kwargs,
    )
    model.reset_parameters()

    with torch.no_grad():
        out = model(z, pos)
        assert out.size() == (1, )

        jit = torch.jit.export(model)
        assert torch.allclose(jit(z, pos), out)

    if is_full_test():
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

        min_loss = float('inf')
        for _ in range(100):
            optimizer.zero_grad()
            out = model(z, pos)
            loss = F.l1_loss(out, torch.tensor([1.0]))
            loss.backward()
            optimizer.step()
            min_loss = min(float(loss), min_loss)
        assert min_loss < 2
