import pytest
import torch

from torch_geometric.nn import radius_graph
from torch_geometric.testing import withCUDA, withPackage
from torch_geometric.utils import coalesce


@withPackage('pyg_lib')
@withCUDA
def test_periodic_radius_graph(device):
    cell = 10 * torch.eye(3, device=device)
    x = torch.tensor([[0.1, 0., 0.], [9.9, 0., 0.], [5., 0., 0.]],
                     device=device)
    assert radius_graph(x, 0.3).numel() == 0
    out = radius_graph(x, 0.3, pbc=True, cell=cell)
    assert coalesce(out).tolist() == [[0, 1], [1, 0]]

    x[0] += 2 * cell[0] - 3 * cell[1]
    shifted = radius_graph(x, 0.3, pbc=True, cell=cell)
    assert torch.equal(coalesce(shifted), coalesce(out))


@withPackage('pyg_lib')
@withCUDA
def test_periodic_radius_graph_bcc(device):
    # Every site in a 2x2x2 bcc supercell has eight first neighbors at
    # sqrt(3) / 2, including the sites on the boundary.
    axis = torch.arange(2, dtype=torch.float, device=device)
    corners = torch.cartesian_prod(axis, axis, axis)
    x = torch.cat([corners, corners + 0.5])
    cell = 2 * torch.eye(3, device=device)
    out = radius_graph(x, 0.9, pbc=True, cell=cell)
    assert out[1].bincount().tolist() == [8] * 16
    assert ((out[0] < 8) != (out[1] < 8)).all()


@withPackage('pyg_lib')
@withCUDA
def test_periodic_radius_graph_skew_cell(device):
    # Rounding fractional displacements misses the image across the y face.
    cell = torch.tensor([[2., 0., 0.], [1.8, 1., 0.], [0., 0., 3.]],
                        device=device)
    x = torch.tensor([[0., 0., 0.], [0.49, 0.49, 0.]], device=device) @ cell
    assert (x[1] - cell[1]).norm() < 0.55 < x[1].norm()
    out = radius_graph(x, 0.55, pbc=True, cell=cell)
    assert coalesce(out).tolist() == [[0, 1], [1, 0]]


@withPackage('pyg_lib')
@withCUDA
def test_periodic_radius_graph_batch(device):
    x = torch.tensor([[0.1, 0., 0.], [3.9, 0., 0.]], device=device)
    x = x.repeat(2, 1)
    batch = torch.tensor([0, 0, 2, 2], device=device)
    cell = torch.eye(3, device=device)
    cells = torch.stack([4 * cell, cell, 6 * cell])
    out = radius_graph(x, 0.3, batch, pbc=True, cell=cells, batch_size=3)
    assert coalesce(out).tolist() == [[0, 1], [1, 0]]
    out = radius_graph(x, 0.3, batch, pbc=True, cell=4 * cell)
    assert coalesce(out).tolist() == [[0, 1, 2, 3], [1, 0, 3, 2]]


@withPackage('pyg_lib')
@withCUDA
def test_periodic_radius_graph_multiple_images(device):
    cell = torch.eye(3, device=device)
    x = torch.tensor([[0., 0., 0.], [0.2, 0., 0.], [0.8, 0., 0.]],
                     device=device)
    for loop in [False, True]:
        out = radius_graph(x, 1.1, loop=loop, pbc=True, cell=cell)
        assert out.size(1) == (9 if loop else 6)
        assert out.size(1) == coalesce(out).size(1)
        assert int((out[0] == out[1]).sum()) == (3 if loop else 0)

    out = radius_graph(x, 1.1, max_num_neighbors=1, pbc=True, cell=cell)
    assert out[1].bincount().tolist() == [1, 1, 1]
    assert not (out[0] == out[1]).any()
    rev = radius_graph(x, 1.1, max_num_neighbors=1, pbc=True, cell=cell,
                       flow='target_to_source')
    assert torch.equal(rev, out.flip(0))


@withPackage('pyg_lib')
def test_periodic_radius_graph_inputs():
    x = torch.empty(0, 3)
    assert radius_graph(x, 1., pbc=True, cell=torch.eye(3)).size() == (2, 0)
    with pytest.raises(ValueError, match='cell'):
        radius_graph(x, 1., pbc=True)
    with pytest.raises(ValueError, match='cell'):
        radius_graph(x, 1., pbc=True, cell=torch.eye(2))
    with pytest.raises(ValueError, match='cell'):
        radius_graph(x, 1., pbc=True, cell=torch.eye(3).repeat(2, 1, 1))
    with pytest.raises(ValueError, match='positions'):
        radius_graph(x[:, :2], 1., pbc=True, cell=torch.eye(3))
