from math import sqrt

import pytest
import torch

from torch_geometric.data import Data
from torch_geometric.transforms import NormalizeRotation


@pytest.mark.parametrize('max_points,sort', [
    (-1, False),
    (3, False),
    (-1, True),
])
def test_normalize_rotation(max_points, sort):
    assert str(NormalizeRotation()) == 'NormalizeRotation()'

    pos = torch.tensor([
        [-2.0, -2.0],
        [-1.0, -1.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
    ])
    normal = torch.tensor([
        [-1.0, 1.0],
        [-1.0, 1.0],
        [-1.0, 1.0],
        [-1.0, 1.0],
        [-1.0, 1.0],
    ])
    data = NormalizeRotation(max_points, sort)(Data(pos=pos, normal=normal))
    assert len(data) == 2

    expected_pos = torch.tensor([
        [-2 * sqrt(2), 0.0],
        [-sqrt(2), 0.0],
        [0.0, 0.0],
        [sqrt(2), 0.0],
        [2 * sqrt(2), 0.0],
    ])
    expected_normal = torch.tensor([[0., 1.]]).expand_as(normal)

    # Eigenvector signs are arbitrary, as is the axis order unless sorted.
    if not sort:
        order = data.pos.var(dim=0).argsort(descending=True)
        data.pos = data.pos[:, order]
        data.normal = data.normal[:, order]

    actual_pos = data.pos if data.pos[-1, 0] > 0 else -data.pos
    torch.testing.assert_close(actual_pos, expected_pos)
    torch.testing.assert_close(data.normal.abs(), expected_normal)


def test_normalize_rotation_repeated_eigenvalues():
    # An equilateral triangle has two equal principal variances.
    pos = torch.tensor([[1., -1., 0.], [0., 1., -1.], [-1., 0., 1.]])
    out = NormalizeRotation()(Data(pos=pos))
    torch.testing.assert_close(torch.pdist(out.pos), torch.pdist(pos))
