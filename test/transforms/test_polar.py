from math import pi as PI

import torch

from torch_geometric.data import Data
from torch_geometric.transforms import Polar


def test_polar():
    assert str(Polar()) == 'Polar(norm=True, max_value=None)'

    pos = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    edge_index = torch.tensor([[0, 1], [1, 0]])
    edge_attr = torch.tensor([1.0, 1.0])

    data = Data(edge_index=edge_index, pos=pos)
    data = Polar(norm=False)(data)
    assert len(data) == 3
    assert data.pos.tolist() == pos.tolist()
    assert data.edge_index.tolist() == edge_index.tolist()
    assert torch.allclose(
        data.edge_attr,
        torch.tensor([[1.0, 0.0], [1.0, PI]]),
        atol=1e-4,
    )

    data = Data(edge_index=edge_index, pos=pos, edge_attr=edge_attr)
    data = Polar(norm=True)(data)
    assert len(data) == 3
    assert data.pos.tolist() == pos.tolist()
    assert data.edge_index.tolist() == edge_index.tolist()
    assert torch.allclose(
        data.edge_attr,
        torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.5]]),
        atol=1e-4,
    )


def test_polar_empty_and_zero_length_edges():
    pos = torch.tensor([[1.0, 2.0], [1.0, 2.0]])

    # Empty edge_index:
    empty_edge_index = torch.empty((2, 0), dtype=torch.long)
    data = Data(edge_index=empty_edge_index, pos=pos)
    data = Polar(norm=True)(data)
    assert data.edge_attr.shape == (0, 2)
    
    # Zero-length edges (self-loops / coincident nodes):
    edge_index = torch.tensor([[0, 0], [0, 1]])
    data = Data(edge_index=edge_index, pos=pos)
    data = Polar(norm=True)(data)
    assert torch.allclose(data.edge_attr, torch.zeros((2, 2)))
