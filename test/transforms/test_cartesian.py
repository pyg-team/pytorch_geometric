import torch

from torch_geometric.data import Data
from torch_geometric.transforms import Cartesian


def test_cartesian():
    assert str(Cartesian()) == 'Cartesian(norm=True, max_value=None)'

    pos = torch.tensor([[-1.0, 0.0], [0.0, 0.0], [2.0, 0.0]])
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    edge_attr = torch.tensor([1.0, 2.0, 3.0, 4.0])

    data = Data(edge_index=edge_index, pos=pos)
    data = Cartesian(norm=False)(data)
    assert len(data) == 3
    assert torch.equal(data.pos, pos)
    assert torch.equal(data.edge_index, edge_index)
    assert torch.allclose(
        data.edge_attr,
        torch.tensor([[-1.0, 0.0], [1.0, 0.0], [-2.0, 0.0], [2.0, 0.0]]),
    )

    data = Data(edge_index=edge_index, pos=pos, edge_attr=edge_attr)
    data = Cartesian(norm=True)(data)
    assert len(data) == 3
    assert torch.equal(data.pos, pos)
    assert torch.equal(data.edge_index, edge_index)
    assert torch.allclose(
        data.edge_attr,
        torch.tensor([
            [1, 0.25, 0.5],
            [2, 0.75, 0.5],
            [3, 0, 0.5],
            [4, 1, 0.5],
        ]),
    )


def test_cartesian_zero_length_edges():
    pos = torch.tensor([[1.0, 2.0], [1.0, 2.0]], requires_grad=True)
    edge_index = torch.tensor([[0, 1], [1, 0]])

    data = Cartesian(norm=True)(Data(pos=pos, edge_index=edge_index))
    assert torch.isfinite(data.edge_attr).all()
    assert torch.allclose(data.edge_attr, torch.tensor([[0.5, 0.5], [0.5,
                                                                     0.5]]))
    data.edge_attr.sum().backward()
    assert pos.grad is not None and torch.isfinite(pos.grad).all()

    pos_int = torch.tensor([[2, 2], [2, 2]])
    data_custom = Cartesian(norm=True, interval=(-1.0, 3.0))(Data(
        pos=pos_int,
        edge_index=edge_index,
    ))
    assert torch.allclose(
        data_custom.edge_attr,
        torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
    )
