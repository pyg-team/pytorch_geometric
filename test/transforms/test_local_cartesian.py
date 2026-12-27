import torch

from torch_geometric.data import Data
from torch_geometric.transforms import LocalCartesian


def test_local_cartesian():
    transform = LocalCartesian()
    assert str(transform) == 'LocalCartesian()'

    pos = torch.tensor([[-1.0, 0.0], [0.0, 0.0], [2.0, 0.0]])
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    edge_attr = torch.tensor([1.0, 2.0, 3.0, 4.0])
    data = Data(edge_index=edge_index, pos=pos)

    data = transform(data)
    assert len(data) == 3
    assert data.pos.tolist() == pos.tolist()
    assert data.edge_index.tolist() == edge_index.tolist()
    assert data.edge_attr.tolist() == [[0.25, 0.5], [1.0, 0.5], [0.0, 0.5],
                                       [1.0, 0.5]]

    data = Data(edge_index=edge_index, pos=pos, edge_attr=edge_attr)
    data = transform(data)
    assert len(data) == 3
    assert data.pos.tolist() == pos.tolist()
    assert data.edge_index.tolist() == edge_index.tolist()
    assert data.edge_attr.tolist() == [[1, 0.25, 0.5], [2, 1.0, 0.5],
                                       [3, 0.0, 0.5], [4, 1.0, 0.5]]


def test_local_cartesian_zero_length_and_empty_edges():
    pos = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 2.0]],
                       requires_grad=True)
    edge_index = torch.tensor([[0, 1, 2], [1, 0, 2]])
    edge_attr = torch.tensor([1.0, 2.0, 3.0])

    data = LocalCartesian(norm=True)(Data(pos=pos, edge_index=edge_index))
    assert torch.isfinite(data.edge_attr).all()
    assert torch.allclose(
        data.edge_attr,
        torch.tensor([[0.0, 0.5], [1.0, 0.5], [0.5, 0.5]]),
    )
    data.edge_attr.sum().backward()
    assert pos.grad is not None and torch.isfinite(pos.grad).all()

    data = LocalCartesian(norm=True, interval=(-1.0, 1.0))(Data(
        pos=pos.detach(),
        edge_index=edge_index,
        edge_attr=edge_attr,
    ))
    assert torch.allclose(
        data.edge_attr,
        torch.tensor([[1.0, -1.0, 0.0], [2.0, 1.0, 0.0], [3.0, 0.0, 0.0]]),
    )

    empty = LocalCartesian(norm=True)(Data(
        pos=pos.detach(),
        edge_index=torch.empty((2, 0), dtype=torch.long),
    ))
    assert empty.edge_attr.size() == (0, 2)
