import pytest
import torch

from torch_geometric.utils import homophily, to_torch_sparse_tensor


@pytest.mark.parametrize('layout', [
    torch.strided,
    torch.sparse_coo,
    torch.sparse_csr,
    torch.sparse_csc,
])
def test_homophily(layout):
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 0, 4]])
    y = torch.tensor([0, 0, 0, 0, 1])
    batch = torch.tensor([0, 0, 0, 1, 1])
    if layout != torch.strided:
        edge_index = to_torch_sparse_tensor(edge_index, layout=layout)

    method = 'edge'
    assert pytest.approx(homophily(edge_index, y, method=method)) == 0.75
    assert homophily(edge_index, y, batch, method).tolist() == [1., 0.]

    method = 'node'
    assert pytest.approx(homophily(edge_index, y, method=method)) == 0.6
    assert homophily(edge_index, y, batch, method).tolist() == [1., 0.]

    method = 'edge_insensitive'
    assert pytest.approx(homophily(edge_index, y, method=method)) == 0.1999999
    assert homophily(edge_index, y, batch, method).tolist() == [0., 0.]


def test_directed_node_homophily():
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 1]])
    adj = to_torch_sparse_tensor(edge_index)
    y = torch.tensor([0, 0, 1])
    assert homophily(adj, y, method='node') == pytest.approx(1 / 6)
