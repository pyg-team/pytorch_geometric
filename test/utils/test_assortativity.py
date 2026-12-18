import pytest
import torch

from torch_geometric.utils import assortativity, to_torch_sparse_tensor


@pytest.mark.parametrize('layout', [
    torch.strided,
    torch.sparse_coo,
    torch.sparse_csr,
    torch.sparse_csc,
])
def test_assortativity(layout):
    # Completely assortative graph:
    edge_index = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 5],
                               [1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2, 5, 4]])
    if layout != torch.strided:
        edge_index = to_torch_sparse_tensor(edge_index, layout=layout)
    out = assortativity(edge_index)
    assert pytest.approx(out, abs=1e-5) == 1.0

    # Completely disassortative graph:
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5, 5, 5, 5, 5],
                               [5, 5, 5, 5, 5, 0, 1, 2, 3, 4]])
    if layout != torch.strided:
        edge_index = to_torch_sparse_tensor(edge_index, layout=layout)
    out = assortativity(edge_index)
    assert pytest.approx(out, abs=1e-5) == -1.0
