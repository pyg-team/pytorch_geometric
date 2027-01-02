import pytest
import torch

from torch_geometric.testing import withPackage
from torch_geometric.utils import narrow, select, to_torch_sparse_tensor


def test_select():
    src = torch.randn(5, 3)
    index = torch.tensor([0, 2, 4])
    mask = torch.tensor([True, False, True, False, True])

    out = select(src, index, dim=0)
    assert torch.equal(out, src[index])
    assert torch.equal(out, select(src, mask, dim=0))
    assert torch.equal(out, torch.tensor(select(src.tolist(), index, dim=0)))
    assert torch.equal(out, torch.tensor(select(src.tolist(), mask, dim=0)))


def test_narrow():
    src = torch.randn(5, 3)

    out = narrow(src, dim=0, start=2, length=2)
    assert torch.equal(out, src[2:4])
    assert torch.equal(out, torch.tensor(narrow(src.tolist(), 0, 2, 2)))


@withPackage('torch>=2.0.0')
@pytest.mark.parametrize('layout', [
    torch.sparse_coo,
    torch.sparse_csr,
    torch.sparse_csc,
])
def test_narrow_torch_sparse(layout):
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    edge_weight = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    adj = to_torch_sparse_tensor(edge_index, edge_weight, size=4,
                                 layout=layout)

    for dim, start, length in [(0, 1, 2), (1, 1, 2), (0, 0, 0), (-1, 1, 2)]:
        out = narrow(adj, dim=dim, start=start, length=length)
        assert out.layout == layout
        assert torch.equal(out.to_dense(),
                           adj.to_dense().narrow(dim, start, length))

    edge_attr = torch.randn(6, 3)
    adj_3d = to_torch_sparse_tensor(edge_index, edge_attr, size=4,
                                    layout=layout)
    for dim, start, length in [(0, 1, 2), (1, 1, 2), (2, 1, 2)]:
        out = narrow(adj_3d, dim=dim, start=start, length=length)
        assert out.layout == layout
        assert torch.equal(out.to_dense(),
                           adj_3d.to_dense().narrow(dim, start, length))

    empty_adj = to_torch_sparse_tensor(torch.empty((2, 0), dtype=torch.long),
                                       torch.empty((0, )), size=4,
                                       layout=layout)
    out = narrow(empty_adj, dim=0, start=1, length=2)
    assert out.layout == layout
    assert out.size() == (2, 4)
    assert out._nnz() == 0
