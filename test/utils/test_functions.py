import torch

from torch_geometric.testing import is_full_test
from torch_geometric.utils import cumsum
from torch_geometric.utils.functions import index_to_size, to_int


def test_cumsum():
    x = torch.tensor([2, 4, 1])
    assert cumsum(x).tolist() == [0, 2, 6, 7]

    x = torch.tensor([[2, 4], [3, 6]])
    assert cumsum(x, dim=1).tolist() == [[0, 2, 6], [0, 3, 9]]


def test_to_int():
    out = to_int(torch.tensor(5))
    assert isinstance(out, int)
    assert out == 5

    if is_full_test():
        jit = torch.jit.script(to_int)
        assert jit(torch.tensor(5)) == 5


def test_index_to_size():
    index = torch.tensor([0, 1, 3, 1])
    empty_index = torch.empty(0, dtype=torch.long)

    assert index_to_size(index) == 4
    assert index_to_size(index.view(2, 2)) == 4
    assert index_to_size(empty_index) == 0

    if is_full_test():
        jit = torch.jit.script(index_to_size)
        assert jit(index) == 4
        assert jit(empty_index) == 0
