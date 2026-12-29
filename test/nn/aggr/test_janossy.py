from itertools import permutations
from unittest.mock import patch

import pytest
import torch

from torch_geometric.nn import (
    GRUAggregation,
    JanossyAggregation,
    SumAggregation,
)


def test_janossy_aggregation():
    x = torch.randn(3, 4, requires_grad=True)
    gru = GRUAggregation(4, 8)
    aggr = JanossyAggregation(gru, num_samples=6)
    assert str(aggr) == (
        'JanossyAggregation(GRUAggregation(4, 8), num_samples=6)')

    # Enumerate the entire distribution for a single graph:
    perms = [torch.tensor(p) for p in permutations(range(3))]
    expected = torch.stack([gru(x[p]) for p in perms]).mean(dim=0)
    with patch('torch.randperm', side_effect=perms):
        out = aggr(x)
    torch.testing.assert_close(out, expected)
    out.sum().backward()
    assert x.grad is not None
    assert all(p.grad is not None for p in gru.parameters())


def test_janossy_batch():
    x = torch.randn(5, 4)
    index = torch.tensor([2, 0, 2, 0, 2])
    ptr = torch.tensor([0, 2, 2, 5])
    gru = GRUAggregation(4, 8)
    aggr = JanossyAggregation(gru, num_samples=1)
    # Interleave two groups with an empty group between them.
    perm = torch.tensor([4, 3, 0, 1, 2])
    expected = gru(x[[3, 1, 4, 0, 2]], index.sort().values)
    with patch('torch.randperm', return_value=perm):
        torch.testing.assert_close(aggr(x, index), expected)
    # CSR input is already grouped. Sample the same within-group order.
    grouped = x[[1, 3, 0, 2, 4]]
    perm = torch.tensor([1, 0, 4, 2, 3])
    with patch('torch.randperm', return_value=perm):
        torch.testing.assert_close(aggr(grouped, ptr=ptr), expected)


def test_janossy_dim():
    aggr = JanossyAggregation(SumAggregation(), num_samples=2)
    x = torch.randn(2, 4, 3)
    index = torch.tensor([1, 0, 0, 1])
    expected = aggr.aggr(x, index, dim_size=3, dim=1)
    torch.testing.assert_close(aggr(x, index, dim_size=3, dim=1), expected)


def test_janossy_invalid_num_samples():
    with pytest.raises(ValueError, match='num_samples'):
        JanossyAggregation(SumAggregation(), num_samples=0)
