from typing import Optional

import torch
from torch import Tensor

from torch_geometric.index import ptr2index
from torch_geometric.nn.aggr import Aggregation


class JanossyAggregation(Aggregation):
    r"""Approximates the permutation average from the
    `"Janossy Pooling: Learning Deep Permutation-Invariant Functions for
    Variable-Size Inputs" <https://arxiv.org/abs/1811.01900>`_ paper.

    Each sample independently shuffles the elements within each group before
    applying an order-sensitive aggregation such as
    :class:`~torch_geometric.nn.aggr.GRUAggregation`.
    The mean over finitely many samples is permutation invariant in
    expectation. Sampling also occurs during evaluation.

    Args:
        aggr (Aggregation): The aggregation to apply to each permutation.
        num_samples (int, optional): Number of permutations to average.
            (default: :obj:`1`)
    """
    def __init__(self, aggr: Aggregation, num_samples: int = 1):
        super().__init__()
        if num_samples < 1:
            raise ValueError("'num_samples' must be positive")
        self.aggr = aggr
        self.num_samples = num_samples

    def reset_parameters(self):
        self.aggr.reset_parameters()

    def forward(
        self,
        x: Tensor,
        index: Optional[Tensor] = None,
        ptr: Optional[Tensor] = None,
        dim_size: Optional[int] = None,
        dim: int = -2,
        **kwargs,
    ) -> Tensor:
        if index is None:
            assert ptr is not None
            index = ptr2index(ptr, output_size=x.size(dim))

        outs = []
        for _ in range(self.num_samples):
            # Stable sorting groups the shuffled elements without changing
            # their random order within each group.
            perm = torch.randperm(x.size(dim), device=x.device)
            group, order = index[perm].sort(stable=True)
            shuffled = x.index_select(dim, perm[order])
            outs.append(self.aggr(shuffled, group, ptr, dim_size, dim,
                                  **kwargs))

        return torch.stack(outs).mean(dim=0)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.aggr}, '
                f'num_samples={self.num_samples})')
