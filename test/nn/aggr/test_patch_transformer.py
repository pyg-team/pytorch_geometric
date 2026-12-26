import pytest
import torch

from torch_geometric.nn import PatchTransformerAggregation
from torch_geometric.testing import withCUDA


@withCUDA
def test_patch_transformer_aggregation(device: torch.device) -> None:
    aggr = PatchTransformerAggregation(
        in_channels=16,
        out_channels=32,
        patch_size=2,
        hidden_channels=8,
        num_transformer_blocks=1,
        heads=2,
        dropout=0.2,
        aggr=['sum', 'mean', 'min', 'max', 'var', 'std'],
        device=device,
    )
    aggr.reset_parameters()
    assert str(aggr) == 'PatchTransformerAggregation(16, 32, patch_size=2)'

    index = torch.tensor([0, 0, 1, 1, 1, 2], device=device)
    x = torch.randn(index.size(0), 16, device=device)

    out = aggr(x, index)
    assert out.device == device
    assert out.size() == (3, aggr.out_channels)


@pytest.mark.parametrize('patch_size', [1, 3, 5])
@pytest.mark.parametrize('max_num_elements', [None, 7])
def test_patch_transformer_aggregation_uses_all_elements(
    patch_size,
    max_num_elements,
):
    aggr = PatchTransformerAggregation(
        in_channels=16,
        out_channels=32,
        patch_size=patch_size,
        hidden_channels=8,
    )

    for sizes in [[1], [2, 1], [4, 6], [7, 2, 3]]:
        index = torch.arange(len(sizes)).repeat_interleave(torch.tensor(sizes))
        x = torch.randn(index.size(0), 16, requires_grad=True)

        out = aggr(x, index, max_num_elements=max_num_elements)
        assert out.size() == (len(sizes), 32)
        assert out.isfinite().all()

        # Every element needs to contribute to the output:
        out.sum().backward()
        assert (x.grad.abs().sum(dim=-1) > 0).all()
