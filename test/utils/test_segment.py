from itertools import product

import pytest
import torch

import torch_geometric.typing
from torch_geometric.index import index2ptr
from torch_geometric.profile import benchmark
from torch_geometric.testing import withCUDA, withoutExtensions
from torch_geometric.utils import scatter, segment, segment_logsumexp


@withCUDA
@withoutExtensions
@pytest.mark.parametrize('reduce', ['sum', 'mean', 'min', 'max'])
def test_segment(device, without_extensions, reduce):
    src = torch.randn(20, 16, device=device)
    ptr = torch.tensor([0, 0, 5, 10, 15, 20], device=device)

    if (not torch_geometric.typing.WITH_SEGMENT_CSR
            and not torch_geometric.typing.WITH_PT20):
        with pytest.raises(ImportError, match=r"requires pyg-lib>=0\.11\.0"):
            segment(src, ptr, reduce=reduce)
    else:
        out = segment(src, ptr, reduce=reduce)

        expected = getattr(torch, reduce)(src.view(4, 5, -1), dim=1)
        expected = expected[0] if isinstance(expected, tuple) else expected

        assert torch.allclose(out[:1], torch.zeros(1, 16, device=device))
        torch.testing.assert_close(out[1:], expected)


@withCUDA
@pytest.mark.skipif(not torch_geometric.typing.WITH_SEGMENT_CSR,
                    reason='pyg-lib CSR segment operator is unavailable')
def test_pyg_segment_csr(device):
    src = torch.tensor([[2.0, 3.0, -4.0]], device=device, requires_grad=True)
    ptr = torch.tensor([[0, 2, 2, 3]], dtype=torch.int32, device=device)

    out = segment(src, ptr, reduce='sum')
    torch.testing.assert_close(out, src.new_tensor([[5.0, 0.0, -4.0]]))
    out.sum().backward()
    torch.testing.assert_close(src.grad, torch.ones_like(src))


@pytest.mark.parametrize('compiling', [False, True])
def test_segment_batched_offsets_error(monkeypatch, compiling):
    src = torch.tensor([[2.0, 3.0, -4.0]])
    ptr = torch.tensor([[0, 2, 3]])
    monkeypatch.setattr(torch_geometric.typing, 'WITH_SEGMENT_CSR', compiling)
    monkeypatch.setattr('torch_geometric.utils._segment.is_compiling',
                        lambda: compiling)

    match = (r"does not support batched CSR offsets" if compiling else
             r"in an arbitrary dimension requires pyg-lib>=0\.11\.0")
    with pytest.raises(ImportError, match=match):
        segment(src, ptr)


@withCUDA
@withoutExtensions
def test_segment_logsumexp(device, without_extensions) -> None:
    src = torch.randn(5, 4, device=device)

    expected = src.logsumexp(dim=0)
    ptr = torch.tensor([0, 0, 5, 5], device=device)
    out = segment_logsumexp(src, ptr, dim=0)
    assert out.size() == (3, 4)
    assert out[0].abs().sum() == 0.0
    assert torch.allclose(expected, out[1])
    assert out[2].abs().sum() == 0.0

    expected = src.logsumexp(dim=1)
    ptr = torch.tensor([0, 0, 4, 4], device=device)
    out = segment_logsumexp(src, ptr, dim=1)
    assert out.size() == (5, 3)
    assert out[:, 0].abs().sum() == 0.0
    assert torch.allclose(expected, out[:, 1])
    assert out[:, 2].abs().sum() == 0.0


if __name__ == '__main__':
    # Insights on GPU (H100, forward + backward):
    # * "mean": Prefer `torch._segment_reduce`.
    # * "min" and "max": Prefer `pyg-lib`.
    # * "sum": Both CSR implementations performed similarly.
    #
    # Insights on CPU (four threads, forward + backward):
    # * `pyg-lib` was faster than native CSR for all four reductions.
    # * `scatter(...)` was faster for "sum" and "mean" with indices.
    import argparse

    from torch_geometric.typing import WITH_SEGMENT_CSR, pyg_lib

    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--backward', action='store_true')
    parser.add_argument('--aggr', type=str, default='all')
    args = parser.parse_args()

    num_nodes_list = [4_000, 8_000, 16_000, 32_000, 64_000]

    if args.aggr == 'all':
        aggrs = ['sum', 'mean', 'min', 'max']
    else:
        aggrs = args.aggr.split(',')

    def pytorch_segment(x, ptr, reduce):
        if reduce == 'min' or reduce == 'max':
            reduce = f'a{aggr}'  # `amin` or `amax`
        return torch._segment_reduce(x, reduce, offsets=ptr)

    def own_segment(x, ptr, reduce):
        return pyg_lib.ops.segment_csr(x, ptr.long(), reduce=reduce)

    def optimized_scatter(x, index, reduce, dim_size):
        return scatter(x, index, dim=0, dim_size=dim_size, reduce=reduce)

    def optimized_segment(x, index, reduce):
        return segment(x, ptr, reduce=reduce)

    for aggr, num_nodes in product(aggrs, num_nodes_list):
        num_edges = num_nodes * 50
        print(f'aggr: {aggr}, #nodes: {num_nodes}, #edges: {num_edges}')

        x = torch.randn(num_edges, 64, device=args.device)
        index = torch.randint(num_nodes, (num_edges, ), device=args.device)
        index, _ = index.sort()
        ptr = index2ptr(index, size=num_nodes)

        funcs = [pytorch_segment]
        func_names = ['PyTorch segment_reduce']
        arg_list = [(x, ptr, aggr)]

        if WITH_SEGMENT_CSR:
            funcs.append(own_segment)
            func_names.append('pyg-lib')
            arg_list.append((x, ptr, aggr))

        funcs.append(optimized_scatter)
        func_names.append('Optimized PyG Scatter')
        arg_list.append((x, index, aggr, num_nodes))

        funcs.append(optimized_segment)
        func_names.append('Optimized PyG Segment')
        arg_list.append((x, ptr, aggr))

        benchmark(
            funcs=funcs,
            func_names=func_names,
            args=arg_list,
            num_steps=100 if args.device == 'cpu' else 1000,
            num_warmups=50 if args.device == 'cpu' else 500,
            backward=args.backward,
        )
