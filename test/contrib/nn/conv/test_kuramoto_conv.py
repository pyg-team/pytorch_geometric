import copy
import math
import sys

import pytest
import torch

import torch_geometric.typing
from torch_geometric import EdgeIndex
from torch_geometric.contrib.nn.conv import KuramotoConv
from torch_geometric.contrib.nn.conv.kuramoto_conv import _squareplus
from torch_geometric.data import Batch, Data
from torch_geometric.index import index2ptr
from torch_geometric.loader import DataLoader
from torch_geometric.nn.aggr import MeanAggregation, SumAggregation
from torch_geometric.testing import (
    has_package,
    onlyFullTest,
    onlyLinux,
    withDevice,
    withPackage,
)
from torch_geometric.typing import SparseTensor
from torch_geometric.utils import (
    add_remaining_self_loops,
    coalesce,
    to_dense_adj,
    to_torch_coo_tensor,
    to_torch_csc_tensor,
    to_torch_csr_tensor,
)


def dense_attention(conv, x, edge_index):
    # Dense reference of the coupling matrix `A[i, j] = a_ij`:
    N, H = x.size(0), conv.heads
    C = conv.attention_channels // H
    edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=N)
    mask = to_dense_adj(edge_index, max_num_nodes=N)[0].t().bool()

    query = conv.lin_query(x).view(N, H, C)
    key = conv.lin_key(x).view(N, H, C)
    score = torch.einsum('ihc,jhc->hij', query, key) / math.sqrt(C)

    dim = -1 if conv.normalize_over == 'target' else -2
    if conv.normalization == 'softmax':
        score = score.masked_fill(~mask, float('-inf'))
        return score.softmax(dim=dim).mean(dim=0)

    score = score - score[:, mask].max()
    score = (score + (score**2 + 4).sqrt()) / 2
    score = score.masked_fill(~mask, 0.0)
    return (score / score.sum(dim=dim, keepdim=True)).mean(dim=0)


def dense_vector_field(x, omega, A, coupling, mean_field=False):
    if mean_field:
        s, c, phi = A @ x.sin(), A @ x.cos(), A @ x
        return omega + coupling * (s**2 + c**2).sqrt() * (phi - x).sin()
    diff = x.unsqueeze(0) - x.unsqueeze(1)  # diff[i, j] = x_j - x_i
    return omega + coupling * (A.unsqueeze(-1) * diff.sin()).sum(dim=1)


def dense_integrate(func, x, time, num_steps, method):
    dt = time / num_steps
    for _ in range(num_steps):
        if method == 'euler':
            x = x + dt * func(x)
        else:  # 3/8-rule RK4:
            k1 = func(x)
            k2 = func(x + dt * k1 / 3)
            k3 = func(x + dt * (k2 - k1 / 3))
            k4 = func(x + dt * (k1 - k2 + k3))
            x = x + (k1 + 3 * (k2 + k3) + k4) * dt / 8
    return x


def get_graph():
    x = torch.randn(6, 8)
    edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 0, 5],
        [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 5, 0],
    ])
    return x, edge_index


def get_weighted_directed_graph(dtype=torch.double):
    # Node 4 has no incoming edges:
    x = torch.rand(5, 3, dtype=dtype)
    omega = torch.randn(5, 3, dtype=dtype)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 4], [1, 2, 0, 0, 1, 3]])
    edge_weight = torch.linspace(0.5, 1.5, edge_index.size(1), dtype=dtype)
    return x, omega, edge_index, edge_weight


def test_squareplus():
    src = torch.randn(10, 2)
    index = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3, 3])
    out = _squareplus(src, index)
    assert out.size() == (10, 2)

    # Agrees with the direct formula after the global shift:
    expected = src - src.max()
    expected = (expected + (expected.square() + 4).sqrt()) / 2
    expected_sum = torch.zeros(4, 2).index_add(0, index, expected)
    assert torch.allclose(out, expected / expected_sum[index], atol=1e-6)
    out_sum = torch.zeros(4, 2).index_add(0, index, out)
    assert torch.allclose(out_sum, torch.ones(4, 2))

    empty = torch.empty(0, dtype=torch.long)
    assert _squareplus(torch.empty(0), empty).numel() == 0


@pytest.mark.parametrize('shape', [(4, ), (4, 2)])
def test_squareplus_batch(shape):
    src1 = torch.randn(shape, requires_grad=True)
    src2 = torch.randn((3, *shape[1:]), requires_grad=True) + 20.0
    index1 = torch.tensor([0, 0, 1, 1])
    index2 = torch.tensor([0, 1, 1])

    out1 = _squareplus(src1, index1)
    out2 = _squareplus(src2, index2)
    expected = torch.cat([out1, out2], dim=0)

    # Single graph with all-zero batch matches the unbatched result exactly:
    assert torch.equal(
        _squareplus(src1, index1, batch=torch.zeros(4, dtype=torch.long)),
        out1,
    )

    src = torch.cat([src1, src2], dim=0)
    index = torch.cat([index1, index2 + 2])
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1])

    out = _squareplus(src, index, batch=batch)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(_squareplus(src, index)[:4], out1)

    grad1, grad2 = torch.autograd.grad(out.square().sum(), [src1, src2])
    assert torch.isfinite(grad1).all() and torch.isfinite(grad2).all()


@pytest.mark.parametrize('dtype,gap', [
    (torch.float16, 1e4),
    (torch.float16, 2e4),
    (torch.float16, 4e4),
    (torch.float16, 6e4),
    (torch.bfloat16, 1e4),
    (torch.bfloat16, 2e4),
    (torch.bfloat16, 4e4),
    (torch.bfloat16, 6e4),
    (torch.bfloat16, 1e38),
    (torch.float32, 1e4),
    (torch.float32, 1e20),
    (torch.float32, 1e38),
    (torch.float64, 1e4),
    (torch.float64, 1e20),
    (torch.float64, 1e38),
    (torch.float64, 1e300),
])
def test_squareplus_large_score_gap(dtype, gap):
    # Coefficients remain positive and sum to one per group across half,
    # single and double precision even for extreme score gaps.
    atol = 1e-2 if dtype == torch.bfloat16 else (
        1e-3 if dtype == torch.float16 else 1e-6)
    src = torch.tensor([0.0, -gap, -gap, -gap], dtype=dtype,
                       requires_grad=True)
    index = torch.tensor([0, 1, 1, 1])
    out = _squareplus(src, index)
    assert out.dtype == dtype
    assert (out > 0).all()
    expected = torch.tensor([1.0, 1.0 / 3, 1.0 / 3, 1.0 / 3], dtype=dtype)
    torch.testing.assert_close(out, expected, rtol=atol, atol=atol)

    weights = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype)
    grad, = torch.autograd.grad((out * weights).sum(), src)
    assert grad.dtype == dtype and torch.isfinite(grad).all()

    # Two singleton groups and a mixed group with extreme gap both stay valid:
    for pair_index in ([0, 1], [0, 0]):
        src2 = torch.tensor([0.0, -gap], dtype=dtype, requires_grad=True)
        out2 = _squareplus(src2, torch.tensor(pair_index))
        assert out2.dtype == dtype and (out2 > 0).all()
        if pair_index == [0, 1]:
            torch.testing.assert_close(out2, torch.ones(2, dtype=dtype),
                                       rtol=atol, atol=atol)
        else:
            torch.testing.assert_close(out2.sum(),
                                       torch.tensor(1.0, dtype=dtype),
                                       rtol=atol, atol=atol)
        grad2, = torch.autograd.grad(
            (out2 * torch.tensor([1.0, 2.0], dtype=dtype)).sum(), src2)
        assert torch.isfinite(grad2).all()


@pytest.mark.parametrize('use_batch', [False, True])
@pytest.mark.parametrize('dtype,tol', [
    (torch.float16, 1e-2),
    (torch.bfloat16, 2e-2),
    (torch.float32, 1e-5),
    (torch.float64, 1e-12),
])
def test_squareplus_dtype_and_grad(dtype, tol, use_batch):
    torch.manual_seed(0)
    src64 = torch.randn(10, 3, dtype=torch.float64, requires_grad=True)
    index = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3, 3])
    batch = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]) if use_batch else None
    w64 = torch.randn(10, 3, dtype=torch.float64)

    out64 = _squareplus(src64, index, batch=batch)
    grad64, = torch.autograd.grad((out64 * w64).sum(), src64)

    src = src64.detach().to(dtype).requires_grad_()
    out = _squareplus(src, index, batch=batch)
    assert out.dtype == dtype
    assert (out > 0).all()
    out_sum = torch.zeros(4, 3, dtype=dtype).index_add(0, index, out)
    torch.testing.assert_close(out_sum, torch.ones(4, 3, dtype=dtype),
                               rtol=tol, atol=tol)
    torch.testing.assert_close(out.double(), out64, rtol=tol, atol=tol)

    grad, = torch.autograd.grad((out * w64.to(dtype)).sum(), src)
    assert grad.dtype == dtype and torch.isfinite(grad).all()
    torch.testing.assert_close(grad.double(), grad64, rtol=tol, atol=tol)


def test_kuramoto_conv():
    x, edge_index = get_graph()
    adj1 = to_torch_csc_tensor(edge_index, size=(6, 6))
    adj2 = to_torch_csr_tensor(edge_index.flip([0]), size=(6, 6))
    # The transposed adjacency matrix in CSC layout (`adj1.t()` is in CSR):
    adj_csc = to_torch_csc_tensor(edge_index.flip([0]), size=(6, 6))
    assert adj1.t().layout == torch.sparse_csr
    assert adj_csc.layout == torch.sparse_csc

    conv = KuramotoConv(8, time=2.0, step_size=0.5, heads=2)
    assert str(conv) == ('KuramotoConv(8, coupling=1.0, time=2.0, '
                         "method='rk4', heads=2, step_size=0.5)")

    out = conv(x, edge_index)
    assert out.size() == (6, 8)
    assert torch.allclose(conv(x, adj1.t()), out, atol=1e-6)
    assert torch.allclose(conv(x, adj2), out, atol=1e-6)
    assert torch.allclose(conv(x, adj_csc), out, atol=1e-6)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        adj3 = SparseTensor.from_edge_index(edge_index, sparse_sizes=(6, 6))
        assert torch.allclose(conv(x, adj3.t()), out, atol=1e-6)

    # Edge weights require `attention=False`:
    edge_weight = torch.rand(edge_index.size(1))
    with pytest.raises(ValueError, match="with 'attention=False'"):
        conv(x, edge_index, edge_weight)

    with pytest.raises(ValueError, match='as their values'):
        conv(x, adj1.t(), edge_weight)


@pytest.mark.parametrize('method', ['euler', 'rk4'])
@pytest.mark.parametrize('mean_field', [False, True])
@pytest.mark.parametrize('normalization', ['softmax', 'squareplus'])
@pytest.mark.parametrize('normalize_over', ['target', 'source'])
def test_kuramoto_conv_dense_reference(method, mean_field, normalization,
                                       normalize_over):
    x, edge_index = get_graph()
    conv = KuramotoConv(8, coupling=0.8, time=1.5, method=method,
                        step_size=0.25, heads=2, attention_channels=12,
                        normalization=normalization,
                        normalize_over=normalize_over, mean_field=mean_field)

    A = dense_attention(conv, x, edge_index)
    expected = dense_integrate(
        lambda h: dense_vector_field(h, x, A, 0.8, mean_field),
        x,
        time=1.5,
        num_steps=6,
        method=method,
    )
    assert torch.allclose(conv(x, edge_index), expected, atol=1e-5)


def test_kuramoto_conv_edge_weight():
    x, edge_index = get_graph()
    edge_weight = torch.rand(edge_index.size(1))
    adj = to_torch_csc_tensor(edge_index, edge_weight, size=(6, 6))

    conv = KuramotoConv(8, coupling=0.5, time=1.0, step_size=0.1,
                        attention=False)
    assert conv.lin_query is None and conv.lin_key is None

    out = conv(x, edge_index, edge_weight)
    assert torch.allclose(conv(x, adj.t()), out, atol=1e-6)

    # The transposed adjacency matrix in CSC layout:
    adj_csc = to_torch_csc_tensor(edge_index.flip([0]), edge_weight, (6, 6))
    assert adj_csc.layout == torch.sparse_csc
    assert torch.allclose(conv(x, adj_csc), out, atol=1e-6)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        adj = SparseTensor.from_edge_index(edge_index, edge_weight, (6, 6))
        assert torch.allclose(conv(x, adj.t()), out, atol=1e-6)

    # Classical Kuramoto model with coupling matrix `A[i, j] = w_ji`:
    A = to_dense_adj(edge_index, edge_attr=edge_weight)[0].t()
    expected = dense_integrate(lambda h: dense_vector_field(h, x, A, 0.5), x,
                               time=1.0, num_steps=10, method='rk4')
    assert torch.allclose(out, expected, atol=1e-5)

    # Without edge weights, all coupling coefficients equal one:
    out = conv(x, edge_index)
    expected = conv(x, edge_index, torch.ones(edge_index.size(1)))
    assert torch.allclose(out, expected, atol=1e-6)


def test_kuramoto_conv_edge_weight_dtype():
    _, edge_index = get_graph()
    x = torch.randn(6, 8, dtype=torch.double)
    edge_weight_f32 = torch.rand(edge_index.size(1), dtype=torch.float32)
    edge_weight_f64 = edge_weight_f32.double()

    conv = KuramotoConv(8, coupling=0.5, time=1.0, step_size=0.1,
                        attention=False)
    expected = conv(x, edge_index, edge_weight_f64)
    assert expected.dtype == torch.double

    # A float32 `edge_weight` is cast to `x.dtype` (float64 and float16):
    out = conv(x, edge_index, edge_weight_f32)
    assert out.dtype == torch.double
    assert torch.allclose(out, expected, atol=1e-12)
    out_f16 = conv(x.half(), edge_index, edge_weight_f32)
    assert out_f16.dtype == torch.float16

    # A float32-valued CSR adjacency is cast to `x.dtype` (float64):
    adj_csr = to_torch_csr_tensor(edge_index.flip([0]), edge_weight_f32,
                                  size=(6, 6))
    out_csr = conv(x, adj_csr)
    assert out_csr.dtype == torch.double
    assert torch.allclose(out_csr, expected, atol=1e-12)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        # With `requires_grad`, `spmm` does not cast the values itself:
        value = edge_weight_f32.clone().requires_grad_()
        adj_t = SparseTensor.from_edge_index(edge_index, value, (6, 6)).t()
        out_st = conv(x, adj_t)
        assert out_st.dtype == torch.double
        assert torch.allclose(out_st, expected, atol=1e-12)


def test_kuramoto_conv_edge_weight_dtype_duplicates():
    # Edge weights are cast to the dtype of `x` before duplicate edges are
    # merged, such that duplicate weights are summed in that dtype:
    x = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    edge_index = torch.tensor([[0, 0, 1], [1, 1, 0]])
    conv = KuramotoConv(1, attention=False, add_self_loops=False)

    # Duplicate `torch.bool` weights sum to two instead of `True`:
    expected = conv(x, edge_index, torch.ones(3, dtype=torch.double))
    out = conv(x, edge_index, torch.ones(3, dtype=torch.bool))
    assert torch.allclose(out, expected, rtol=0, atol=1e-12)
    out = conv(x.float(), edge_index, torch.ones(3, dtype=torch.bool))
    expected_f32 = conv(x.float(), edge_index, torch.ones(3))
    assert torch.allclose(out, expected_f32, rtol=0, atol=1e-6)
    assert torch.allclose(out.double(), expected, atol=1e-6)

    # `2048 + 1` is not representable in float16, but it is in float64:
    edge_index = torch.tensor([[0, 0], [1, 1]])
    weight = torch.tensor([2048.0, 1.0], dtype=torch.float16)
    conv = KuramotoConv(1, time=1e-3, step_size=1e-3, attention=False,
                        add_self_loops=False)
    expected = conv(x, edge_index, weight.double())
    out = conv(x, edge_index, weight)
    assert torch.allclose(out, expected, rtol=0, atol=1e-12)

    # The same holds for uncoalesced sparse COO and CSR matrices, whose entry
    # `[i, j]` stores the edge `j -> i`:
    for value in [weight, torch.ones(2, dtype=torch.bool)]:
        expected = conv(x, edge_index, value.double())
        coo = torch.sparse_coo_tensor(edge_index.flip(0), value, (2, 2))
        csr = torch.sparse_csr_tensor(torch.tensor([0, 0, 2]),
                                      torch.tensor([0, 0]), value, (2, 2))
        for adj in [coo, csr]:
            assert torch.allclose(conv(x, adj), expected, rtol=0, atol=1e-12)

    # The cast keeps the edge weights in the autograd graph:
    weight_f64 = weight.double().requires_grad_()
    weight_f32 = weight.float().requires_grad_()
    grad_f64, = torch.autograd.grad(
        conv(x, edge_index, weight_f64).sum(), weight_f64)
    grad_f32, = torch.autograd.grad(
        conv(x, edge_index, weight_f32).sum(), weight_f32)
    assert grad_f32.dtype == torch.float32
    assert torch.allclose(grad_f32.double(), grad_f64, atol=1e-6)


@pytest.mark.parametrize('attention', [True, False])
def test_kuramoto_conv_omega_dtype(attention):
    # A float64 `omega` is cast to the dtype of float32 `x`, like edge weights,
    # for edge indices and sparse matrices:
    x, edge_index = get_graph()
    omega = torch.randn(6, 8)
    csr = to_torch_csr_tensor(edge_index.flip([0]), size=(6, 6))
    conv = KuramotoConv(8, time=1.0, step_size=0.5, attention=attention)

    for adj in [edge_index, csr]:
        expected = conv(x, adj, omega=omega)
        omega_f64 = omega.double().requires_grad_()
        out = conv(x, adj, omega=omega_f64)
        assert out.dtype == torch.float32
        assert torch.allclose(out, expected, atol=1e-6)

        grad, = torch.autograd.grad(out.sum(), omega_f64)
        assert grad.dtype == torch.double
        assert torch.isfinite(grad).all()


def test_kuramoto_conv_invalid_edge_index():
    x, edge_index = get_graph()
    conv = KuramotoConv(8)
    expected = conv(x, edge_index)

    # Transposed, floating-point and wrongly shaped edge indices are rejected
    # before preprocessing:
    match = "'edge_index' must be an integer tensor of shape"
    for invalid in [
            edge_index.t(),
            edge_index.float(),
            edge_index[0],
            edge_index.view(1, 2, -1),
    ]:
        with pytest.raises(ValueError, match=match):
            conv(x, invalid)

    # An `EdgeIndex` is a tensor subclass and is still supported:
    adj = EdgeIndex(edge_index, sparse_size=(6, 6))
    assert torch.allclose(conv(x, adj), expected, atol=1e-6)
    for partial in [(6, None), (None, 6), (None, None)]:
        adj = EdgeIndex(edge_index, sparse_size=partial)
        assert torch.allclose(conv(x, adj), expected, atol=1e-6)

    # Mismatched `EdgeIndex.sparse_size()` is rejected:
    for bad_size in [(4, 4), (6, 4), (4, 6), (4, None), (None, 4)]:
        adj = EdgeIndex(edge_index, sparse_size=bad_size)
        with pytest.raises(ValueError,
                           match=r'must have sparse_size \(6, 6\)'):
            conv(x, adj)
    empty_adj = EdgeIndex(torch.empty(2, 0, dtype=torch.long),
                          sparse_size=(3, 3))
    with pytest.raises(ValueError, match=r'must have sparse_size \(0, 0\)'):
        conv(torch.randn(0, 8), empty_adj)

    # Negative and out-of-range dense indices are rejected:
    x4 = torch.randn(4, 8)
    for bad_ei in [
            torch.tensor([[0, -1], [1, 2]]),
            torch.tensor([[0, 0], [1, 5]]),
            torch.tensor([[0, 4], [1, 0]]),
            EdgeIndex(torch.tensor([[0, 4], [1, 0]])),
    ]:
        with pytest.raises(ValueError, match='out-of-range node indices'):
            conv(x4, bad_ei)


@pytest.mark.parametrize('dtype', [
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
])
def test_kuramoto_conv_integer_edge_index(dtype, monkeypatch):
    import torch_geometric.contrib.nn.conv.kuramoto_conv as mod

    x, edge_index = get_graph()
    batch = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    conv = KuramotoConv(8, time=1.0, step_size=0.5, heads=2,
                        normalization='squareplus', add_self_loops=False)
    expected = conv(x, edge_index, batch=batch)

    coalesce_dtypes = []
    orig_coalesce = mod.coalesce

    def checked_coalesce(ei, *args, **kwargs):
        coalesce_dtypes.append(ei.dtype)
        return orig_coalesce(ei, *args, **kwargs)

    monkeypatch.setattr(mod, 'coalesce', checked_coalesce)

    prop_dtypes = []
    orig_propagate = conv.propagate

    def checked_propagate(adj, *args, **kwargs):
        prop_dtypes.append(adj.dtype)
        return orig_propagate(adj, *args, **kwargs)

    monkeypatch.setattr(conv, 'propagate', checked_propagate)

    out = conv(x, edge_index.to(dtype), batch=batch.to(dtype))
    assert coalesce_dtypes == [torch.long]
    assert len(prop_dtypes) > 0 and all(dt == torch.long for dt in prop_dtypes)
    assert torch.equal(out, expected)

    if dtype == torch.int32 and torch_geometric.typing.WITH_PT20:
        adj = EdgeIndex(edge_index.int(), sparse_size=(6, 6))
        out_ei = conv(x, adj, batch=batch.int())
        assert coalesce_dtypes == [torch.long, torch.long]
        assert torch.equal(out_ei, expected)


def test_kuramoto_conv_explain_not_implemented():
    x, edge_index = get_graph()
    conv = KuramotoConv(8)
    expected = conv(x, edge_index)

    conv.explain = True
    with pytest.raises(NotImplementedError, match='explainability'):
        conv(x, edge_index)

    conv.explain = False
    assert torch.equal(conv(x, edge_index), expected)


def test_kuramoto_conv_uncoupled():
    x, edge_index = get_graph()
    omega = torch.randn_like(x)

    # Without coupling, phases rotate with their natural frequencies:
    conv = KuramotoConv(8, coupling=0.0, time=2.5, step_size=1.0)
    assert torch.allclose(conv(x, edge_index), x + 2.5 * x, atol=1e-6)
    out = conv(x, edge_index, omega=omega)
    assert torch.allclose(out, x + 2.5 * omega, atol=1e-6)


def test_kuramoto_conv_keyword_only_arguments():
    # As in `KuramotoGNN`, `batch` follows `edge_weight`, while `omega` and
    # `return_attention_weights` are keyword-only:
    x, edge_index = get_graph()
    omega = torch.randn_like(x)
    batch = torch.zeros(6, dtype=torch.long)
    conv = KuramotoConv(8, time=1.0, normalization='squareplus')
    with pytest.raises(TypeError):
        conv(x, edge_index, None, None, omega)
    with pytest.raises(TypeError):
        conv(x, edge_index, None, None, True)

    out = conv(x, edge_index, None, batch, omega=omega)
    assert torch.equal(out, conv(x, edge_index, batch=batch, omega=omega))


@pytest.mark.parametrize('mean_field', [False, True])
def test_kuramoto_conv_no_edges(mean_field):
    # Without edges and self-loops, phases rotate with their natural
    # frequencies exactly, and gradients stay finite:
    x = torch.randn(4, 8, dtype=torch.double, requires_grad=True)
    edge_index = torch.empty(2, 0, dtype=torch.long)
    conv = KuramotoConv(8, time=1.0, step_size=0.25, attention=False,
                        mean_field=mean_field, add_self_loops=False)

    out = conv(x, edge_index)
    assert torch.allclose(out, 2.0 * x, rtol=0, atol=1e-12)
    grad, = torch.autograd.grad(out.sum(), x)
    assert torch.allclose(grad, torch.full_like(x, 2.0), rtol=0, atol=1e-12)


def test_kuramoto_conv_mean_field_zero_magnitude():
    # Node 0 is coupled to two nodes of equal phase with opposite weights,
    # such that `sum_j a_0j exp(i x_j) = 0`. The mean-field coupling term then
    # vanishes, and backpropagation through `r_0 = 0` stays finite:
    x = torch.randn(3, 8, dtype=torch.double)
    x[2] = x[1]
    x.requires_grad_()
    edge_index = torch.tensor([[1, 2], [0, 0]])
    edge_weight = torch.tensor([1.0, -1.0], dtype=torch.double)
    conv = KuramotoConv(8, time=1.0, step_size=0.25, attention=False,
                        mean_field=True, add_self_loops=False)

    out = conv(x, edge_index, edge_weight)
    assert torch.allclose(out, 2.0 * x, rtol=0, atol=1e-12)
    grad, = torch.autograd.grad(out.sum(), x)
    assert torch.allclose(grad, torch.full_like(x, 2.0), rtol=0, atol=1e-12)


def test_kuramoto_conv_frequency_synchronization():
    # Strongly coupled oscillators lock to their mean natural frequency:
    x = torch.rand(4, 1)
    omega = torch.tensor([[0.1], [0.2], [0.3], [0.4]])
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])

    conv1 = KuramotoConv(1, coupling=5.0, time=20.0, step_size=0.1,
                         attention=False)
    conv2 = KuramotoConv(1, coupling=5.0, time=21.0, step_size=0.1,
                         attention=False)
    x1 = conv1(x, edge_index, omega=omega)
    x2 = conv2(x, edge_index, omega=omega)
    assert torch.allclose(x2 - x1, omega.mean().expand_as(x1), atol=1e-3)
    assert (x2 - omega.mean() * 21.0).std() > 0.01  # Phases stay distinct.


def test_kuramoto_conv_gradients():
    x, edge_index = get_graph()
    x.requires_grad_()

    conv = KuramotoConv(8, time=2.0, step_size=0.5, heads=2)
    conv(x, edge_index).square().sum().backward()
    for grad in [x.grad, conv.lin_query.weight.grad, conv.lin_key.weight.grad]:
        assert grad is not None
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0

    # Gradients through the natural frequencies can be disabled:
    conv = KuramotoConv(8, coupling=0.0, time=2.0, attention=False)
    x.grad = None
    conv(x, edge_index).sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, 3.0))

    conv = KuramotoConv(8, coupling=0.0, time=2.0, attention=False,
                        detach_omega=True)
    x.grad = None
    conv(x, edge_index).sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))


@pytest.mark.parametrize('method', ['euler', 'rk4'])
def test_kuramoto_conv_last_step(method):
    x, edge_index = get_graph()
    conv = KuramotoConv(8, time=1.25, method=method, step_size=0.5)
    out = conv(x, edge_index)

    A = dense_attention(conv, x, edge_index)

    def func(h):
        return dense_vector_field(h, x, A, conv.coupling)

    # Two steps of size 0.5 followed by a shortened step of size 0.25:
    expected = dense_integrate(func, x, time=1.0, num_steps=2, method=method)
    expected = dense_integrate(func, expected, time=0.25, num_steps=1,
                               method=method)
    assert torch.allclose(out, expected, atol=1e-5)

    # A full third step would end at time 1.5 instead:
    overshoot = dense_integrate(func, x, time=1.5, num_steps=3, method=method)
    assert not torch.allclose(out, overshoot, atol=1e-3)


@pytest.mark.parametrize('normalize_over', ['target', 'source'])
def test_kuramoto_conv_squareplus_batch(normalize_over):
    torch.manual_seed(0)
    x1 = torch.randn(4, 8)
    edge_index1 = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    x2 = torch.randn(5, 8) * 10.0
    edge_index2 = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]])

    conv = KuramotoConv(8, time=1.0, step_size=0.5, heads=2,
                        normalization='squareplus',
                        normalize_over=normalize_over)
    out1 = conv(x1, edge_index1)
    out2 = conv(x2, edge_index2)
    expected = torch.cat([out1, out2], dim=0)

    x = torch.cat([x1, x2], dim=0)
    edge_index = torch.cat([edge_index1, edge_index2 + x1.size(0)], dim=1)
    batch = torch.cat([
        torch.zeros(x1.size(0), dtype=torch.long),
        torch.ones(x2.size(0), dtype=torch.long),
    ])

    out = conv(x, edge_index, batch=batch)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)

    # Without `batch`, the larger scores of graph 2 change graph 1's output:
    out_no_batch = conv(x, edge_index)
    assert not torch.allclose(out_no_batch[:x1.size(0)], out1)

    # Softmax still works when `batch` is passed:
    conv_softmax = KuramotoConv(8, time=1.0, step_size=0.5, heads=2,
                                normalization='softmax',
                                normalize_over=normalize_over)
    expected_sm = torch.cat([
        conv_softmax(x1, edge_index1),
        conv_softmax(x2, edge_index2),
    ], dim=0)
    torch.testing.assert_close(
        conv_softmax(x, edge_index, batch=batch),
        expected_sm,
        rtol=1e-5,
        atol=1e-6,
    )


def test_kuramoto_conv_invalid_arguments():
    with pytest.raises(ValueError, match="must be divisible by 'heads'"):
        KuramotoConv(8, heads=3)
    with pytest.raises(ValueError, match="'normalization' must be"):
        KuramotoConv(8, normalization='sparsemax')
    with pytest.raises(ValueError, match="'normalize_over' must be"):
        KuramotoConv(8, normalize_over='both')
    with pytest.raises(ValueError, match="'time' must be positive"):
        KuramotoConv(8, time=0.0)
    with pytest.raises(ValueError, match="'time' must be positive"):
        KuramotoConv(8, time=float('nan'))
    with pytest.raises(ValueError, match="'time' must be positive"):
        KuramotoConv(8, time=float('inf'))
    with pytest.raises(ValueError, match="'step_size' must be positive"):
        KuramotoConv(8, step_size=0.0)
    with pytest.raises(ValueError, match="'step_size' must be positive"):
        KuramotoConv(8, step_size=float('nan'))
    with pytest.raises(ValueError, match="'step_size' must be positive"):
        KuramotoConv(8, step_size=float('inf'))
    with pytest.raises(ValueError, match="'in_channels' must be positive"):
        KuramotoConv(-1)
    for coupling in [float('nan'), float('inf'), float('-inf')]:
        with pytest.raises(ValueError, match="'coupling' must be finite"):
            KuramotoConv(8, coupling=coupling)
    with pytest.raises(ValueError, match="'heads' must be positive"):
        KuramotoConv(8, heads=0)
    with pytest.raises(ValueError, match="'attention_channels' must be"):
        KuramotoConv(8, attention_channels=0)
    # Other aggregations are rejected before `MessagePassing` generates the
    # (class-wide) code of `propagate`:
    for aggr in ['mean', 'max', MeanAggregation(), ['sum', 'mean'], None]:
        with pytest.raises(ValueError, match="only supports aggr='add'"):
            KuramotoConv(8, aggr=aggr)
    with pytest.raises(ValueError, match="only supports node_dim=0"):
        KuramotoConv(8, node_dim=1)
    for decomposed_layers in [0, -1, 2]:
        with pytest.raises(ValueError,
                           match="only supports decomposed_layers=1"):
            KuramotoConv(8, decomposed_layers=decomposed_layers)

    # `decomposed_layers` changed after construction is rejected in `forward`:
    x, edge_index = get_graph()
    conv = KuramotoConv(8)
    conv.decomposed_layers = 2
    with pytest.raises(ValueError, match="only supports decomposed_layers=1"):
        conv(x, edge_index)
    conv.decomposed_layers = 1
    assert conv(x, edge_index).size() == x.size()

    # The default aggregation and node_dim can also be passed explicitly:
    assert KuramotoConv(8, aggr='add').aggr == 'add'
    assert KuramotoConv(8, aggr='sum').aggr == 'sum'
    assert KuramotoConv(8, node_dim=0).node_dim == 0
    assert KuramotoConv(8, decomposed_layers=1).decomposed_layers == 1

    x, edge_index = get_graph()
    conv = KuramotoConv(8)
    with pytest.raises(ValueError, match="'method' must be a string"):
        KuramotoConv(8, method=123)
    with pytest.raises(ValueError, match=r"'batch' must have shape \[6\]"):
        conv(x, edge_index, batch=torch.zeros(5, dtype=torch.long))
    with pytest.raises(ValueError, match=r"'batch' must have shape \[6\]"):
        conv(x, edge_index, batch=torch.zeros(7, dtype=torch.long))
    with pytest.raises(ValueError, match=r"'batch' must have shape \[6\]"):
        conv(x, edge_index, batch=torch.zeros(6, 1, dtype=torch.long))
    with pytest.raises(ValueError, match="'batch' must be an integer tensor"):
        conv(x, edge_index, batch=torch.zeros(6))
    with pytest.raises(ValueError, match="'batch' must be an integer tensor"):
        conv(x, edge_index, batch=torch.zeros(6, dtype=torch.bool))
    # Negative batch entries are rejected (in eager mode) where `batch` is
    # used, i.e., with squareplus attention, and are otherwise not checked:
    bad_batch = torch.tensor([0, 0, -1, 1, 1, 1])
    conv_batch = KuramotoConv(8, normalization='squareplus')
    with pytest.raises(ValueError, match='must not contain negative'):
        conv_batch(x, edge_index, batch=bad_batch)
    conv_batch = KuramotoConv(8, normalization='softmax')
    assert conv_batch(x, edge_index, batch=bad_batch).size() == x.size()
    with pytest.raises(ValueError, match="must be a floating-point tensor"):
        conv(torch.zeros(6, 8, dtype=torch.long), edge_index)


@pytest.mark.parametrize('attention', [True, False])
def test_kuramoto_conv_sparse_size_mismatch(attention):
    _, edge_index = get_graph()
    x = torch.randn(4, 8)
    adj = to_torch_csr_tensor(edge_index.flip([0]), size=(6, 6))

    conv = KuramotoConv(8, attention=attention)
    with pytest.raises(ValueError,
                       match=r'must have size \(4, 4\) \(got \(6, 6\)\)'):
        conv(x, adj)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        adj_t = SparseTensor.from_edge_index(edge_index, sparse_sizes=(6, 6))
        with pytest.raises(ValueError,
                           match=r'must have size \(4, 4\) \(got \(6, 6\)\)'):
            conv(x, adj_t.t())


def test_kuramoto_conv_sum_aggregation():
    # A `SumAggregation` module is equivalent to the default aggr='add', also
    # for sparse inputs, which use the fused sparse matrix product:
    x, edge_index = get_graph()
    csr = to_torch_csr_tensor(edge_index.flip([0]), size=(6, 6))
    conv1 = KuramotoConv(8, time=1.0, step_size=0.5, heads=2)
    conv2 = KuramotoConv(8, time=1.0, step_size=0.5, heads=2,
                         aggr=SumAggregation())
    assert conv2.aggr == 'add'
    assert isinstance(conv2.aggr_module, SumAggregation)
    assert conv2.fuse

    conv2.load_state_dict(conv1.state_dict())
    for adj in [edge_index, csr]:
        assert torch.allclose(conv2(x, adj), conv1(x, adj), atol=1e-6)


def test_kuramoto_conv_repr():
    conv = KuramotoConv(8)
    assert str(conv) == ('KuramotoConv(8, coupling=1.0, time=1.0, '
                         "method='rk4', heads=1)")

    # Without attention, `heads` is replaced by `attention=False`:
    conv = KuramotoConv(8, coupling=0.5, method='euler', attention=False)
    assert str(conv) == ('KuramotoConv(8, coupling=0.5, time=1.0, '
                         "method='euler', attention=False)")

    # Options that differ from their defaults are appended:
    conv = KuramotoConv(8, time=2.0, step_size=0.25, heads=2,
                        normalization='squareplus', normalize_over='source',
                        mean_field=True, detach_omega=True,
                        add_self_loops=False)
    assert str(conv) == ('KuramotoConv(8, coupling=1.0, time=2.0, '
                         "method='rk4', heads=2, step_size=0.25, "
                         "normalization='squareplus', "
                         "normalize_over='source', mean_field=True, "
                         'detach_omega=True, add_self_loops=False)')

    # A non-default `attention_channels` is shown with attention:
    conv = KuramotoConv(16, heads=8, attention_channels=128)
    assert str(conv) == ('KuramotoConv(16, coupling=1.0, time=1.0, '
                         "method='rk4', heads=8, attention_channels=128)")
    assert 'attention_channels' not in str(KuramotoConv(16, heads=8))

    # Attention options are ignored and not shown without attention:
    conv = KuramotoConv(8, attention=False, attention_channels=4,
                        normalization='squareplus', normalize_over='source')
    assert str(conv) == ('KuramotoConv(8, coupling=1.0, time=1.0, '
                         "method='rk4', attention=False)")


@withPackage('torchdiffeq')
def test_kuramoto_conv_repr_adjoint():
    conv = KuramotoConv(8, method='dopri5', adjoint=True)
    assert str(conv) == ('KuramotoConv(8, coupling=1.0, time=1.0, '
                         "method='dopri5', heads=1, adjoint=True)")

    # `step_size` is only shown for fixed-grid methods:
    conv = KuramotoConv(8, method='dopri5', step_size=0.5)
    assert str(conv) == ('KuramotoConv(8, coupling=1.0, time=1.0, '
                         "method='dopri5', heads=1)")
    conv = KuramotoConv(8, method='midpoint', step_size=0.5)
    assert str(conv) == ('KuramotoConv(8, coupling=1.0, time=1.0, '
                         "method='midpoint', heads=1, step_size=0.5)")


@pytest.mark.parametrize('attention', [True, False])
def test_kuramoto_conv_target_to_source(attention):
    # Reversing the flow of edge indices is equivalent to reversing the edges:
    x, omega, edge_index, edge_weight = get_weighted_directed_graph()
    weight = None if attention else edge_weight
    conv1 = KuramotoConv(3, time=1.0, step_size=0.25, heads=1,
                         attention=attention).double()
    conv2 = KuramotoConv(3, time=1.0, step_size=0.25, heads=1,
                         attention=attention,
                         flow='target_to_source').double()
    conv2.load_state_dict(conv1.state_dict())

    expected = conv1(x, edge_index.flip([0]), weight, omega=omega)
    out = conv2(x, edge_index, weight, omega=omega)
    assert torch.allclose(out, expected, atol=1e-10)

    # Sparse matrices are rejected before any preprocessing:
    adj = to_torch_csr_tensor(edge_index.flip([0]), edge_weight, (5, 5))
    with pytest.raises(ValueError, match="flow='target_to_source'"):
        conv2(x, adj, omega=omega)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        adj_t = SparseTensor.from_edge_index(edge_index, edge_weight, (5, 5))
        with pytest.raises(ValueError, match="flow='target_to_source'"):
            conv2(x, adj_t.t(), omega=omega)


@pytest.mark.parametrize('normalization', ['softmax', 'squareplus'])
def test_kuramoto_conv_return_attention_weights(normalization):
    x, edge_index = get_graph()
    conv = KuramotoConv(8, time=1.0, step_size=0.5, heads=2,
                        normalization=normalization)
    expected = conv(x, edge_index)
    A = dense_attention(conv, x, edge_index)  # A[i, j] = a_ij

    out, (index, alpha) = conv(x, edge_index, return_attention_weights=True)
    assert torch.allclose(out, expected, atol=1e-6)
    assert index.size() == (2, 18)  # 12 edges and 6 self-loops.
    assert alpha.size() == (18, )
    assert alpha.requires_grad

    # The coefficients of each target node sum to one, and agree with the
    # dense reference:
    alpha_sum = torch.zeros(6).index_add(0, index[1], alpha.detach())
    assert torch.allclose(alpha_sum, torch.ones(6), atol=1e-6)
    dense = to_dense_adj(index, edge_attr=alpha, max_num_nodes=6)[0].t()
    assert torch.allclose(dense, A, atol=1e-5)

    # Without the argument (or with `False`), only the output is returned:
    out = conv(x, edge_index, return_attention_weights=False)
    assert isinstance(out, torch.Tensor)
    assert torch.allclose(out, expected, atol=1e-6)

    with torch.no_grad():
        # Duplicate edges are merged into one coefficient:
        dup_index = torch.cat([edge_index, edge_index[:, :3]], dim=1)
        _, (index, alpha) = conv(x, dup_index, return_attention_weights=True)
        assert index.size() == (2, 18)
        dense = to_dense_adj(index, edge_attr=alpha, max_num_nodes=6)[0].t()
        assert torch.allclose(dense, A, atol=1e-5)

        adj = EdgeIndex(edge_index, sparse_size=(6, 6))
        _, (index, alpha) = conv(x, adj, return_attention_weights=True)
        dense = to_dense_adj(index, edge_attr=alpha, max_num_nodes=6)[0].t()
        assert torch.allclose(dense, A, atol=1e-5)

        # Sparse matrices are returned in the layout of the input, with the
        # coefficients as values in the order of the matrix:
        index_t = edge_index.flip([0])
        for layout, to_sparse in [
            (torch.sparse_coo, to_torch_coo_tensor),
            (torch.sparse_csr, to_torch_csr_tensor),
            (torch.sparse_csc, to_torch_csc_tensor),
        ]:
            adj = to_sparse(index_t, size=(6, 6))
            out, (adj_t, alpha) = conv(x, adj, return_attention_weights=True)
            assert torch.allclose(out, expected, atol=1e-6)
            assert adj_t.layout == layout
            assert adj_t.size() == (6, 6)
            assert torch.equal(adj_t.values(), alpha)
            assert torch.allclose(adj_t.to_dense(), A, atol=1e-5)

        if torch_geometric.typing.WITH_TORCH_SPARSE:
            adj = SparseTensor.from_edge_index(edge_index, sparse_sizes=(6, 6))
            out, adj_t = conv(x, adj.t(), return_attention_weights=True)
            assert torch.allclose(out, expected, atol=1e-6)
            assert isinstance(adj_t, SparseTensor)
            assert adj_t.sparse_sizes() == (6, 6)
            assert torch.allclose(adj_t.to_dense(), A, atol=1e-5)


def test_kuramoto_conv_return_attention_weights_edge_cases():
    # Graphs without nodes return empty coefficients:
    conv = KuramotoConv(8)
    x = torch.randn(0, 8)
    edge_index = torch.empty(2, 0, dtype=torch.long)
    out, (index, alpha) = conv(x, edge_index, return_attention_weights=True)
    assert out.size() == (0, 8)
    assert index.size() == (2, 0)
    assert alpha.size() == (0, )

    adj = torch.sparse_csr_tensor(torch.zeros(1, dtype=torch.long),
                                  torch.empty(0, dtype=torch.long),
                                  torch.empty(0), size=(0, 0))
    out, (adj_t, alpha) = conv(x, adj, return_attention_weights=True)
    assert out.size() == (0, 8)
    assert adj_t.layout == torch.sparse_csr
    assert adj_t.size() == (0, 0)
    assert alpha.size() == (0, )

    # Without attention, there are no attention weights to return:
    x, edge_index = get_graph()
    conv = KuramotoConv(8, attention=False)
    match = "'return_attention_weights' with 'attention=True'"
    with pytest.raises(ValueError, match=match):
        conv(x, edge_index, return_attention_weights=True)
    assert conv(x, edge_index, return_attention_weights=False).size() == (6, 8)


def test_kuramoto_conv_return_attention_weights_reuses_sparse(monkeypatch):
    import torch_geometric.contrib.nn.conv.kuramoto_conv as mod

    x, edge_index = get_graph()
    x.requires_grad_()
    conv = KuramotoConv(8, time=1.0, step_size=0.5, heads=2)
    expected = conv(x, edge_index)
    A = dense_attention(conv, x, edge_index)

    counts = {'coalesce': 0, 'index_sort': 0}
    orig_coalesce = mod.coalesce
    orig_sort = mod.index_sort

    def counted_coalesce(*args, **kwargs):
        counts['coalesce'] += 1
        return orig_coalesce(*args, **kwargs)

    def counted_sort(*args, **kwargs):
        counts['index_sort'] += 1
        return orig_sort(*args, **kwargs)

    monkeypatch.setattr(mod, 'coalesce', counted_coalesce)
    monkeypatch.setattr(mod, 'index_sort', counted_sort)

    index_t = edge_index.flip([0])
    for layout, to_sparse, expected_sorts in [
        (torch.sparse_coo, to_torch_coo_tensor, 1),
        (torch.sparse_csr, to_torch_csr_tensor, 1),
        (torch.sparse_csc, to_torch_csc_tensor, 2),
    ]:
        counts['coalesce'] = 0
        counts['index_sort'] = 0
        adj = to_sparse(index_t, size=(6, 6))
        out, (adj_t, alpha) = conv(x, adj, return_attention_weights=True)
        assert counts['coalesce'] == 1
        assert counts['index_sort'] == expected_sorts
        assert adj_t.layout == layout
        assert torch.allclose(out, expected, atol=1e-6)
        assert torch.equal(adj_t.values(), alpha)
        assert torch.allclose(adj_t.to_dense(), A, atol=1e-5)
        grad, = torch.autograd.grad(out.sum() + alpha.sum(), x)
        assert torch.isfinite(grad).all()

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        counts['coalesce'] = 0
        counts['index_sort'] = 0
        adj = SparseTensor.from_edge_index(edge_index, sparse_sizes=(6, 6))
        out, adj_t = conv(x, adj.t(), return_attention_weights=True)
        assert counts['coalesce'] == 1
        assert counts['index_sort'] == 0
        assert isinstance(adj_t, SparseTensor)
        assert torch.allclose(out, expected, atol=1e-6)
        assert torch.allclose(adj_t.to_dense(), A, atol=1e-5)
        grad, = torch.autograd.grad(out.sum() + adj_t.storage.value().sum(), x)
        assert torch.isfinite(grad).all()

    # Non-empty graph without edges (`add_self_loops=False`) across sparse
    # layouts:
    conv_no_loops = KuramotoConv(8, add_self_loops=False)
    x4 = torch.randn(4, 8)
    empty = torch.empty(2, 0, dtype=torch.long)
    for layout, to_sparse in [
        (torch.sparse_coo, to_torch_coo_tensor),
        (torch.sparse_csr, to_torch_csr_tensor),
        (torch.sparse_csc, to_torch_csc_tensor),
    ]:
        adj = to_sparse(empty, size=(4, 4))
        out, (adj_t, alpha) = conv_no_loops(x4, adj,
                                            return_attention_weights=True)
        assert adj_t.layout == layout
        assert adj_t.size() == (4, 4)
        assert alpha.size() == (0, )
        assert torch.allclose(out, 2.0 * x4, atol=1e-6)
    if torch_geometric.typing.WITH_TORCH_SPARSE:
        adj = SparseTensor.from_edge_index(empty, sparse_sizes=(4, 4))
        out, adj_t = conv_no_loops(x4, adj, return_attention_weights=True)
        assert isinstance(adj_t, SparseTensor)
        assert adj_t.sparse_sizes() == (4, 4)
        assert adj_t.nnz() == 0
        assert torch.allclose(out, 2.0 * x4, atol=1e-6)


@withPackage('torchdiffeq')
@pytest.mark.parametrize('method', ['euler', 'rk4'])
def test_kuramoto_conv_torchdiffeq_fixed_step(method):
    from torchdiffeq import odeint

    x, edge_index = get_graph()
    conv = KuramotoConv(8, time=1.3, method=method, step_size=0.25, heads=2)
    out = conv(x, edge_index)

    # The built-in solvers use the same grid and schemes as `torchdiffeq`:
    A = dense_attention(conv, x, edge_index)
    expected = odeint(lambda t, h: dense_vector_field(h, x, A, 1.0), x,
                      torch.tensor([0.0, 1.3]), method=method,
                      options=dict(step_size=0.25))[-1]
    assert torch.allclose(out, expected, atol=1e-5)


@withPackage('torchdiffeq')
@pytest.mark.parametrize('mean_field', [False, True])
def test_kuramoto_conv_torchdiffeq_adaptive(mean_field):
    _, edge_index = get_graph()
    # Phases within one radian keep the mean-field `r_i` away from zero, where
    # it is not differentiable and solvers converge slowly:
    x = torch.rand(6, 8, dtype=torch.double, requires_grad=True)
    conv1 = KuramotoConv(8, time=2.0, method='rk4', step_size=0.01, heads=2,
                         mean_field=mean_field)
    conv2 = KuramotoConv(8, time=2.0, method='dopri5', heads=2,
                         mean_field=mean_field,
                         solver_kwargs=dict(rtol=1e-10, atol=1e-12))
    conv3 = KuramotoConv(8, time=2.0, method='dopri5', heads=2,
                         mean_field=mean_field, adjoint=True,
                         solver_kwargs=dict(rtol=1e-10, atol=1e-12))
    conv1.double()
    conv2.double().load_state_dict(conv1.state_dict())
    conv3.double().load_state_dict(conv1.state_dict())

    outs, grads = [], []
    for conv in [conv1, conv2, conv3]:
        out = conv(x, edge_index)
        x_grad, weight_grad = torch.autograd.grad(out.square().sum(),
                                                  [x, conv.lin_query.weight])
        outs.append(out)
        grads.append((x_grad, weight_grad))

    # Direct and adjoint backpropagation through an adaptive solver agree with
    # backpropagation through a fine fixed-step solver:
    for out, (x_grad, weight_grad) in zip(outs[1:], grads[1:]):
        assert torch.allclose(out, outs[0], atol=1e-6)
        assert torch.allclose(x_grad, grads[0][0], atol=1e-5)
        assert torch.allclose(weight_grad, grads[0][1], atol=1e-5)


@withPackage('torchdiffeq')
def test_kuramoto_conv_adjoint_sparse():
    x, edge_index = get_graph()
    adj = to_torch_csr_tensor(edge_index.flip([0]), size=(6, 6))

    conv = KuramotoConv(8, time=1.0, method='rk4', step_size=0.1, adjoint=True)
    out = conv(x, adj)
    assert torch.allclose(out, conv(x, edge_index), atol=1e-6)

    out.sum().backward()
    assert conv.lin_query.weight.grad is not None
    assert conv.lin_query.weight.grad.abs().sum() > 0


@withPackage('torchdiffeq')
def test_kuramoto_conv_adjoint_empty_graph():
    x = torch.randn(4, 8, requires_grad=True)
    edge_index = torch.empty(2, 0, dtype=torch.long)

    conv1 = KuramotoConv(8, time=1.0, method='rk4', step_size=0.5,
                         add_self_loops=False, adjoint=False)
    conv2 = KuramotoConv(8, time=1.0, method='rk4', step_size=0.5,
                         add_self_loops=False, adjoint=True)
    conv2.load_state_dict(conv1.state_dict())

    out1 = conv1(x, edge_index)
    out2 = conv2(x, edge_index)
    assert torch.allclose(out1, x + 1.0 * x, atol=1e-6)
    assert torch.allclose(out2, out1, atol=1e-6)

    grad1, = torch.autograd.grad(out1.sum(), x)
    grad2, = torch.autograd.grad(out2.sum(), x)
    assert torch.allclose(grad2, grad1, atol=1e-6)
    assert torch.allclose(grad2, torch.full_like(x, 2.0), atol=1e-6)

    # Without edges, the attention parameters get zero gradients (rather than
    # none) with and without the adjoint method, also if `x` does not require
    # gradients:
    for requires_grad in [False, True]:
        for conv in [conv1, conv2]:
            conv.zero_grad(set_to_none=True)
            x_ = x.detach().requires_grad_(requires_grad)
            conv(x_, edge_index).sum().backward()
            for param in conv.parameters():
                assert param.grad is not None
                assert torch.all(param.grad == 0)

    # The same holds for edge weights that require gradients:
    for adjoint in [False, True]:
        conv = KuramotoConv(8, time=1.0, method='rk4', step_size=0.5,
                            attention=False, add_self_loops=False,
                            adjoint=adjoint)
        edge_weight = torch.empty(0, requires_grad=True)
        out = conv(x.detach(), edge_index, edge_weight)
        grad, = torch.autograd.grad(out.sum(), edge_weight)
        assert torch.equal(grad, torch.zeros(0))


def check_zero_nodes(conv):
    # Edge indices and empty sparse matrices on a graph without nodes give an
    # empty output of the dtype of `x`, through which autograd still works:
    empty_index = torch.empty(2, 0, dtype=torch.long)
    for layout in [None, torch.sparse_coo, torch.sparse_csr]:
        for dtype in [torch.float, torch.double]:
            # Without attention, (empty) edge weights or sparse values that
            # require gradients are kept in the autograd graph as well:
            value = torch.empty(0, requires_grad=not conv.attention)
            edge_weight = None
            if layout is None:
                adj = empty_index
                edge_weight = None if conv.attention else value
            elif layout == torch.sparse_coo:
                adj = torch.sparse_coo_tensor(empty_index, value, (0, 0))
            else:
                adj = torch.sparse_csr_tensor(torch.zeros(1, dtype=torch.long),
                                              torch.empty(0, dtype=torch.long),
                                              value, size=(0, 0))

            conv = copy.deepcopy(conv).to(dtype)
            x = torch.randn(0, 8, dtype=dtype, requires_grad=True)
            out = conv(x, adj, edge_weight)
            assert out.size() == (0, 8)
            assert out.dtype == dtype

            out.sum().backward()
            assert x.grad is not None and x.grad.size() == (0, 8)
            # As on non-empty graphs, every parameter gets a gradient:
            for param in conv.parameters():
                assert param.grad is not None
                assert torch.all(param.grad == 0)
            if not conv.attention:
                assert value.grad is not None
                assert torch.equal(value.grad, torch.zeros(0))

            if layout is None and not conv.attention:
                # Without any edge weight:
                x = torch.randn(0, 8, dtype=dtype, requires_grad=True)
                out = conv(x, adj)
                assert out.size() == (0, 8)
                assert out.dtype == dtype
                out.sum().backward()
                assert x.grad is not None and x.grad.size() == (0, 8)

    # Edges on a graph without nodes are rejected:
    with pytest.raises(ValueError, match="must be empty for a graph"):
        conv(torch.randn(0, 8), torch.tensor([[0], [0]]))


@pytest.mark.parametrize('attention', [True, False])
@pytest.mark.parametrize('method', ['euler', 'rk4'])
def test_kuramoto_conv_zero_nodes(method, attention):
    conv = KuramotoConv(8, method=method, step_size=0.5, attention=attention)
    check_zero_nodes(conv)


@withPackage('torchdiffeq')
@pytest.mark.parametrize('attention', [True, False])
@pytest.mark.parametrize('method,adjoint', [
    ('dopri5', False),
    ('dopri5', True),
    ('rk4', True),
])
def test_kuramoto_conv_zero_nodes_torchdiffeq(method, adjoint, attention):
    # Adaptive solvers and the adjoint method would divide by zero in their
    # error norms:
    conv = KuramotoConv(8, method=method, adjoint=adjoint, attention=attention)
    check_zero_nodes(conv)


@pytest.mark.parametrize('mean_field', [False, True])
@pytest.mark.parametrize('normalize_over', ['target', 'source'])
def test_kuramoto_conv_directed_graph(normalize_over, mean_field):
    # Node 4 has no incoming edges and node 5 is isolated:
    x = torch.randn(6, 8)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 4], [1, 2, 0, 0, 1, 3]])
    conv = KuramotoConv(8, time=1.0, method='rk4', step_size=0.25, heads=2,
                        normalize_over=normalize_over, mean_field=mean_field)

    A = dense_attention(conv, x, edge_index)
    expected = dense_integrate(
        lambda h: dense_vector_field(h, x, A, 1.0, mean_field),
        x,
        time=1.0,
        num_steps=4,
        method='rk4',
    )
    assert torch.allclose(conv(x, edge_index), expected, atol=1e-5)

    adj = to_torch_csr_tensor(edge_index.flip([0]), size=(6, 6))
    assert torch.allclose(conv(x, adj), expected, atol=1e-5)
    adj = EdgeIndex(edge_index, sparse_size=(6, 6))
    assert torch.allclose(conv(x, adj), expected, atol=1e-5)


def _check_sparse_gradients(attention, normalization, mean_field, adjoint,
                            layouts):
    torch.manual_seed(0)
    x, omega, edge_index, edge_weight = get_weighted_directed_graph(
        torch.float)
    conv_ref = KuramotoConv(3, time=1.0, method='rk4', step_size=0.05, heads=2,
                            attention_channels=4, attention=attention,
                            normalization=normalization, mean_field=mean_field,
                            adjoint=False)
    conv = copy.deepcopy(conv_ref)
    conv.adjoint = adjoint

    def run(module, layout, use_adjoint):
        module.adjoint = use_adjoint
        x_ = x.clone().requires_grad_()
        omega_ = omega.clone().requires_grad_()
        weight_ = edge_weight.clone().requires_grad_()
        value = None if attention else weight_
        index_t = edge_index.flip([0])

        if layout is None:
            adj, weight = edge_index, value
        elif layout == 'sparse_tensor':
            adj = SparseTensor.from_edge_index(index_t, value, (5, 5))
            weight = None
        elif layout == torch.sparse_csr:
            adj, weight = to_torch_csr_tensor(index_t, value, (5, 5)), None
        elif layout == torch.sparse_csc:
            adj, weight = to_torch_csc_tensor(index_t, value, (5, 5)), None
            assert adj.layout == torch.sparse_csc
        else:
            adj, weight = to_torch_coo_tensor(index_t, value, (5, 5)), None
        out = module(x_, adj, weight, omega=omega_)

        inputs = [x_, omega_] + list(module.parameters())
        if not attention:
            inputs.append(weight_)
        grads = torch.autograd.grad(out.sin().sum(), inputs)
        return out, grads

    ref_out, ref_grads = run(conv_ref, None, False)
    atol = 2e-5 if adjoint else 1e-5
    for layout in layouts:
        out, grads = run(conv, layout, adjoint)
        assert torch.allclose(out, ref_out, atol=atol)
        for actual, expected in zip(grads, ref_grads):
            assert torch.allclose(actual, expected, atol=atol)


@pytest.mark.parametrize('mean_field', [False, True])
@pytest.mark.parametrize('attention,normalization', [
    (True, 'softmax'),
    (True, 'squareplus'),
    (False, 'softmax'),
])
@pytest.mark.parametrize('adjoint', [
    False,
    pytest.param(
        True,
        marks=pytest.mark.skipif(
            not has_package('torchdiffeq'),
            reason='Package torchdiffeq not found',
        ),
    ),
])
def test_kuramoto_conv_sparse_gradients(attention, normalization, mean_field,
                                        adjoint):
    # Outputs and gradients (w.r.t. x, omega, parameters, and sparse edge
    # weights) agree with the direct `edge_index` computation across native
    # sparse layouts and adjoint differentiation. For `torch.sparse` inputs,
    # this requires a new sparse matrix per solver stage on PyTorch builds
    # without MKL (*e.g.*, on Apple silicon).
    layouts = [torch.sparse_csr, torch.sparse_csc, torch.sparse_coo]
    if adjoint:
        layouts = [None] + layouts
    _check_sparse_gradients(attention, normalization, mean_field, adjoint,
                            layouts)


@withPackage('torch_sparse')
@pytest.mark.parametrize('mean_field', [False, True])
@pytest.mark.parametrize('attention,normalization', [
    (True, 'softmax'),
    (True, 'squareplus'),
    (False, 'softmax'),
])
@pytest.mark.parametrize('adjoint', [
    False,
    pytest.param(
        True,
        marks=pytest.mark.skipif(
            not has_package('torchdiffeq'),
            reason='Package torchdiffeq not found',
        ),
    ),
])
def test_kuramoto_conv_sparse_tensor_gradients(attention, normalization,
                                               mean_field, adjoint):
    _check_sparse_gradients(attention, normalization, mean_field, adjoint,
                            ['sparse_tensor'])


@onlyLinux
@onlyFullTest
@withPackage('torch>=2.1.0')
def test_compile_kuramoto_conv():
    # Compiled and eager forward and backward passes agree for one
    # configuration (edge indices, attention, built-in RK4); this does not
    # test full-graph compilation or other options:
    x, edge_index = get_graph()
    x.requires_grad_()
    conv = KuramotoConv(8, time=2.0, step_size=0.5, heads=2)
    inputs = [x] + list(conv.parameters())

    out = torch.compile(conv)(x, edge_index)
    expected = conv(x, edge_index)
    assert torch.allclose(out, expected, atol=1e-6)

    # Compiled and eager backpropagation agree:
    grads = torch.autograd.grad(out.sin().sum(), inputs)
    expected_grads = torch.autograd.grad(expected.sin().sum(), inputs)
    for grad, expected_grad in zip(grads, expected_grads):
        assert torch.allclose(grad, expected_grad, atol=1e-5)


@pytest.mark.parametrize('attention', [False, True])
def test_kuramoto_conv_rejects_broadcast_frequencies(attention):
    x, edge_index = get_graph()
    conv = KuramotoConv(8, attention=attention)
    for omega in [torch.zeros(1, 8), torch.zeros(6, 1), torch.zeros(8)]:
        with pytest.raises(ValueError,
                           match="'omega' must have the same shape"):
            conv(x, edge_index, omega=omega)
    with pytest.raises(ValueError, match="'x' must have shape"):
        conv(torch.randn(6, 7), edge_index)
    with pytest.raises(ValueError, match="'x' must have shape"):
        conv(torch.randn(2, 6, 8), edge_index)


def test_kuramoto_conv_rejects_broadcast_weights():
    x, edge_index = get_graph()
    conv = KuramotoConv(8, attention=False, add_self_loops=False)
    for weight in [torch.ones(1), torch.ones(edge_index.size(1), 1)]:
        with pytest.raises(ValueError, match="'edge_weight' must have shape"):
            conv(x, edge_index, edge_weight=weight)


@pytest.mark.parametrize('coupling', [0.0, -1.5])
def test_kuramoto_conv_zero_and_negative_coupling(coupling):
    # Zero and negative (repulsive) coupling strengths are valid:
    x, edge_index = get_graph()
    conv = KuramotoConv(8, coupling=coupling, time=1.0, step_size=0.25,
                        heads=2)

    A = dense_attention(conv, x, edge_index)
    expected = dense_integrate(
        lambda h: dense_vector_field(h, x, A, coupling),
        x,
        time=1.0,
        num_steps=4,
        method='rk4',
    )
    assert torch.allclose(conv(x, edge_index), expected, atol=1e-5)


def to_csr_with_duplicates(edge_index, edge_weight, num_nodes):
    # A CSR matrix in the transposed layout that keeps duplicate entries:
    row, col = edge_index[1], edge_index[0]
    perm = (row * num_nodes + col).argsort(stable=True)
    return torch.sparse_csr_tensor(index2ptr(row[perm], num_nodes), col[perm],
                                   edge_weight[perm],
                                   size=(num_nodes, num_nodes))


@pytest.mark.parametrize('add_self_loops', [True, False])
@pytest.mark.parametrize('mean_field', [False, True])
@pytest.mark.parametrize('attention', [True, False])
def test_kuramoto_conv_duplicate_edges(attention, mean_field, add_self_loops):
    # Node 1 receives the edge 0 -> 1 twice, and node 2 has two self-loops.
    # All input formats merge duplicates in the same way: with attention, as
    # in the simple graph, and without, by summing their weights:
    x = torch.rand(4, 8, dtype=torch.double)
    edge_index = torch.tensor([[0, 0, 2, 2, 2, 3, 1], [1, 1, 1, 2, 2, 0, 3]])
    edge_weight = torch.tensor([0.5, 1.0, 1.5, 0.7, 0.3, 1.2, 0.9],
                               dtype=torch.double)
    conv = KuramotoConv(8, time=1.0, step_size=0.25, heads=2,
                        attention=attention, mean_field=mean_field,
                        add_self_loops=add_self_loops).double()

    layouts = ['reference', 'edge_index', 'edge_index_cls', 'coo', 'csr']
    if torch_geometric.typing.WITH_TORCH_SPARSE:
        layouts.append('sparse_tensor')

    outs, grads = [], []
    for layout in layouts:
        x_ = x.clone().requires_grad_()
        weight = edge_weight.clone().requires_grad_()
        index_t = edge_index.flip([0])
        if layout == 'reference':  # The simple graph:
            adj, value = coalesce(edge_index, weight, num_nodes=4)
            value = None if attention else value
        elif layout == 'edge_index':
            adj, value = edge_index, None if attention else weight
        elif layout == 'edge_index_cls':
            adj = EdgeIndex(edge_index, sparse_size=(4, 4))
            value = None if attention else weight
        elif layout == 'coo':  # Not coalesced:
            adj = torch.sparse_coo_tensor(index_t, weight, (4, 4))
            value = None
        elif layout == 'csr':
            # PyTorch cannot backpropagate to the values of a compressed
            # sparse matrix with duplicate entries (its backward coalesces
            # them), so the weight gradient is only compared for the other
            # layouts:
            adj = to_csr_with_duplicates(edge_index, weight.detach(), 4)
            value = None
        else:  # Not coalesced:
            adj = SparseTensor(row=index_t[0], col=index_t[1], value=weight,
                               sparse_sizes=(4, 4))
            value = None
        out = conv(x_, adj, value)

        inputs = [x_] + list(conv.parameters())
        if not attention and layout != 'csr':
            inputs.append(weight)
        outs.append(out)
        grads.append(torch.autograd.grad(out.sin().sum(), inputs))

    for out, grad in zip(outs[1:], grads[1:]):
        assert torch.allclose(out, outs[0], atol=1e-10)
        for actual, expected in zip(grad, grads[0]):
            assert torch.allclose(actual, expected, atol=1e-10)

    if attention and add_self_loops:  # Matches the dense reference:
        A = dense_attention(conv, x, edge_index)
        expected = dense_integrate(
            lambda h: dense_vector_field(h, x, A, 1.0, mean_field),
            x,
            time=1.0,
            num_steps=4,
            method='rk4',
        )
        assert torch.allclose(outs[1], expected, atol=1e-10)


def test_kuramoto_conv_solver_kwargs():
    # Options that would not affect the forward pass of the built-in solvers
    # are rejected, with and without the adjoint method:
    for method in ['euler', 'rk4']:
        for adjoint in [False, True]:
            for kwargs in [
                    dict(rtol=1e-3),
                    dict(atol=1e-3),
                    dict(options=dict(perturb=True)),
            ]:
                with pytest.raises(ValueError, match='are not supported'):
                    KuramotoConv(8, method=method, adjoint=adjoint,
                                 solver_kwargs=kwargs)
            with pytest.raises(ValueError, match="via 'step_size'"):
                KuramotoConv(8, method=method, adjoint=adjoint,
                             solver_kwargs=dict(options=dict(step_size=0.1)))

    # The step size of `torchdiffeq`'s fixed-grid methods is `step_size`:
    with pytest.raises(ValueError, match="via 'step_size'"):
        KuramotoConv(8, method='midpoint',
                     solver_kwargs=dict(options=dict(step_size=0.1)))

    # Arguments set by the operator itself are rejected:
    for key in ['func', 'y0', 'method', 't', 'adjoint_params']:
        with pytest.raises(ValueError, match='cannot set'):
            KuramotoConv(8, method='dopri5', solver_kwargs={key: None})

    # Backward-only options of the adjoint method are dropped without
    # `adjoint=True`:
    kwargs = dict(adjoint_rtol=1e-3, adjoint_options=dict(step_size=0.1))
    conv = KuramotoConv(8, method='rk4', step_size=0.5, solver_kwargs=kwargs)
    assert conv._solver_kwargs() == dict(options=dict(step_size=0.5))

    # Empty options are accepted by the built-in solvers:
    x, edge_index = get_graph()
    conv1 = KuramotoConv(8, solver_kwargs=dict(options={}))
    conv2 = KuramotoConv(8)
    conv2.load_state_dict(conv1.state_dict())
    assert torch.equal(conv1(x, edge_index), conv2(x, edge_index))


@withPackage('torchdiffeq')
def test_kuramoto_conv_solver_kwargs_torchdiffeq():
    # The step size of `torchdiffeq`'s fixed-grid methods is `step_size`:
    conv = KuramotoConv(8, method='midpoint', step_size=0.5,
                        solver_kwargs=dict(options=dict(perturb=True)))
    assert conv._solver_kwargs() == dict(
        options=dict(perturb=True, step_size=0.5))

    # Backward-only options of the adjoint method are used with
    # `adjoint=True`:
    kwargs = dict(adjoint_rtol=1e-3, adjoint_options=dict(step_size=0.1))
    conv = KuramotoConv(8, method='rk4', step_size=0.5, adjoint=True,
                        solver_kwargs=kwargs)
    assert conv._solver_kwargs() == dict(kwargs, options=dict(step_size=0.5))

    # Adaptive methods receive all options unchanged:
    kwargs = dict(rtol=1e-6, atol=1e-8, options=dict(first_step=0.1))
    conv = KuramotoConv(8, method='dopri5', solver_kwargs=kwargs)
    assert conv._solver_kwargs() == kwargs


@withPackage('torchdiffeq')
def test_kuramoto_conv_unknown_method():
    # Unknown methods are rejected at construction rather than in the first
    # forward pass, with and without the adjoint method:
    for adjoint in [False, True]:
        with pytest.raises(ValueError, match="'method' must be one of"):
            KuramotoConv(8, method='rk5', adjoint=adjoint)
        with pytest.raises(ValueError, match="'method' must be one of"):
            KuramotoConv(8, method='Euler', adjoint=adjoint)

    # The methods of `torchdiffeq` are accepted:
    for method in ['euler', 'rk4', 'midpoint', 'dopri5']:
        for adjoint in [False, True]:
            conv = KuramotoConv(8, method=method, adjoint=adjoint)
            assert conv.method == method


def test_kuramoto_conv_missing_torchdiffeq(monkeypatch):
    x, edge_index = get_graph()
    pre_built = None
    if has_package('torchdiffeq'):
        # Covers the defensive check in `_integrate` if `torchdiffeq` becomes
        # unavailable after module construction:
        pre_built = KuramotoConv(8, method='dopri5')

    # Without `torchdiffeq`, all methods other than the built-in ones (which
    # cannot be checked then) and the adjoint method fail at construction:
    monkeypatch.setitem(sys.modules, 'torchdiffeq', None)
    for kwargs in [
            dict(method='dopri5'),
            dict(method='rk5'),
            dict(method='rk4', adjoint=True),
    ]:
        match = (f"requires the 'torchdiffeq' package for method "
                 f"'{kwargs['method']}' or 'adjoint=True'")
        with pytest.raises(ImportError, match=match):
            KuramotoConv(8, **kwargs)
    if pre_built is not None:
        with pytest.raises(ImportError, match="requires the 'torchdiffeq'"):
            pre_built(x, edge_index)

    # The built-in solvers do not need `torchdiffeq`:
    for method in ['euler', 'rk4']:
        conv = KuramotoConv(8, method=method)
        assert conv(x, edge_index).size() == (6, 8)


@withPackage('torchdiffeq')
@pytest.mark.parametrize('mean_field', [False, True])
@pytest.mark.parametrize('method', ['euler', 'rk4'])
def test_kuramoto_conv_adjoint_forward_settings(method, mean_field):
    # The adjoint method integrates the forward pass with `torchdiffeq`,
    # which gives the same result as the built-in solvers for the same
    # settings, including a last step shortened to end at `time`:
    x, omega, edge_index, edge_weight = get_weighted_directed_graph()
    omega.requires_grad_()
    outs = []
    for adjoint in [False, True]:
        conv = KuramotoConv(3, coupling=1.5, time=1.3, method=method,
                            step_size=0.25, attention=False,
                            mean_field=mean_field, adjoint=adjoint)
        outs.append(conv(x, edge_index, edge_weight, omega=omega))
    assert torch.allclose(outs[1], outs[0], rtol=0, atol=1e-10)


@withPackage('torchdiffeq')
@pytest.mark.parametrize('mean_field', [False, True])
def test_kuramoto_conv_adjoint_explicit_inputs(mean_field):
    # Direct and adjoint backpropagation agree for the explicit inputs of the
    # simulator (initial phases, natural frequencies and edge weights) on a
    # directed, weighted graph:
    x, omega, edge_index, edge_weight = get_weighted_directed_graph()
    target = torch.randn_like(x)
    grads = []
    for adjoint in [False, True]:
        inputs = [t.clone().requires_grad_() for t in (x, omega, edge_weight)]
        conv = KuramotoConv(3, coupling=1.5, time=1.3, method='rk4',
                            step_size=0.01, attention=False,
                            mean_field=mean_field, adjoint=adjoint)
        out = conv(inputs[0], edge_index, inputs[2], omega=inputs[1])
        grads.append(torch.autograd.grad((out.sin() * target).sum(), inputs))

    for actual, expected in zip(grads[1], grads[0]):
        assert expected.abs().sum() > 0
        assert torch.allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize('layout', [None, torch.sparse_csr])
@pytest.mark.parametrize('mean_field', [False, True])
@pytest.mark.parametrize('method', ['euler', 'rk4'])
def test_kuramoto_conv_gradcheck(method, mean_field, layout):
    # Gradients w.r.t. the initial phases, natural frequencies and edge
    # weights agree with finite differences:
    x, omega, edge_index, edge_weight = get_weighted_directed_graph()
    conv = KuramotoConv(3, coupling=1.5, time=0.7, method=method,
                        step_size=0.25, attention=False, mean_field=mean_field)

    def func(x, omega, edge_weight):
        if layout is None:
            return conv(x, edge_index, edge_weight, omega=omega)
        adj = to_torch_csr_tensor(edge_index.flip([0]), edge_weight, (5, 5))
        return conv(x, adj, omega=omega)

    inputs = [t.clone().requires_grad_() for t in (x, omega, edge_weight)]
    assert torch.autograd.gradcheck(func, inputs)


@withPackage('torch>=2.0.0')
@pytest.mark.parametrize('normalize_over', ['target', 'source'])
@pytest.mark.parametrize('normalization', ['softmax', 'squareplus'])
def test_kuramoto_conv_gradcheck_attention(normalization, normalize_over):
    # Gradients w.r.t. the input features and the attention parameters agree
    # with finite differences:
    from torch.func import functional_call

    x, _, edge_index, _ = get_weighted_directed_graph()
    conv = KuramotoConv(3, time=0.7, step_size=0.25, heads=2,
                        attention_channels=4, normalization=normalization,
                        normalize_over=normalize_over).double()
    names = [name for name, _ in conv.named_parameters()]

    def func(x, *params):
        return functional_call(conv, dict(zip(names, params)), (x, edge_index))

    inputs = [x.clone().requires_grad_()]
    inputs += [p.detach().clone().requires_grad_() for p in conv.parameters()]
    assert torch.autograd.gradcheck(func, inputs)


@pytest.mark.parametrize('method', ['euler', 'rk4'])
def test_kuramoto_conv_uncoupled_jacobian(method):
    # Without coupling, X(T) = X(0) + T * Omega, such that dX(T)/dX(0) = I and
    # dX(T)/dOmega = T * I, also with a last step shortened to end at T. With
    # the default Omega = X(0), dX(T)/dX(0) = (1 + T) * I:
    _, edge_index = get_graph()
    x = torch.randn(6, 2, dtype=torch.double)
    omega = torch.randn(6, 2, dtype=torch.double)
    conv = KuramotoConv(2, coupling=0.0, time=1.3, method=method,
                        step_size=0.5, heads=2).double()
    eye = torch.eye(12, dtype=torch.double).view(6, 2, 6, 2)

    out = conv(x, edge_index, omega=omega)
    assert torch.allclose(out, x + 1.3 * omega, rtol=0, atol=1e-12)

    jac_x, jac_omega = torch.autograd.functional.jacobian(
        lambda x, omega: conv(x, edge_index, omega=omega), (x, omega))
    assert torch.allclose(jac_x, eye, rtol=0, atol=1e-12)
    assert torch.allclose(jac_omega, 1.3 * eye, rtol=0, atol=1e-12)

    jac = torch.autograd.functional.jacobian(lambda x: conv(x, edge_index), x)
    assert torch.allclose(jac, 2.3 * eye, rtol=0, atol=1e-12)


@pytest.mark.parametrize('method,order,step_sizes', [
    ('euler', 1, [0.1, 0.05, 0.025]),
    ('rk4', 4, [0.2, 0.1, 0.05]),
])
def test_kuramoto_conv_convergence_order(method, order, step_sizes):
    # Two coupled oscillators with zero natural frequencies keep their mean
    # phase, and their phase difference d(t) = x_1(t) - x_0(t) follows
    # tan(d(t) / 2) = tan(d(0) / 2) * exp(-2 * K * t). The error against this
    # exact solution decreases with the order of the solver, also when the
    # integration time is not a multiple of the step size:
    coupling, time = 1.0, 1.01
    x = torch.tensor([[0.3], [2.3]], dtype=torch.double)
    edge_index = torch.tensor([[0, 1], [1, 0]])
    omega = torch.zeros_like(x)

    mean = float(x.mean())
    diff = 2 * math.atan(math.tan(1.0) * math.exp(-2 * coupling * time))
    expected = torch.tensor([[mean - diff / 2], [mean + diff / 2]],
                            dtype=torch.double)

    errors = []
    for step_size in step_sizes:
        conv = KuramotoConv(1, coupling=coupling, time=time, method=method,
                            step_size=step_size, attention=False,
                            add_self_loops=False)
        out = conv(x, edge_index, omega=omega)
        assert abs(float(out.mean()) - mean) < 1e-12
        errors.append(float((out - expected).abs().max()))

    orders = [math.log2(e1 / e2) for e1, e2 in zip(errors[:-1], errors[1:])]
    tol = 0.1 if order == 1 else 0.3
    assert all(abs(o - order) < tol for o in orders), orders


@pytest.mark.parametrize('layout', [None, torch.sparse_csr])
@pytest.mark.parametrize('mean_field', [False, True])
@pytest.mark.parametrize('normalize_over', ['target', 'source'])
@pytest.mark.parametrize('normalization', ['softmax', 'squareplus'])
def test_kuramoto_conv_permutation_equivariance(normalization, normalize_over,
                                                mean_field, layout):
    # Relabeling the nodes, together with their natural frequencies and graph
    # assignments, permutes the output and the input gradient accordingly:
    x = torch.randn(7, 4, dtype=torch.double)
    omega = torch.randn(7, 4, dtype=torch.double)
    edge_index = torch.tensor([[0, 1, 1, 2, 3, 4, 5, 6, 6],
                               [1, 0, 2, 0, 1, 5, 6, 4, 5]])
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    conv = KuramotoConv(4, time=1.0, step_size=0.25, heads=2,
                        normalization=normalization,
                        normalize_over=normalize_over,
                        mean_field=mean_field).double()

    def run(x, omega, edge_index, batch):
        x = x.clone().requires_grad_()
        adj = edge_index
        if layout is not None:
            adj = to_torch_csr_tensor(edge_index.flip([0]), size=(7, 7))
        out = conv(x, adj, omega=omega, batch=batch)
        grad, = torch.autograd.grad(out.sin().sum(), x)
        return out, grad

    # New node `k` is old node `perm[k]`, and old node `i` is new node
    # `inv[i]`:
    perm = torch.randperm(7)
    inv = perm.argsort()
    out, grad = run(x, omega, edge_index, batch)
    out_perm, grad_perm = run(x[perm], omega[perm], inv[edge_index],
                              batch[perm])
    assert torch.allclose(out_perm, out[perm], atol=1e-10)
    assert torch.allclose(grad_perm, grad[perm], atol=1e-10)


@pytest.mark.parametrize('layout', [None, torch.sparse_csr])
@pytest.mark.parametrize('normalization', ['softmax', 'squareplus'])
def test_kuramoto_conv_batch_gradients(normalization, layout):
    # With `batch`, a mini-batch of two graphs gives the same outputs and
    # gradients as the two graphs on their own, *i.e.*, adding an unrelated
    # graph does not change the outputs or gradients of the first one:
    x1 = torch.randn(4, 4, dtype=torch.double)
    edge_index1 = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 2]])
    x2 = 10.0 * torch.randn(3, 4, dtype=torch.double)
    edge_index2 = torch.tensor([[0, 1, 2], [1, 2, 0]])
    conv = KuramotoConv(4, time=1.0, step_size=0.25, heads=2,
                        normalization=normalization).double()

    def run(x, edge_index, batch):
        x = x.clone().requires_grad_()
        adj = edge_index
        if layout is not None:
            N = x.size(0)
            adj = to_torch_csr_tensor(edge_index.flip([0]), size=(N, N))
        out = conv(x, adj, batch=batch)
        grads = torch.autograd.grad(out.sin().sum(),
                                    [x] + list(conv.parameters()))
        return out, grads

    out1, grads1 = run(x1, edge_index1, torch.zeros(4, dtype=torch.long))
    out2, grads2 = run(x2, edge_index2, torch.zeros(3, dtype=torch.long))
    out, grads = run(
        torch.cat([x1, x2], dim=0),
        torch.cat([edge_index1, edge_index2 + 4], dim=1),
        torch.tensor([0, 0, 0, 0, 1, 1, 1]),
    )

    assert torch.allclose(out, torch.cat([out1, out2], dim=0), atol=1e-10)
    assert torch.allclose(grads[0], torch.cat([grads1[0], grads2[0]], dim=0),
                          atol=1e-10)
    for grad, grad1, grad2 in zip(grads[1:], grads1[1:], grads2[1:]):
        assert torch.allclose(grad, grad1 + grad2, atol=1e-10)


def run_on_device(conv, device, x, omega, edge_index, edge_weight, layout):
    conv = copy.deepcopy(conv).to(device)
    inputs = [
        t.detach().clone().to(device).requires_grad_() for t in (x, omega)
    ]
    if conv.attention:
        weight = None
    else:
        weight = edge_weight.detach().clone().to(device).requires_grad_()
        inputs.append(weight)

    edge_index = edge_index.to(device)
    if layout is None:
        out = conv(inputs[0], edge_index, weight, omega=inputs[1])
    else:
        adj = to_torch_csr_tensor(edge_index.flip([0]), weight, (5, 5))
        out = conv(inputs[0], adj, omega=inputs[1])

    inputs += list(conv.parameters())
    grads = torch.autograd.grad(out.sin().sum(), inputs)
    return [t.detach().cpu() for t in (out, ) + grads]


@withDevice
@pytest.mark.parametrize('layout', [None, torch.sparse_csr])
@pytest.mark.parametrize('attention', [True, False])
def test_kuramoto_conv_device(device, attention, layout):
    # Outputs and gradients agree with the CPU on all available devices, for
    # explicit frequencies and weighted edges on a directed graph:
    if layout is not None and device.type not in {'cpu', 'cuda'}:
        pytest.skip(f"Sparse CSR inputs are not tested on '{device.type}'")
    x, omega, edge_index, edge_weight = get_weighted_directed_graph(
        torch.float)
    conv = KuramotoConv(3, coupling=1.5, time=1.3, step_size=0.25, heads=2,
                        attention_channels=4, attention=attention)
    args = (x, omega, edge_index, edge_weight, layout)

    expected = run_on_device(conv, torch.device('cpu'), *args)
    actual = run_on_device(conv, device, *args)
    for a, e in zip(actual, expected):
        assert torch.allclose(a, e, atol=1e-5)


@withDevice
@withPackage('torchdiffeq')
@pytest.mark.parametrize('adjoint', [False, True])
def test_kuramoto_conv_device_adaptive(device, adjoint):
    # Adaptive integration agrees with the CPU on all available devices:
    x, omega, edge_index, edge_weight = get_weighted_directed_graph(
        torch.float)
    conv = KuramotoConv(3, coupling=1.5, time=1.3, method='dopri5',
                        attention=False, adjoint=adjoint,
                        solver_kwargs=dict(rtol=1e-6, atol=1e-7))
    args = (x, omega, edge_index, edge_weight, None)

    expected = run_on_device(conv, torch.device('cpu'), *args)
    actual = run_on_device(conv, device, *args)
    # Rounding differences can change the accepted steps in single precision,
    # so the adjoint gradients are compared with a relative tolerance:
    for a, e in zip(actual, expected):
        assert torch.allclose(a, e, rtol=1e-3, atol=1e-4)


@withDevice
@pytest.mark.parametrize('dtype,tol', [
    (torch.bfloat16, 5e-2),
    (torch.float16, 5e-3),
])
@pytest.mark.parametrize('attention,normalization', [
    (True, 'softmax'),
    (True, 'squareplus'),
    (False, 'softmax'),
])
def test_kuramoto_conv_reduced_precision(device, dtype, tol, attention,
                                         normalization):
    if (dtype == torch.bfloat16 and device.type == 'cuda'
            and not torch.cuda.is_bf16_supported()):
        pytest.skip('bfloat16 is not supported on this CUDA device')
    torch.manual_seed(0)
    x64, omega64, edge_index, ew64 = get_weighted_directed_graph(torch.double)
    conv64 = KuramotoConv(3, coupling=0.8, time=1.0, step_size=0.5, heads=1,
                          attention=attention,
                          normalization=normalization).double()

    x64.requires_grad_()
    omega64.requires_grad_()
    ew64.requires_grad_()
    ref_out = conv64(x64, edge_index, None if attention else ew64,
                     omega=omega64)
    ref_in = [x64, omega64] + ([] if attention else [ew64])
    ref_in += list(conv64.parameters())
    ref_grads = torch.autograd.grad(ref_out.sin().sum(), ref_in)

    conv = copy.deepcopy(conv64).to(device=device, dtype=dtype)
    x = x64.detach().to(device=device, dtype=dtype).requires_grad_()
    omega = omega64.detach().to(device=device, dtype=dtype).requires_grad_()
    ew = None if attention else ew64.detach().to(device=device,
                                                 dtype=dtype).requires_grad_()
    ei = edge_index.to(device)
    out = conv(x, ei, ew, omega=omega)
    assert out.dtype == dtype

    inputs = [x, omega] + ([] if attention else [ew]) + list(conv.parameters())
    grads = torch.autograd.grad(out.sin().sum(), inputs)
    torch.testing.assert_close(out.cpu().double(), ref_out, rtol=tol, atol=tol)
    for actual, expected in zip(grads, ref_grads):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.cpu().double(), expected, rtol=tol,
                                   atol=tol)


@withDevice
@pytest.mark.parametrize('attention,normalization', [
    (True, 'softmax'),
    (True, 'squareplus'),
    (False, 'softmax'),
])
def test_kuramoto_conv_autocast(device, attention, normalization):
    if device.type not in {'cpu', 'cuda'}:
        pytest.skip(f"autocast is not tested on '{device.type}'")
    torch.manual_seed(0)
    x64, omega64, edge_index, ew64 = get_weighted_directed_graph(torch.double)
    conv64 = KuramotoConv(3, coupling=0.8, time=1.0, step_size=0.5, heads=1,
                          attention=attention,
                          normalization=normalization).double()
    x64.requires_grad_()
    omega64.requires_grad_()
    ew64.requires_grad_()
    ref_out = conv64(x64, edge_index, None if attention else ew64,
                     omega=omega64)
    ref_in = [x64, omega64] + ([] if attention else [ew64])
    ref_in += list(conv64.parameters())
    ref_grads = torch.autograd.grad(ref_out.sin().sum(), ref_in)

    amp_dtype = torch.bfloat16 if device.type == 'cpu' else torch.float16
    conv = copy.deepcopy(conv64).float().to(device)
    x = x64.detach().float().to(device).requires_grad_()
    omega = omega64.detach().float().to(device).requires_grad_()
    ew = None if attention else ew64.detach().float().to(
        device).requires_grad_()
    ei = edge_index.to(device)
    with torch.autocast(device.type, dtype=amp_dtype):
        out = conv(x, ei, ew, omega=omega)
        loss = out.sin().sum()
        if attention:
            # Coefficients stay float32 under autocast on every device:
            _, (_, alpha) = conv(x, ei, omega=omega,
                                 return_attention_weights=True)
            assert alpha.dtype == torch.float32
        # Half-precision inputs (*e.g.*, from an autocast encoder) keep their
        # dtype, and so do the coefficients:
        x_half, omega_half = x.detach().to(amp_dtype), omega.to(amp_dtype)
        ew_half = None if attention else ew.detach()
        out_half = conv(x_half, ei, ew_half, omega=omega_half.detach())
        assert out_half.dtype == amp_dtype
        if attention:
            _, (_, alpha) = conv(x_half, ei, omega=omega_half.detach(),
                                 return_attention_weights=True)
            assert alpha.dtype == amp_dtype
    inputs = [x, omega] + ([] if attention else [ew]) + list(conv.parameters())
    grads = torch.autograd.grad(loss, inputs)
    torch.testing.assert_close(out.cpu().double(), ref_out, rtol=2e-2,
                               atol=2e-2)
    for actual, expected in zip(grads, ref_grads):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.cpu().double(), expected, rtol=2e-2,
                                   atol=2e-2)


def _overflow_attention_inputs(dtype):
    x = torch.tensor([
        [1.0, 1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0, -1.0],
        [1.0, 1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0, -1.0],
        [1.0, 1.0, 1.0, 1.0],
    ], dtype=dtype)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 4], [1, 2, 0, 0, 1, 3]])
    return x, edge_index


def _set_overflow_attention_weights(conv):
    with torch.no_grad():
        conv.lin_query.weight.fill_(50.0)
        conv.lin_query.bias.zero_()
        conv.lin_key.weight.fill_(50.0)
        conv.lin_key.bias.zero_()


@withDevice
@pytest.mark.parametrize('dtype,tol', [
    (torch.bfloat16, 5e-2),
    (torch.float16, 5e-3),
])
@pytest.mark.parametrize('normalization', ['softmax', 'squareplus'])
@pytest.mark.parametrize('normalize_over', ['target', 'source'])
def test_kuramoto_conv_attention_overflow(device, dtype, tol, normalization,
                                          normalize_over):
    if (dtype == torch.bfloat16 and device.type == 'cuda'
            and not torch.cuda.is_bf16_supported()):
        pytest.skip('bfloat16 is not supported on this CUDA device')
    # Query/key entries of +-200 across 4 channels per head give dot products
    # of +-160,000, which overflow float16 before normalization unless scores
    # are computed in float32:
    x, edge_index = _overflow_attention_inputs(dtype)
    x, edge_index = x.to(device), edge_index.to(device)
    conv = KuramotoConv(4, coupling=0.8, time=1.0, step_size=0.5, heads=2,
                        attention_channels=8, normalization=normalization,
                        normalize_over=normalize_over).to(device, dtype)
    _set_overflow_attention_weights(conv)

    conv32 = copy.deepcopy(conv).float()
    out32, (_, alpha32) = conv32(x.float(), edge_index,
                                 return_attention_weights=True)

    out, (_, alpha) = conv(x, edge_index, return_attention_weights=True)
    assert out.dtype == dtype and torch.isfinite(out).all()
    assert alpha.dtype == dtype and torch.isfinite(alpha).all()
    torch.testing.assert_close(alpha.float(), alpha32, rtol=tol, atol=tol)
    torch.testing.assert_close(out.float(), out32, rtol=tol, atol=tol)


def test_kuramoto_conv_attention_overflow_direct_float16():
    # Without upcasting, (q * k).sum(-1) on the same float16 projections
    # overflows to +-inf even though q, k and q * k are finite:
    x, edge_index = _overflow_attention_inputs(torch.float16)
    conv = KuramotoConv(4, heads=2, attention_channels=8).half()
    _set_overflow_attention_weights(conv)
    with torch.no_grad():
        q = conv.lin_query(x).view(-1, 2, 4)
        k = conv.lin_key(x).view(-1, 2, 4)
        assert torch.isfinite(q).all() and torch.isfinite(k).all()
        raw_scores = (q[edge_index[1]] * k[edge_index[0]]).sum(dim=-1)
    assert raw_scores.dtype == torch.float16
    assert torch.isinf(raw_scores).all()


@pytest.mark.parametrize('attention,normalization,normalize_over', [
    (False, 'softmax', 'target'),
    (True, 'softmax', 'target'),
    (True, 'softmax', 'source'),
    (True, 'squareplus', 'target'),
    (True, 'squareplus', 'source'),
])
def test_kuramoto_conv_edge_order_invariance(attention, normalization,
                                             normalize_over):
    torch.manual_seed(0)
    x, omega, edge_index, edge_weight = get_weighted_directed_graph(
        torch.double)
    # Include a duplicate edge so coalescing is also exercised:
    edge_index = torch.cat([edge_index, edge_index[:, :1]], dim=1)
    edge_weight = torch.cat([edge_weight, edge_weight[:1]])
    conv = KuramotoConv(3, time=1.0, step_size=0.25, heads=1,
                        attention=attention, normalization=normalization,
                        normalize_over=normalize_over).double()

    def run(ei, ew):
        x_ = x.clone().requires_grad_()
        omega_ = omega.clone().requires_grad_()
        ew_ = None if attention else ew.clone().requires_grad_()
        out = conv(x_, ei, ew_, omega=omega_)
        ins = [x_, omega_] + ([] if attention else [ew_])
        ins += list(conv.parameters())
        grads = torch.autograd.grad(out.sin().sum(), ins)
        return out, grads

    perm = torch.randperm(edge_index.size(1))
    inv_perm = perm.argsort()
    out1, grads1 = run(edge_index, edge_weight)
    out2, grads2 = run(edge_index[:, perm], edge_weight[perm])
    torch.testing.assert_close(out2, out1, rtol=1e-12, atol=1e-12)
    for idx, (g2, g1) in enumerate(zip(grads2, grads1)):
        if not attention and idx == 2:
            g2 = g2[inv_perm]
        torch.testing.assert_close(g2, g1, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('normalization', ['softmax', 'squareplus'])
def test_kuramoto_conv_pyg_batch(normalization):
    torch.manual_seed(0)
    # In float64, the batched and the per-graph gradients agree up to
    # rounding (in float32, their different summation orders differ by up
    # to ~1e-5 relative):
    data_list = [
        Data(x=torch.randn(4, 8, dtype=torch.double),
             edge_index=torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 2]])),
        Data(x=torch.randn(3, 8, dtype=torch.double),
             edge_index=torch.empty(2, 0, dtype=torch.long)),
        Data(x=torch.randn(5, 8, dtype=torch.double) * 10.0,
             edge_index=torch.tensor([[0, 1, 2, 3, 4, 1], [1, 2, 3, 4, 0,
                                                           3]])),
    ]
    conv = KuramotoConv(8, time=1.0, step_size=0.5, heads=2,
                        normalization=normalization).double()

    per_out, per_grads = [], []
    for d in data_list:
        conv.zero_grad()
        out_i = conv(d.x, d.edge_index)
        out_i.sin().sum().backward()
        per_out.append(out_i.detach())
        per_grads.append([p.grad.detach().clone() for p in conv.parameters()])
    expected_out = torch.cat(per_out, dim=0)
    expected_grads = [sum(gs) for gs in zip(*per_grads)]

    for batch in [
            Batch.from_data_list(data_list),
            next(iter(DataLoader(data_list, batch_size=len(data_list)))),
    ]:
        conv.zero_grad()
        out = conv(batch.x, batch.edge_index, batch=batch.batch)
        out.sin().sum().backward()
        torch.testing.assert_close(out, expected_out, rtol=1e-5, atol=1e-6)
        for p, expected_g in zip(conv.parameters(), expected_grads):
            torch.testing.assert_close(p.grad, expected_g, rtol=1e-5,
                                       atol=1e-6)
