import math

import pytest
import torch

import torch_geometric.typing
from torch_geometric import EdgeIndex
from torch_geometric.contrib.nn.conv import KuramotoConv
from torch_geometric.contrib.nn.conv.kuramoto_conv import squareplus
from torch_geometric.testing import onlyFullTest, onlyLinux, withPackage
from torch_geometric.typing import SparseTensor
from torch_geometric.utils import (
    add_remaining_self_loops,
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


def test_squareplus():
    src = torch.randn(10, 2)
    index = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3, 3])
    out = squareplus(src, index)
    assert out.size() == (10, 2)

    # Agrees with the direct formula after the global shift:
    expected = src - src.max()
    expected = (expected + (expected.square() + 4).sqrt()) / 2
    expected_sum = torch.zeros(4, 2).index_add(0, index, expected)
    assert torch.allclose(out, expected / expected_sum[index], atol=1e-6)
    out_sum = torch.zeros(4, 2).index_add(0, index, out)
    assert torch.allclose(out_sum, torch.ones(4, 2))

    empty = torch.empty(0, dtype=torch.long)
    assert squareplus(torch.empty(0), empty).numel() == 0


@pytest.mark.parametrize('shape', [(4, ), (4, 2)])
def test_squareplus_batch(shape):
    src1 = torch.randn(shape, requires_grad=True)
    src2 = torch.randn((3, *shape[1:]), requires_grad=True) + 20.0
    index1 = torch.tensor([0, 0, 1, 1])
    index2 = torch.tensor([0, 1, 1])

    out1 = squareplus(src1, index1)
    out2 = squareplus(src2, index2)
    expected = torch.cat([out1, out2], dim=0)

    # Single graph with all-zero batch matches the unbatched result exactly:
    assert torch.equal(
        squareplus(src1, index1, batch=torch.zeros(4, dtype=torch.long)),
        out1,
    )

    src = torch.cat([src1, src2], dim=0)
    index = torch.cat([index1, index2 + 2])
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1])

    out = squareplus(src, index, batch=batch)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(squareplus(src, index)[:4], out1)

    grad1, grad2 = torch.autograd.grad(out.square().sum(), [src1, src2])
    assert torch.isfinite(grad1).all() and torch.isfinite(grad2).all()


@pytest.mark.parametrize('gap', [1e4, 1e20])
def test_squareplus_large_score_gap(gap):
    # Scores far below the global maximum keep their relative weights. The
    # direct formula cancels to zero for `gap=1e4` and overflows for `1e20`:
    src = torch.tensor([0.0, -gap, -gap], requires_grad=True)
    index = torch.tensor([0, 1, 1])
    out = squareplus(src, index)
    assert torch.allclose(out, torch.tensor([1.0, 0.5, 0.5]))

    grad, = torch.autograd.grad((out * torch.tensor([1., 2., 3.])).sum(), src)
    assert torch.isfinite(grad).all()


def test_kuramoto_conv():
    x, edge_index = get_graph()
    adj1 = to_torch_csc_tensor(edge_index, size=(6, 6))
    adj2 = to_torch_csr_tensor(edge_index.flip([0]), size=(6, 6))

    conv = KuramotoConv(8, time=2.0, step_size=0.5, heads=2)
    assert str(conv) == ('KuramotoConv(8, coupling=1.0, time=2.0, '
                         "method='rk4', heads=2)")

    out = conv(x, edge_index)
    assert out.size() == (6, 8)
    assert torch.allclose(conv(x, adj1.t()), out, atol=1e-6)
    assert torch.allclose(conv(x, adj2), out, atol=1e-6)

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


def test_kuramoto_conv_uncoupled():
    x, edge_index = get_graph()
    omega = torch.randn_like(x)

    # Without coupling, phases rotate with their natural frequencies:
    conv = KuramotoConv(8, coupling=0.0, time=2.5, step_size=1.0)
    assert torch.allclose(conv(x, edge_index), x + 2.5 * x, atol=1e-6)
    out = conv(x, edge_index, omega=omega)
    assert torch.allclose(out, x + 2.5 * omega, atol=1e-6)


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
    with pytest.raises(ValueError, match="'heads' must be positive"):
        KuramotoConv(8, heads=0)
    with pytest.raises(ValueError, match="'attention_channels' must be"):
        KuramotoConv(8, attention_channels=0)
    with pytest.raises(ValueError, match="only supports aggr='add'"):
        KuramotoConv(8, aggr='mean')
    with pytest.raises(ValueError, match="only supports node_dim=0"):
        KuramotoConv(8, node_dim=1)
    with pytest.raises(ValueError, match="'decomposed_layers' > 1"):
        KuramotoConv(8, decomposed_layers=2)

    # The default aggregation and node_dim can also be passed explicitly:
    assert KuramotoConv(8, aggr='add').aggr == 'add'
    assert KuramotoConv(8, aggr='sum').aggr == 'sum'
    assert KuramotoConv(8, node_dim=0).node_dim == 0

    x, edge_index = get_graph()
    conv = KuramotoConv(8)
    with pytest.raises(ValueError, match=r"'batch' must have shape \[6\]"):
        conv(x, edge_index, batch=torch.zeros(5, dtype=torch.long))
    with pytest.raises(ValueError, match=r"'batch' must have shape \[6\]"):
        conv(x, edge_index, batch=torch.zeros(7, dtype=torch.long))
    with pytest.raises(ValueError, match=r"'batch' must have shape \[6\]"):
        conv(x, edge_index, batch=torch.zeros(6, 1, dtype=torch.long))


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


@pytest.mark.parametrize('mean_field', [False, True])
@pytest.mark.parametrize('attention', [True, False])
def test_kuramoto_conv_sparse_gradients(attention, mean_field):
    # Gradients agree for all input formats. For `torch.sparse` inputs, this
    # requires a new sparse matrix per solver stage on PyTorch builds without
    # MKL (*e.g.*, on Apple silicon), which cannot accumulate the sparse
    # gradients of a sparse matrix that is used multiple times:
    x, edge_index = get_graph()
    conv = KuramotoConv(8, time=1.0, method='rk4', step_size=0.25, heads=2,
                        attention=attention, mean_field=mean_field)

    layouts = [None, torch.sparse_csr, torch.sparse_coo]
    if torch_geometric.typing.WITH_TORCH_SPARSE:
        layouts.append('sparse_tensor')

    grads = []
    for layout in layouts:
        x_ = x.clone().requires_grad_()
        edge_weight = torch.linspace(0.5, 1.5, edge_index.size(1))
        edge_weight.requires_grad_()
        value = None if attention else edge_weight
        index_t = edge_index.flip([0])

        if layout is None:
            adj, weight = edge_index, value
        elif layout == 'sparse_tensor':
            adj = SparseTensor.from_edge_index(index_t, value, (6, 6))
            weight = None
        elif layout == torch.sparse_csr:
            adj, weight = to_torch_csr_tensor(index_t, value, (6, 6)), None
        else:
            adj, weight = to_torch_coo_tensor(index_t, value, (6, 6)), None
        out = conv(x_, adj, weight)

        inputs = [x_] + list(conv.parameters())
        if not attention:
            inputs.append(edge_weight)
        grads.append(torch.autograd.grad(out.sin().sum(), inputs))

    for grad in grads[1:]:
        for actual, expected in zip(grad, grads[0]):
            assert torch.allclose(actual, expected, atol=1e-5)


@onlyLinux
@onlyFullTest
@withPackage('torch>=2.1.0')
def test_compile_kuramoto_conv():
    x, edge_index = get_graph()
    conv = KuramotoConv(8, time=2.0, step_size=0.5, heads=2)

    out = torch.compile(conv)(x, edge_index)
    assert torch.allclose(conv(x, edge_index), out, atol=1e-6)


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
