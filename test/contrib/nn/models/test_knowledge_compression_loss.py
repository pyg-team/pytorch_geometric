import math
import warnings

import pytest
import torch

from torch_geometric.contrib.nn import KnowledgeCompressionLoss


def make_inputs(num_nodes=64, dim=16, seed=0, dtype=torch.float64):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    p = torch.randn(num_nodes, dim, generator=gen, dtype=dtype)
    # Shift and scale t for a different distribution.
    t = torch.randn(num_nodes, dim, generator=gen, dtype=dtype) * 0.5 + 1.0
    return p, t


def test_repr():
    loss = KnowledgeCompressionLoss()
    assert repr(loss) == (
        f"KnowledgeCompressionLoss(lambda_kl={loss.lambda_kl}, "
        f"eps={loss.eps})")


def test_perfect_alignment():
    # Perfect alignment (p == t) should give zero loss.
    loss = KnowledgeCompressionLoss()
    _, t = make_inputs()
    p = t.clone()
    output = loss(p, t)
    assert torch.allclose(output, torch.tensor(0.0, dtype=p.dtype))
    assert output.item() == pytest.approx(0.0, abs=1e-9)


def test_instance_loss_matches_eq4():
    p, t = make_inputs(num_nodes=32, dim=8)
    loss = KnowledgeCompressionLoss()
    instance_loss = loss.instance_loss(p, t)
    # Manually compute the instance loss as per Equation (4).
    expected = torch.stack([
        torch.linalg.vector_norm(p[i] - t[i])**2 for i in range(p.size(0))
    ]).mean()
    assert instance_loss.item() == pytest.approx(expected.item(), rel=1e-12)

    element_wise_mse = torch.nn.functional.mse_loss(p, t)
    assert instance_loss.item() == pytest.approx(8 * element_wise_mse.item(),
                                                 rel=1e-12)


def test_kl_matches_torch_distributions():
    p, t = make_inputs(num_nodes=256, dim=12)
    eps = 1e-6
    loss = KnowledgeCompressionLoss(eps=eps)
    kl_loss = loss.kl_loss(p, t)
    distribution_g = torch.distributions.Normal(
        p.mean(0), (p.var(0, correction=0) + eps).sqrt())
    distribution_t = torch.distributions.Normal(
        t.mean(0), (t.var(0, correction=0) + eps).sqrt())
    kl_div = torch.distributions.kl_divergence(distribution_g,
                                               distribution_t).sum()
    assert kl_loss.item() == pytest.approx(kl_div.item(), rel=1e-10)


def test_kl_direction():
    # KL is asymmetric and the paper specifies KL(N_g || N_t). Verify the
    # forward (graph -> LLM) direction; the reverse should differ in magnitude.
    gen = torch.Generator().manual_seed(1)
    p = 0.01 * torch.randn(512, 4, generator=gen, dtype=torch.float64)
    t = 10.0 * torch.randn(512, 4, generator=gen, dtype=torch.float64)
    loss = KnowledgeCompressionLoss()
    forward_kl_loss = loss.kl_loss(p, t)
    reverse_kl_loss = loss.kl_loss(t, p)
    assert forward_kl_loss.item() != pytest.approx(reverse_kl_loss.item(),
                                                   rel=0.5)

    eps = loss.eps
    mu_g = p.mean(0)
    var_g = p.var(0, correction=0) + eps
    mu_t = t.mean(0)
    var_t = t.var(0, correction=0) + eps
    expected = 0.5 * (var_t.log() - var_g.log() +
                      (var_g + (mu_g - mu_t)**2) / var_t - 1).sum()
    assert forward_kl_loss.item() == pytest.approx(expected.item(), rel=1e-12)


def test_total_is_weighted_sum_eq6():
    p, t = make_inputs()
    for lam in (1e-3, 0.5, 2.0):
        loss = KnowledgeCompressionLoss(lambda_kl=lam)
        total, inst, kl = loss(p, t, return_parts=True)
        assert total.item() == pytest.approx(inst.item() + lam * kl.item(),
                                             rel=1e-12)


def test_default_lambda_is_paper_value():
    # Appendix C fixes the KL weight to 1e-3.
    assert KnowledgeCompressionLoss().lambda_kl == pytest.approx(1e-3)


def test_lambda_zero_disables_regularizer():
    p, t = make_inputs()
    loss = KnowledgeCompressionLoss(lambda_kl=0.0)
    total, inst, kl = loss(p, t, return_parts=True)
    assert total.item() == pytest.approx(inst.item(), rel=1e-12)
    assert kl.item() == 0.0


def test_alignment_index_restricts_both_terms():
    # Passing `index` must be equivalent to slicing p and t beforehand, for
    # both the instance term and the moment estimation.
    p, t = make_inputs(num_nodes=100)
    index = torch.arange(0, 100, 3)
    loss = KnowledgeCompressionLoss(lambda_kl=1.0)

    via_index = loss(p, t, index=index, return_parts=True)
    via_slice = loss(p[index], t[index], return_parts=True)
    for a, b in zip(via_index, via_slice):
        assert a.item() == pytest.approx(b.item(), rel=1e-12)

    # A proper subset must differ from the full set.
    assert loss(p, t).item() != pytest.approx(
        loss(p, t, index=index).item(), rel=1e-6)


def test_boolean_mask_index():
    p, t = make_inputs(num_nodes=50)
    mask = torch.zeros(50, dtype=torch.bool)
    mask[::2] = True
    loss = KnowledgeCompressionLoss()
    assert loss(p, t, index=mask).item() == pytest.approx(
        loss(p[mask], t[mask]).item(), rel=1e-12)


def test_numerical_safety_zero_var():
    # Constant embeddings have zero empirical variance in every dimension;
    # eps keeps the log and division finite.
    p = torch.ones(10, 4)
    t = torch.full((10, 4), 2.0)
    loss = KnowledgeCompressionLoss()
    assert torch.isfinite(loss(p, t))
    # Single-sample pool.
    assert torch.isfinite(loss(p[:1], t[:1]))


def test_gradients_flow_to_purified_embeddings():
    p, t = make_inputs(dtype=torch.float32)
    p.requires_grad_(True)
    loss = KnowledgeCompressionLoss(lambda_kl=1.0)
    loss(p, t).backward()
    assert p.grad is not None
    assert torch.isfinite(p.grad).all()
    assert p.grad.abs().sum() > 0


def test_gradcheck_closed_form():
    p, t = make_inputs(num_nodes=32, dim=5)
    p.requires_grad_(True)
    loss = KnowledgeCompressionLoss(lambda_kl=1.0)
    assert torch.autograd.gradcheck(lambda x: loss(x, t), (p, ))


def test_identical_distrib_diff_instances():
    # A permutation of t has identical empirical moments but non-zero instance
    # distance, so KL ~ 0 while the instance term > 0. This separates global
    # structure from instance correspondence.
    _, t = make_inputs(num_nodes=128)
    perm = torch.randperm(128, generator=torch.Generator().manual_seed(2))
    p = t[perm]
    loss = KnowledgeCompressionLoss(lambda_kl=1.0)
    _, inst, kl = loss(p, t, return_parts=True)
    assert kl.item() == pytest.approx(0.0, abs=1e-9)
    assert inst.item() > 1.0


def test_kl_known_value_univariate():
    # Analytic sanity check on the 1D case with controlled moments:
    # p ~ N(0, 1), t ~ N(1, 4), so KL = 0.5 * (log(4) + (1 + 1) / 4 - 1).
    n = 100000
    gen = torch.Generator().manual_seed(3)
    p = torch.randn(n, 1, generator=gen, dtype=torch.float64)
    t = 2.0 * torch.randn(n, 1, generator=gen, dtype=torch.float64) + 1.0
    loss = KnowledgeCompressionLoss()
    expected = 0.5 * math.log(4.0) - 0.25
    assert loss.kl_loss(p, t).item() == pytest.approx(expected, rel=1e-2)


def test_input_validation():
    loss = KnowledgeCompressionLoss()
    with pytest.raises(ValueError, match="2-dimensional"):
        loss(torch.randn(8), torch.randn(8))
    with pytest.raises(ValueError, match="same shape"):
        loss(torch.randn(8, 4), torch.randn(8, 5))
    with pytest.raises(ValueError, match="empty"):
        loss(torch.randn(8, 4), torch.randn(8, 4),
             index=torch.tensor([], dtype=torch.long))
    with pytest.raises(ValueError, match="lambda_kl"):
        KnowledgeCompressionLoss(lambda_kl=-1.0)
    with pytest.raises(ValueError, match="eps"):
        KnowledgeCompressionLoss(eps=0.0)


def test_small_pool_warning():
    loss = KnowledgeCompressionLoss()
    p, t = make_inputs(num_nodes=64, dim=4)
    with pytest.warns(UserWarning, match="only 31 nodes"):
        loss(p, t, index=torch.arange(31))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss(p, t, index=torch.arange(32))
        KnowledgeCompressionLoss(lambda_kl=0.0)(p, t, index=torch.arange(1))
