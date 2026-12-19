"""Knowledge Compression loss from Chen et al. (ACL 2026).

Reference: https://aclanthology.org/2026.acl-long.1398/
Equations (4)-(6) and (10)-(11) describe the instance-level and
distribution-level alignment terms.
"""

import warnings
from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn


class KnowledgeCompressionLoss(nn.Module):
    r"""Knowledge Compression objective of the Proxy-Purifier model
    from `"Compressing LLM Knowledge into Graph Representations for
    Text-attributed Graphs Learning"
    <https://aclanthology.org/2026.acl-long.1398>`_.

    .. math::
        \mathcal{L}_{\textrm{align}} =
        \underbrace{\frac{1}{|A|} \sum_{i \in A}
        \| \mathbf{p}_i - \mathbf{t}_i \|_2^2}_{\mathcal{L}_{\textrm{inst}}}
        + \lambda_{\textrm{KL}} \cdot D_{\textrm{KL}}\!\left(
        \mathcal{N}(\boldsymbol{\mu}_g, \boldsymbol{\sigma}_g^2) \,\|\,
        \mathcal{N}(\boldsymbol{\mu}_t, \boldsymbol{\sigma}_t^2) \right)

    where :math:`\mathbf{p}_i` are purified graph representations (e.g. the
    output of :class:`~torch_geometric.contrib.nn.models.ProxyPurifier`),
    :math:`\mathbf{t}_i` are
    the frozen LLM text embeddings, and the diagonal Gaussian moments are
    estimated empirically over the alignment pool.

    .. note::
        The instance term sums squared errors over feature dimensions and
        averages over nodes, so it equals
        :obj:`text_dim * F.mse_loss(p[index], t[index])`. Expect loss values
        roughly :obj:`text_dim` times larger than :obj:`F.mse_loss` would
        give, and scale learning rates or loss weights accordingly.

    Arguments:
        lambda_kl (float, optional): Weight of the distribution-level KL
            regularizer. Setting it to ``0.0`` recovers the pure instance-level
            objective (the Proxy + Purifier ablation in Table 4 of the paper).
            Appendix C uses ``1e-3``. (default: ``1e-3``)
        eps (float, optional): Small constant added to both empirical
            variances to avoid division by zero. (default: ``1e-6``)

    Example:
        >>> loss_fn = KnowledgeCompressionLoss()
        >>> p, t = torch.randn(256, 768), torch.randn(256, 768)
        >>> loss_fn(p, t).shape
        torch.Size([])
        >>> # Align only nodes that have text; p and t stay full-size.
        >>> train_mask = torch.arange(256) < 160
        >>> loss_fn(p, t, index=train_mask).shape
        torch.Size([])
    """
    def __init__(self, lambda_kl: float = 1e-3, eps: float = 1e-6) -> None:
        super().__init__()
        if lambda_kl < 0:
            raise ValueError(
                f"lambda_kl must be non-negative, received {lambda_kl}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, received {eps}")
        self.lambda_kl = lambda_kl
        self.eps = eps

    def instance_loss(self, p: Tensor, t: Tensor) -> Tensor:
        r"""Instance-level alignment constraint from Equation (4): squared
        Euclidean distance per node, averaged over nodes.

        This differs from :func:`torch.nn.functional.mse_loss`, which averages
        over all elements rather than over nodes.
        """
        return (p - t).pow(2).sum(dim=-1).mean()

    def kl_loss(self, p: Tensor, t: Tensor) -> Tensor:
        r"""Distribution-level regularization from Equations (10)-(11).

        Closed-form KL divergence between diagonal Gaussians fit to the
        empirical moments of :obj:`p` (graph side) and :obj:`t` (LLM side),
        in the direction
        :math:`D_{\textrm{KL}}(\mathcal{N}_g \,\|\, \mathcal{N}_t)`.
        """
        # Population (biased) variance follows the moment-matching
        # interpretation; with a single sample it degenerates to 0 and is
        # kept finite by eps.
        mu_g = p.mean(dim=0)
        sigma_g = p.var(dim=0, correction=0) + self.eps
        mu_t = t.mean(dim=0)
        sigma_t = t.var(dim=0, correction=0) + self.eps

        kl_div = 0.5 * (sigma_t.log() - sigma_g.log() +
                        (sigma_g +
                         (mu_g - mu_t).pow(2)) / sigma_t - 1.0).sum()
        return kl_div

    def forward(
        self,
        p: Tensor,
        t: Tensor,
        index: Optional[Tensor] = None,
        return_parts: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor, Tensor]]:
        r"""Computes the stage 1 alignment objective.

        Arguments:
            p (torch.Tensor): Purified graph representations
                :math:`\mathbf{p}_i \in \mathbb{R}^{d_t}`, e.g. the output of
                :class:`~torch_geometric.contrib.nn.models.ProxyPurifier`.
                Shape :obj:`[num_nodes, text_dim]`.
            t (torch.Tensor): LLM text embeddings
                :math:`\mathbf{t}_i \in \mathbb{R}^{d_t}`. Shape
                :obj:`[num_nodes, text_dim]`. These act as fixed supervision
                targets, so detach them if they carry gradients you do not
                want to backpropagate through. Both terms depend on the scale
                of :obj:`t`, and the purifier learns to match that scale.
                L2-normalize :obj:`t` (:obj:`F.normalize(t, dim=-1)`) when it
                comes from an encoder meant for cosine similarity (e.g.
                sentence-transformers) or when its norms are large or vary
                across nodes (e.g. pooled LLM hidden states). Keep it
                unnormalized only if its scale carries meaning and its norms
                are already close to 1.
            index (torch.Tensor, optional): Indices or boolean mask of the
                alignment set :math:`A` (also used as the moment-estimation
                pool :math:`S`). The KL term estimates per-dimension means and
                variances over this set, so use at least 128 nodes per call
                (full batch, or large mini-batches). With fewer than 32 nodes
                the variance estimates collapse toward :obj:`eps` and the
                total loss explodes: with a single node it can be hundreds of
                times its full-batch value. (default: :obj:`None`)
            return_parts (bool, optional): If set to :obj:`True`, also returns
                the two unweighted components
                :math:`(\mathcal{L}_{\textrm{inst}}, D_{\textrm{KL}})`.
                (default: :obj:`False`)

        Returns:
            The total loss, or a tuple ``(total, instance, kl)`` if
            :obj:`return_parts` is :obj:`True`.
        """
        if p.dim() != 2 or t.dim() != 2:
            raise ValueError(
                f"Both p and t must be 2-dimensional tensors of shape "
                f"[num_nodes, text_dim], received {list(p.size())} and "
                f"{list(t.size())}")
        if p.size() != t.size():
            raise ValueError(
                f"p and t must have the same shape, received purified "
                f"embeddings {list(p.size())} and text embeddings "
                f"{list(t.size())}")
        if index is not None:
            p = p[index]
            t = t[index]
        if p.size(0) == 0:
            raise ValueError("The alignment set cannot be empty")

        if self.lambda_kl > 0 and p.size(0) < 32:
            warnings.warn(
                f"The alignment set has only {p.size(0)} nodes. The KL term "
                f"needs at least 32 (128 recommended) to estimate variances, "
                f"so the loss will be dominated by noise. Use larger batches "
                f"or set 'lambda_kl=0.0'.",
                stacklevel=2,
            )

        instance_loss = self.instance_loss(p, t)
        # Skip moment computation when the regularizer is disabled, so the
        # ablation path adds no overhead.
        if self.lambda_kl > 0:
            kl_loss = self.kl_loss(p, t)
        else:
            kl_loss = torch.zeros((), dtype=p.dtype, device=p.device)
        total_loss = instance_loss + self.lambda_kl * kl_loss

        if return_parts:
            return total_loss, instance_loss, kl_loss
        return total_loss

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}(lambda_kl={self.lambda_kl}, "
                f"eps={self.eps})")
