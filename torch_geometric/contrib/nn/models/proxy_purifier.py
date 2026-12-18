"""Hierarchical Proxy-Purifier from Chen et al. (ACL 2026).

Reference: https://aclanthology.org/2026.acl-long.1398/
Equations (2)-(3) and Appendix C describe the projection and refinement.
"""

import math

import torch
from torch import Tensor, nn


class ProxyPurifier(nn.Module):
    r"""Proxy-Purifier module of the Hierarchical Proxy-Purifier model from
    `"Compressing LLM Knowledge into Graph Representations for
    Text-attributed Graphs Learning"
    <https://aclanthology.org/2026.acl-long.1398>`_.

    Projects graph embeddings into the LLM text space and refines them
    residually:

    .. math::
        \mathbf{h}_i &= \mathbf{W}_{\textrm{proxy}} \mathbf{z}_i + \mathbf{b}

        \mathbf{p}_i &= \mathbf{h}_i + \boldsymbol{\alpha} \odot
        \textrm{MLP}\left( [\mathbf{z}_i \,\|\, \mathbf{h}_i] \right)

    where :math:`\mathbf{z}_i` are GNN embeddings, the purifier MLP is
    Linear :math:`\to` ReLU :math:`\to` Dropout :math:`\to` Linear with no
    extra normalization, and :math:`\boldsymbol{\alpha}` is a learnable
    per-feature residual scale. Text embeddings are training targets, not
    forward inputs: pass the output :math:`\mathbf{p}_i` together with the
    LLM embeddings :math:`\mathbf{t}_i` to
    :class:`~torch_geometric.contrib.nn.models.KnowledgeCompressionLoss`.

    It is used in two stages: in stage 1, train it with
    :class:`~torch_geometric.contrib.nn.models.KnowledgeCompressionLoss` to map
    frozen GNN embeddings :math:`\mathbf{z}_i` onto cached text embeddings
    :math:`\mathbf{t}_i`; in stage 2, train a task head on its output
    :math:`\mathbf{p}_i`, which requires no text at inference time.

    Arguments:
        graph_dim (int): Dimension of each input GNN embedding.
        text_dim (int): Dimension of each output (and target LLM) embedding.
        hidden_dim (int, optional): Purifier hidden width. Appendix C uses
            ``512``. (default: ``512``)
        dropout (float, optional): Hidden dropout probability. Appendix C
            uses ``0.1``. (default: ``0.1``)
        residual_scale_init (float, optional): Initial value of each learnable
            residual scale component (an implementation choice).
            (default: ``1.0``)

    Example:
        >>> model = ProxyPurifier(graph_dim=128, text_dim=768)
        >>> model(torch.randn(8, 128)).shape
        torch.Size([8, 768])
    """
    def __init__(
        self,
        graph_dim: int,
        text_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        residual_scale_init: float = 1.0,
    ) -> None:
        super().__init__()
        for name, value in (
            ("graph_dim", graph_dim),
            ("text_dim", text_dim),
            ("hidden_dim", hidden_dim),
        ):
            if isinstance(value,
                          bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer, received {value!r}")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(
                f"dropout must be between 0 and 1, received {dropout}")
        if not math.isfinite(residual_scale_init):
            raise ValueError("residual_scale_init must be finite, "
                             f"received {residual_scale_init}")

        self.graph_dim = graph_dim
        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.proxy = nn.Linear(graph_dim, text_dim)
        self.purifier = nn.Sequential(
            nn.Linear(graph_dim + text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, text_dim),
        )
        self.residual_scale = nn.Parameter(
            torch.full((text_dim, ), float(residual_scale_init)))

    def forward(self, z: Tensor) -> Tensor:
        r"""Computes the purified graph representations.

        Arguments:
            z (torch.Tensor): GNN embeddings :math:`\mathbf{z}_i`. Shape
                :obj:`[..., graph_dim]`, typically
                :obj:`[num_nodes, graph_dim]`.

        Returns:
            The purified embeddings :math:`\mathbf{p}_i` of shape
            :obj:`[..., text_dim]`. Gradients flow through both branches into
            :obj:`z`. Freeze the GNN when you start from a pretrained
            encoder, as in the paper: :obj:`z` can then be computed once and
            cached, and stage 1 only fits the purifier. Train the GNN jointly
            only if you have no pretrained encoder, and in that case add a
            task loss, or the GNN learns nothing but to imitate the text.
        """
        if z.dim() < 1 or z.size(-1) != self.graph_dim:
            raise ValueError(
                f"z must be a tensor of shape [..., {self.graph_dim}], "
                f"received {list(z.size())}")
        proxy = self.proxy(z)
        residual = self.purifier(torch.cat((z, proxy), dim=-1))
        return proxy + self.residual_scale * residual

    def extra_repr(self) -> str:
        # extra_repr (not __repr__) keeps the submodule listing in the output.
        return (f"graph_dim={self.graph_dim}, text_dim={self.text_dim}, "
                f"hidden_dim={self.hidden_dim}, dropout={self.dropout}")
