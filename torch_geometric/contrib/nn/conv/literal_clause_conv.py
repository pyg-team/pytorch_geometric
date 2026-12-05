r"""Message passing on the literal-clause graph of a CNF formula.

Context: SAT-based cryptanalysis encodes a cipher's equations as a CNF
formula, typically by guessing part of the secret state and leaving a SAT
solver to refute or complete the guess (see
:mod:`torch_geometric.contrib.utils.cnf` for references). On such instances
the solver's branching order dominates its running time. RLAF (J. Tönshoff
and M. Grohe, `"Learning from Algorithm Feedback: One-Shot SAT Solver
Guidance with GNNs" <https://arxiv.org/abs/2505.16053>`_, ICLR 2026) runs a
GNN built from this layer once per formula and turns its per-variable
outputs into branching weights for the solver. Its experiments include
CNF instances from attacks on the HiTag2 stream cipher, which is used in
car immobilizer keys.

The layer is a variant of the NeuroSAT update (D. Selsam et al.,
`"Learning a SAT Solver from Single-Bit Supervision"
<https://arxiv.org/abs/1802.03685>`_, ICLR 2019) and does not depend on any
cryptographic structure: it applies to any CNF formula.
"""
from typing import Tuple, Union

import torch
from torch import Tensor
from torch.nn import Dropout, LayerNorm, Linear, Sequential, SiLU

from torch_geometric.nn.aggr import Aggregation
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import reset
from torch_geometric.typing import PairTensor


def _flip_literals(x: Tensor) -> Tensor:
    r"""Swaps every pair of rows :math:`(2i, 2i+1)` of :obj:`x`, *i.e.*, maps
    the embedding of each literal to the embedding of its negation, given the
    literal order of :meth:`torch_geometric.contrib.utils.from_cnf`.
    """
    if x.size(0) % 2 != 0:
        raise ValueError(f"Expected an even number of literals "
                         f"(got {x.size(0)})")
    return x.view(-1, 2, x.size(-1)).flip(1).reshape(x.size())


class LiteralClauseConv(MessagePassing):
    r"""The literal-clause message passing layer from the `"Learning from
    Algorithm Feedback: One-Shot SAT Solver Guidance with GNNs"
    <https://arxiv.org/abs/2505.16053>`_ paper, a variant of the NeuroSAT
    update from the `"Learning a SAT Solver from Single-Bit Supervision"
    <https://arxiv.org/abs/1802.03685>`_ paper.

    It operates on the bipartite literal-clause graph of a CNF formula (see
    :meth:`torch_geometric.contrib.utils.from_cnf`) and updates clauses and
    literals in two consecutive half-steps, each a residual update followed
    by layer normalization:

    .. math::
        \mathbf{h}_c &\leftarrow \mathrm{LN} \left( \mathbf{h}_c +
        \mathrm{MLP}_{\mathcal{C}} \left( \left[ \mathbf{h}_c \,\Vert\,
        \bigoplus_{\ell \in c} \mathbf{h}_{\ell} \right] \right) \right)

        \mathbf{h}_{\ell} &\leftarrow \mathrm{LN} \left( \mathbf{h}_{\ell} +
        \mathrm{MLP}_{\mathcal{L}} \left( \left[ \mathbf{h}_{\ell} \,\Vert\,
        \mathbf{h}_{\neg \ell} \,\Vert\, \bigoplus_{c \ni \ell}
        \mathbf{h}_c \right] \right) \right)

    where :math:`\bigoplus` is the aggregation scheme (:obj:`"mean"` by
    default) and :math:`\neg \ell` is the negation of literal :math:`\ell`.
    The literal update reads the clause embeddings already updated in the
    first half-step.
    Each :math:`\mathrm{MLP}` has two linear layers with a SiLU activation.

    Literals must be ordered so that literal :math:`2i` and literal
    :math:`2i+1` are negations of each other, as produced by
    :meth:`~torch_geometric.contrib.utils.from_cnf` and preserved by
    mini-batching.

    .. code-block:: python

        from torch_geometric.contrib.nn.conv import LiteralClauseConv
        from torch_geometric.contrib.utils import from_cnf

        data = from_cnf([[1, -2], [2, 3]])
        x_literal = torch.randn(data['literal'].num_nodes, 32)
        x_clause = torch.randn(data['clause'].num_nodes, 32)

        conv = LiteralClauseConv(32)
        edge_index = data['literal', 'in', 'clause'].edge_index
        x_literal, x_clause = conv(x_literal, x_clause, edge_index)

    Args:
        channels (int): Size of each literal and clause embedding.
        aggr (str or Aggregation, optional): The aggregation scheme to use,
            *e.g.*, :obj:`"mean"`, :obj:`"sum"` or :obj:`"max"`.
            It must return :obj:`channels` features per node, so a list of
            aggregations (multi-aggregation) is not supported.
            (default: :obj:`"mean"`)
        dropout (float, optional): Dropout probability inside the MLPs.
            (default: :obj:`0.`)
        **kwargs (optional): Additional arguments of
            :class:`torch_geometric.nn.conv.MessagePassing`.

    Shapes:
        - **input:**
          literal features :math:`(|\mathcal{L}|, F)`,
          clause features :math:`(|\mathcal{C}|, F)`,
          edge indices :math:`(2, |\mathcal{E}|)` from literals to clauses
        - **output:** updated literal features :math:`(|\mathcal{L}|, F)` and
          clause features :math:`(|\mathcal{C}|, F)`
    """
    def __init__(
        self,
        channels: int,
        aggr: Union[str, Aggregation] = 'mean',
        dropout: float = 0.,
        **kwargs,
    ):
        super().__init__(aggr=aggr, **kwargs)
        self.channels = channels

        self.clause_mlp = Sequential(
            Linear(2 * channels, channels),
            SiLU(),
            Dropout(dropout),
            Linear(channels, channels),
        )
        self.literal_mlp = Sequential(
            Linear(3 * channels, channels),
            SiLU(),
            Dropout(dropout),
            Linear(channels, channels),
        )
        self.clause_norm = LayerNorm(channels)
        self.literal_norm = LayerNorm(channels)

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        reset(self.clause_mlp)
        reset(self.literal_mlp)
        self.clause_norm.reset_parameters()
        self.literal_norm.reset_parameters()

    def forward(
        self,
        x_literal: Tensor,
        x_clause: Tensor,
        edge_index: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        r"""Runs the forward pass of the module.

        Args:
            x_literal (torch.Tensor): The literal embeddings.
            x_clause (torch.Tensor): The clause embeddings.
            edge_index (torch.Tensor): The literal-to-clause edge indices,
                *e.g.*, :obj:`data['literal', 'in', 'clause'].edge_index`.
        """
        num_literals, num_clauses = x_literal.size(0), x_clause.size(0)

        # Half-step 1: every clause reads its literals.
        x: PairTensor = (x_literal, x_clause)
        # propagate_type: (x: PairTensor)
        agg = self.propagate(edge_index, x=x, size=(num_literals, num_clauses))
        update = self.clause_mlp(torch.cat([x_clause, agg], dim=-1))
        x_clause = self.clause_norm(x_clause + update)

        # Half-step 2: every literal reads its (updated) clauses and its
        # negation.
        x = (x_clause, x_literal)
        agg = self.propagate(edge_index.flip([0]), x=x,
                             size=(num_clauses, num_literals))
        mlp_input = torch.cat(
            [x_literal, _flip_literals(x_literal), agg], dim=-1)
        x_literal = self.literal_norm(x_literal + self.literal_mlp(mlp_input))

        return x_literal, x_clause

    def message(self, x_j: Tensor) -> Tensor:
        return x_j

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.channels}, '
                f'aggr={self.aggr})')
