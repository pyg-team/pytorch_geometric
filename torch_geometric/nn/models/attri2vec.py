import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Embedding, Linear
from torch.utils.data import DataLoader

from torch_geometric.index import index2ptr
from torch_geometric.typing import WITH_PYG_LIB
from torch_geometric.utils import sort_edge_index
from torch_geometric.utils.num_nodes import maybe_num_nodes


def _random_walk_uniform(
    rowptr: Tensor,
    col: Tensor,
    start: Tensor,
    walk_length: int,
) -> Tensor:
    r"""Samples uniform random walks on a CSR graph without ``pyg-lib``."""
    cur = start.detach().to(device='cpu', dtype=torch.long)
    walks = [cur]
    rowcount = rowptr[1:] - rowptr[:-1]
    for _ in range(walk_length):
        deg = rowcount[cur]
        has_nbr = deg > 0
        nxt = cur.clone()
        if has_nbr.any():
            active_deg = deg[has_nbr]
            active_ptr = rowptr[cur[has_nbr]]
            offset = (torch.rand(active_deg.size(0)) *
                      active_deg.to(torch.float)).to(torch.long)
            offset = torch.minimum(offset, active_deg - 1)
            nxt[has_nbr] = col[active_ptr + offset]
        cur = nxt
        walks.append(cur)
    return torch.stack(walks, dim=-1)


class Attri2Vec(torch.nn.Module):
    r"""The Attri2Vec model from the `"Attributed Network Embedding via
    Subspace Discovery" <https://arxiv.org/abs/1901.04095>`_ paper.

    Learns inductive node embeddings by mapping node attributes into a latent
    subspace guided by random-walk context pairs and negative sampling. Unlike
    :class:`~torch_geometric.nn.models.Node2Vec`, target node embeddings are
    computed from node features via a linear or non-linear transformation
    rather than a lookup table, enabling out-of-sample inference for unseen
    nodes.

    Args:
        edge_index (torch.Tensor): The edge indices.
        in_channels (int): The size of each input node feature vector.
        embedding_dim (int): The size of each output embedding vector. Must be
            even when :obj:`activation='kernel'`.
        walk_length (int): The walk length.
        context_size (int): The actual context size considered for positive
            samples. This parameter increases the effective sampling rate by
            reusing samples across different source nodes.
        walks_per_node (int, optional): The number of walks to sample for each
            node. (default: :obj:`1`)
        p (float, optional): Likelihood of immediately revisiting a node in the
            walk. Values other than :obj:`1.0` require :obj:`pyg-lib>=0.6.0`.
            (default: :obj:`1.0`)
        q (float, optional): Control parameter to interpolate between
            breadth-first and depth-first strategies. Values other than
            :obj:`1.0` require :obj:`pyg-lib>=0.6.0`. (default: :obj:`1.0`)
        num_negative_samples (int, optional): The number of negative samples to
            use for each positive sample. (default: :obj:`1`)
        num_nodes (int, optional): The number of nodes. (default: :obj:`None`)
        activation (str, optional): Attribute mapping transformation from
            :obj:`['linear', 'relu', 'kernel', 'sigmoid']`.
            (default: :obj:`'linear'`)
        bias (bool, optional): If set to :obj:`True`, adds a learnable bias to
            the attribute transformation layer. (default: :obj:`False`)
        normalize (str, optional): Optional embedding normalization
            (:obj:`None` or :obj:`'l2'`). (default: :obj:`None`)
        sparse (bool, optional): If set to :obj:`True`, gradients w.r.t. the
            context embedding matrix will be sparse. (default: :obj:`False`)
    """
    _VALID_ACTIVATIONS = ('linear', 'relu', 'kernel', 'sigmoid')

    def __init__(
        self,
        edge_index: Tensor,
        in_channels: int,
        embedding_dim: int,
        walk_length: int,
        context_size: int,
        walks_per_node: int = 1,
        p: float = 1.0,
        q: float = 1.0,
        num_negative_samples: int = 1,
        num_nodes: Optional[int] = None,
        activation: str = 'linear',
        bias: bool = False,
        normalize: Optional[str] = None,
        sparse: bool = False,
    ):
        super().__init__()

        if activation not in self._VALID_ACTIVATIONS:
            raise ValueError(
                f"Invalid 'activation' ({activation}). Expected one of "
                f"{self._VALID_ACTIVATIONS}.")
        if activation == 'kernel' and embedding_dim % 2 != 0:
            raise ValueError(
                "'embedding_dim' must be even when activation='kernel'.")
        if normalize not in (None, 'l2'):
            raise ValueError(
                f"Invalid 'normalize' ({normalize}). Expected None or 'l2'.")

        if WITH_PYG_LIB:
            self.random_walk_fn = torch.ops.pyg.random_walk
        elif p == 1.0 and q == 1.0:
            self.random_walk_fn = None
        else:
            raise ImportError(
                f"'{self.__class__.__name__}' with p != 1 or q != 1 "
                f"requires 'pyg-lib>=0.6.0'")

        assert walk_length >= context_size

        self.num_nodes = maybe_num_nodes(edge_index, num_nodes)
        row, col = sort_edge_index(edge_index, num_nodes=self.num_nodes).cpu()
        self.rowptr, self.col = index2ptr(row, self.num_nodes), col

        self.EPS = 1e-15
        self.in_channels = in_channels
        self.embedding_dim = embedding_dim
        self.walk_length = walk_length - 1
        self.context_size = context_size
        self.walks_per_node = walks_per_node
        self.p = p
        self.q = q
        self.num_negative_samples = num_negative_samples
        self.activation = activation
        self.normalize = normalize

        if activation == 'kernel':
            out_dim = embedding_dim // 2
        else:
            out_dim = embedding_dim
        self.lin = Linear(in_channels, out_dim, bias=bias)
        self.context_embedding = Embedding(self.num_nodes, embedding_dim,
                                           sparse=sparse)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        r"""Resets all learnable parameters of the module.

        Following Algorithm 1 of the paper, the attribute mapping weights are
        randomly initialized while the context embeddings are initialized to
        zero.
        """
        self.lin.reset_parameters()
        torch.nn.init.zeros_(self.context_embedding.weight)

    def forward(self, x: Tensor, batch: Optional[Tensor] = None) -> Tensor:
        r"""Computes attribute-projected embeddings for nodes in :obj:`batch`
        (or all rows in :obj:`x` when :obj:`batch` is :obj:`None`).
        """
        if batch is not None:
            x = x[batch]
        z = self.lin(x)
        if self.activation == 'relu':
            z = F.relu(z)
        elif self.activation == 'sigmoid':
            z = torch.sigmoid(z)
        elif self.activation == 'kernel':
            scale = 1.0 / math.sqrt(self.in_channels)
            z = scale * torch.cat([torch.cos(z), torch.sin(z)], dim=-1)
        if self.normalize == 'l2':
            z = F.normalize(z, p=2, dim=-1)
        return z

    def loader(self, **kwargs) -> DataLoader:
        r"""Returns a data loader yielding positive and negative walks."""
        return DataLoader(range(self.num_nodes), collate_fn=self.sample,
                          **kwargs)

    def pos_sample(self, batch: Tensor) -> Tensor:
        r"""Samples positive random-walk context windows for :obj:`batch`."""
        batch = batch.repeat(self.walks_per_node)
        if self.random_walk_fn is not None:
            rw = self.random_walk_fn(self.rowptr, self.col, batch,
                                     self.walk_length, self.p, self.q)
            if not isinstance(rw, Tensor):
                rw = rw[0]
        else:
            rw = _random_walk_uniform(self.rowptr, self.col, batch,
                                      self.walk_length)

        walks = []
        num_walks_per_rw = 1 + self.walk_length + 1 - self.context_size
        for j in range(num_walks_per_rw):
            walks.append(rw[:, j:j + self.context_size])
        return torch.cat(walks, dim=0)

    def neg_sample(self, batch: Tensor) -> Tensor:
        r"""Samples negative random-walk context windows for :obj:`batch`."""
        batch = batch.repeat(self.walks_per_node * self.num_negative_samples)

        rw = torch.randint(self.num_nodes, (batch.size(0), self.walk_length),
                           dtype=batch.dtype, device=batch.device)
        rw = torch.cat([batch.view(-1, 1), rw], dim=-1)

        walks = []
        num_walks_per_rw = 1 + self.walk_length + 1 - self.context_size
        for j in range(num_walks_per_rw):
            walks.append(rw[:, j:j + self.context_size])
        return torch.cat(walks, dim=0)

    def sample(self, batch: Union[List[int], Tensor]) -> Tuple[Tensor, Tensor]:
        r"""Samples paired positive and negative walks for :obj:`batch`."""
        if not isinstance(batch, Tensor):
            batch = torch.tensor(batch)
        return self.pos_sample(batch), self.neg_sample(batch)

    def loss(self, pos_rw: Tensor, neg_rw: Tensor, x: Tensor) -> Tensor:
        r"""Computes the negative-sampling loss from Eq. (15) of the paper."""
        # Positive loss.
        start, rest = pos_rw[:, 0], pos_rw[:, 1:].contiguous()
        h_start = self(x, start).view(pos_rw.size(0), 1, self.embedding_dim)
        h_rest = self.context_embedding(rest.view(-1)).view(
            pos_rw.size(0), -1, self.embedding_dim)
        out = (h_start * h_rest).sum(dim=-1).view(-1)
        pos_loss = -torch.log(torch.sigmoid(out) + self.EPS).mean()

        # Negative loss.
        start, rest = neg_rw[:, 0], neg_rw[:, 1:].contiguous()
        h_start = self(x, start).view(neg_rw.size(0), 1, self.embedding_dim)
        h_rest = self.context_embedding(rest.view(-1)).view(
            neg_rw.size(0), -1, self.embedding_dim)
        out = (h_start * h_rest).sum(dim=-1).view(-1)
        neg_loss = -torch.log(1 - torch.sigmoid(out) + self.EPS).mean()

        return pos_loss + neg_loss

    def test(
        self,
        train_z: Tensor,
        train_y: Tensor,
        test_z: Tensor,
        test_y: Tensor,
        solver: str = 'lbfgs',
        *args,
        **kwargs,
    ) -> float:
        r"""Evaluates latent space quality via a logistic regression downstream
        task.
        """
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(*args, solver=solver,
                                 **kwargs).fit(train_z.detach().cpu().numpy(),
                                               train_y.detach().cpu().numpy())
        return clf.score(test_z.detach().cpu().numpy(),
                         test_y.detach().cpu().numpy())

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.num_nodes}, '
                f'{self.in_channels}, {self.embedding_dim})')
