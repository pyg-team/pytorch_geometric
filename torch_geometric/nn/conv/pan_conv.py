from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.nn import Parameter

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.typing import Adj
from torch_geometric.utils import degree, is_torch_sparse_tensor, spmm
from torch_geometric.utils.sparse import set_sparse_value


class PANConv(MessagePassing):
    r"""The path integral based convolutional operator from the
    `"Path Integral Based Convolution and Pooling for Graph Neural Networks"
    <https://arxiv.org/abs/2006.16811>`_ paper.

    .. math::
        \mathbf{X}^{\prime} = \mathbf{M} \mathbf{X} \mathbf{W}

    where :math:`\mathbf{M}` denotes the normalized and learned maximal entropy
    transition (MET) matrix that includes neighbors up to :obj:`filter_size`
    hops:

    .. math::

        \mathbf{M} = \mathbf{Z}^{-1/2} \sum_{n=0}^L e^{-\frac{E(n)}{T}}
        \mathbf{A}^n \mathbf{Z}^{-1/2}

    Args:
        in_channels (int): Size of each input sample, or :obj:`-1` to derive
            the size from the first input(s) to the forward method.
        out_channels (int): Size of each output sample.
        filter_size (int): The filter size :math:`L`.
        **kwargs (optional): Additional arguments of
            :class:`torch_geometric.nn.conv.MessagePassing`.

    Shapes:
        - **input:**
          node features :math:`(|\mathcal{V}|, F_{in})`,
          edge indices :math:`(2, |\mathcal{E}|)`,
        - **output:** node features :math:`(|\mathcal{V}|, F_{out})` and
          the MET matrix :math:`(|\mathcal{V}|, |\mathcal{V}|)` as a
          sparse COO tensor
    """
    def __init__(self, in_channels: int, out_channels: int, filter_size: int,
                 **kwargs):

        kwargs.setdefault('aggr', 'add')
        super().__init__(**kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.filter_size = filter_size

        self.lin = Linear(in_channels, out_channels)
        self.weight = Parameter(torch.empty(filter_size + 1))

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        self.lin.reset_parameters()
        self.weight.data.fill_(0.5)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
    ) -> Tuple[Tensor, Tensor]:

        if is_torch_sparse_tensor(edge_index):
            adj_t = edge_index.to_sparse()
        else:
            # Keep the multiplicity of parallel edges when coalescing.
            adj_t = torch.sparse_coo_tensor(edge_index.flip([0]),
                                            x.new_ones(edge_index.size(1)),
                                            (x.size(0), x.size(0)))

        adj_t = self.panentropy(adj_t.coalesce(), dtype=x.dtype)
        row, col = adj_t.indices().unbind(0)
        deg = degree(row, adj_t.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.clamp_min_(1).pow_(-0.5)
        value = deg_inv_sqrt[row] * adj_t.values() * deg_inv_sqrt[col]
        M = set_sparse_value(adj_t, value)

        out = self.propagate(M, x=x, edge_weight=value)
        out = self.lin(out)
        return out, M

    def message(self, x_j: Tensor, edge_weight: Tensor) -> Tensor:
        return edge_weight.view(-1, 1) * x_j

    def message_and_aggregate(self, adj_t: Adj, x: Tensor) -> Tensor:
        if isinstance(adj_t, Tensor) and self.aggr in ['add', 'sum']:
            return torch.sparse.mm(adj_t, x)
        return spmm(adj_t, x, reduce=self.aggr)

    def panentropy(self, adj_t: Tensor,
                   dtype: Optional[torch.dtype] = None) -> Tensor:
        adj_t = adj_t.to(dtype=dtype)
        diag = torch.arange(adj_t.size(0), device=adj_t.device)
        # Each hop multiplies the previous term by its learned weight.
        # Apply the cumulative weights outside the sparse matrix products.
        coeff = self.weight.cumprod(dim=0)
        out = torch.sparse_coo_tensor(torch.stack([diag, diag]),
                                      coeff[0].expand(diag.numel()),
                                      adj_t.size(), dtype=dtype)

        power = adj_t
        for i in range(1, self.filter_size + 1):
            if i > 1:
                power = torch.sparse.mm(power, adj_t)
            out = out + power * coeff[i]

        return out.coalesce()

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, filter_size={self.filter_size})')
