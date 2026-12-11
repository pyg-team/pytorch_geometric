import math
from typing import Any, Callable, Dict, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from torch_geometric.contrib.nn.conv import KuramotoConv
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import reset
from torch_geometric.nn.resolver import activation_resolver
from torch_geometric.typing import Adj, OptTensor


class KuramotoGNN(torch.nn.Module):
    r"""The KuramotoGNN model from the `"From Coupled Oscillators to Graph
    Neural Networks: Reducing Over-smoothing via a Kuramoto Model-based
    Approach" <https://arxiv.org/abs/2311.03260>`_ paper.

    A linear encoder maps node features to initial phases
    :math:`\mathbf{X}(0)`, which also serve as natural frequencies
    :math:`\boldsymbol{\Omega} = \mathbf{X}(0)` unless :obj:`omega` is passed
    to :meth:`forward`.
    The phases are then evolved by a single
    :class:`~torch_geometric.contrib.nn.conv.KuramotoConv` up to time
    :math:`T`, and decoded by a linear layer:

    .. math::
        \mathbf{X}(0) &= \mathbf{X} \mathbf{W}_{\textrm{in}} +
        \mathbf{b}_{\textrm{in}}

        \mathbf{X}(T) &= \textrm{KuramotoConv}(\mathbf{X}(0))

        \mathbf{Y} &= \sigma(\mathbf{X}(T)) \mathbf{W}_{\textrm{out}} +
        \mathbf{b}_{\textrm{out}}

    These equations omit dropout and clamping. The forward pass applies, in
    order: input dropout, the encoder, the optional clamping of
    :math:`\mathbf{X}(0)` to :math:`[0, \pi]`, the oscillator integration,
    the activation :math:`\sigma`, dropout, and the decoder.
    Each of the :obj:`hidden_channels` is a separate real-valued phase (see
    :class:`~torch_geometric.contrib.nn.conv.KuramotoConv`).

    .. code-block:: python

        import torch
        from torch_geometric.contrib.nn.models import KuramotoGNN

        x = torch.randn(4, 16)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
        model = KuramotoGNN(in_channels=16, hidden_channels=64,
                            out_channels=7, time=8.0, heads=8)
        logits = model(x, edge_index)  # [4, 7]

    See `examples/contrib/kuramoto_gnn.py
    <https://github.com/pyg-team/pytorch_geometric/blob/master/examples/
    contrib/kuramoto_gnn.py>`_ for a training script and a step-size
    convergence check, and
    :class:`~torch_geometric.contrib.nn.conv.KuramotoConv` for its main
    arguments and solver settings.

    .. note::

        **Released-code compatibility (advanced).** Only needed for
        comparisons with the authors' released implementation. The following
        matches its Cora configuration as closely as supported
        (:obj:`"dopri5"` requires :obj:`torchdiffeq`):

        .. code-block:: python

            model = KuramotoGNN(
                in_channels,
                hidden_channels=16,
                out_channels=num_classes,
                coupling=0.9,
                time=8.0,
                input_dropout=0.5,
                dropout=0.046878964627763316,
                clamp=True,
                heads=8,
                attention_channels=128,
                add_self_loops=True,
                mean_field=True,
                normalization='squareplus',
                normalize_over='source',
                detach_omega=True,
                method='dopri5',
                adjoint=False,
                solver_kwargs={
                    'rtol': 821.9773048827274e-9,
                    'atol': 821.9773048827274e-7,
                },
            )
            torch.nn.init.constant_(model.conv.lin_query.weight, 1e-5)
            torch.nn.init.constant_(model.conv.lin_key.weight, 1e-5)
            out = model(x, edge_index.flip(0))

        Only the query and key weights (not biases) are initialized to
        :math:`10^{-5}`, so attention starts out almost uniform. Passing
        :obj:`edge_index.flip(0)` matches the released code's aggregation
        direction, which is opposite to PyG's :obj:`source_to_target`
        (immaterial on undirected graphs). Its cosine-similarity and Pearson
        attention and its batch normalization (used in some of its dataset
        configurations) are not ported, and matching the configuration is not
        the same as reproducing its benchmark numbers.

    Args:
        in_channels (int): Size of each input sample, or :obj:`-1` to derive
            the size from the first input(s) to the forward method.
        hidden_channels (int): Number of oscillators per node (each hidden
            channel is one oscillator phase).
        out_channels (int): Size of each output sample.
        coupling (float, optional): The coupling strength :math:`K`, a fixed
            constant that needs to be finite. (default: :obj:`1.0`)
        time (float, optional): The finite integration time :math:`T > 0`.
            (default: :obj:`1.0`)
        input_dropout (float, optional): Dropout probability of the input
            features, in :math:`[0, 1]`. (default: :obj:`0.0`)
        dropout (float, optional): Dropout probability of the final oscillator
            states, in :math:`[0, 1]`. (default: :obj:`0.0`)
        act (str or Callable, optional): The non-linear activation function
            :math:`\sigma` applied to the final oscillator states. If set to
            :obj:`None`, no activation is applied. (default: :obj:`"relu"`)
        act_kwargs (Dict[str, Any], optional): Arguments passed to the
            respective activation function defined by :obj:`act`.
            (default: :obj:`None`)
        clamp (bool, optional): If set to :obj:`True`, will clamp the initial
            phases :math:`\mathbf{X}(0)` to :math:`[0, \pi]`, as in the
            official implementation. (default: :obj:`False`)
        **kwargs (optional): Additional arguments of
            :class:`~torch_geometric.contrib.nn.conv.KuramotoConv`, *e.g.*,
            :obj:`method`, :obj:`step_size`, :obj:`heads` or
            :obj:`mean_field`.

    Shapes:
        - **input:**
          node features :math:`(|\mathcal{V}|, F_{in})`,
          edge indices :math:`(2, |\mathcal{E}|)`
          or sparse matrix :math:`(|\mathcal{V}|, |\mathcal{V}|)`,
          edge weights :math:`(|\mathcal{E}|)` *(optional)*,
          batch indices :math:`(|\mathcal{V}|)` *(optional)*,
          natural frequencies :math:`(|\mathcal{V}|, F_{hidden})`
          *(optional)*
        - **output:** node features :math:`(|\mathcal{V}|, F_{out})`
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        coupling: float = 1.0,
        time: float = 1.0,
        input_dropout: float = 0.0,
        dropout: float = 0.0,
        act: Union[str, Callable, None] = 'relu',
        act_kwargs: Optional[Dict[str, Any]] = None,
        clamp: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        if in_channels != -1 and in_channels <= 0:
            raise ValueError(f"'in_channels' must be positive or -1 "
                             f"(got {in_channels})")
        if hidden_channels <= 0:
            raise ValueError(f"'hidden_channels' must be positive "
                             f"(got {hidden_channels})")
        if out_channels <= 0:
            raise ValueError(f"'out_channels' must be positive "
                             f"(got {out_channels})")
        if not 0.0 <= input_dropout <= 1.0:
            raise ValueError(f"'input_dropout' must be in [0, 1] "
                             f"(got {input_dropout})")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"'dropout' must be in [0, 1] (got {dropout})")

        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.input_dropout = input_dropout
        self.dropout = dropout
        self.clamp = clamp

        self.encoder = Linear(in_channels, hidden_channels)
        self.conv = KuramotoConv(hidden_channels, coupling=coupling, time=time,
                                 **kwargs)
        self.act = activation_resolver(act, **(act_kwargs or {}))
        self.decoder = Linear(hidden_channels, out_channels)

    @property
    def in_channels(self) -> int:
        r"""Size of each input sample."""
        return self.encoder.in_channels

    def reset_parameters(self) -> None:
        r"""Resets all learnable parameters of the module, including those
        of a learnable activation such as :class:`torch.nn.PReLU`.
        """
        self.encoder.reset_parameters()
        self.conv.reset_parameters()
        reset(self.act)
        self.decoder.reset_parameters()

    def forward(
        self,
        x: Tensor,
        edge_index: Adj,
        edge_weight: OptTensor = None,
        batch: OptTensor = None,
        *,
        omega: OptTensor = None,
    ) -> Tensor:
        r"""Maps node features to node-level outputs.

        Args:
            x (torch.Tensor): The input node features of shape
                :obj:`[num_nodes, in_channels]`.
            edge_index (torch.Tensor or SparseTensor): The edge indices of
                shape :obj:`[2, num_edges]`, or a sparse adjacency matrix of
                shape :obj:`[num_nodes, num_nodes]` in PyG's transposed layout
                (:obj:`adj_t[i, j]` is an edge from node :math:`j` to node
                :math:`i`).
            edge_weight (torch.Tensor, optional): The edge weights of shape
                :obj:`[num_edges]`. Only supported with :obj:`attention=False`,
                in which case they are used as coupling coefficients. Must be
                :obj:`None` for sparse adjacency matrices.
                (default: :obj:`None`)
            batch (torch.Tensor, optional): The graph of each node in a
                mini-batch, of shape :obj:`[num_nodes]`. Only affects
                :obj:`normalization="squareplus"`, shifting each graph's
                scores by its own maximum so attention coefficients do not
                depend on other graphs (see
                :class:`~torch_geometric.contrib.nn.conv.KuramotoConv` for
                mini-batch behavior with fixed-step vs. adaptive solvers). If
                :obj:`None`, all nodes form one graph as in the official
                implementation. (default: :obj:`None`)
            omega (torch.Tensor, optional): Keyword-only natural frequencies
                :math:`\boldsymbol{\Omega}` of shape
                :obj:`[num_nodes, hidden_channels]`, *e.g.*, for frequency
                ablations. They are passed to the operator unchanged, *i.e.*,
                without dropout or clamping. If set to :obj:`None`, will use
                the initial phases :math:`\mathbf{X}(0)`.
                (default: :obj:`None`)

        Returns:
            torch.Tensor: The un-normalized outputs of shape
            :obj:`[num_nodes, out_channels]`, *e.g.*, logits for node
            classification. No softmax is applied.

        Raises:
            ValueError: If :obj:`omega` is not of shape
                :obj:`[num_nodes, hidden_channels]`, or for any other invalid
                argument rejected by
                :meth:`~torch_geometric.contrib.nn.conv.KuramotoConv.forward`
                (*e.g.*, :obj:`edge_weight` with :obj:`attention=True`). These
                checks are done by the operator, whose errors propagate
                unchanged (see its :obj:`Raises` section). An :obj:`x` of the
                wrong dtype or number of features fails earlier, in the
                linear encoder, with PyTorch's own error.
        """
        x = F.dropout(x, p=self.input_dropout, training=self.training)
        x = self.encoder(x)
        if self.clamp:
            x = x.clamp(min=0.0, max=math.pi)
        x = self.conv(x, edge_index, edge_weight, omega=omega, batch=batch)
        if self.act is not None:
            x = self.act(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.decoder(x)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.hidden_channels}, {self.out_channels}, '
                f'conv={self.conv})')
