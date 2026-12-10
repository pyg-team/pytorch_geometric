import math
from typing import (
    Any,
    Callable,
    Dict,
    Literal,
    Optional,
    Tuple,
    Union,
    overload,
)

import torch
from torch import Tensor

from torch_geometric import EdgeIndex, is_compiling
from torch_geometric.index import index2ptr
from torch_geometric.nn.aggr import SumAggregation
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.typing import Adj, OptTensor, SparseTensor
from torch_geometric.utils import (
    add_remaining_self_loops,
    coalesce,
    index_sort,
    is_torch_sparse_tensor,
    scatter,
    softmax,
    spmm,
    to_edge_index,
    to_torch_coo_tensor,
    to_torch_csc_tensor,
    to_torch_csr_tensor,
)

# Methods that `torchdiffeq` integrates on a fixed grid of size `step_size`:
FIXED_GRID_METHODS = frozenset({
    'euler', 'midpoint', 'heun2', 'heun3', 'rk4', 'explicit_adams',
    'implicit_adams', 'fixed_adams'
})
# Methods integrated by the built-in solvers unless `adjoint=True`:
BUILTIN_METHODS = frozenset({'euler', 'rk4'})
# Options of `torchdiffeq.odeint_adjoint` that only affect the backward pass:
ADJOINT_ONLY_KWARGS = frozenset(
    {'adjoint_rtol', 'adjoint_atol', 'adjoint_method', 'adjoint_options'})
# Arguments of `torchdiffeq.odeint(_adjoint)` that the operator sets itself:
RESERVED_SOLVER_KWARGS = frozenset(
    {'func', 'y0', 't', 'method', 'adjoint_params'})


def _squareplus(src: Tensor, index: Tensor, num_nodes: Optional[int] = None,
                batch: Optional[Tensor] = None) -> Tensor:
    r"""Normalizes :obj:`src` within the groups given by :obj:`index` via
    :math:`\textrm{squareplus}(x) = (x + \sqrt{x^2 + 4}) / 2` in place of
    :math:`\exp(x)`, as done in the official KuramotoGNN implementation.

    Scores are shifted beforehand: by their global maximum when :obj:`batch` is
    :obj:`None` (as in the official implementation), or by the maximum of
    their own graph when :obj:`batch` is given. Since squareplus is not
    shift-invariant (unlike :meth:`~torch_geometric.utils.softmax`), without
    :obj:`batch` the result for one group depends on the scores of all other
    groups, *e.g.*, on the other graphs of a mini-batch; passing :obj:`batch`
    shifts each graph's scores by its own maximum so that graphs do not
    influence each other.

    Unlike the official implementation, which evaluates squareplus directly
    (such that scores far below the maximum cancel or underflow to zero, and
    their groups lose all weight), this uses the identity
    :math:`\log \textrm{squareplus}(x) = \textrm{asinh}(x / 2)` for all real
    :math:`x`: the normalization is evaluated as
    :meth:`~torch_geometric.utils.softmax` applied to
    :math:`\textrm{asinh}(x / 2)`, with half-precision inputs promoted to
    :obj:`float32` internally and cast back. Halving before shifting by the
    maximum avoids overflow even when scores span the full finite range. For
    every finite input in :obj:`float16`, :obj:`bfloat16`, :obj:`float32` and
    :obj:`float64`, the output preserves the input dtype, gradients are
    finite, and coefficients within each non-empty group are positive (up to
    output-dtype underflow for extreme ratios within a group) and sum to one.
    In :class:`KuramotoConv`, half-precision attention scores and their
    normalization (:obj:`"softmax"` or :obj:`"squareplus"`) are also computed
    in :obj:`float32` (see the notes on reduced precision there).

    Args:
        src (torch.Tensor): The source tensor of shape :obj:`[num_edges]` or
            :obj:`[num_edges, heads]`.
        index (torch.Tensor): The group of each element along the first
            dimension, *e.g.*, the target node of each edge.
        num_nodes (int, optional): The number of groups, *i.e.*,
            :obj:`max(index) + 1`. (default: :obj:`None`)
        batch (torch.Tensor, optional): The graph of each element along the
            first dimension of :obj:`src`, of shape :obj:`[num_edges]`. If
            given, scores are shifted by the maximum over all elements and
            heads of each element's graph instead of the global maximum.
            (default: :obj:`None`)

    Returns:
        torch.Tensor: The normalized coefficients, with the shape and dtype of
        :obj:`src`. They sum to one within each non-empty group.
    """
    if src.numel() == 0:
        return src
    dtype = src.dtype
    if dtype in (torch.float16, torch.bfloat16):
        src = src.float()
    if batch is None:
        src_max = src.max()
    else:
        elem_max = src if src.dim() == 1 else src.flatten(1).amax(dim=1)
        graph_max = scatter(elem_max, batch, dim=0, reduce='max')
        src_max = graph_max.index_select(0, batch)
        if src.dim() > 1:
            src_max = src_max.view(-1, *([1] * (src.dim() - 1)))
    # `log squareplus(src - src_max) = asinh((src - src_max) / 2)`. Halving
    # before subtracting avoids overflow when `src` spans over half the dtype
    # range, and `softmax` shifts each group by its own maximum before `exp`
    # (no group sum can underflow, unlike dividing by sums of squareplus).
    # Gradients of scores more than `sqrt(finfo.max)` below the maximum
    # (*e.g.*, 1.8e19 in float32) underflow to zero in `asinh`'s backward:
    log_sp = torch.asinh(0.5 * src - 0.5 * src_max)
    return softmax(log_sp, index, num_nodes=num_nodes).to(dtype)


def _is_integer(dtype: torch.dtype) -> bool:
    r"""Returns :obj:`True` if :obj:`dtype` is one of the integer types that
    :class:`~torch_geometric.nn.conv.MessagePassing` accepts for edge
    indices.
    """
    return dtype in (torch.uint8, torch.int8, torch.int16, torch.int32,
                     torch.int64)


def _euler_step(func: Callable[[Tensor], Tensor], x: Tensor,
                dt: float) -> Tensor:
    r"""Returns the state after one explicit Euler step of size :obj:`dt`
    for :math:`d\mathbf{x}/dt = \textrm{func}(\mathbf{x})`, starting from
    :obj:`x`.
    """
    return x + dt * func(x)


def _rk4_step(func: Callable[[Tensor], Tensor], x: Tensor,
              dt: float) -> Tensor:
    r"""Returns the state after one step of size :obj:`dt` of the
    fourth-order Runge-Kutta method in its 3/8-rule variant (Kutta's 3/8
    rule) for :math:`d\mathbf{x}/dt = \textrm{func}(\mathbf{x})`, starting
    from :obj:`x`. This is the scheme of :obj:`torchdiffeq`'s :obj:`"rk4"`
    method, such that both agree on the same grid.
    """
    k1 = func(x)
    k2 = func(x + dt * k1 / 3)
    k3 = func(x + dt * (k2 - k1 / 3))
    k4 = func(x + dt * (k1 - k2 + k3))
    return x + (k1 + 3 * (k2 + k3) + k4) * dt / 8


class KuramotoConv(MessagePassing):
    r"""The Kuramoto oscillator operator from the `"From Coupled Oscillators
    to Graph Neural Networks: Reducing Over-smoothing via a Kuramoto
    Model-based Approach" <https://arxiv.org/abs/2311.03260>`_ paper.

    Node features are treated as phases of coupled oscillators, which evolve
    according to the Kuramoto model

    .. math::
        \frac{d \mathbf{x}_i(t)}{dt} = \boldsymbol{\omega}_i + K
        \sum_{j \in \mathcal{N}(i) \cup \{ i \}} a_{i,j}
        \sin \left( \mathbf{x}_j(t) - \mathbf{x}_i(t) \right),

    which is integrated from :math:`t = 0` to :math:`t = T`, starting from
    the input features :math:`\mathbf{X}(0)`, to return :math:`\mathbf{X}(T)`.
    The self-loop :math:`j = i` is included only if
    :obj:`add_self_loops=True` (default).
    By default, the natural frequencies are given by
    :math:`\boldsymbol{\Omega} = \mathbf{X}(0)`.
    The paper argues that different natural frequencies let nodes
    synchronize in frequency rather than in phase, which reduces
    over-smoothing for long integration times.

    Each of the :math:`F` feature channels is a separate phase: the sine acts
    elementwise, such that every channel evolves as its own Kuramoto model on
    the same graph and with the same coupling coefficients :math:`a_{i,j}`.
    Phases are real numbers and are not wrapped into :math:`[0, 2\pi)`.
    Node states :obj:`x` must be floating-point tensors (native PyTorch sparse
    matrices on CPU require :obj:`float32` or :obj:`float64`). Reduced
    precision (:obj:`float16`, :obj:`bfloat16` and :obj:`torch.autocast`) is
    tested on CPU and CUDA only for :obj:`edge_index` inputs with the
    built-in :obj:`"rk4"` solver, with and without attention. For these
    dtypes, attention scores and their normalization are computed in
    :obj:`float32`, so the coefficients stay finite as long as the scaled
    query-key dot products are finite in :obj:`float32`, which holds for all
    finite :obj:`float16` projections (but not for extremely large
    :obj:`bfloat16` ones, since :obj:`bfloat16` has the exponent range of
    :obj:`float32`); under :obj:`torch.autocast`, they are computed in
    :obj:`float32` and then take the dtype of :obj:`x` (staying
    :obj:`float32` for :obj:`float32` inputs). Sparse adjacency inputs may
    fail in reduced precision, because PyTorch's sparse matrix products do
    not support all half-precision cases (*e.g.*, CSR on CPU in
    :obj:`bfloat16`), so use :obj:`edge_index` there. :obj:`torchdiffeq`
    solvers (*e.g.*, :obj:`"dopri5"`) and :obj:`adjoint=True` are not tested
    in reduced precision; use :obj:`float32` for them, since the time grid
    :obj:`[0, time]` has the dtype of :obj:`x` (in :obj:`float16`, *e.g.*,
    :obj:`1e-8` rounds to zero).

    .. code-block:: python

        conv = KuramotoConv(in_channels=16, time=4.0, heads=4)
        out = conv(x, edge_index)

        # Classical Kuramoto oscillator simulation with custom frequencies:
        sim = KuramotoConv(in_channels=1, coupling=2.0, time=5.0,
                           step_size=0.1, attention=False)
        phases = sim(x0, edge_index, edge_weight=w, omega=omega)

    By default, the coupling coefficients :math:`a_{i,j}` are given by
    scaled dot-product attention, computed once from :math:`\mathbf{X}(0)`
    (and kept fixed during integration) and averaged over :math:`H` heads:

    .. math::
        a_{i,j} = \frac{1}{H} \sum_{h=1}^H \textrm{softmax}_j \left(
        \frac{(\mathbf{W}^{(h)}_Q \mathbf{x}_i(0) + \mathbf{b}^{(h)}_Q)^{\top}
        (\mathbf{W}^{(h)}_K \mathbf{x}_j(0) + \mathbf{b}^{(h)}_K)}{\sqrt{d}}
        \right),

    where :math:`d` denotes the number of attention channels per head, and
    :math:`\mathbf{b}^{(h)}_Q` and :math:`\mathbf{b}^{(h)}_K` are the biases
    of the query and key projections.
    If :obj:`attention=False`, the coupling coefficients are given by
    :obj:`edge_weight` (or the values of a sparse adjacency matrix, or one if
    no edge weights are given), which recovers the classical Kuramoto model
    on a (weighted) graph. Passing :obj:`edge_weight` requires
    :obj:`attention=False`.

    Edge lists, :class:`~torch_geometric.EdgeIndex`, native PyTorch sparse
    tensors (COO, CSR, CSC) and :class:`torch_sparse.SparseTensor` give the
    same result because duplicate edges are merged first in the same way across
    all formats: with attention, as a simple graph with a single coefficient
    :math:`a_{i,j}`; without attention, by summing their edge weights, where
    each unweighted copy contributes a weight of one.

    With the default :obj:`flow="source_to_target"`, node :math:`i` is coupled
    to the source nodes :math:`j` of edges :math:`(j, i)`, *i.e.*, messages
    flow from :obj:`edge_index[0]` to :obj:`edge_index[1]`.
    Sparse adjacency matrices follow PyG's transposed layout, in which entry
    :math:`(i, j)` holds the coupling of node :math:`i` to node :math:`j`
    (*e.g.*, as returned by
    :class:`~torch_geometric.transforms.ToSparseTensor`).

    For sparse adjacency inputs, each evaluation of the vector field reduces
    to a single sparse-dense matrix product
    :math:`\mathbf{A} [\sin(\mathbf{X}) \, \Vert \, \cos(\mathbf{X})]` via
    :math:`\sin(\mathbf{x}_j - \mathbf{x}_i) = \sin(\mathbf{x}_j)
    \cos(\mathbf{x}_i) - \cos(\mathbf{x}_j) \sin(\mathbf{x}_i)`, which avoids
    materializing per-edge messages at every solver stage. This saves memory,
    but is not necessarily faster than :obj:`edge_index` inputs.
    Note that whenever sparse values require gradients (with attention, or
    with :obj:`attention=False` when sparse input values require gradients),
    PyTorch backpropagates to the values of :class:`torch.sparse.Tensor`
    matrices through a dense :math:`|\mathcal{V}| \times |\mathcal{V}|`
    gradient (as of PyTorch 2.10), which is slow and needs memory quadratic
    in the number of nodes, such that :obj:`edge_index` or
    :class:`torch_sparse.SparseTensor` inputs are preferable for training on
    large graphs.
    PyTorch also cannot backpropagate to the values of
    compressed (CSR or CSC) matrices with duplicate entries; coalesce such
    matrices first, or pass :obj:`edge_index` and :obj:`edge_weight` instead.

    PyG explainability (:obj:`explain=True`) is not supported and raises a
    :obj:`NotImplementedError` in :meth:`forward`, because edges are merged and
    reordered before message passing.

    If :obj:`mean_field=True`, the coupling term is replaced by the
    mean-field formulation of the official implementation

    .. math::
        \frac{d \mathbf{x}_i(t)}{dt} = \boldsymbol{\omega}_i + K
        \mathbf{r}_i \odot \sin(\boldsymbol{\phi}_i - \mathbf{x}_i),
        \qquad \mathbf{r}_i = \Big| \sum_j a_{i,j} e^{\iota \mathbf{x}_j}
        \Big|, \quad \boldsymbol{\phi}_i = \sum_j a_{i,j} \mathbf{x}_j,

    which uses the weighted phase sum :math:`\boldsymbol{\phi}_i` (a weighted
    average if the coefficients of each node sum to one) in place of the
    argument of :math:`\sum_j a_{i,j} e^{\iota \mathbf{x}_j}`, and is thus
    not identical to the equation above. The magnitude
    :math:`\mathbf{r}_i` is evaluated exactly, such that the coupling term
    vanishes where :math:`\sum_j a_{i,j} e^{\iota \mathbf{x}_j}` does, *e.g.*,
    for nodes without incoming edges when :obj:`add_self_loops=False`.
    Unlike the equation above, :math:`\mathbf{r}_i` is not differentiable
    there, and backpropagation uses the subgradient zero (as for
    :meth:`torch.linalg.vector_norm`) to keep gradients finite.
    Adaptive solvers may converge slowly near such points.

    .. note::

        The `official implementation
        <https://github.com/Fsoft-AIC/Reducing-Over-smoothing-via-a-Kuramoto-
        Model-based-Approach>`_ always uses :obj:`mean_field=True` and
        :obj:`detach_omega=True`, and clamps :math:`\mathbf{X}(0)` to
        :math:`[0, \pi]` (see :obj:`clamp` in
        :class:`~torch_geometric.contrib.nn.models.KuramotoGNN`).
        The attention normalization and direction are dataset-specific
        hyperparameters there, *e.g.*, :obj:`normalization="squareplus"` and
        :obj:`normalize_over="source"` on Cora.
        It further initializes the query and key weights to :math:`10^{-5}`,
        such that attention coefficients start out (almost) uniform.
        :class:`~torch_geometric.contrib.nn.models.KuramotoGNN` gives the
        complete configuration.

    .. note::

        For examples, see `examples/contrib/kuramoto_gnn.py
        <https://github.com/pyg-team/pytorch_geometric/blob/master/examples/
        contrib/kuramoto_gnn.py>`_ (node classification) and
        `examples/contrib/kuramoto_oscillators.py
        <https://github.com/pyg-team/pytorch_geometric/blob/master/examples/
        contrib/kuramoto_oscillators.py>`_ (oscillator simulation and
        coupling recovery).

    **Argument organization.** The arguments fall into three groups:

    - **Paper model:** :obj:`coupling`, :obj:`time`, :obj:`heads`, the
      attention options (:obj:`attention`, :obj:`attention_channels`,
      :obj:`normalization`, :obj:`normalize_over`) and :obj:`add_self_loops`.
    - **Numerical controls:** :obj:`method`, :obj:`step_size`, :obj:`adjoint`
      and :obj:`solver_kwargs`; fixed-step :obj:`"euler"` and :obj:`"rk4"` are
      built in so that :obj:`torchdiffeq` is not a mandatory dependency.
    - **Released-code variants:** :obj:`mean_field`,
      :obj:`normalization="squareplus"`, :obj:`normalize_over="source"` and
      :obj:`detach_omega` (plus :obj:`clamp` on
      :class:`~torch_geometric.contrib.nn.models.KuramotoGNN`), kept as options
      of the same class to allow controlled comparisons against the paper's
      equation.

    **Choosing the solver settings.** For node classification, start with
    :obj:`coupling=1.0`, :obj:`method="rk4"`, :obj:`step_size=1.0` and
    :obj:`time` between :obj:`4.0` and :obj:`8.0` (the example uses
    :obj:`time=8.0, heads=8`): on Cora and Actor, halving :obj:`step_size`
    changed test accuracy by about 0.1 points or less, and with the default
    softmax attention, :obj:`"euler"`, :obj:`"rk4"` and :obj:`"dopri5"` gave
    similar accuracy on Cora. Fixed-step solvers can become inaccurate when
    :obj:`coupling * step_size` is large, silently degrading training (in an
    exploratory check on Cora, not a guarantee, :obj:`coupling=4.0` with
    :obj:`step_size=1.0` failed to fit the training nodes, whereas
    :obj:`step_size=0.5` trained normally). With
    :obj:`normalize_over="source"`, incoming weights are unnormalized and
    fixed-step solvers need much smaller steps (on Cora, Euler needed
    :obj:`step_size=0.1` at :obj:`time=8.0`). To check convergence, retrain or
    re-evaluate with half the :obj:`step_size` and compare, or use an adaptive
    solver such as :obj:`method="dopri5"` (requires :obj:`torchdiffeq`) with
    tolerances passed through :obj:`solver_kwargs`:

    .. code-block:: python

        model = KuramotoGNN(in_channels, 64, num_classes, time=8.0,
                            step_size=1.0)
        ...  # train
        fine = KuramotoGNN(in_channels, 64, num_classes, time=8.0,
                           step_size=0.5)
        fine.load_state_dict(model.state_dict())
        model.eval()
        fine.eval()
        with torch.no_grad():
            out, out_fine = model(x, edge_index), fine(x, edge_index)
            agree = (out.argmax(-1) == out_fine.argmax(-1)).float().mean()
            diff = (out - out_fine).abs().max()

    High prediction agreement (:obj:`agree` close to :obj:`1.0`) suggests
    that classification decisions are insensitive to the refinement; compare
    the logits (:obj:`diff`) or the phases as well when numerical accuracy
    matters.

    Args:
        in_channels (int): Size of each input sample.
        coupling (float, optional): The coupling strength :math:`K`, which
            needs to be finite. Zero decouples the oscillators, and negative
            values give repulsive coupling. (default: :obj:`1.0`)
        time (float, optional): The integration time :math:`T > 0`, *i.e.*,
            the continuous depth of the operator. (default: :obj:`1.0`)
        method (str, optional): The ODE solver. :obj:`"euler"` and
            :obj:`"rk4"` use built-in fixed-step solvers (the latter in the
            3/8-rule variant of :obj:`torchdiffeq`); any other method,
            *e.g.*, :obj:`"dopri5"` (as used in the paper), is forwarded to
            :obj:`torchdiffeq.odeint`, which needs to be installed. With
            :obj:`adjoint=True`, every method is forwarded to
            :obj:`torchdiffeq.odeint_adjoint`. With :obj:`torchdiffeq`
            installed, unknown method names raise a :obj:`ValueError` at
            construction; without :obj:`torchdiffeq`, any method other than
            :obj:`"euler"` and :obj:`"rk4"` (as well as :obj:`adjoint=True`
            with any method) raises an :obj:`ImportError` at construction
            instead, since unknown names cannot be told apart from
            :obj:`torchdiffeq` solvers. (default: :obj:`"rk4"`)
        step_size (float, optional): The step size :math:`> 0` of fixed-step
            solvers. The built-in :obj:`"euler"` and :obj:`"rk4"` solvers take
            :obj:`ceil(time / step_size)` steps, the last of which is
            shortened to end exactly at :obj:`time`. For the
            fixed-grid methods of :obj:`torchdiffeq` (including
            :obj:`"euler"` and :obj:`"rk4"` with :obj:`adjoint=True`), it is
            passed as :obj:`options["step_size"]`, and the grid follows
            :obj:`torchdiffeq`, which ends at :obj:`time` in the same way.
            :obj:`step_size` is the only way to set the step size of the
            forward solve, such that :obj:`"euler"` and :obj:`"rk4"` compute
            the same forward pass with and without :obj:`adjoint=True`.
            Adaptive methods such as :obj:`"dopri5"` ignore it.
            (default: :obj:`1.0`)
        attention (bool, optional): If set to :obj:`False`, will use edge
            weights (or one if none are given) instead of learned attention
            coefficients. If set to :obj:`True`, the values of sparse input
            matrices are ignored, and passing :obj:`edge_weight` raises a
            :obj:`ValueError`. This also decides how duplicate edges are
            merged (see above). (default: :obj:`True`)
        heads (int, optional): Number of attention heads :math:`H`. Ignored
            if :obj:`attention=False`, but still needs to be positive.
            (default: :obj:`1`)
        attention_channels (int, optional): Size of the query and key
            projections, summed over all heads. Needs to be divisible by
            :obj:`heads`. If set to :obj:`None`, will use :obj:`in_channels`.
            Ignored if :obj:`attention=False`, but still needs to be
            positive (the divisibility is then not checked).
            (default: :obj:`None`)
        normalization (str, optional): The attention normalization,
            :obj:`"softmax"` or :obj:`"squareplus"`. As in the official
            implementation, :obj:`"squareplus"` shifts all scores by their
            global maximum when :obj:`batch=None`, so that the coefficients of
            a graph depend on the other graphs of a mini-batch; passing
            :obj:`batch` to :meth:`forward` shifts each graph's scores by its
            own maximum instead. Ignored if :obj:`attention=False`, but still
            needs to be one of the above. (default: :obj:`"softmax"`)
        normalize_over (str, optional): Whether attention coefficients sum to
            one over the incoming edges of each target node
            (:obj:`"target"`) or over the outgoing edges of each source node
            (:obj:`"source"`). With :obj:`"source"`, the coefficients of a
            target node may sum to much more than one, and fixed-step
            solvers may then require much smaller step sizes. Ignored if
            :obj:`attention=False`, but still needs to be one of the above.
            (default: :obj:`"target"`)
        mean_field (bool, optional): If set to :obj:`True`, will use the
            mean-field formulation of the official implementation.
            (default: :obj:`False`)
        detach_omega (bool, optional): If set to :obj:`True`, gradients will
            not flow through the natural frequencies
            :math:`\boldsymbol{\Omega}`, as in the official implementation.
            (default: :obj:`False`)
        add_self_loops (bool, optional): If set to :obj:`False`, will not add
            self-loops to the input graph. Otherwise, a self-loop is added to
            every node that does not have one yet. With
            :obj:`attention=False`, such added self-loops are assigned an edge
            weight of one; with attention, they receive learned attention
            coefficients like all other edges. (default: :obj:`True`)
        adjoint (bool, optional): If set to :obj:`True`, will backpropagate
            via the adjoint method of :obj:`torchdiffeq.odeint_adjoint`,
            which uses memory independent of the number of solver steps.
            (default: :obj:`False`)
        solver_kwargs (Dict[str, Any], optional): Additional arguments passed
            to :obj:`torchdiffeq.odeint` or :obj:`torchdiffeq.odeint_adjoint`,
            *e.g.*, :obj:`rtol`, :obj:`atol` or :obj:`options` of adaptive
            methods. For :obj:`"euler"` and :obj:`"rk4"`, only the backward
            options of the adjoint method (:obj:`adjoint_rtol`,
            :obj:`adjoint_atol`, :obj:`adjoint_method` and
            :obj:`adjoint_options`) are accepted, and other options raise a
            :obj:`ValueError`. Fixed-grid methods take their step size from
            :obj:`step_size`, and :obj:`options["step_size"]` raises a
            :obj:`ValueError`. Of the other fixed-grid methods, only
            :obj:`"implicit_adams"` and :obj:`"fixed_adams"` use :obj:`rtol`
            and :obj:`atol`, which :obj:`torchdiffeq` ignores otherwise. The
            backward options take effect only with :obj:`adjoint=True`, and
            are dropped otherwise, since there is no adjoint backward pass
            then. :obj:`func`, :obj:`y0`, :obj:`t`, :obj:`method` and
            :obj:`adjoint_params` are set by the operator and cannot be
            passed. (default: :obj:`None`)
        **kwargs (optional): Additional arguments of
            :class:`torch_geometric.nn.conv.MessagePassing`. :obj:`aggr`
            must be :obj:`"add"` (default), :obj:`"sum"` or a
            :class:`~torch_geometric.nn.aggr.SumAggregation` module,
            :obj:`node_dim` must be :obj:`0` (default) and
            :obj:`decomposed_layers` must be :obj:`1` (default); other values
            raise a :obj:`ValueError`. :obj:`flow="target_to_source"` reverses
            the direction of edge indices, and raises a :obj:`ValueError` in
            :meth:`forward` for sparse adjacency matrices, which need to be
            transposed instead.

    Shapes:
        - **input:**
          node features :math:`(|\mathcal{V}|, F)`,
          edge indices :math:`(2, |\mathcal{E}|)`
          or sparse matrix :math:`(|\mathcal{V}|, |\mathcal{V}|)`,
          edge weights :math:`(|\mathcal{E}|)` *(optional)*,
          batch indices :math:`(|\mathcal{V}|)` *(optional)*,
          natural frequencies :math:`(|\mathcal{V}|, F)` *(optional)*
        - **output:** node features :math:`(|\mathcal{V}|, F)`.
          If :obj:`return_attention_weights=True` for edge indices, then
          :math:`((|\mathcal{V}|, F), ((2, |\mathcal{E}'|),
          (|\mathcal{E}'|)))`, where :math:`\mathcal{E}'` denotes the edges
          after merging duplicates and adding self-loops. For a
          :class:`torch.sparse.Tensor`, then :math:`((|\mathcal{V}|, F),
          ((|\mathcal{V}|, |\mathcal{V}|), (|\mathcal{E}'|)))`, *i.e.*, a
          sparse matrix in the layout of the input holding the coefficients,
          and the coefficients. For a :class:`torch_sparse.SparseTensor`,
          then :math:`((|\mathcal{V}|, F), (|\mathcal{V}|, |\mathcal{V}|))`,
          *i.e.*, a :class:`torch_sparse.SparseTensor` holding the
          coefficients.
    """
    def __init__(
        self,
        in_channels: int,
        coupling: float = 1.0,
        time: float = 1.0,
        method: str = 'rk4',
        step_size: float = 1.0,
        attention: bool = True,
        heads: int = 1,
        attention_channels: Optional[int] = None,
        normalization: str = 'softmax',
        normalize_over: str = 'target',
        mean_field: bool = False,
        detach_omega: bool = False,
        add_self_loops: bool = True,
        adjoint: bool = False,
        solver_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        # `MessagePassing` stores `str(aggr)`, and only fuses message passing
        # for sparse inputs (via `message_and_aggregate`, which always sums)
        # for strings such as 'add'. Since its fused code is generated once
        # per class, `aggr` is checked before initialization, and a
        # `SumAggregation` module is passed on as 'add':
        aggr = kwargs.setdefault('aggr', 'add')
        if type(aggr) is SumAggregation:
            aggr = kwargs['aggr'] = 'add'
        if not isinstance(aggr, str) or aggr not in {'add', 'sum'}:
            raise ValueError(f"'{self.__class__.__name__}' only supports "
                             f"aggr='add' (got {aggr!r})")
        kwargs.setdefault('node_dim', 0)
        super().__init__(**kwargs)

        if self.node_dim != 0:
            raise ValueError(f"'{self.__class__.__name__}' only supports "
                             f"node_dim=0 (got {self.node_dim})")
        # `propagate` cannot split the optional `x` and `h` arguments of
        # `message` into decomposed layers:
        if self.decomposed_layers != 1:
            raise ValueError(f"'{self.__class__.__name__}' only supports "
                             f"decomposed_layers=1 (got "
                             f"{self.decomposed_layers})")

        if in_channels <= 0:
            raise ValueError(f"'in_channels' must be positive "
                             f"(got {in_channels})")
        if not math.isfinite(coupling):
            raise ValueError(f"'coupling' must be finite (got {coupling})")
        if not math.isfinite(time) or time <= 0:
            raise ValueError(f"'time' must be positive and finite "
                             f"(got {time})")
        if not math.isfinite(step_size) or step_size <= 0:
            raise ValueError(f"'step_size' must be positive and finite "
                             f"(got {step_size})")
        if normalization not in {'softmax', 'squareplus'}:
            raise ValueError(f"'normalization' must be 'softmax' or "
                             f"'squareplus' (got '{normalization}')")
        if normalize_over not in {'target', 'source'}:
            raise ValueError(f"'normalize_over' must be 'target' or 'source' "
                             f"(got '{normalize_over}')")

        if heads <= 0:
            raise ValueError(f"'heads' must be positive (got {heads})")
        if attention_channels is None:
            attention_channels = in_channels
        if attention_channels <= 0:
            raise ValueError(f"'attention_channels' must be positive "
                             f"(got {attention_channels})")
        if attention and attention_channels % heads != 0:
            raise ValueError(f"'attention_channels' ({attention_channels}) "
                             f"must be divisible by 'heads' ({heads})")

        self.in_channels = in_channels
        self.coupling = coupling
        self.time = time
        self.method = method
        self.step_size = step_size
        self.attention = attention
        self.heads = heads
        self.attention_channels = attention_channels
        self.normalization = normalization
        self.normalize_over = normalize_over
        self.mean_field = mean_field
        self.detach_omega = detach_omega
        self.add_self_loops = add_self_loops
        self.adjoint = adjoint
        # A copy, such that later changes to the caller's dictionary do not
        # bypass the checks below:
        self.solver_kwargs = dict(solver_kwargs or {})
        self._solver_kwargs()  # Rejects unsupported solver options early.
        self._check_method()

        if attention:
            self.lin_query = Linear(in_channels, attention_channels)
            self.lin_key = Linear(in_channels, attention_channels)
        else:
            self.register_module('lin_query', None)
            self.register_module('lin_key', None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        r"""Resets all learnable parameters of the module."""
        super().reset_parameters()
        if self.lin_query is not None:
            self.lin_query.reset_parameters()
        if self.lin_key is not None:
            self.lin_key.reset_parameters()

    @overload
    def forward(
        self,
        x: Tensor,
        edge_index: Adj,
        edge_weight: OptTensor = None,
        batch: OptTensor = None,
        *,
        omega: OptTensor = None,
        return_attention_weights: Optional[Literal[False]] = None,
    ) -> Tensor:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: OptTensor = None,
        batch: OptTensor = None,
        *,
        omega: OptTensor = None,
        return_attention_weights: Literal[True],
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Tensor,
        edge_index: SparseTensor,
        edge_weight: OptTensor = None,
        batch: OptTensor = None,
        *,
        omega: OptTensor = None,
        return_attention_weights: Literal[True],
    ) -> Tuple[Tensor, SparseTensor]:
        pass

    def forward(  # noqa: F811
        self,
        x: Tensor,
        edge_index: Adj,
        edge_weight: OptTensor = None,
        batch: OptTensor = None,
        *,
        omega: OptTensor = None,
        return_attention_weights: Optional[bool] = None,
    ) -> Union[
            Tensor,
            Tuple[Tensor, Tuple[Tensor, Tensor]],
            Tuple[Tensor, SparseTensor],
    ]:
        r"""Integrates the phases :math:`\mathbf{X}(0)` from time :math:`0`
        to :obj:`self.time` and returns the final phases
        :math:`\mathbf{X}(T)`.

        The coupling coefficients :math:`a_{i,j}` are computed once, before
        integration, and are kept fixed for all solver steps.

        Args:
            x (torch.Tensor): The initial phases :math:`\mathbf{X}(0)` of
                shape :obj:`[num_nodes, in_channels]`.
            edge_index (torch.Tensor or SparseTensor): The edge indices of
                shape :obj:`[2, num_edges]`, or a :class:`torch.sparse.Tensor`
                or :class:`torch_sparse.SparseTensor` adjacency matrix of shape
                :obj:`[num_nodes, num_nodes]` in the transposed layout
                described above. The values of a sparse matrix are its edge
                weights, which are only used with :obj:`attention=False` and
                ignored otherwise.
            edge_weight (torch.Tensor, optional): The edge weights of shape
                :obj:`[num_edges]`. Only supported with :obj:`attention=False`,
                in which case they are used as coupling coefficients
                :math:`a_{i,j}` (cast to the dtype of :obj:`x`). Must be
                :obj:`None` for sparse adjacency matrices, which carry their
                edge weights as values. (default: :obj:`None`)
            batch (torch.Tensor, optional): The graph of each node in a
                mini-batch, of shape :obj:`[num_nodes]`. Only affects
                :obj:`normalization="squareplus"`, whose scores are then
                shifted per graph so that graphs do not influence each other.
                If :obj:`None`, all nodes form one graph as in the official
                implementation. (default: :obj:`None`)
            omega (torch.Tensor, optional): Keyword-only natural frequencies
                :math:`\boldsymbol{\Omega}`, with the shape of :obj:`x`
                (cast to the dtype of :obj:`x`, like :obj:`edge_weight`).
                If set to :obj:`None`, will use :math:`\mathbf{X}(0)`.
                Broadcasting across nodes or channels is not supported.
                (default: :obj:`None`)
            return_attention_weights (bool, optional): Keyword-only. If set to
                :obj:`True`, will additionally return the attention
                coefficients :math:`a_{i,j}` (averaged over heads) of all
                edges that couple the oscillators, *i.e.*, after merging
                duplicate edges and adding self-loops. For edge indices
                (including :class:`~torch_geometric.EdgeIndex`), they are
                returned as a tuple :obj:`(edge_index, attention_weights)` of
                shapes :obj:`[2, num_edges]` and :obj:`[num_edges]`. For a
                :class:`torch.sparse.Tensor`, they are returned as a tuple
                :obj:`(adj_t, attention_weights)`, where :obj:`adj_t` is a
                sparse matrix in the layout of the input (COO, CSR or CSC)
                and in the transposed layout described above, whose values are
                :obj:`attention_weights`. For a
                :class:`torch_sparse.SparseTensor`, they are returned as such a
                :class:`torch_sparse.SparseTensor`. Requires
                :obj:`attention=True`. (default: :obj:`None`)

        Returns:
            torch.Tensor or tuple: The final phases :math:`\mathbf{X}(T)`,
            with the shape of :obj:`x`, and the attention coefficients if
            :obj:`return_attention_weights=True`.

        Raises:
            ValueError: If :obj:`edge_weight` is given for a sparse adjacency
                matrix or with :obj:`attention=True`, if a sparse adjacency
                matrix is not of shape :obj:`[num_nodes, num_nodes]`, if an
                :class:`~torch_geometric.EdgeIndex` has a defined
                :obj:`sparse_size` other than :obj:`(num_nodes, num_nodes)`,
                if edge indices are not an integer tensor of shape
                :obj:`[2, num_edges]`, if dense edge indices contain indices
                outside :obj:`[0, num_nodes - 1]` (checked in eager mode
                only, and skipped under :meth:`torch.compile`), if
                :obj:`batch` is not an integer tensor of shape
                :obj:`[num_nodes]`, or if :obj:`batch` contains negative
                entries where it is used (with attention and
                :obj:`normalization="squareplus"`; checked in eager mode
                only, as for edge indices).
                Also raised if :obj:`self.decomposed_layers` is not :obj:`1`
                (*e.g.*, if changed after construction), if
                :obj:`x` is not a floating-point tensor, if :obj:`x`,
                :obj:`omega`, or the coupling weights do not have their
                documented shapes (broadcasting is not supported), and for
                sparse adjacency matrices with :obj:`flow="target_to_source"`,
                for a non-empty :obj:`edge_index` of a graph without nodes,
                and for :obj:`return_attention_weights=True` with
                :obj:`attention=False`.
            ImportError: If :obj:`torchdiffeq` is needed but not installed
                (usually raised at construction already).
            NotImplementedError: If :obj:`self.explain` is :obj:`True`.
        """
        if self.explain:
            raise NotImplementedError(
                f"'{self.__class__.__name__}' does not support PyG "
                f"explainability ('explain=True'), because it merges and "
                f"reorders edges before message passing")
        # `decomposed_layers` has a public setter and may have been changed
        # after construction:
        if self.decomposed_layers != 1:
            raise ValueError(f"'{self.__class__.__name__}' only supports "
                             f"decomposed_layers=1 (got "
                             f"{self.decomposed_layers})")

        is_sparse_tensor = isinstance(edge_index, SparseTensor)
        is_torch_sparse = is_torch_sparse_tensor(edge_index)
        is_sparse = is_sparse_tensor or is_torch_sparse
        if is_sparse and self.flow == 'target_to_source':
            # Raised by `MessagePassing` as well, but only after all
            # preprocessing and attention computations:
            raise ValueError(f"'{self.__class__.__name__}' does not support "
                             f"flow='target_to_source' for sparse adjacency "
                             f"matrices (pass the transposed matrix, e.g., "
                             f"'adj_t.t()', with the default flow instead)")
        if is_sparse and edge_weight is not None:
            raise ValueError(f"'{self.__class__.__name__}' expects the edge "
                             f"weights of sparse adjacency matrices as their "
                             f"values (with 'attention=False')")
        if self.attention and edge_weight is not None:
            raise ValueError(f"'{self.__class__.__name__}' only supports "
                             f"'edge_weight' with 'attention=False'")
        if return_attention_weights and not self.attention:
            raise ValueError(f"'{self.__class__.__name__}' only supports "
                             f"'return_attention_weights' with "
                             f"'attention=True'")

        if x.dim() != 2 or x.size(-1) != self.in_channels:
            raise ValueError(f"'x' must have shape [num_nodes, "
                             f"{self.in_channels}] (got {list(x.size())})")
        if not x.is_floating_point():
            raise ValueError(f"'x' must be a floating-point tensor "
                             f"(got {x.dtype})")
        if omega is not None and omega.size() != x.size():
            raise ValueError(f"'omega' must have the same shape as 'x' "
                             f"(got {list(omega.size())})")

        num_nodes = x.size(0)
        if batch is not None and batch.size() != (num_nodes, ):
            raise ValueError(f"'batch' must have shape [{num_nodes}] "
                             f"(got {list(batch.size())})")
        if batch is not None and not _is_integer(batch.dtype):
            raise ValueError(f"'batch' must be an integer tensor "
                             f"(got {batch.dtype})")
        if batch is not None:
            batch = batch.long()
            # Negative entries would fail inside `scatter` (with a device-side
            # assert on CUDA). Checked in eager mode only, like edge indices,
            # and only where `batch` is used:
            if (self.attention and self.normalization == 'squareplus'
                    and not is_compiling() and batch.numel() > 0):
                min_batch = int(batch.min())
                if min_batch < 0:
                    raise ValueError(f"'batch' must not contain negative "
                                     f"entries (got min {min_batch})")

        layout: Optional[torch.layout] = None
        if isinstance(edge_index, SparseTensor):
            sparse_size = edge_index.sparse_sizes()
            if sparse_size != (num_nodes, num_nodes):
                raise ValueError(
                    f"'edge_index' must have size {(num_nodes, num_nodes)} "
                    f'(got {sparse_size})')
        elif is_torch_sparse:
            layout = edge_index.layout
            torch_size = tuple(edge_index.size())
            if torch_size != (num_nodes, num_nodes):
                raise ValueError(
                    f"'edge_index' must have size {(num_nodes, num_nodes)} "
                    f'(got {torch_size})')
        else:
            if (edge_index.dim() != 2 or edge_index.size(0) != 2
                    or not _is_integer(edge_index.dtype)):
                # Checked early, since `coalesce` and
                # `add_remaining_self_loops` would otherwise fail with
                # unrelated errors:
                raise ValueError(
                    f"'edge_index' must be an integer tensor of shape "
                    f"[2, num_edges] or a sparse adjacency matrix (got shape "
                    f"{list(edge_index.size())} and {edge_index.dtype})")
            if isinstance(edge_index, EdgeIndex):
                num_rows, num_cols = edge_index.sparse_size()
                if ((num_rows is not None and num_rows != num_nodes)
                        or (num_cols is not None and num_cols != num_nodes)):
                    raise ValueError(f"'edge_index' must have sparse_size "
                                     f"{(num_nodes, num_nodes)} "
                                     f"(got {(num_rows, num_cols)})")
                edge_index = edge_index.as_tensor()
            edge_index = edge_index.long()

        use_attention = self.attention

        # Cast like `edge_weight`, since a different dtype would change the
        # dtype of the solver state (and fail for sparse inputs):
        omega = x if omega is None else omega.to(x.dtype)
        if self.detach_omega:
            omega = omega.detach()

        # Self-loops and coupling coefficients are computed on the edge list.
        # Sparse inputs are converted back afterwards, such that each
        # evaluation of the vector field is a single sparse matrix product:
        if isinstance(edge_index, SparseTensor):
            row, col, edge_weight = edge_index.coo()
            edge_index = torch.stack([col, row], dim=0)
        elif is_torch_sparse and edge_index.layout == torch.sparse_coo:
            # `to_edge_index` marks COO matrices as coalesced in-place, which
            # does not support backpropagation to their values. The values
            # are cast first, since `coalesce` sums duplicates in their dtype:
            coo = edge_index.to(x.dtype).coalesce()
            edge_index, edge_weight = coo.indices().flip([0]), coo.values()
        elif is_torch_sparse:
            edge_index, edge_weight = to_edge_index(edge_index)
            edge_index = edge_index.flip([0])

        if not use_attention and edge_weight is not None:
            if edge_weight.size() != (edge_index.size(1), ):
                raise ValueError("'edge_weight' must have shape [num_edges] "
                                 f"(got {list(edge_weight.size())})")

        if num_nodes == 0:
            # There is nothing to integrate, and the adaptive solvers and the
            # adjoint method of `torchdiffeq` would divide by `x.numel() == 0`
            # in their error norms. The (empty) uncoupled solution keeps the
            # output connected to `x` and `omega` for autograd (and to the
            # attention parameters or edge weights via the terms below):
            if not is_sparse and edge_index.size(1) > 0:
                raise ValueError(f"'edge_index' must be empty for a graph "
                                 f"without nodes (got {edge_index.size(1)} "
                                 f"edges)")
            out = x + self.time * omega
            alpha = x.new_empty(0)
            if use_attention:
                assert self.lin_query is not None and self.lin_key is not None
                # Applying the projections, as on non-empty graphs, gives the
                # attention parameters zero gradients instead of none and
                # checks the dtype of `x` against them:
                zero = (self.lin_query(x).sum() + self.lin_key(x).sum()) * 0.0
                out, alpha = out + zero, alpha + zero
            elif edge_weight is not None:
                # Gives (empty) edge weights or sparse values that require
                # gradients a zero gradient instead of none:
                out = out + edge_weight.to(x.dtype).sum() * 0.0
            if return_attention_weights:
                edge_index = torch.empty(2, 0, dtype=torch.long,
                                         device=x.device)
                return out, self._attention_weights(edge_index, alpha,
                                                    num_nodes, layout,
                                                    is_sparse_tensor)
            return out

        if not is_sparse and not is_compiling() and edge_index.numel() > 0:
            min_index = int(edge_index.min())
            max_index = int(edge_index.max())
            if min_index < 0 or max_index >= num_nodes:
                raise ValueError(
                    f"'edge_index' contains out-of-range node indices "
                    f"(min {min_index}, max {max_index}, expected in "
                    f"[0, {num_nodes - 1}])")

        if use_attention:  # Values of sparse inputs are ignored.
            edge_weight = None
        elif edge_weight is None:  # Each copy of an edge counts once.
            edge_weight = x.new_ones(edge_index.size(1))
        else:
            # Cast before merging duplicates, which are summed in the dtype
            # of `edge_weight` (*e.g.*, as a logical OR for `torch.bool`):
            edge_weight = edge_weight.to(x.dtype)

        # Merge duplicate edges, such that all input formats agree (sparse
        # COO inputs are coalesced, while edge lists and CSR matrices may
        # contain duplicates): with attention, each edge gets a single
        # coefficient, as in a simple graph; without, duplicate weights are
        # summed, which leaves the coupling term unchanged. Sparse inputs are
        # sorted by target node, and edge lists usually by source node, which
        # avoids reordering already coalesced inputs:
        edge_index, edge_weight = coalesce(edge_index, edge_weight,
                                           num_nodes=num_nodes,
                                           sort_by_row=not is_sparse)

        if self.add_self_loops:
            edge_index, edge_weight = add_remaining_self_loops(
                edge_index, edge_weight, fill_value=1.0, num_nodes=num_nodes)

        if use_attention:
            assert self.lin_query is not None and self.lin_key is not None
            H, C = self.heads, self.attention_channels // self.heads
            query = self.lin_query(x).view(-1, H, C)
            key = self.lin_key(x).view(-1, H, C)
            # edge_updater_type: (query: Tensor, key: Tensor,
            #                     batch: OptTensor)
            alpha = self.edge_updater(edge_index, query=query, key=key,
                                      batch=batch)
            # Under autocast, `edge_update` returns float32 coefficients. They
            # take the dtype of `x`, such that float32 inputs keep float32
            # coefficients and half-precision inputs stay in their dtype:
            alpha = alpha.to(x.dtype)
        else:
            assert edge_weight is not None
            alpha = edge_weight

        adj: Adj = edge_index
        edge_weight = alpha
        sparse_adj: Optional[SparseTensor] = None
        csr: Optional[Tuple[Tensor, Tensor, Tensor]] = None
        row_sorted: Optional[Tensor] = None
        if is_sparse_tensor:
            sparse_adj = adj = SparseTensor(
                row=edge_index[1],
                col=edge_index[0],
                value=alpha,
                sparse_sizes=(num_nodes, num_nodes),
            )
            edge_weight = None
        elif is_torch_sparse:
            # Sort the edges by target node once to obtain the CSR layout of
            # the transposed adjacency matrix:
            row, col = edge_index[1], edge_index[0]
            _, perm = index_sort(row * num_nodes + col,
                                 max_value=num_nodes * num_nodes)
            row_sorted = row[perm]
            csr = (index2ptr(row_sorted, num_nodes), col[perm], alpha[perm])
            edge_weight = None

        if self.adjoint:
            # The adjoint method differentiates the vector field w.r.t. each
            # of `alpha` and `omega` separately. Since `alpha` is computed
            # from `omega = x` by default, `omega` needs to enter the vector
            # field as a separate node to not count the path through `alpha`
            # twice:
            omega = omega.view_as(omega)

        def vector_field(x: Tensor) -> Tensor:
            adj_t = adj
            if csr is not None:
                # A new sparse matrix is created for every evaluation, since
                # backpropagating through a single one used at every solver
                # stage sums up sparse gradients, which PyTorch does not
                # support on CPUs without MKL (*e.g.*, on Apple silicon):
                adj_t = torch.sparse_csr_tensor(*csr,
                                                size=(num_nodes, num_nodes))
            return omega + self.coupling * self._coupling(
                x, adj_t, edge_weight)

        adjoint_params = tuple(t for t in (alpha, omega)
                               if t.requires_grad and t.numel() > 0)
        out = self._integrate(vector_field, x, adjoint_params)
        if self.adjoint and alpha.requires_grad and alpha.numel() == 0:
            # `adjoint_params` excludes empty tensors, which `torchdiffeq`
            # does not support. On graphs without edges, this gives the
            # attention parameters (or edge weights) zero gradients instead
            # of none, as without the adjoint method:
            out = out + (alpha.sum() * 0.0).to(out.dtype)
        if return_attention_weights:
            return out, self._attention_weights(
                edge_index,
                alpha,
                num_nodes,
                layout,
                is_sparse_tensor,
                sparse_adj=sparse_adj,
                csr=csr,
                row_sorted=row_sorted,
            )
        return out

    def _attention_weights(
        self,
        edge_index: Tensor,
        alpha: Tensor,
        num_nodes: int,
        layout: Optional[torch.layout],
        is_sparse_tensor: bool,
        sparse_adj: Optional[SparseTensor] = None,
        csr: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
        row_sorted: Optional[Tensor] = None,
    ) -> Union[Tuple[Tensor, Tensor], SparseTensor]:
        r"""Returns the coefficients :obj:`alpha` of the edges in
        :obj:`edge_index` in the format of the input adjacency, as described
        for :obj:`return_attention_weights` in :meth:`forward`.
        :obj:`layout` is the layout of a :class:`torch.sparse.Tensor` input,
        and :obj:`None` otherwise.
        """
        size = (num_nodes, num_nodes)
        if is_sparse_tensor:
            if sparse_adj is not None:
                return sparse_adj
            return SparseTensor(row=edge_index[1], col=edge_index[0],
                                value=alpha, sparse_sizes=size)
        if layout is None:
            return edge_index, alpha

        if layout == torch.sparse_csr:
            if csr is not None:
                return torch.sparse_csr_tensor(*csr, size=size), csr[2]
            return to_torch_csr_tensor(edge_index.flip([0]), alpha, size,
                                       is_coalesced=True), alpha

        if layout == torch.sparse_coo:
            if row_sorted is not None and csr is not None:
                index_t = torch.stack([row_sorted, csr[1]], dim=0)
                alpha = csr[2]
            else:
                index_t = edge_index.flip([0])
            return to_torch_coo_tensor(index_t, alpha, size,
                                       is_coalesced=True), alpha

        # CSC is sorted by column rather than row; since duplicates were
        # already merged in `forward`, only a column-major sort is needed:
        index_t = edge_index.flip([0])
        if index_t.size(1) > 0:
            _, perm = index_sort(index_t[1] * num_nodes + index_t[0],
                                 max_value=num_nodes * num_nodes)
            index_t, alpha = index_t[:, perm], alpha[perm]
        return to_torch_csc_tensor(index_t, alpha, size,
                                   is_coalesced=True), alpha

    def _coupling(self, x: Tensor, adj: Adj, edge_weight: OptTensor) -> Tensor:
        r"""Returns the coupling term of the vector field at phases :obj:`x`,
        *i.e.*, before scaling by :math:`K` and adding
        :math:`\boldsymbol{\Omega}`.

        This is :math:`\sum_j a_{i,j} \sin(\mathbf{x}_j - \mathbf{x}_i)` by
        default, and :math:`\mathbf{r}_i \odot \sin(\boldsymbol{\phi}_i -
        \mathbf{x}_i)` if :obj:`mean_field=True`. The coefficients
        :math:`a_{i,j}` are given by :obj:`edge_weight` for edge indices, and
        by the values of :obj:`adj` for sparse matrices.
        """
        if self.mean_field:
            h = torch.cat([x.sin(), x.cos(), x], dim=-1)
            # propagate_type: (x: OptTensor, h: OptTensor,
            #                  edge_weight: OptTensor)
            out = self.propagate(adj, x=None, h=h, edge_weight=edge_weight)
            sin_aggr, cos_aggr, x_aggr = out.split(x.size(-1), dim=-1)
            # `r = |sum_j a_ij exp(i x_j)|`. Unlike `sqrt(sin**2 + cos**2)`,
            # `vector_norm` backpropagates zero (rather than NaN) where `r`
            # vanishes, without changing `r` itself:
            r = torch.linalg.vector_norm(torch.stack([sin_aggr, cos_aggr]),
                                         dim=0)
            return r * torch.sin(x_aggr - x)

        # propagate_type: (x: OptTensor, h: OptTensor, edge_weight: OptTensor)
        return self.propagate(adj, x=x, h=None, edge_weight=edge_weight)

    def _integrate(
        self,
        func: Callable[[Tensor], Tensor],
        x: Tensor,
        adjoint_params: Tuple[Tensor, ...],
    ) -> Tensor:
        r"""Integrates :math:`d\mathbf{x}/dt = \textrm{func}(\mathbf{x})`
        from time :math:`0` to :obj:`self.time`, starting from :obj:`x`, and
        returns the final state.

        The built-in :obj:`"euler"` and :obj:`"rk4"` solvers are used unless
        :obj:`adjoint=True`. All other cases are forwarded to
        :obj:`torchdiffeq`. :obj:`adjoint_params` lists the tensors that
        :obj:`func` depends on and that require gradients (the coupling
        coefficients and natural frequencies). The adjoint method
        backpropagates to these tensors only, and cannot find them by
        itself, since they are intermediate results rather than parameters
        of a :class:`torch.nn.Module`.
        """
        kwargs = self._solver_kwargs()
        if self.method in BUILTIN_METHODS and not self.adjoint:
            step = _euler_step if self.method == 'euler' else _rk4_step
            num_steps = max(1, math.ceil(round(self.time / self.step_size, 8)))
            for _ in range(num_steps - 1):
                x = step(func, x, self.step_size)
            return step(func, x, self.time - (num_steps - 1) * self.step_size)

        try:
            from torchdiffeq import odeint, odeint_adjoint
        except ImportError as e:
            raise ImportError(f"'{self.__class__.__name__}' requires the "
                              f"'torchdiffeq' package for method "
                              f"'{self.method}' or 'adjoint=True'") from e

        def ode_func(t: Tensor, x: Tensor) -> Tensor:
            return func(x)

        t = torch.tensor([0.0, self.time], dtype=x.dtype, device=x.device)
        if self.adjoint:
            out = odeint_adjoint(ode_func, x, t, method=self.method,
                                 adjoint_params=adjoint_params, **kwargs)
        else:
            out = odeint(ode_func, x, t, method=self.method, **kwargs)
        return out[-1]

    def _check_method(self) -> None:
        r"""Rejects unknown methods at construction, and raises an
        :obj:`ImportError` if :obj:`torchdiffeq` is needed but not installed.

        The built-in :obj:`"euler"` and :obj:`"rk4"` solvers are always
        available. All other methods and :obj:`adjoint=True` need
        :obj:`torchdiffeq`, whose solver table decides which methods exist.
        Without :obj:`torchdiffeq`, the method names cannot be checked, such
        that the :obj:`ImportError` is raised for any other method.
        """
        if not isinstance(self.method, str):
            raise ValueError(f"'method' must be a string "
                             f"(got {self.method!r})")
        if self.method in BUILTIN_METHODS and not self.adjoint:
            return

        try:
            import torchdiffeq  # noqa: F401
        except ImportError as e:
            raise ImportError(f"'{self.__class__.__name__}' requires the "
                              f"'torchdiffeq' package for method "
                              f"'{self.method}' or 'adjoint=True'") from e

        try:  # The solver table is not part of the public API:
            from torchdiffeq._impl.odeint import SOLVERS
        except (ImportError, AttributeError):  # pragma: no cover
            return  # Leaves the validation to `torchdiffeq`.

        if self.method not in SOLVERS:
            raise ValueError(f"'method' must be one of {sorted(SOLVERS)} "
                             f"(got {self.method!r})")

    def _solver_kwargs(self) -> Dict[str, Any]:
        r"""Returns the keyword arguments for :obj:`torchdiffeq.odeint` or
        :obj:`torchdiffeq.odeint_adjoint` from :obj:`self.solver_kwargs`.

        The step size of fixed-grid methods is always :obj:`self.step_size`,
        such that the forward pass of :obj:`"euler"` and :obj:`"rk4"` does not
        depend on :obj:`adjoint`. Options that the built-in solvers would
        ignore and a fixed-grid step size in :obj:`options` raise a
        :obj:`ValueError`, and backward-only options of the adjoint method are
        dropped unless :obj:`adjoint=True`.
        """
        name = self.__class__.__name__
        kwargs = dict(self.solver_kwargs)
        reserved = sorted(RESERVED_SOLVER_KWARGS & kwargs.keys())
        if len(reserved) > 0:
            raise ValueError(f"'solver_kwargs' cannot set {reserved}, which "
                             f"'{name}' sets itself")

        options = kwargs.get('options')
        if (self.method in FIXED_GRID_METHODS and options is not None
                and 'step_size' in options):
            raise ValueError(f"Set the step size of method '{self.method}' "
                             f"via 'step_size' rather than "
                             f"'solver_kwargs[\"options\"][\"step_size\"]'")
        if options is not None and len(options) == 0:
            del kwargs['options']

        if self.method in BUILTIN_METHODS:
            forward = sorted(set(kwargs.keys()) - ADJOINT_ONLY_KWARGS)
            if len(forward) > 0:
                raise ValueError(f"'solver_kwargs' {forward} are not "
                                 f"supported for method '{self.method}', "
                                 f"whose forward pass is set by 'step_size' "
                                 f"alone")

        if not self.adjoint:
            for key in ADJOINT_ONLY_KWARGS:
                kwargs.pop(key, None)

        if self.method in FIXED_GRID_METHODS:
            kwargs['options'] = dict(
                kwargs.get('options') or {}, step_size=self.step_size)
        return kwargs

    # `MessagePassing` collects the arguments of `edge_update`, `message` and
    # `message_and_aggregate` from their signatures, so the overrides below
    # deliberately differ from the signatures of the base class:
    def edge_update(  # type: ignore[override]
        self,
        query_i: Tensor,
        key_j: Tensor,
        index: Tensor,
        edge_index_j: Tensor,
        dim_size: Optional[int],
        size_j: Optional[int],
        batch: OptTensor,
    ) -> Tensor:
        r"""Computes the attention coefficients :math:`a_{i,j}` of all edges
        :math:`(j, i)` from the initial phases, see the class docstring.

        :obj:`query_i` and :obj:`key_j` hold the query and key projections
        of each edge's target and source node, of shape
        :obj:`[num_edges, heads, attention_channels // heads]`. Scores are
        normalized over the incoming edges of each target node (:obj:`index`)
        or, if :obj:`normalize_over="source"`, over the outgoing edges of
        each source node (:obj:`edge_index_j`), and are then averaged over
        heads. :obj:`batch` holds the graph of each node and only affects
        :obj:`normalization="squareplus"`. It may be :obj:`None`, but needs to
        be passed to :meth:`edge_updater` explicitly. For half-precision
        inputs, scores, normalization and head averaging run in :obj:`float32`
        before casting back (staying :obj:`float32` under
        :obj:`torch.autocast` on any device, before :meth:`forward` casts
        them to the dtype of :obj:`x`); the class documentation's
        notes on reduced precision say when coefficients stay finite.

        Returns:
            torch.Tensor: The coefficients of shape :obj:`[num_edges]`.
        """
        dtype = torch.promote_types(query_i.dtype, key_j.dtype)
        is_half = dtype in (torch.float16, torch.bfloat16)
        # Under `torch.autocast`, coefficients stay in float32 on any device:
        cast_back = is_half and not torch.is_autocast_enabled(
            query_i.device.type)
        if is_half:
            query_i = query_i.float()
            key_j = key_j.float()

        alpha = (query_i * key_j).sum(dim=-1) / math.sqrt(query_i.size(-1))

        if self.normalize_over == 'source':
            index, dim_size = edge_index_j, size_j

        if self.normalization == 'softmax':
            alpha = softmax(alpha, index, num_nodes=dim_size)
        else:
            edge_batch = None if batch is None else batch[index]
            alpha = _squareplus(alpha, index, num_nodes=dim_size,
                                batch=edge_batch)

        alpha = alpha.mean(dim=-1)
        return alpha.to(dtype) if cast_back else alpha

    def message(  # type: ignore[override]
        self,
        x_i: OptTensor,
        x_j: OptTensor,
        h_j: OptTensor,
        edge_weight: OptTensor,
    ) -> Tensor:
        r"""Computes the coupling messages of all edges :math:`(j, i)` for
        edge-index inputs, scaled by the coefficients :obj:`edge_weight`
        (:math:`a_{i,j}`).

        Either :obj:`x_i` and :obj:`x_j` or :obj:`h_j` are given: :obj:`x_i`
        and :obj:`x_j` hold the target and source phases for the default
        formulation, whose message is
        :math:`a_{i,j} \sin(\mathbf{x}_j - \mathbf{x}_i)`. With
        :obj:`mean_field=True`, :obj:`h_j` holds the source rows of
        :math:`[\sin(\mathbf{X}) \, \Vert \, \cos(\mathbf{X}) \, \Vert \,
        \mathbf{X}]` instead, whose weighted sums give the imaginary and real
        parts of :math:`\sum_j a_{i,j} e^{\iota \mathbf{x}_j}` and the
        averaged phase :math:`\boldsymbol{\phi}_i`.
        """
        if h_j is not None:  # Mean-field, `h = [sin(X) || cos(X) || X]`.
            out = h_j
        else:
            assert x_i is not None and x_j is not None
            out = torch.sin(x_j - x_i)
        return out if edge_weight is None else edge_weight.view(-1, 1) * out

    def message_and_aggregate(  # type: ignore[override]
        self,
        adj_t: Adj,
        x: OptTensor,
        h: OptTensor,
    ) -> Tensor:
        r"""Computes the aggregated coupling term for sparse adjacency
        inputs as sparse-dense matrix products with :obj:`adj_t`, whose values
        are the coefficients :math:`a_{i,j}`.

        Either :obj:`x` or :obj:`h` is given: for the default formulation,
        :obj:`x` holds the phases :math:`\mathbf{X}`, and the coupling term
        :math:`\sum_j a_{i,j} \sin(\mathbf{x}_j - \mathbf{x}_i)` is obtained
        from a single product with :math:`[\sin(\mathbf{X}) \, \Vert \,
        \cos(\mathbf{X})]`. With :obj:`mean_field=True`, :obj:`h` holds
        :math:`[\sin(\mathbf{X}) \, \Vert \, \cos(\mathbf{X}) \, \Vert \,
        \mathbf{X}]`, and its product with :obj:`adj_t` is returned as is.
        """
        if h is not None:  # Mean-field, `h = [sin(X) || cos(X) || X]`.
            return spmm(adj_t, h)

        assert x is not None
        sin_x, cos_x = x.sin(), x.cos()
        out = spmm(adj_t, torch.cat([sin_x, cos_x], dim=-1))
        sin_aggr, cos_aggr = out.split(x.size(-1), dim=-1)
        return sin_aggr * cos_x - cos_aggr * sin_x

    def __repr__(self) -> str:
        args = [
            f'{self.in_channels}',
            f'coupling={self.coupling}',
            f'time={self.time}',
            f'method={self.method!r}',
            f'heads={self.heads}' if self.attention else 'attention=False',
        ]
        # Further options are only shown if they apply and differ from their
        # defaults (`step_size` only affects fixed-grid methods, and the
        # attention options only affect `attention=True`):
        defaults: Dict[str, Any] = {}
        if self.method in FIXED_GRID_METHODS:
            defaults['step_size'] = 1.0
        if self.attention:
            defaults.update(attention_channels=self.in_channels,
                            normalization='softmax', normalize_over='target')
        defaults.update(mean_field=False, detach_omega=False,
                        add_self_loops=True, adjoint=False)
        for name, default in defaults.items():
            value = getattr(self, name)
            if value != default:
                args.append(f'{name}={value!r}')
        return f'{self.__class__.__name__}({", ".join(args)})'
