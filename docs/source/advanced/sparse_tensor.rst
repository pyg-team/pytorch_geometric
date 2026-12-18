Memory-Efficient Aggregations
=============================

.. warning::

    Support for ``torch_sparse.SparseTensor`` is deprecated and was removed in PyG 2.9.
    PyG 2.9 and later ignore ``torch-sparse`` when installed.
    Use a native PyTorch sparse tensor or :class:`~torch_geometric.EdgeIndex` when upgrading.

The :class:`~torch_geometric.nn.conv.message_passing.MessagePassing` interface of :pyg:`PyG` relies on a gather-scatter scheme to aggregate messages from neighboring nodes.
For example, consider the message passing layer

.. math::

    \mathbf{x}^{\prime}_i = \sum_{j \in \mathcal{N}(i)} \textrm{MLP}(\mathbf{x}_j - \mathbf{x}_i),

that can be implemented as:

.. code-block:: python

    from torch_geometric.nn import MessagePassing

    x = ...           # Node features of shape [num_nodes, num_features]
    edge_index = ...  # Edge indices of shape [2, num_edges]

    class MyConv(MessagePassing):
        def __init__(self):
            super().__init__(aggr="add")

        def forward(self, x, edge_index):
            return self.propagate(edge_index, x=x)

        def message(self, x_i, x_j):
            return MLP(x_j - x_i)

Under the hood, the :class:`~torch_geometric.nn.conv.message_passing.MessagePassing` implementation produces a code that looks as follows:

.. code-block:: python

    from torch_geometric.utils import scatter

    x = ...           # Node features of shape [num_nodes, num_features]
    edge_index = ...  # Edge indices of shape [2, num_edges]

    x_j = x[edge_index[0]]  # Source node features [num_edges, num_features]
    x_i = x[edge_index[1]]  # Target node features [num_edges, num_features]

    msg = MLP(x_j - x_i)  # Compute message for each edge

    # Aggregate messages based on target node indices
    out = scatter(msg, edge_index[1], dim=0, dim_size=x.size(0), reduce='sum')

While the gather-scatter formulation generalizes to a lot of useful GNN implementations, it has the disadvantage of explicitly materalizing :obj:`x_j` and :obj:`x_i`, resulting in a high memory footprint on large and dense graphs.

Luckily, not all GNNs need to be implemented by explicitly materalizing :obj:`x_j` and/or :obj:`x_i`.
In some cases, GNNs can also be implemented as a simple-sparse matrix multiplication.
As a general rule of thumb, this holds true for GNNs that do not make use of the central node features :obj:`x_i` or multi-dimensional edge features when computing messages.
For example, the :class:`~torch_geometric.nn.conv.GINConv` layer

.. math::

    \mathbf{x}^{\prime}_i = \textrm{MLP} \left( (1 + \epsilon) \cdot \mathbf{x}_i + \sum_{j \in \mathcal{N}(i)} \mathbf{x}_j \right),

is equivalent to computing

.. math::

    \mathbf{X}^{\prime} = \textrm{MLP} \left( (1 + \epsilon) \cdot \mathbf{X} + \mathbf{A}\mathbf{X} \right),

where :math:`\mathbf{A}` denotes a sparse adjacency matrix of shape :obj:`[num_nodes, num_nodes]`.
This formulation allows to leverage dedicated and fast sparse-matrix multiplication implementations.

The :class:`~torch_geometric.nn.conv.message_passing.MessagePassing` interface accepts both edge indices and native PyTorch sparse adjacency matrices.
For the default source-to-target flow, pass the **transposed adjacency** :obj:`adj_t`.
Each row represents a target node and each column represents a source node.
You can build it directly in compressed sparse row (CSR) format by reversing the rows of :obj:`edge_index`.
Specify the size to include isolated nodes.

.. code-block:: python

    import torch
    from torch_geometric.utils import spmm, to_torch_csr_tensor

    x = torch.randn(4, 16)
    edge_index = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]])
    adj_t = to_torch_csr_tensor(edge_index.flip(0), size=x.size(0))

    rowptr = adj_t.crow_indices()
    col = adj_t.col_indices()
    value = adj_t.values()
    out = spmm(adj_t, x, reduce="sum")

For example, :class:`~torch_geometric.nn.conv.GCNConv` and :class:`~torch_geometric.nn.conv.GINConv` produce the same results with either input on this graph.

.. code-block:: python

    from torch.nn import Linear, ReLU, Sequential
    from torch_geometric.nn import GCNConv, GINConv

    conv = GCNConv(16, 32)
    torch.testing.assert_close(conv(x, edge_index), conv(x, adj_t))

    conv = GINConv(nn=Sequential(Linear(16, 32), ReLU(), Linear(32, 32)))
    torch.testing.assert_close(conv(x, edge_index), conv(x, adj_t))

A layer can fuse message computation and aggregation by implementing :meth:`~torch_geometric.nn.conv.MessagePassing.message_and_aggregate`.
When the layer receives a sparse adjacency matrix, this method can use :func:`~torch_geometric.utils.spmm` to avoid materializing one feature vector per edge.
Here is a simplified GIN layer.

.. code-block:: python

    from torch_geometric.nn import MessagePassing

    class MyGINConv(MessagePassing):
        def __init__(self, mlp, eps=0.0):
            super().__init__(aggr="add")
            self.mlp = mlp
            self.eps = eps

        def forward(self, x, edge_index):
            out = self.propagate(edge_index, x=x)
            return self.mlp((1 + self.eps) * x + out)

        def message(self, x_j):
            return x_j

        def message_and_aggregate(self, adj_t, x):
            return spmm(adj_t, x, reduce=self.aggr)

To convert a dataset, apply :class:`~torch_geometric.transforms.ToSparseTensor` after any transforms that require :obj:`edge_index`.
By default, it stores the transposed adjacency in :obj:`data.adj_t` and removes :obj:`data.edge_index`.

.. code-block:: python

    import torch
    import torch.nn.functional as F

    from torch_geometric.nn import GCNConv
    import torch_geometric.transforms as T
    from torch_geometric.datasets import Planetoid

    dataset = Planetoid("Planetoid", name="Cora", transform=T.ToSparseTensor())
    data = dataset[0]
    assert data.adj_t.layout == torch.sparse_csr


    class GNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = GCNConv(dataset.num_features, 16, cached=True)
            self.conv2 = GCNConv(16, dataset.num_classes, cached=True)

        def forward(self, x, adj_t):
            x = self.conv1(x, adj_t)
            x = F.relu(x)
            x = self.conv2(x, adj_t)
            return F.log_softmax(x, dim=1)

    model = GNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def train(data):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.adj_t)
        loss = F.nll_loss(out, data.y)
        loss.backward()
        optimizer.step()
        return float(loss)

    for epoch in range(1, 201):
        loss = train(data)

For layers that use edge weights or multidimensional edge features, store them as the values of the sparse adjacency.
For example, :class:`~torch_geometric.nn.conv.GMMConv` accepts a sparse COO tensor with a vector of features per edge.

.. code-block:: python

    from torch_geometric.nn import GMMConv
    from torch_geometric.utils import to_torch_coo_tensor

    edge_attr = torch.rand(edge_index.size(1), 3)
    adj_t = to_torch_coo_tensor(edge_index.flip(0), edge_attr, size=x.size(0))
    conv = GMMConv(16, 32, dim=3, kernel_size=5)
    torch.testing.assert_close(conv(x, edge_index, edge_attr), conv(x, adj_t))

Some operations still require :obj:`edge_index`.
Use :func:`~torch_geometric.utils.to_edge_index` and reverse the rows to recover the source-to-target orientation.
The converted edge order can differ from the original order.
Converting to a sparse matrix coalesces duplicate edges, so keep the original edge list if you need to distinguish parallel edges.

.. code-block:: python

    from torch_geometric.utils import to_edge_index

    index, edge_attr = to_edge_index(adj_t)
    edge_index = index.flip(0)
