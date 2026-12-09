from typing import Callable, Optional, Tuple

import pytest
import torch
from torch import Tensor

from torch_geometric.nn import (
    GIN,
    GraphNorm,
    GraphSizeNorm,
    HypergraphConv,
    InstanceNorm,
    LayerNorm,
    MeanSubtractionNorm,
    PairNorm,
    RGCNConv,
    TopKPooling,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.nn.resolver import aggregation_resolver
from torch_geometric.testing import withPackage
from torch_geometric.utils import (
    add_self_loops,
    degree,
    index_to_mask,
    one_hot,
    scatter,
    softmax,
    to_dense_adj,
    to_dense_batch,
)


def get_batch(
    num_graphs: int,
    num_nodes: int,
    num_edges: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    r"""Returns a mini-batch of :obj:`num_graphs` random graphs, each holding
    :obj:`num_nodes` nodes and :obj:`num_edges` edges.
    """
    x = torch.randn(num_graphs * num_nodes, 8)
    batch = torch.arange(num_graphs).repeat_interleave(num_nodes)
    offset = num_nodes * torch.arange(num_graphs).repeat_interleave(num_edges)
    edge_index = torch.randint(num_nodes, (2, num_graphs * num_edges)) + offset
    return x, edge_index, batch


def check_export(
    func: Callable[[Tensor, Tensor, Tensor], Tensor],
    module: Optional[torch.nn.Module] = None,
) -> None:
    r"""Exports :obj:`func(x, edge_index, batch)` via
    :meth:`torch.export.export` and ensures that the exported program is still
    correct for mini-batches with a different number of nodes, edges and
    examples, *i.e.* that none of them got specialized during export.
    """
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.module = module  # Register parameters and buffers (if any).

        def forward(self, x: Tensor, edge_index: Tensor,
                    batch: Tensor) -> Tensor:
            return func(x, edge_index, batch)

    model = Model().eval()
    args = get_batch(num_graphs=3, num_nodes=5, num_edges=12)

    dim = torch.export.Dim.AUTO
    dynamic_shapes = ({0: dim}, {1: dim}, {0: dim})
    program = torch.export.export(model, args, dynamic_shapes=dynamic_shapes)
    exported_model = program.module()

    other_args = get_batch(num_graphs=5, num_nodes=7, num_edges=20)
    for inputs in [args, other_args]:
        expected = model(*inputs)
        out = exported_model(*inputs)
        assert out.size() == expected.size()
        assert torch.allclose(out, expected, atol=1e-6)


@withPackage('torch>=2.10.0')
@pytest.mark.parametrize('reduce', ['sum', 'mean', 'min', 'max', 'mul'])
def test_export_scatter(reduce):
    check_export(lambda x, _, batch: scatter(x, batch, dim=0, reduce=reduce))


@withPackage('torch>=2.10.0')
def test_export_scatter_empty():
    class Model(torch.nn.Module):
        def forward(self, x: Tensor, index: Tensor) -> Tensor:
            return scatter(x, index, dim=0, reduce='sum')

    args = (torch.randn(6, 8), torch.tensor([0, 0, 1, 1, 2, 2]))
    dim = torch.export.Dim.AUTO
    dynamic_shapes = ({0: dim}, {0: dim})
    program = torch.export.export(Model(), args, dynamic_shapes=dynamic_shapes)

    # The exported program should still be able to handle empty inputs:
    out = program.module()(torch.randn(0, 8), torch.empty(0, dtype=torch.long))
    assert out.size() == (0, 8)


@withPackage('torch>=2.10.0')
@pytest.mark.parametrize('pool', [
    global_add_pool,
    global_mean_pool,
    global_max_pool,
])
def test_export_global_pool(pool):
    check_export(lambda x, _, batch: pool(x, batch))


@withPackage('torch>=2.10.0')
@pytest.mark.parametrize('aggr', [
    'sum',
    'mean',
    'min',
    'max',
    'mul',
    'var',
    'std',
    'softmax',
    'powermean',
])
def test_export_aggregation(aggr):
    module = aggregation_resolver(aggr)
    check_export(lambda x, _, batch: module(x, batch), module)


@withPackage('torch>=2.12.0')
def test_export_median_aggregation():
    module = aggregation_resolver('median')
    check_export(lambda x, _, batch: module(x, batch), module)


@withPackage('torch>=2.10.0')
def test_export_multi_aggregation():
    module = aggregation_resolver('multi', aggrs=['mean', 'max', 'std'])
    check_export(lambda x, _, batch: module(x, batch), module)


@withPackage('torch>=2.10.0')
@pytest.mark.parametrize('norm', [
    GraphNorm(8),
    InstanceNorm(8),
    LayerNorm(8, mode='graph'),
    GraphSizeNorm(),
    MeanSubtractionNorm(),
    PairNorm(),
])
def test_export_norm(norm):
    check_export(lambda x, _, batch: norm(x, batch), norm)


@withPackage('torch>=2.10.0')
def test_export_to_dense_batch():
    check_export(lambda x, _, batch: to_dense_batch(x, batch)[0])
    check_export(lambda x, _, batch: to_dense_batch(x, batch)[1])


@withPackage('torch>=2.10.0')
def test_export_to_dense_adj():
    check_export(lambda _, edge_index, batch: to_dense_adj(edge_index, batch))
    check_export(lambda _, edge_index, batch: to_dense_adj(
        edge_index, batch, batch_size=6, max_num_nodes=4))


@withPackage('torch>=2.10.0')
def test_export_num_nodes():
    check_export(lambda _, edge_index, __: degree(edge_index[0]))
    check_export(lambda _, edge_index, __: add_self_loops(edge_index)[0])
    check_export(
        lambda x, edge_index, _: softmax(x[edge_index[0]], edge_index[1]))


@withPackage('torch>=2.10.0')
def test_export_one_hot():
    check_export(lambda _, __, batch: one_hot(batch))


@withPackage('torch>=2.10.0')
def test_export_index_to_mask():
    check_export(lambda _, edge_index, __: index_to_mask(edge_index[0]))


@withPackage('torch>=2.10.0')
def test_export_rgcn_conv():
    conv = RGCNConv(8, 16, num_relations=3)
    check_export(
        lambda x, edge_index, _: conv(x, edge_index, edge_index[0] % 3), conv)


@withPackage('torch>=2.10.0')
def test_export_hypergraph_conv():
    conv = HypergraphConv(8, 16)
    check_export(lambda x, edge_index, _: conv(x, edge_index), conv)


@withPackage('torch>=2.10.0')
def test_export_graph_classification():
    class GNN(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gnn = GIN(8, 16, num_layers=2, norm='graph_norm')
            self.pool = TopKPooling(16, ratio=0.5)
            self.lin = torch.nn.Linear(16, 4)

        def forward(self, x: Tensor, edge_index: Tensor,
                    batch: Tensor) -> Tensor:
            x = self.gnn(x, edge_index, batch=batch)
            x, edge_index, _, batch, _, _ = self.pool(x, edge_index,
                                                      batch=batch)
            return self.lin(global_mean_pool(x, batch))

    model = GNN()
    check_export(model, model)
