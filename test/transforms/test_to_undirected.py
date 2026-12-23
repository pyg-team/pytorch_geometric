import pytest
import torch

from torch_geometric.data import Batch, Data, HeteroData
from torch_geometric.testing import withPackage
from torch_geometric.transforms import ToUndirected
from torch_geometric.utils import from_dgl, from_networkx, to_networkx


def test_to_undirected():
    assert str(ToUndirected()) == 'ToUndirected()'

    edge_index = torch.tensor([[2, 0, 2], [3, 1, 0]])
    edge_weight = torch.randn(edge_index.size(1))
    edge_attr = torch.randn(edge_index.size(1), 8)

    perm = torch.tensor([1, 2, 1, 2, 0, 0])

    data = Data(edge_index=edge_index, edge_weight=edge_weight,
                edge_attr=edge_attr, num_nodes=4)
    data = ToUndirected()(data)
    assert len(data) == 4
    assert data.edge_index.tolist() == [[0, 0, 1, 2, 2, 3], [1, 2, 0, 0, 3, 2]]
    assert data.edge_weight.tolist() == edge_weight[perm].tolist()
    assert data.edge_attr.tolist() == edge_attr[perm].tolist()
    assert data.num_nodes == 4


def test_to_undirected_single_edge():
    data = Data(edge_index=torch.tensor([[0], [1]]), num_nodes=3,
                edge_attr=torch.tensor([1.]), edge_label=torch.tensor([3]),
                time=torch.tensor([2]), y=torch.tensor([7]))

    out = ToUndirected()(data)
    assert out.edge_index.tolist() == [[0, 1], [1, 0]]
    assert out.edge_attr.tolist() == [1., 1.]
    assert out.edge_label.tolist() == [3, 3]
    assert out.time.tolist() == [2, 2]
    assert data.edge_index.tolist() == [[0], [1]]
    assert data.edge_attr.tolist() == [1.]
    assert data.y.tolist() == [7]
    assert out.y.tolist() == [7]
    assert not out.is_node_attr('y')
    assert not out.is_edge_attr('y')


@pytest.mark.parametrize(
    'edge_index, y',
    [
        ([[], []], [7]),
        ([[0], [1]], 7),
        ([[0], [0]], [7]),  # A self-loop would double the label.
        ([[0], [1]], [[7, 8]]),
        ([[0, 1], [1, 2]], [7]),
        ([[0, 1], [1, 0]], [7, 8]),
    ])
def test_to_undirected_preserves_target(edge_index, y):
    data = Data(edge_index=torch.tensor(edge_index, dtype=torch.long),
                num_nodes=3, y=torch.tensor(y))
    out = ToUndirected()(data)
    assert torch.equal(out.y, data.y)
    assert not out.is_edge_attr('y')
    assert not out.is_node_attr('y')


def test_to_undirected_node_target():
    # Nodes and edges have the same count before the transform.
    data = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]), num_nodes=3,
                y=torch.tensor([1, 2, 3]))
    assert data.is_node_attr('y')
    out = ToUndirected()(data)
    assert out.is_node_attr('y')
    assert out.subgraph(torch.tensor([0, 2])).y.tolist() == [1, 3]


def test_to_undirected_preserves_target_in_edge_subgraph():
    # The graph target matches the edge count only after adding reverse edges.
    data = Data(edge_index=torch.tensor([[0], [1]]), num_nodes=3,
                y=torch.tensor([7, 9]))
    out = ToUndirected()(data).clone()
    assert not out.is_edge_attr('y')
    assert out.edge_subgraph(torch.tensor([0])).y.tolist() == [7, 9]
    out.y = torch.tensor([1, 2, 3])
    assert out.is_node_attr('y')


@pytest.mark.parametrize('edge_attrs, num_nodes', [(None, 2), (['y'], 3)])
def test_to_undirected_homogeneous_edge_target(edge_attrs, num_nodes):
    data = HeteroData()
    data.graph_target = torch.tensor([9])
    data['v'].num_nodes = num_nodes
    data['v', 'v'].edge_index = torch.tensor([[0], [1]])
    data['v', 'v'].y = torch.tensor([7])

    homogeneous = data.to_homogeneous(edge_attrs=edge_attrs)
    out = ToUndirected()(homogeneous)
    assert out.y.tolist() == [7, 7]
    assert out.graph_target.tolist() == [9]
    recovered = out.to_heterogeneous()
    assert recovered['v', 'v'].y.tolist() == [7, 7]
    assert recovered.graph_target.tolist() == [9]
    assert homogeneous.y.tolist() == [7]

    mapping = homogeneous.to_dict()
    assert set(mapping) == set(homogeneous.keys())
    restored = ToUndirected()(Data.from_dict(mapping))
    assert torch.equal(restored.y, out.y)
    assert torch.equal(restored.graph_target, out.graph_target)


def test_to_undirected_batched_edge_target():
    data = HeteroData()
    data['v'].num_nodes = 3
    data['v', 'v'].edge_index = torch.tensor([[0], [1]])
    data['v', 'v'].y = torch.tensor([7])
    graph = data.to_homogeneous()
    batch = Batch.from_data_list([graph, graph])
    out = ToUndirected()(batch)
    assert out.y.tolist() == [7, 7, 7, 7]
    assert out[1].edge_index.tolist() == [[0, 1], [1, 0]]
    assert out[1].y.tolist() == [7, 7]
    item = batch.to_data_list()[0]
    assert ToUndirected()(item).y.tolist() == [7, 7]

    # Reusing the key for a graph target must not inherit an old edge role.
    del item.y
    item.y = torch.tensor([9])
    assert ToUndirected()(item).y.tolist() == [9]
    assert ToUndirected()(graph).y.tolist() == [7, 7]
    batch = Batch.from_data_list([graph, graph], exclude_keys=['y'])
    batch.y = torch.tensor([9, 10])
    assert ToUndirected()(batch).y.tolist() == [9, 10]


def test_to_undirected_follow_batch():
    data = Data(edge_index=torch.tensor([[0], [1]]), num_nodes=3,
                edge_weight=torch.tensor([4.]), y=torch.tensor([7]))
    batch = Batch.from_data_list([data, data],
                                 follow_batch=['edge_index', 'y'])
    out = ToUndirected()(batch)
    assert out.edge_index_batch.tolist() == [0, 0, 1, 1]
    assert out.edge_index_ptr.tolist() == [0, 2, 4]
    assert out.y_batch.tolist() == [0, 1]
    assert out.y_ptr.tolist() == [0, 1, 2]
    assert out[1].edge_index.tolist() == [[0, 1], [1, 0]]
    assert out[1].edge_weight.tolist() == [4., 4.]
    assert batch[1].edge_index.tolist() == [[0], [1]]


@pytest.mark.parametrize('reverse', [False, True])
def test_to_undirected_mixed_targets(reverse):
    data = HeteroData()
    data['v'].num_nodes = 3
    data['v', 'v'].edge_index = torch.tensor([[0], [1]])
    data.y = torch.tensor([7])
    graph = data.to_homogeneous()
    del data.y
    data['v', 'v'].y = torch.tensor([5])
    edge = data.to_homogeneous()

    graphs = [edge, graph] if reverse else [graph, edge]
    expected = [[5, 5], [7]] if reverse else [[7], [5, 5]]
    batch = Batch.from_data_list(graphs, follow_batch=['y'])
    batch.tag = 'test'
    out = [ToUndirected()(g).y.tolist() for g in batch.to_data_list()]
    assert out == expected
    out = ToUndirected()(batch)
    assert [g.y.tolist() for g in out.to_data_list()] == expected
    assert out.tag == 'test'
    assert out.y_batch.tolist() == ([0, 0, 1] if reverse else [0, 1, 1])
    assert batch.y_ptr.tolist() == [0, 1, 2]


@withPackage('networkx')
def test_to_undirected_networkx_target():
    import networkx as nx

    graph = nx.DiGraph()
    graph.add_nodes_from([0, 1])
    graph.add_edge(0, 1, y=7)
    graph.graph['target'] = [3, 4]
    out = ToUndirected()(from_networkx(graph))
    assert out.y.tolist() == [7, 7]
    assert to_networkx(out, edge_attrs=['y'])[1][0]['y'] == 7
    assert not out.is_node_attr('target')
    assert not out.is_edge_attr('target')

    del graph[0][1]['y']
    graph.graph['y'] = [7]
    assert ToUndirected()(from_networkx(graph)).y.tolist() == [7]


@withPackage('networkx')
def test_replaced_graph_target():
    import networkx as nx

    graph = nx.DiGraph(y=[7])
    graph.add_nodes_from([0, 1, 2])
    graph.add_edge(0, 1)
    data = from_networkx(graph)
    assert not data.is_node_attr('y')
    data.y = torch.tensor([10, 20, 30])
    assert data.is_node_attr('y')
    assert data.subgraph(torch.tensor([0, 1])).y.tolist() == [10, 20]


@withPackage('dgl')
def test_to_undirected_dgl_edge_target():
    import dgl

    graph = dgl.graph(([0], [1]), num_nodes=3)
    graph.ndata['x'] = torch.ones(3, 1)
    graph.edata['y'] = torch.tensor([7])
    assert ToUndirected()(from_dgl(graph)).y.tolist() == [7, 7]


def test_to_undirected_with_duplicates():
    edge_index = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 2]])
    edge_weight = torch.ones(4)

    data = Data(edge_index=edge_index, edge_weight=edge_weight, num_nodes=3,
                y=torch.tensor([7, 8, 9, 10]))
    data = ToUndirected()(data)
    assert len(data) == 4
    assert data.y.tolist() == [7, 8, 9, 10]
    assert data.edge_index.tolist() == [[0, 0, 1, 1, 2], [0, 1, 0, 2, 1]]
    assert data.edge_weight.tolist() == [2, 2, 2, 1, 1]
    assert data.num_nodes == 3


def test_hetero_to_undirected():
    edge_index = torch.tensor([[2, 0], [3, 1]])
    edge_weight = torch.randn(edge_index.size(1))
    edge_attr = torch.randn(edge_index.size(1), 8)

    perm = torch.tensor([1, 1, 0, 0])

    data = HeteroData()
    data['v'].num_nodes = 4
    data['w'].num_nodes = 4
    data['v', 'v'].edge_index = edge_index
    data['v', 'v'].edge_weight = edge_weight
    data['v', 'v'].edge_attr = edge_attr
    data['v', 'v'].y = torch.tensor([7, 8])
    data['v', 'w'].edge_index = edge_index
    data['v', 'w'].edge_weight = edge_weight
    data['v', 'w'].edge_attr = edge_attr

    assert not data.is_undirected()
    data = ToUndirected()(data)
    assert data.is_undirected()

    assert data['v', 'v'].edge_index.tolist() == [[0, 1, 2, 3], [1, 0, 3, 2]]
    assert data['v', 'v'].edge_weight.tolist() == edge_weight[perm].tolist()
    assert data['v', 'v'].edge_attr.tolist() == edge_attr[perm].tolist()
    assert data['v', 'v'].y.tolist() == [8, 8, 7, 7]
    assert data['v', 'w'].edge_index.tolist() == edge_index.tolist()
    assert data['v', 'w'].edge_weight.tolist() == edge_weight.tolist()
    assert data['v', 'w'].edge_attr.tolist() == edge_attr.tolist()
    assert data['w', 'v'].edge_index.tolist() == [[3, 1], [2, 0]]
    assert data['w', 'v'].edge_weight.tolist() == edge_weight.tolist()
    assert data['w', 'v'].edge_attr.tolist() == edge_attr.tolist()
