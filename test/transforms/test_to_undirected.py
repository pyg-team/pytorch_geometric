import torch

from torch_geometric.data import Batch, Data, HeteroData
from torch_geometric.transforms import ToUndirected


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


def test_to_undirected_with_duplicates():
    edge_index = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 2]])
    edge_weight = torch.ones(4)

    data = Data(edge_index=edge_index, edge_weight=edge_weight, num_nodes=3)
    data = ToUndirected()(data)
    assert len(data) == 3
    assert data.edge_index.tolist() == [[0, 0, 1, 1, 2], [0, 1, 0, 2, 1]]
    assert data.edge_weight.tolist() == [2, 2, 2, 1, 1]
    assert data.num_nodes == 3


def test_to_undirected_batch():
    graphs = [
        Data(edge_index=torch.tensor([[0, 1], [1, 2]]),
             edge_attr=torch.tensor([1., 2.]), num_nodes=3),
        Data(edge_index=torch.empty((2, 0), dtype=torch.long),
             edge_attr=torch.empty(0), num_nodes=1),
        Data(edge_index=torch.tensor([[0, 1], [1, 0]]),
             edge_attr=torch.tensor([3., 4.]), num_nodes=2),
    ]
    batch = Batch.from_data_list(graphs, follow_batch=['edge_attr'])
    transform = ToUndirected()
    out = transform(batch)

    for graph, actual, original in zip(graphs, out.to_data_list(),
                                       batch.to_data_list()):
        expected = transform(graph)
        assert torch.equal(actual.edge_index, expected.edge_index)
        assert torch.equal(actual.edge_attr, expected.edge_attr)
        assert torch.equal(original.edge_index, graph.edge_index)
        assert torch.equal(original.edge_attr, graph.edge_attr)
    assert out.edge_attr_batch.tolist() == [0, 0, 0, 0, 2, 2]
    assert out.edge_attr_ptr.tolist() == [0, 4, 4, 6]


def test_to_undirected_batch_with_graph_targets():
    # The total number of edges matches the number of graph labels, but the
    # per-graph counts differ.
    graphs = [
        Data(
            edge_index=torch.tensor([[0, 1], [1, 2]]),
            edge_attr=torch.tensor([7., 8.]),
            y=torch.tensor([17]),
            num_nodes=3,
        ),
        Data(edge_index=torch.empty((2, 0), dtype=torch.long),
             edge_attr=torch.empty(0), y=torch.tensor([23]), num_nodes=2),
    ]
    batch = Batch.from_data_list(graphs, follow_batch=['y'])
    out = ToUndirected()(batch)

    assert out.y.tolist() == [17, 23]
    assert out.y_batch.tolist() == [0, 1]
    assert out.y_ptr.tolist() == [0, 1, 2]
    first, second = out.to_data_list()
    assert first.y.item() == 17 and second.y.item() == 23
    assert first.edge_attr.tolist() == [7., 7., 8., 8.]
    assert second.edge_attr.numel() == 0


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
    data['v', 'w'].edge_index = edge_index
    data['v', 'w'].edge_weight = edge_weight
    data['v', 'w'].edge_attr = edge_attr

    from torch_geometric.transforms import ToUndirected

    assert not data.is_undirected()
    data = ToUndirected()(data)
    assert data.is_undirected()

    assert data['v', 'v'].edge_index.tolist() == [[0, 1, 2, 3], [1, 0, 3, 2]]
    assert data['v', 'v'].edge_weight.tolist() == edge_weight[perm].tolist()
    assert data['v', 'v'].edge_attr.tolist() == edge_attr[perm].tolist()
    assert data['v', 'w'].edge_index.tolist() == edge_index.tolist()
    assert data['v', 'w'].edge_weight.tolist() == edge_weight.tolist()
    assert data['v', 'w'].edge_attr.tolist() == edge_attr.tolist()
    assert data['w', 'v'].edge_index.tolist() == [[3, 1], [2, 0]]
    assert data['w', 'v'].edge_weight.tolist() == edge_weight.tolist()
    assert data['w', 'v'].edge_attr.tolist() == edge_attr.tolist()
