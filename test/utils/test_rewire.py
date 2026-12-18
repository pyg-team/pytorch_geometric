import torch

from torch_geometric.utils import is_undirected, rewire_edges, to_undirected


def test_rewire_edges():
    edges = to_undirected(torch.tensor([[0, 2], [1, 3]]))
    out = rewire_edges(edges, num_swaps=1)
    assert is_undirected(out)
    assert torch.equal(out[0].bincount(), edges[0].bincount())
    assert not ((out[0] == 0) & (out[1] == 1)).any()


def test_rewire_edges_multiple_rounds():
    row = torch.arange(12)
    edges = to_undirected(torch.stack([row, (row + 1) % 12]))
    out = rewire_edges(edges)
    assert is_undirected(out)
    assert torch.equal(out[0].bincount(), edges[0].bincount())
    assert not (out[0] == out[1]).any()
    assert out.unique(dim=1).size(1) == edges.size(1)


def test_rewire_edges_complete_graph():
    edges = torch.triu_indices(4, 4, offset=1)
    out = rewire_edges(to_undirected(edges))
    assert torch.equal(to_undirected(out), to_undirected(edges))
