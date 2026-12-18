from collections import Counter, deque
from itertools import combinations

import pytest
import torch

from torch_geometric import seed_everything
from torch_geometric.testing import withCUDA
from torch_geometric.utils import (
    add_random_edge,
    coalesce,
    degree_preserving_rewire,
    erdos_renyi_graph,
    is_undirected,
    mask_feature,
    shuffle_node,
    sort_edge_index,
    to_undirected,
)


def test_shuffle_node():
    x = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.float)

    out = shuffle_node(x, training=False)
    assert out[0].tolist() == x.tolist()
    assert out[1].tolist() == list(range(len(x)))

    torch.manual_seed(5)
    out = shuffle_node(x)
    assert out[0].tolist() == [[3.0, 4.0, 5.0], [0.0, 1.0, 2.0]]
    assert out[1].tolist() == [1, 0]

    torch.manual_seed(10)
    x = torch.arange(21).view(7, 3).to(torch.float)
    batch = torch.tensor([0, 0, 1, 1, 2, 2, 2])
    out = shuffle_node(x, batch)
    assert out[0].tolist() == [[3.0, 4.0, 5.0], [0.0, 1.0, 2.0],
                               [9.0, 10.0, 11.0], [6.0, 7.0, 8.0],
                               [12.0, 13.0, 14.0], [18.0, 19.0, 20.0],
                               [15.0, 16.0, 17.0]]
    assert out[1].tolist() == [1, 0, 3, 2, 4, 6, 5]


def test_mask_feature():
    x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
                     dtype=torch.float)

    out = mask_feature(x, training=False)
    assert out[0].tolist() == x.tolist()
    assert torch.all(out[1])

    torch.manual_seed(4)
    out = mask_feature(x)
    assert out[0].tolist() == [[1.0, 2.0, 0.0, 0.0], [5.0, 6.0, 0.0, 0.0],
                               [9.0, 10.0, 0.0, 0.0]]
    assert out[1].tolist() == [[True, True, False, False]]

    torch.manual_seed(5)
    out = mask_feature(x, mode='row')
    assert out[0].tolist() == [[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0],
                               [9.0, 10.0, 11.0, 12.0]]
    assert out[1].tolist() == [[True], [False], [True]]

    torch.manual_seed(7)
    out = mask_feature(x, mode='all')
    assert out[0].tolist() == [[1.0, 0.0, 3.0, 4.0], [0.0, 0.0, 0.0, 8.0],
                               [0.0, 10.0, 11.0, 12.0]]

    assert out[1].tolist() == [[True, False, True, True],
                               [False, False, False, True],
                               [False, True, True, True]]

    torch.manual_seed(7)
    out = mask_feature(x, mode='all', fill_value=-1)
    assert out[0].tolist() == [[1.0, -1.0, 3.0, 4.0], [-1.0, -1.0, -1.0, 8.0],
                               [-1.0, 10.0, 11.0, 12.0]]

    assert out[1].tolist() == [[True, False, True, True],
                               [False, False, False, True],
                               [False, True, True, True]]


def test_add_random_edge():
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    out = add_random_edge(edge_index, p=0.5, training=False)
    assert out[0].tolist() == edge_index.tolist()
    assert out[1].tolist() == [[], []]

    seed_everything(5)
    out = add_random_edge(edge_index, p=0.5)
    assert out[0].tolist() == [[0, 1, 1, 2, 2, 3, 3, 1, 2],
                               [1, 0, 2, 1, 3, 2, 0, 3, 0]]
    assert out[1].tolist() == [[3, 1, 2], [0, 3, 0]]

    seed_everything(6)
    out = add_random_edge(edge_index, p=0.5, force_undirected=True)
    assert out[0].tolist() == [[0, 1, 1, 2, 2, 3, 1, 3],
                               [1, 0, 2, 1, 3, 2, 3, 1]]
    assert out[1].tolist() == [[1, 3], [3, 1]]
    assert is_undirected(out[0])
    assert is_undirected(out[1])

    # Test for bipartite graph:
    seed_everything(7)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [2, 3, 1, 4, 2, 1]])
    with pytest.raises(RuntimeError, match="not supported for bipartite"):
        add_random_edge(edge_index, force_undirected=True, num_nodes=(6, 5))
    out = add_random_edge(edge_index, p=0.5, num_nodes=(6, 5))
    assert out[0].tolist() == [[0, 1, 2, 3, 4, 5, 2, 0, 2],
                               [2, 3, 1, 4, 2, 1, 0, 4, 2]]
    assert out[1].tolist() == [[2, 0, 2], [0, 4, 2]]


@pytest.mark.parametrize('undirected', [False, True])
@withCUDA
def test_degree_preserving_rewire(undirected, device):
    torch.manual_seed(10)
    num_nodes = 51  # Includes a node with no incident edges.
    edge_index = erdos_renyi_graph(50, 0.2, directed=not undirected)
    edge_index = edge_index.flip(1).to(device)

    torch.manual_seed(42)
    out = degree_preserving_rewire(edge_index, num_nodes=num_nodes)
    assert out.device == device
    assert out.dtype == torch.long
    assert out.shape == edge_index.shape
    assert torch.equal(out, coalesce(out))
    assert not torch.equal(out, coalesce(edge_index))
    assert (out[0] != out[1]).all()
    assert is_undirected(out) == undirected
    for before, after in zip(edge_index, out):
        assert torch.equal(before.bincount(minlength=num_nodes),
                           after.bincount(minlength=num_nodes))

    # Auto-detection and the default number of attempts produce the same
    # results as explicit values.
    num_edges = edge_index.size(1) // (2 if undirected else 1)
    torch.manual_seed(42)
    assert torch.equal(
        out, degree_preserving_rewire(edge_index, 10 * num_edges, undirected))


def test_degree_preserving_rewire_single_attempt():
    edge_index = torch.tensor([[0, 2], [1, 3]])
    # Rejection occurs on this graph only when the same slot is chosen twice.
    # A single attempt can return either the original or the swapped graph.
    torch.manual_seed(7)
    targets = {
        tuple(
            degree_preserving_rewire(edge_index, num_attempts=1)[1].tolist())
        for _ in range(32)
    }
    assert targets == {(1, 3), (3, 1)}


@pytest.mark.parametrize('undirected', [False, True])
def test_degree_preserving_rewire_forbidden(undirected):
    edge_index = torch.tensor([[0, 2], [1, 3]])
    if undirected:
        edge_index = to_undirected(edge_index)
        # Block the other two matchings by using opposite orientations.
        forbidden = torch.tensor([[0, 3], [2, 0]])
    else:
        forbidden = torch.tensor([[0], [3]])

    torch.manual_seed(8)
    for _ in range(16):
        out = degree_preserving_rewire(edge_index,
                                       forbidden_edge_index=forbidden)
        assert torch.equal(out, edge_index)

    with pytest.raises(ValueError, match='contains a non-loop edge'):
        degree_preserving_rewire(edge_index, forbidden_edge_index=edge_index)


@pytest.mark.parametrize('undirected', [False, True])
def test_degree_preserving_rewire_loops(undirected):
    edge_index = torch.tensor([[2, 1, 3, 0], [3, 1, 3, 1]])
    if undirected:
        edge_index = to_undirected(edge_index)

    torch.manual_seed(0)
    out = degree_preserving_rewire(edge_index, undirected=undirected)
    assert out[:, out[0] == out[1]].tolist() == [[1, 3], [1, 3]]
    assert out.size(1) == edge_index.size(1)

    out = degree_preserving_rewire(edge_index, num_attempts=0,
                                   undirected=undirected)
    assert torch.equal(out, coalesce(edge_index))


@pytest.mark.parametrize('undirected, edge_index', [
    (False, torch.empty((2, 0), dtype=torch.long)),
    (False, torch.tensor([[0], [1]])),
    (False, torch.tensor([[0], [0]])),
    (True, torch.empty((2, 0), dtype=torch.long)),
    (True, torch.tensor([[0, 1], [1, 0]])),
    (True, torch.tensor([[0], [0]])),
])
def test_degree_preserving_rewire_trivial(undirected, edge_index):
    out = degree_preserving_rewire(edge_index, undirected=undirected)
    assert torch.equal(out, sort_edge_index(edge_index))


def test_degree_preserving_rewire_trivial_forbidden():
    edge_index = torch.tensor([[0], [1]])
    with pytest.raises(ValueError, match='contains a non-loop edge'):
        degree_preserving_rewire(edge_index, forbidden_edge_index=edge_index)


def test_degree_preserving_rewire_negative_attempts():
    edge_index = torch.tensor([[0], [1]])
    with pytest.raises(ValueError, match='must be non-negative'):
        degree_preserving_rewire(edge_index, num_attempts=-1)


def test_degree_preserving_rewire_directed_reachability():
    # Two-edge swaps cannot reverse this directed cycle, even though the
    # reversed cycle has the same in- and out-degree sequence.
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    out = degree_preserving_rewire(edge_index, num_attempts=100)
    assert torch.equal(out, sort_edge_index(edge_index))


@pytest.mark.parametrize('edges, match', [
    ([(0, 1), (0, 1), (2, 3)], 'duplicate edges'),
    ([(0, 0), (0, 0), (0, 1), (1, 0)], 'duplicate edges'),
    ([(0, 1), (2, 1), (2, 0)], 'must be undirected'),
])
def test_degree_preserving_rewire_invalid(edges, match):
    edge_index = torch.tensor(edges).t()
    with pytest.raises(ValueError, match=match):
        degree_preserving_rewire(edge_index, undirected=True)


def _reachable_graphs(start, undirected):
    states = {start}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        for (a, b), (c, d) in combinations(state, 2):
            proposals = [[(a, d), (c, b)]]
            if undirected:
                proposals.append([(a, c), (b, d)])
            for proposal in proposals:
                if any(u == v for u, v in proposal):
                    continue
                if undirected:
                    proposal = [(min(u, v), max(u, v)) for u, v in proposal]
                added = frozenset(proposal)
                if len(added) != 2 or added & state:
                    continue
                next_state = (state - {(a, b), (c, d)}) | added
                if next_state not in states:
                    states.add(next_state)
                    queue.append(next_state)
    return states


@pytest.mark.parametrize('undirected, edges, num_attempts', [
    (False, [(0, 1), (1, 2), (2, 3), (3, 0)], 120),
    (True, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)], 120),
    (False, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 0), (4, 0), (3, 4)], 200),
])
def test_degree_preserving_rewire_uniformity(undirected, edges, num_attempts):
    edge_index = torch.tensor(edges).t()
    if undirected:
        edge_index = to_undirected(edge_index)

    def edge_set(edge_index):
        return frozenset((a, b) for a, b in edge_index.t().tolist()
                         if not undirected or a < b)

    states = _reachable_graphs(edge_set(edge_index), undirected)
    # 99.9th percentiles of chi-square, indexed by degrees of freedom.
    critical_value = {
        8: 26.1245,
        52: 89.2722,
        69: 111.0551,
    }[len(states) - 1]
    draws = 3500

    def chi_square(num_attempts):
        counts = Counter(
            edge_set(
                degree_preserving_rewire(edge_index, num_attempts, undirected))
            for _ in range(draws))
        assert counts.keys() <= states
        expected = draws / len(states)
        return sum(
            (counts[state] - expected)**2 / expected for state in states)

    torch.manual_seed(123)
    assert chi_square(num_attempts) < critical_value
    assert chi_square(1) > critical_value
