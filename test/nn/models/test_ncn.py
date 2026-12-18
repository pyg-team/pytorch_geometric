import importlib.util
from pathlib import Path

import torch

from torch_geometric.data import Data
from torch_geometric.nn.models.ncn import (
    NCNLinkPredictor,
    common_neighbor_adj,
    common_neighbor_pool,
)
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import negative_sampling, subgraph, to_undirected


def _positive_exclusion_graph():
    path = (Path(__file__).resolve().parents[3] / 'examples' /
            'ncn_link_pred.py')
    spec = importlib.util.spec_from_file_location('ncn_link_pred', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.positive_exclusion_graph


def _ones_mlp(mlp) -> None:
    for lin in mlp.lins:
        torch.nn.init.constant_(lin.weight, 1.0)
        if lin.bias is not None:
            torch.nn.init.zeros_(lin.bias)


def test_common_neighbor_pool():
    x = torch.tensor([
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 2.0],
        [3.0, 4.0],
        [9.0, 9.0],
    ])
    # One-direction edges, a self-loop, and the direct pair (0, 1).
    edge_index = torch.tensor([
        [0, 1, 0, 0],
        [2, 2, 0, 1],
    ])
    pairs = torch.tensor([
        [0, 0],
        [1, 4],
    ])
    out = common_neighbor_pool(x, edge_index, pairs)
    assert torch.equal(out[0], x[2])
    assert torch.equal(out[1], torch.zeros(2))

    two = torch.tensor([
        [0, 0, 1, 1],
        [2, 3, 2, 3],
    ])
    summed = common_neighbor_pool(x, two, pairs[:, :1])
    assert torch.equal(summed[0], x[2] + x[3])


def _set_intersection_pool(x, edge_index, pairs):
    neighbors = [set() for _ in range(x.size(0))]
    for src, dst in edge_index.t().tolist():
        if src == dst:
            continue
        neighbors[src].add(dst)
        neighbors[dst].add(src)
    rows = []
    for src, dst in pairs.t().tolist():
        common = neighbors[src] & neighbors[dst]
        if common:
            rows.append(x[sorted(common)].sum(dim=0))
        else:
            rows.append(torch.zeros(x.size(-1)))
    return torch.stack(rows, dim=0)


def test_pool_matches_set_intersection():
    generator = torch.Generator().manual_seed(0)
    num_nodes = 12
    x = torch.arange(num_nodes * 3, dtype=torch.float).view(num_nodes, 3)
    random_edges = torch.randint(0, num_nodes, (2, 40), generator=generator)
    # One-direction edges, a direct scored edge, and a self-loop.
    edge_index = torch.cat([
        random_edges,
        torch.tensor([[0, 1], [1, 1]]),
    ], dim=1)
    pairs = torch.tensor([
        [0, 2, 5, 0, 7, 4],
        [1, 4, 5, 0, 3, 8],
    ])
    got = common_neighbor_pool(x, edge_index, pairs)
    expected = _set_intersection_pool(x, edge_index, pairs)
    assert torch.equal(got, expected)

    # deg(0) = 1 and deg(1) = 3, so the two directions expand opposite ends.
    ordered_x = torch.arange(6, dtype=torch.float).view(6, 1)
    ordered_edges = torch.tensor([
        [0, 1, 1, 1],
        [2, 2, 3, 4],
    ])
    ordered_pairs = torch.tensor([[0, 1], [1, 0]])
    ordered = common_neighbor_pool(ordered_x, ordered_edges, ordered_pairs)
    assert torch.equal(ordered, ordered_x[2].expand(2, 1))
    assert torch.equal(
        ordered,
        _set_intersection_pool(ordered_x, ordered_edges, ordered_pairs),
    )


def test_empty_graph_pools_to_zero():
    x = torch.arange(8, dtype=torch.float).view(4, 2)
    pairs = torch.tensor([[0, 1], [2, 3]])
    empty = torch.empty(2, 0, dtype=torch.long)
    assert torch.equal(
        common_neighbor_pool(x, empty, pairs),
        torch.zeros(2, 2),
    )
    loops = torch.tensor([[0, 2], [0, 2]])
    assert torch.equal(
        common_neighbor_pool(x, loops, pairs),
        torch.zeros(2, 2),
    )


def test_prepared_adj_matches_pool():
    x = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [4.0, 5.0],
        [3.0, 4.0],
        [9.0, 9.0],
    ])
    edge_index = torch.tensor([
        [0, 1, 0, 0],
        [2, 2, 0, 1],
    ])
    pairs = torch.tensor([[0, 0], [1, 4]])
    direct = common_neighbor_pool(x, edge_index, pairs)
    adj = common_neighbor_adj(edge_index, num_nodes=x.size(0))
    prepared = common_neighbor_pool(x, edge_index, pairs, adj=adj)
    assert torch.equal(prepared, direct)
    assert torch.equal(
        common_neighbor_pool(x, edge_index, pairs, adj=adj),
        prepared,
    )


def test_held_out_positives_stay_out_of_negatives():
    torch.manual_seed(0)
    src = torch.arange(20)
    dst = (src + 1) % 20
    chord_src = torch.arange(0, 20, 2)
    chord_dst = (chord_src + 2) % 20
    edge_index = torch.cat([
        torch.stack((src, dst)),
        torch.stack((chord_src, chord_dst)),
    ], dim=1)
    edge_index = to_undirected(edge_index, num_nodes=20)
    data = Data(
        x=torch.randn(20, 2),
        edge_index=edge_index,
        num_nodes=20,
    )
    train_data, val_data, test_data = RandomLinkSplit(
        num_val=0.2,
        num_test=0.2,
        is_undirected=True,
        disjoint_train_ratio=0.5,
        add_negative_train_samples=False,
    )(data)
    known = _positive_exclusion_graph()(
        train_data.edge_index,
        (
            (train_data.edge_label_index, train_data.edge_label),
            (val_data.edge_label_index, val_data.edge_label),
            (test_data.edge_label_index, test_data.edge_label),
        ),
        num_nodes=20,
    )
    known_pairs = set(zip(known[0].tolist(), known[1].tolist()))
    message = set(
        zip(
            train_data.edge_index[0].tolist(),
            train_data.edge_index[1].tolist(),
        ))
    supervised = train_data.edge_label_index[:, train_data.edge_label.bool()]
    held_out = [(int(a), int(b)) for a, b in supervised.t().tolist()
                if (int(a), int(b)) not in message]
    assert held_out
    for src_id, dst_id in held_out:
        assert (src_id, dst_id) in known_pairs
        assert (dst_id, src_id) in known_pairs

    for split in (val_data, test_data):
        pos = split.edge_label_index[:, split.edge_label.bool()]
        for src_id, dst_id in pos.t().tolist():
            assert (int(src_id), int(dst_id)) in known_pairs
            assert (int(dst_id), int(src_id)) in known_pairs

    neg = negative_sampling(
        edge_index=known,
        num_nodes=20,
        num_neg_samples=supervised.size(1),
        method='sparse',
    )
    for src_id, dst_id in neg.t().tolist():
        assert (int(src_id), int(dst_id)) not in known_pairs


def test_unmatched_nonfinite_values_stay_out_of_the_pool():
    # Node 1 is a neighbor of 0 only. Pair (0, 2) intersects at 3.
    x = torch.tensor([[1.0], [float('nan')], [2.0], [4.0], [float('inf')]])
    edge_index = torch.tensor([
        [0, 0, 2],
        [1, 3, 3],
    ])
    pairs = torch.tensor([[0], [2]])
    out = common_neighbor_pool(x, edge_index, pairs)
    assert torch.equal(out, x[3].view(1, -1))

    x[1] = float('inf')
    out = common_neighbor_pool(x, edge_index, pairs)
    assert torch.equal(out, x[3].view(1, -1))


def test_cn1_wiring_uses_beta():
    # Locks the released add-after-project head. Official ``CNLinkPredictor``
    # uses a deeper tower under its default flags, so this is not a bitwise
    # checkpoint comparison.
    torch.manual_seed(0)
    x = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.5, 0.5],
        [0.25, 0.0],
    ])
    edge_index = torch.tensor([
        [0, 1, 0],
        [2, 2, 3],
    ])
    pairs = torch.tensor([[0, 1], [1, 0]])
    model = NCNLinkPredictor(2, 4, dropout=0.0)
    pool = common_neighbor_pool(x, edge_index, pairs)
    src, dst = pairs
    structural = model.cn_mlp(pool)
    pair = model.pair_mlp(x[src] * x[dst])
    manual = model.out_mlp(model.beta * structural + pair).view(-1)
    assert torch.equal(model(x, edge_index, pairs), manual)

    model.beta.data.fill_(0)
    zero_beta = model.out_mlp(model.pair_mlp(x[src] * x[dst])).view(-1)
    assert torch.equal(model(x, edge_index, pairs), zero_beta)


def test_direct_edge_is_not_a_common_neighbor():
    x = torch.arange(4, dtype=torch.float).view(4, 1)
    edge_index = torch.tensor([
        [0, 1],
        [1, 0],
    ])
    pairs = torch.tensor([[0], [1]])
    out = common_neighbor_pool(x, edge_index, pairs)
    assert torch.equal(out, torch.zeros(1, 1))


def test_ncn_distinguishes_common_neighbor_features():
    # Same endpoint features and the same common-neighbor count.
    # Figure 3: the common-neighbor features differ.
    x = torch.tensor([
        [1.0],
        [1.0],
        [1.0],
        [1.0],
        [1.0],
        [3.0],
    ])
    edge_index = torch.tensor([
        [0, 1, 3, 4],
        [2, 2, 5, 5],
    ])
    pairs = torch.tensor([
        [0, 3],
        [1, 4],
    ])
    model = NCNLinkPredictor(1, 1, dropout=0.0)
    _ones_mlp(model.cn_mlp)
    _ones_mlp(model.pair_mlp)
    _ones_mlp(model.out_mlp)
    model.beta.data.fill_(1)

    scores = model(x, edge_index, pairs)
    assert scores.size() == (2, )
    assert not torch.allclose(scores[0], scores[1])


def test_ncn_shapes_reset_and_empty_pairs():
    model = NCNLinkPredictor(8, 16)
    assert str(model) == 'NCNLinkPredictor(8, 16, out_channels=1)'

    x = torch.randn(5, 8)
    edge_index = torch.tensor([
        [0, 1, 2],
        [1, 2, 3],
    ])
    pairs = torch.tensor([
        [0, 1],
        [1, 2],
    ])
    out = model(x, edge_index, pairs)
    assert out.size() == (2, )

    wide = NCNLinkPredictor(8, 16, out_channels=3, dropout=0.0)
    wide_out = wide(x, edge_index, pairs)
    assert wide_out.size() == (2, 3)

    empty_pairs = torch.empty(2, 0, dtype=torch.long)
    empty = model(x, edge_index, empty_pairs)
    assert empty.size() == (0, )

    model.beta.data.fill_(4)
    model.reset_parameters()
    assert model.beta.item() == 1


def test_self_pair_sums_neighbors():
    x = torch.tensor([[1.0], [10.0], [100.0]])
    edge_index = torch.tensor([
        [0, 1],
        [1, 0],
    ])
    out = common_neighbor_pool(x, edge_index, torch.tensor([[0], [0]]))
    assert torch.equal(out, x[1].view(1, -1))


def _local_subgraph(subset, edge_index, pairs, num_nodes):
    sub_edge_index, _ = subgraph(
        subset,
        edge_index,
        relabel_nodes=True,
        num_nodes=num_nodes,
    )
    mapper = subset.new_full((num_nodes, ), -1)
    mapper[subset] = torch.arange(subset.numel())
    return sub_edge_index, mapper[pairs]


def test_ncn_local_subgraph():
    # Pair (0, 1) has common neighbor 2. Node 4 lies outside the subgraph.
    num_nodes = 5
    x = torch.tensor([
        [1.0, 0.0],
        [1.0, 0.0],
        [4.0, 5.0],
        [0.0, 0.0],
        [9.0, 9.0],
    ])
    edge_index = torch.tensor([
        [0, 2, 0, 4],
        [2, 1, 3, 0],
    ])
    pairs = torch.tensor([[0], [1]])
    full = common_neighbor_pool(x, edge_index, pairs)
    assert torch.equal(full, x[2].view(1, -1))

    subset = torch.tensor([0, 1, 2, 3])
    sub_edge_index, local_pairs = _local_subgraph(subset, edge_index, pairs,
                                                  num_nodes)
    local = common_neighbor_pool(x[subset], sub_edge_index, local_pairs)
    assert torch.equal(local, full)
    assert int(local_pairs.max()) < subset.numel()

    model = NCNLinkPredictor(2, 4, dropout=0.0)
    local_x = x[subset].detach().requires_grad_(True)
    logits = model(local_x, sub_edge_index, local_pairs)
    assert logits.size(0) == local_pairs.size(1)
    logits.sum().backward()
    assert local_x.grad is not None

    # A sampled subgraph that missed the common neighbor has a zero pool.
    ends = torch.tensor([0, 1])
    budget_edge_index, budget_pairs = _local_subgraph(ends, edge_index, pairs,
                                                      num_nodes)
    budget = common_neighbor_pool(x[ends], budget_edge_index, budget_pairs)
    assert torch.equal(budget, torch.zeros(1, 2))
