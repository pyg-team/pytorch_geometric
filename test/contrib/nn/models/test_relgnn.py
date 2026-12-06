import math

import pytest
import torch
import torch.nn.functional as F

from torch_geometric.contrib.nn.models import RelGNN
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader
from torch_geometric.testing import withDevice, withPackage

# The rel-f1 schema of RelBench, with foreign keys as
# `(table, column, referenced table)`:
REL_F1_NODE_TYPES = [
    'qualifying', 'drivers', 'results', 'standings', 'races', 'constructors',
    'constructor_results', 'circuits', 'constructor_standings'
]
REL_F1_FKEYS = [
    ('qualifying', 'raceId', 'races'),
    ('qualifying', 'driverId', 'drivers'),
    ('qualifying', 'constructorId', 'constructors'),
    ('results', 'raceId', 'races'),
    ('results', 'driverId', 'drivers'),
    ('results', 'constructorId', 'constructors'),
    ('standings', 'raceId', 'races'),
    ('standings', 'driverId', 'drivers'),
    ('races', 'circuitId', 'circuits'),
    ('constructor_results', 'raceId', 'races'),
    ('constructor_results', 'constructorId', 'constructors'),
    ('constructor_standings', 'raceId', 'races'),
    ('constructor_standings', 'constructorId', 'constructors'),
]

# The output of `get_atomic_routes` of the official implementation
# (`examples/atomic_routes.py`) on the rel-f1 schema, in its own format:
# `('dim-dim', src, rel, dst)`, or
# `('dim-fact-dim', mid, rel_dst, dst, src, rev_rel_src, mid)` for a route
# `src -> mid -> dst`:
OFFICIAL_REL_F1_ROUTES = [
    ('dim-fact-dim', 'qualifying', 'f2p_raceId', 'races', 'drivers',
     'rev_f2p_driverId', 'qualifying'),
    ('dim-fact-dim', 'qualifying', 'f2p_raceId', 'races', 'constructors',
     'rev_f2p_constructorId', 'qualifying'),
    ('dim-fact-dim', 'qualifying', 'f2p_driverId', 'drivers', 'races',
     'rev_f2p_raceId', 'qualifying'),
    ('dim-fact-dim', 'qualifying', 'f2p_driverId', 'drivers', 'constructors',
     'rev_f2p_constructorId', 'qualifying'),
    ('dim-fact-dim', 'qualifying', 'f2p_constructorId', 'constructors',
     'races', 'rev_f2p_raceId', 'qualifying'),
    ('dim-fact-dim', 'qualifying', 'f2p_constructorId', 'constructors',
     'drivers', 'rev_f2p_driverId', 'qualifying'),
    ('dim-fact-dim', 'results', 'f2p_raceId', 'races', 'drivers',
     'rev_f2p_driverId', 'results'),
    ('dim-fact-dim', 'results', 'f2p_raceId', 'races', 'constructors',
     'rev_f2p_constructorId', 'results'),
    ('dim-fact-dim', 'results', 'f2p_driverId', 'drivers', 'races',
     'rev_f2p_raceId', 'results'),
    ('dim-fact-dim', 'results', 'f2p_driverId', 'drivers', 'constructors',
     'rev_f2p_constructorId', 'results'),
    ('dim-fact-dim', 'results', 'f2p_constructorId', 'constructors', 'races',
     'rev_f2p_raceId', 'results'),
    ('dim-fact-dim', 'results', 'f2p_constructorId', 'constructors', 'drivers',
     'rev_f2p_driverId', 'results'),
    ('dim-fact-dim', 'standings', 'f2p_raceId', 'races', 'drivers',
     'rev_f2p_driverId', 'standings'),
    ('dim-fact-dim', 'standings', 'f2p_driverId', 'drivers', 'races',
     'rev_f2p_raceId', 'standings'),
    ('dim-dim', 'races', 'f2p_circuitId', 'circuits'),
    ('dim-dim', 'circuits', 'rev_f2p_circuitId', 'races'),
    ('dim-fact-dim', 'constructor_results', 'f2p_raceId', 'races',
     'constructors', 'rev_f2p_constructorId', 'constructor_results'),
    ('dim-fact-dim', 'constructor_results', 'f2p_constructorId',
     'constructors', 'races', 'rev_f2p_raceId', 'constructor_results'),
    ('dim-fact-dim', 'constructor_standings', 'f2p_raceId', 'races',
     'constructors', 'rev_f2p_constructorId', 'constructor_standings'),
    ('dim-fact-dim', 'constructor_standings', 'f2p_constructorId',
     'constructors', 'races', 'rev_f2p_raceId', 'constructor_standings'),
]

# A small schema with a single foreign key table (`races`), a table with two
# foreign keys (`standings`) and one with three (`results`):
TOY_NUM_NODES = {
    'circuits': 3,
    'races': 5,
    'drivers': 5,
    'constructors': 3,
    'results': 9,
    'standings': 6,
}
TOY_CHANNELS = 4
TOY_FKEYS = [
    ('races', 'circuitId', 'circuits'),
    ('results', 'raceId', 'races'),
    ('results', 'driverId', 'drivers'),
    ('results', 'constructorId', 'constructors'),
    ('standings', 'raceId', 'races'),
    ('standings', 'driverId', 'drivers'),
]


def get_edge_types(fkeys):
    edge_types = []
    for table, col, pkey_table in fkeys:
        edge_types.append((table, f'f2p_{col}', pkey_table))
        edge_types.append((pkey_table, f'rev_f2p_{col}', table))
    return edge_types


def get_toy_input(seed=0, dtype=torch.float):
    r"""Returns random features and edges of the toy schema. Every row
    references one random row per foreign key, except for the last driver,
    which is never referenced. Some rows reference the same pair of rows,
    *i.e.* form repeated route instances. As in sampled subgraphs, some
    forward and reverse edges are dropped independently of each other.
    """
    gen = torch.Generator().manual_seed(seed)
    x_dict = {
        node_type: torch.randn(num_nodes, TOY_CHANNELS, generator=gen,
                               dtype=dtype)
        for node_type, num_nodes in TOY_NUM_NODES.items()
    }
    edge_index_dict = {}
    for table, col, pkey_table in TOY_FKEYS:
        num_rows = TOY_NUM_NODES[table]
        num_pkeys = TOY_NUM_NODES[pkey_table]
        if pkey_table == 'drivers':
            num_pkeys -= 1
        row = torch.arange(num_rows)
        ref = torch.randint(num_pkeys, (num_rows, ), generator=gen)
        keep = torch.rand(num_rows, generator=gen) > 0.2
        edge_index_dict[(table, f'f2p_{col}',
                         pkey_table)] = torch.stack([row[keep], ref[keep]])
        keep = torch.rand(num_rows, generator=gen) > 0.2
        edge_index_dict[(pkey_table, f'rev_f2p_{col}',
                         table)] = torch.stack([ref[keep], row[keep]])
    return x_dict, edge_index_dict


def get_toy_model(num_layers=2, heads=2):
    metadata = (list(TOY_NUM_NODES), get_edge_types(TOY_FKEYS))
    return RelGNN(TOY_CHANNELS, 8, 3, num_layers, metadata,
                  target_node_type='drivers', heads=heads)


def route_key(route):
    r"""The key of the module of :obj:`route` in every layer."""
    if len(route) == 1:
        return route[0]
    (src, rel_1, mid), (_, rel_2, dst) = route
    return (src, rel_1, mid, rel_2, dst)


def reference_attention(conv, x_src, x_dst, edge_index, heads, channels):
    r"""The messages :math:`\mathbf{m}^{r}_i` of :class:`RelGNN`, computed
    node by node.
    """
    attn = conv.attn
    query = F.linear(x_dst, attn.lin_query.weight, attn.lin_query.bias)
    key = F.linear(x_src, attn.lin_key.weight, attn.lin_key.bias)
    value = F.linear(x_src, attn.lin_value.weight, attn.lin_value.bias)
    query = query.view(-1, heads, channels)
    key = key.view(-1, heads, channels)
    value = value.view(-1, heads, channels)

    src, dst = edge_index
    out = x_dst.new_zeros(x_dst.size(0), heads * channels)
    for i in range(x_dst.size(0)):
        j = src[dst == i]
        if j.numel() > 0:
            score = (query[i] * key[j]).sum(-1) / math.sqrt(channels)
            alpha = score.softmax(dim=0)  # [num_instances, heads]
            out[i] = (alpha.unsqueeze(-1) * value[j]).sum(dim=0).view(-1)
    out = out + F.linear(x_dst, attn.lin_skip.weight, attn.lin_skip.bias)
    return F.linear(out, conv.lin.weight, conv.lin.bias)


def reference_fuse(conv, x_src, x_mid, edge_index):
    r"""The fused features :math:`\mathbf{h}^{r}_u` of :class:`RelGNN`,
    *i.e.* :obj:`W_1 h_mid + W_2 sum(h_src) + b`.
    """
    src, mid = edge_index
    agg = x_mid.new_zeros(x_mid.size(0), x_src.size(-1))
    agg = agg.index_add(0, mid, x_src[src])
    out = F.linear(agg, conv.fuse.lin_l.weight, conv.fuse.lin_l.bias)
    return out + F.linear(x_mid, conv.fuse.lin_r.weight)


def reference_forward(model, x_dict, edge_index_dict):
    r"""A transparent implementation of RelGNN using the parameters of
    :obj:`model`.
    """
    heads, channels = model.heads, model.hidden_channels
    for layer, norm_dict in zip(model.convs, model.norms):
        outs = {}
        for route in model.atomic_routes:
            conv = layer.convs[route_key(route)]
            if len(route) == 1:
                src, _, dst = route[0]
                out = reference_attention(conv, x_dict[src], x_dict[dst],
                                          edge_index_dict[route[0]], heads,
                                          channels)
            else:
                (src, _, mid), (_, _, dst) = route
                x_fuse = reference_fuse(conv, x_dict[src], x_dict[mid],
                                        edge_index_dict[route[0]])
                out = reference_attention(conv, x_fuse, x_dict[dst],
                                          edge_index_dict[route[1]], heads,
                                          channels)
                outs.setdefault(mid, []).append(x_fuse)
            outs.setdefault(dst, []).append(out)

        x_dict = {}
        for node_type, msgs in outs.items():
            out = sum(msgs)
            norm = norm_dict[node_type]
            mean = out.mean(dim=-1, keepdim=True)
            var = out.var(dim=-1, unbiased=False, keepdim=True)
            out = (out - mean) / (var + norm.eps).sqrt()
            x_dict[node_type] = (out * norm.weight + norm.bias).relu()

    x = x_dict[model.target_node_type]
    return F.linear(x, model.head.weight, model.head.bias)


def test_atomic_routes_match_official_rel_f1():
    metadata = (REL_F1_NODE_TYPES, get_edge_types(REL_F1_FKEYS))
    model = RelGNN(16, 16, 1, 1, metadata, target_node_type='drivers')

    expected = []
    for route in OFFICIAL_REL_F1_ROUTES:
        if route[0] == 'dim-dim':
            expected.append((route[1:], ))
        else:  # Fusion `src -> mid` first, attention `mid -> dst` last:
            _, mid, rel_dst, dst, src, rev_rel_src, _ = route
            expected.append(((src, rev_rel_src, mid), (mid, rel_dst, dst)))

    assert model.atomic_routes == expected
    assert str(model) == ("RelGNN(16, 1, num_layers=1, num_routes=20, "
                          "heads=1, target_node_type='drivers')")


def test_atomic_routes_special_cases():
    # Two foreign keys into the same table, plus a self-referencing one:
    fkeys = [
        ('matches', 'home_team', 'teams'),
        ('matches', 'away_team', 'teams'),
        ('matches', 'rematch_of', 'matches'),
        ('teams', 'league', 'leagues'),
    ]
    metadata = (['matches', 'teams', 'leagues'], get_edge_types(fkeys))
    model = RelGNN(4, 4, 1, 1, metadata, target_node_type='teams').double()

    home = ('matches', 'f2p_home_team', 'teams')
    rev_home = ('teams', 'rev_f2p_home_team', 'matches')
    away = ('matches', 'f2p_away_team', 'teams')
    rev_away = ('teams', 'rev_f2p_away_team', 'matches')
    rematch = ('matches', 'f2p_rematch_of', 'matches')
    rev_rematch = ('matches', 'rev_f2p_rematch_of', 'matches')
    league = ('teams', 'f2p_league', 'leagues')
    rev_league = ('leagues', 'rev_f2p_league', 'teams')
    assert model.atomic_routes == [
        (rev_away, home),
        (rev_home, away),
        (rematch, ),
        (rev_rematch, ),
        (league, ),
        (rev_league, ),
    ]

    x_dict = {
        'matches': torch.randn(4, 4, dtype=torch.double),
        'teams': torch.randn(3, 4, dtype=torch.double),
        'leagues': torch.randn(2, 4, dtype=torch.double),
    }
    edge_index_dict = {
        home: torch.tensor([[0, 1, 2, 3], [0, 1, 0, 2]]),
        rev_home: torch.tensor([[0, 1, 0, 2], [0, 1, 2, 3]]),
        away: torch.tensor([[0, 1, 2, 3], [1, 2, 2, 0]]),
        rev_away: torch.tensor([[1, 2, 2, 0], [0, 1, 2, 3]]),
        rematch: torch.tensor([[3], [0]]),
        rev_rematch: torch.tensor([[0], [3]]),
        league: torch.tensor([[0, 1, 2], [0, 0, 1]]),
        rev_league: torch.tensor([[0, 0, 1], [0, 1, 2]]),
    }
    out = model(x_dict, edge_index_dict)
    assert out.size() == (3, 1)
    expected = reference_forward(model, x_dict, edge_index_dict)
    assert torch.allclose(out, expected, atol=1e-10)


def test_forward_and_backward_match_reference():
    torch.manual_seed(12345)
    model = get_toy_model(num_layers=2, heads=2).double()
    x_dict, edge_index_dict = get_toy_input(seed=1, dtype=torch.double)
    for x in x_dict.values():
        x.requires_grad_()

    out = model(x_dict, edge_index_dict)
    expected = reference_forward(model, x_dict, edge_index_dict)
    assert out.size() == (TOY_NUM_NODES['drivers'], 3)
    assert torch.allclose(out, expected, atol=1e-10)

    weight = torch.randn_like(out)
    inputs = list(x_dict.values()) + list(model.parameters())
    grads = torch.autograd.grad((out * weight).sum(), inputs,
                                allow_unused=True)
    expected_grads = torch.autograd.grad((expected * weight).sum(), inputs,
                                         allow_unused=True)
    for grad, expected_grad in zip(grads, expected_grads):
        if expected_grad is None:
            assert grad is None or bool((grad == 0).all())
        else:
            assert torch.allclose(grad, expected_grad, atol=1e-10)


def test_empty_neighborhoods():
    model = get_toy_model(num_layers=1, heads=1).double()
    x_dict, edge_index_dict = get_toy_input(dtype=torch.double)
    edge_index_dict = {
        key: torch.empty(2, 0, dtype=torch.long)
        for key in edge_index_dict
    }
    out = model(x_dict, edge_index_dict)
    assert torch.allclose(out, reference_forward(model, x_dict,
                                                 edge_index_dict), atol=1e-10)

    # Node types without any node are supported as well:
    x_dict = {key: x[:0] for key, x in x_dict.items()}
    assert model(x_dict, edge_index_dict).size() == (0, 3)


def test_zero_layers_uses_target_features():
    model = get_toy_model(num_layers=0)
    x_dict, edge_index_dict = get_toy_input()
    out = model(x_dict, edge_index_dict)
    expected = F.linear(x_dict['drivers'], model.head.weight, model.head.bias)
    torch.testing.assert_close(out, expected)


def test_validation_errors():
    metadata = (list(TOY_NUM_NODES), get_edge_types(TOY_FKEYS))
    fkey = ('races', 'f2p_circuitId', 'circuits')

    with pytest.raises(ValueError, match="'num_layers' must be non-negative"):
        get_toy_model(num_layers=-1)
    with pytest.raises(ValueError, match="'heads' must be positive"):
        get_toy_model(heads=0)
    with pytest.raises(ValueError, match="Could not infer any foreign key"):
        RelGNN(4, 8, 1, 1, (['drivers'], [('drivers', 'likes', 'drivers')]),
               target_node_type='drivers')
    with pytest.raises(ValueError, match="has no reverse edge type"):
        RelGNN(4, 8, 1, 1, (['races', 'circuits'], [fkey]),
               target_node_type='races')
    with pytest.raises(ValueError, match="neither a foreign key"):
        RelGNN(4, 8, 1, 1, (metadata[0], metadata[1] + [
            ('drivers', 'likes', 'drivers'),
        ]), target_node_type='drivers')
    with pytest.raises(ValueError, match="does not take part"):
        RelGNN(4, 8, 1, 1, (metadata[0] + ['isolated'], metadata[1]),
               target_node_type='isolated')


@withDevice
def test_device(device):
    model = get_toy_model().to(device)
    x_dict, edge_index_dict = get_toy_input()
    x_dict = {key: x.to(device) for key, x in x_dict.items()}
    edge_index_dict = {
        key: edge_index.to(device)
        for key, edge_index in edge_index_dict.items()
    }
    out = model(x_dict, edge_index_dict)
    assert out.device.type == device.type
    assert out.size() == (TOY_NUM_NODES['drivers'], 3)
    out.sum().backward()


def test_state_dict_and_reset_parameters():
    torch.manual_seed(0)
    model = get_toy_model()
    x_dict, edge_index_dict = get_toy_input()
    out = model(x_dict, edge_index_dict)

    loaded = get_toy_model()
    loaded.load_state_dict(model.state_dict())
    assert torch.allclose(loaded(x_dict, edge_index_dict), out)

    loaded.reset_parameters()
    assert not torch.allclose(loaded(x_dict, edge_index_dict), out)


@withPackage('pyg_lib')
def test_temporal_neighbor_loader():
    # A tiny temporal database of drivers (static), races and results:
    data = HeteroData()
    data['drivers'].x = torch.randn(2, 4)
    data['races'].x = torch.randn(4, 4)
    data['races'].time = torch.tensor([10, 20, 30, 40])
    race, driver = torch.tensor([0, 1, 2, 3, 1]), torch.tensor([0, 0, 0, 0, 1])
    data['results'].x = torch.randn(5, 4)
    data['results'].time = data['races'].time[race]
    result = torch.arange(5)
    data['results', 'f2p_raceId',
         'races'].edge_index = torch.stack([result, race])
    data['races', 'rev_f2p_raceId',
         'results'].edge_index = torch.stack([race, result])
    data['results', 'f2p_driverId',
         'drivers'].edge_index = torch.stack([result, driver])
    data['drivers', 'rev_f2p_driverId',
         'results'].edge_index = torch.stack([driver, result])

    torch.manual_seed(0)
    model = RelGNN(4, 8, 1, 2, data.metadata(), target_node_type='drivers')
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Every seed is a driver at a cutoff time. Sampled subgraphs only contain
    # rows up to the cutoff, and some of them contain no edges at all:
    loader = NeighborLoader(data, num_neighbors=[-1, -1], time_attr='time',
                            input_nodes=('drivers', torch.tensor([0, 1, 0])),
                            input_time=torch.tensor([5, 20, 35]), batch_size=3)
    batch = next(iter(loader))
    y = torch.tensor([0., 1., 1.])

    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        out = model(batch.x_dict, batch.edge_index_dict)
        out = out[:batch['drivers'].batch_size].view(-1)
        loss = F.binary_cross_entropy_with_logits(out, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
