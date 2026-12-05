import pytest
import torch
import torch.nn.functional as F

from torch_geometric.contrib.nn.conv import LiteralClauseConv
from torch_geometric.contrib.nn.conv.literal_clause_conv import _flip_literals
from torch_geometric.contrib.utils import from_cnf
from torch_geometric.data import Batch
from torch_geometric.testing import is_full_test, onlyLinux, withDevice

# (x1 OR NOT x2) AND (x2 OR x3) AND (x1 OR x3), i.e. literal nodes
# 0 = x1, 1 = NOT x1, 2 = x2, 3 = NOT x2, 4 = x3, 5 = NOT x3:
#   clause 0 = {0, 3}, clause 1 = {2, 4}, clause 2 = {0, 4}.
CLAUSES = [[1, -2], [2, 3], [1, 3]]
X_LITERAL = [1., 2., 3., 4., 5., 6.]
X_CLAUSE = [10., 20., 30.]

SEEDS = list(range(10))
AGGRS = ['mean', 'sum', 'max']


def small_cnf(random_cnf, seed):
    r"""A random formula with at most 8 variables and 12 clauses of up to 4
    literals (see the :obj:`random_cnf` fixture in :obj:`conftest.py`).
    """
    return random_cnf(seed, max_vars=8, max_clauses=12, max_clause_size=4)


def dense_aggregate(adj, x, reduce):
    r"""Reference aggregation: row :math:`i` of the output combines the rows of
    :obj:`x` selected by row :math:`i` of the 0/1 matrix :obj:`adj`.
    Rows with no neighbors give zeros, as in PyG.
    """
    if reduce == 'sum':
        return adj @ x
    if reduce == 'mean':
        return (adj @ x) / adj.sum(1, keepdim=True).clamp(min=1)
    assert reduce == 'max'
    masked = x.unsqueeze(0).masked_fill(adj.unsqueeze(-1) == 0, float('-inf'))
    out = masked.max(dim=1).values
    return out.masked_fill(out == float('-inf'), 0.)


def reference_mlp(mlp, x):
    r"""Reference two-layer MLP, written out with functional ops as the
    docstring of :class:`LiteralClauseConv` specifies: Linear, SiLU, then
    Linear. It only reads the weights of :obj:`mlp`, so a change in how the
    layer wires its MLP modules makes the comparison fail.
    """
    first, last = mlp[0], mlp[-1]
    hidden = F.silu(F.linear(x, first.weight, first.bias))
    return F.linear(hidden, last.weight, last.bias)


def reference_norm(norm, x):
    r"""Reference layer normalization over the feature dimension, using the
    learned scale and shift of :obj:`norm`.
    """
    return F.layer_norm(x, (x.size(-1), ), norm.weight, norm.bias, norm.eps)


def dense_reference(conv, x_literal, x_clause, edge_index, reduce):
    r"""Computes the expected output of :obj:`conv` with plain dense matrix
    products and functional ops, reading only the weights of :obj:`conv`.

    It writes out the layer's two half-steps directly from the formula in
    the :class:`LiteralClauseConv` docstring, without message passing, so
    that the tests can check :obj:`conv` against an independent
    implementation. It is only used to compute expected results, and is
    not part of the library.
    """
    # Clause-by-literal incidence matrix: adj[c, l] = 1 iff literal l is in c.
    adj = torch.zeros(x_clause.size(0), x_literal.size(0))
    adj[edge_index[1], edge_index[0]] = 1.

    # Half-step 1: clauses read their literals.
    agg = dense_aggregate(adj, x_literal, reduce)
    update = reference_mlp(conv.clause_mlp, torch.cat([x_clause, agg], dim=1))
    x_clause = reference_norm(conv.clause_norm, x_clause + update)

    # Half-step 2: literals read their updated clauses and their negation.
    agg = dense_aggregate(adj.t(), x_clause, reduce)
    negation = x_literal[torch.arange(x_literal.size(0)) ^ 1]
    update = reference_mlp(conv.literal_mlp,
                           torch.cat([x_literal, negation, agg], dim=1))
    x_literal = reference_norm(conv.literal_norm, x_literal + update)
    return x_literal, x_clause


# Example-based tests ########################################################


@pytest.mark.parametrize('rows,expected', [
    ([1., 2., 3., 4., 5., 6.], [2., 1., 4., 3., 6., 5.]),
    ([7., 8.], [8., 7.]),
])
def test_flip_literals(rows, expected):
    out = _flip_literals(torch.tensor(rows).view(-1, 1))
    assert out.view(-1).tolist() == expected


@pytest.mark.parametrize('num_rows', [1, 3, 5])
def test_flip_literals_odd(num_rows):
    with pytest.raises(ValueError, match="even number of literals"):
        _flip_literals(torch.randn(num_rows, 2))


@pytest.mark.parametrize(
    'aggr,expected_clause,expected_literal',
    [
        # clause c: aggregate of literal values {1, 4}, {3, 5}, {1, 5};
        # literal l: aggregate of clause values (no clause -> 0).
        ('mean', [2.5, 4., 3.], [20., 0., 20., 10., 25., 0.]),
        ('sum', [5., 8., 6.], [40., 0., 20., 10., 50., 0.]),
        ('max', [4., 5., 5.], [30., 0., 20., 10., 30., 0.]),
    ])
def test_aggregation(aggr, expected_clause, expected_literal):
    edge_index = from_cnf(CLAUSES)['literal', 'in', 'clause'].edge_index
    x_literal = torch.tensor(X_LITERAL).view(-1, 1)
    x_clause = torch.tensor(X_CLAUSE).view(-1, 1)
    conv = LiteralClauseConv(1, aggr=aggr)

    out = conv.propagate(edge_index, x=(x_literal, x_clause), size=(6, 3))
    assert out.view(-1).tolist() == expected_clause
    out = conv.propagate(edge_index.flip([0]), x=(x_clause, x_literal),
                         size=(3, 6))
    assert out.view(-1).tolist() == expected_literal


@pytest.mark.parametrize('aggr,expected_repr', [
    ('mean', 'LiteralClauseConv(16, aggr=mean)'),
    ('sum', 'LiteralClauseConv(16, aggr=sum)'),
    ('max', 'LiteralClauseConv(16, aggr=max)'),
])
def test_repr(aggr, expected_repr):
    assert str(LiteralClauseConv(16, aggr=aggr)) == expected_repr


# Property-based tests on random formulas ####################################


@pytest.mark.parametrize('aggr', AGGRS)
@pytest.mark.parametrize('seed', SEEDS)
def test_matches_dense_reference(seed, aggr, random_cnf):
    torch.manual_seed(seed)
    clauses, num_vars = small_cnf(random_cnf, seed)
    data = from_cnf(clauses, num_vars)
    edge_index = data['literal', 'in', 'clause'].edge_index
    x_literal = torch.randn(2 * num_vars, 16)
    x_clause = torch.randn(len(clauses), 16)

    conv = LiteralClauseConv(16, aggr=aggr)
    out_literal, out_clause = conv(x_literal, x_clause, edge_index)
    assert out_literal.size() == (2 * num_vars, 16)
    assert out_clause.size() == (len(clauses), 16)

    expected = dense_reference(conv, x_literal, x_clause, edge_index, aggr)
    assert torch.allclose(out_literal, expected[0], atol=1e-5)
    assert torch.allclose(out_clause, expected[1], atol=1e-5)


@pytest.mark.parametrize('aggr', AGGRS)
@pytest.mark.parametrize('seed', SEEDS)
def test_equivariance(seed, aggr, random_cnf):
    # Renaming variables, flipping their signs and reordering clauses
    # describes the same formula, so outputs must be permuted accordingly.
    torch.manual_seed(seed)
    clauses, num_vars = small_cnf(random_cnf, seed)
    var_perm = torch.randperm(num_vars)  # Variable v + 1 -> var_perm[v] + 1.
    sign = torch.randint(0, 2, (num_vars, )) * 2 - 1
    clause_perm = torch.randperm(len(clauses))

    def rename(lit):
        v = abs(lit) - 1
        return int(sign[v]) * (1 if lit > 0 else -1) * (int(var_perm[v]) + 1)

    renamed = [[rename(lit) for lit in clauses[i]]
               for i in clause_perm.tolist()]

    # New literal index of every old literal:
    literal_map = torch.empty(2 * num_vars, dtype=torch.long)
    for v in range(num_vars):
        flip = int(sign[v] < 0)
        literal_map[2 * v] = 2 * int(var_perm[v]) + flip
        literal_map[2 * v + 1] = 2 * int(var_perm[v]) + 1 - flip

    data1 = from_cnf(clauses, num_vars)
    data2 = from_cnf(renamed, num_vars)
    x_literal = torch.randn(2 * num_vars, 8)
    x_clause = torch.randn(len(clauses), 8)
    x_literal2 = torch.empty_like(x_literal)
    x_literal2[literal_map] = x_literal

    conv = LiteralClauseConv(8, aggr=aggr)
    out1 = conv(x_literal, x_clause, data1['literal', 'in',
                                           'clause'].edge_index)
    out2 = conv(x_literal2, x_clause[clause_perm], data2['literal', 'in',
                                                         'clause'].edge_index)
    assert torch.allclose(out1[0], out2[0][literal_map], atol=1e-5)
    assert torch.allclose(out1[1][clause_perm], out2[1], atol=1e-5)


@pytest.mark.parametrize('aggr', AGGRS)
@pytest.mark.parametrize('seed', SEEDS)
def test_batching(seed, aggr, random_cnf):
    # Mini-batching keeps every literal next to its negation, so a batch
    # gives the same output as its graphs one at a time:
    torch.manual_seed(seed)
    data_list = [
        from_cnf(*small_cnf(random_cnf, seed + 1000 * i)) for i in range(3)
    ]
    batch = Batch.from_data_list(data_list)

    conv = LiteralClauseConv(8, aggr=aggr, dropout=0.5).eval()
    lin = torch.nn.Linear(1, 8)
    out = conv(lin(batch['literal'].x), lin(batch['clause'].x),
               batch['literal', 'in', 'clause'].edge_index)

    expected = [
        conv(lin(d['literal'].x), lin(d['clause'].x),
             d['literal', 'in', 'clause'].edge_index) for d in data_list
    ]
    assert torch.allclose(out[0], torch.cat([e[0] for e in expected]),
                          atol=1e-5)
    assert torch.allclose(out[1], torch.cat([e[1] for e in expected]),
                          atol=1e-5)


# TorchScript and torch.compile ##############################################


def test_jit():
    edge_index = from_cnf(CLAUSES)['literal', 'in', 'clause'].edge_index
    x_literal, x_clause = torch.randn(6, 8), torch.randn(3, 8)
    conv = LiteralClauseConv(8)
    expected = conv(x_literal, x_clause, edge_index)

    if is_full_test():
        jit = torch.jit.script(conv)
        out = jit(x_literal, x_clause, edge_index)
        assert torch.allclose(out[0], expected[0], atol=1e-6)
        assert torch.allclose(out[1], expected[1], atol=1e-6)


@withDevice
@onlyLinux
def test_compile(device):
    import torch._dynamo as dynamo

    edge_index = from_cnf(CLAUSES)['literal', 'in', 'clause'].edge_index
    edge_index = edge_index.to(device)
    x_literal = torch.randn(6, 8, device=device)
    x_clause = torch.randn(3, 8, device=device)
    conv = LiteralClauseConv(8).to(device)

    explanation = dynamo.explain(conv)(x_literal, x_clause, edge_index)
    assert explanation.graph_break_count == 0

    expected = conv(x_literal, x_clause, edge_index)
    out = torch.compile(conv)(x_literal, x_clause, edge_index)
    assert torch.allclose(out[0], expected[0], atol=1e-6)
    assert torch.allclose(out[1], expected[1], atol=1e-6)
