import random
from collections import Counter

import pytest
import torch

from torch_geometric.contrib.utils import (
    from_cnf,
    from_dimacs,
    literal_index,
    parse_dimacs,
)


def random_cnf(seed: int):
    r"""A random CNF formula for the property tests below: up to 12 variables
    (some possibly unused), up to 20 clauses of 1 to 5 literals, with
    repeated literals inside a clause allowed.
    """
    rng = random.Random(seed)
    num_vars = rng.randint(1, 12)
    clauses = [[
        rng.choice([-1, 1]) * rng.randint(1, num_vars)
        for _ in range(rng.randint(1, 5))
    ] for _ in range(rng.randint(1, 20))]
    return clauses, num_vars


def to_dimacs(clauses, num_vars) -> str:
    lines = [f'p cnf {num_vars} {len(clauses)}']
    lines += [' '.join(map(str, clause)) + ' 0' for clause in clauses]
    return '\n'.join(lines) + '\n'


SEEDS = list(range(25))

# Example-based tests ########################################################


@pytest.mark.parametrize('lit,expected', [
    (1, 0),
    (-1, 1),
    (3, 4),
    (-3, 5),
    (100, 198),
    (-100, 199),
])
def test_literal_index(lit, expected):
    assert literal_index(lit) == expected


def test_literal_index_zero():
    with pytest.raises(ValueError, match="not a valid DIMACS literal"):
        literal_index(0)


@pytest.mark.parametrize(
    'clauses,num_vars,edges,deg_literal,deg_clause',
    [
        # (x1 OR NOT x2) AND (x2 OR x3):
        ([[1, -2], [2, 3]], None, {(0, 0), (3, 0), (2, 1),
                                   (4, 1)}, [1, 0, 1, 1, 1, 0], [2, 2]),
        # Duplicate literals within a clause are merged:
        ([[1, 1, -2]], None, {(0, 0), (3, 0)}, [1, 0, 0, 1], [2]),
        # Unused variables still get literal nodes:
        ([[1]], 3, {(0, 0)}, [1, 0, 0, 0, 0, 0], [1]),
        # A tautology keeps both literals of its variable:
        ([[2, -2]], None, {(2, 0), (3, 0)}, [0, 0, 1, 1], [2]),
    ])
def test_from_cnf(clauses, num_vars, edges, deg_literal, deg_clause):
    data = from_cnf(clauses, num_vars)
    assert data.node_types == ['literal', 'clause']
    assert data.edge_types == [('literal', 'in', 'clause')]

    edge_index = data['literal', 'in', 'clause'].edge_index
    assert set(map(tuple, edge_index.t().tolist())) == edges

    deg_literal = torch.tensor(deg_literal, dtype=torch.float)
    deg_clause = torch.tensor(deg_clause, dtype=torch.float)
    assert data['literal'].num_nodes == deg_literal.numel()
    assert data['clause'].num_nodes == deg_clause.numel()
    assert torch.allclose(data['literal'].x.view(-1), deg_literal.log1p())
    assert torch.allclose(data['clause'].x.view(-1), deg_clause.log1p())


def test_from_cnf_without_features():
    data = from_cnf([[1, -2]], add_degree_features=False)
    assert 'x' not in data['literal'] and 'x' not in data['clause']


@pytest.mark.parametrize('clauses,num_vars,match', [
    ([[1, 3]], 2, "contains variable 3"),
    ([[1], []], None, "Clause 1 is empty"),
    ([[1, 0]], None, "not a valid DIMACS literal"),
])
def test_from_cnf_errors(clauses, num_vars, match):
    with pytest.raises(ValueError, match=match):
        from_cnf(clauses, num_vars)


@pytest.mark.parametrize(
    'text,clauses,num_vars',
    [
        # Comments, a clause spanning two lines and the SATLIB '%' terminator:
        ('c comment\np cnf 3 3\n1 -2 0\n2\n3 0\n-1 -3 0\n%\n0\n',
         [[1, -2], [2, 3], [-1, -3]], 3),
        # Several clauses on one line:
        ('p cnf 2 2\n1 2 0 -1 -2 0\n', [[1, 2], [-1, -2]], 2),
        # A missing final '0':
        ('p cnf 2 1\n1 -2', [[1, -2]], 2),
        # Blank lines and extra whitespace:
        ('\n  p cnf 1 1 \n\n  -1   0  \n', [[-1]], 1),
    ])
def test_parse_dimacs(text, clauses, num_vars):
    assert parse_dimacs(text) == (clauses, num_vars)


@pytest.mark.parametrize('text,match', [
    ('1 2 0\n', "Missing DIMACS header"),
    ('p sat 2 1\n1 2 0\n', "Invalid DIMACS header"),
    ('p cnf 2\n1 2 0\n', "Invalid DIMACS header"),
])
def test_parse_dimacs_errors(text, match):
    with pytest.raises(ValueError, match=match):
        parse_dimacs(text)


# Property-based tests on random formulas ####################################


@pytest.mark.parametrize('lit', list(range(-50, 0)) + list(range(1, 51)))
def test_literal_index_negation_property(lit):
    # A literal and its negation share a variable and differ in the lowest
    # bit, which is what keeps them adjacent after mini-batching:
    assert literal_index(lit) ^ 1 == literal_index(-lit)
    assert literal_index(lit) // 2 == abs(lit) - 1


@pytest.mark.parametrize('seed', SEEDS)
def test_from_cnf_properties(seed):
    clauses, num_vars = random_cnf(seed)
    data = from_cnf(clauses, num_vars)
    edge_index = data['literal', 'in', 'clause'].edge_index

    assert data['literal'].num_nodes == 2 * num_vars
    assert data['clause'].num_nodes == len(clauses)

    # Exactly one edge per distinct (literal, clause) occurrence:
    expected = {(literal_index(lit), i)
                for i, clause in enumerate(clauses)
                for lit in clause}
    assert set(map(tuple, edge_index.t().tolist())) == expected
    assert edge_index.size(1) == len(expected)

    # Features are log(1 + degree):
    deg_literal = Counter(lit for lit, _ in expected)
    deg_clause = Counter(i for _, i in expected)
    assert data['literal'].x.view(-1).tolist() == pytest.approx([
        torch.tensor(float(deg_literal[j])).log1p().item()
        for j in range(2 * num_vars)
    ])
    assert data['clause'].x.view(-1).tolist() == pytest.approx([
        torch.tensor(float(deg_clause[i])).log1p().item()
        for i in range(len(clauses))
    ])


@pytest.mark.parametrize('seed', SEEDS)
def test_from_cnf_relabeling_property(seed):
    # Negating every occurrence of a variable swaps its two literal nodes and
    # changes nothing else:
    clauses, num_vars = random_cnf(seed)
    flipped_var = random.Random(seed).randint(1, num_vars)
    flipped = [[-lit if abs(lit) == flipped_var else lit for lit in clause]
               for clause in clauses]

    perm = torch.arange(2 * num_vars)
    perm[2 * (flipped_var - 1)] = 2 * (flipped_var - 1) + 1
    perm[2 * (flipped_var - 1) + 1] = 2 * (flipped_var - 1)

    data1, data2 = from_cnf(clauses, num_vars), from_cnf(flipped, num_vars)
    edges1 = data1['literal', 'in', 'clause'].edge_index.clone()
    edges1[0] = perm[edges1[0]]
    edges2 = data2['literal', 'in', 'clause'].edge_index
    assert set(map(tuple,
                   edges1.t().tolist())) == set(map(tuple,
                                                    edges2.t().tolist()))
    assert torch.equal(data1['literal'].x[perm], data2['literal'].x)


@pytest.mark.parametrize('seed', SEEDS)
def test_dimacs_round_trip_property(seed, tmp_path):
    clauses, num_vars = random_cnf(seed)
    text = to_dimacs(clauses, num_vars)
    assert parse_dimacs(text) == (clauses, num_vars)

    path = tmp_path / 'formula.cnf'
    path.write_text(text)
    data1, data2 = from_dimacs(str(path)), from_cnf(clauses, num_vars)
    for key in [('literal', 'in', 'clause')]:
        assert torch.equal(data1[key].edge_index, data2[key].edge_index)
    for node_type in ['literal', 'clause']:
        assert torch.equal(data1[node_type].x, data2[node_type].x)
