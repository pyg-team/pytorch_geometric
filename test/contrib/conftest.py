import random
from typing import Callable, List, Tuple

import pytest


@pytest.fixture
def random_cnf() -> Callable[..., Tuple[List[List[int]], int]]:
    r"""Returns a generator of random CNF formulas for property-based tests.

    :obj:`random_cnf(seed, max_vars, max_clauses, max_clause_size)` returns
    the clauses and the number of variables of a formula with 1 to
    :obj:`max_vars` variables (some possibly unused) and 1 to
    :obj:`max_clauses` clauses of 1 to :obj:`max_clause_size` literals
    (repeated literals inside a clause allowed). The same seed always gives
    the same formula.
    """
    def generate(
        seed: int,
        max_vars: int = 12,
        max_clauses: int = 20,
        max_clause_size: int = 5,
    ) -> Tuple[List[List[int]], int]:
        rng = random.Random(seed)
        num_vars = rng.randint(1, max_vars)
        clauses = [[
            rng.choice([-1, 1]) * rng.randint(1, num_vars)
            for _ in range(rng.randint(1, max_clause_size))
        ] for _ in range(rng.randint(1, max_clauses))]
        return clauses, num_vars

    return generate
