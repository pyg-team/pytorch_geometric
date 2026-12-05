r"""Utilities to turn Boolean formulas in conjunctive normal form (CNF) into
graphs for graph neural networks.

Context:

* **CNF and SAT.** A CNF formula is a conjunction of clauses, each a
  disjunction of literals (a variable :math:`x_v` or its negation
  :math:`\neg x_v`). Deciding whether a CNF has a satisfying assignment is
  the Boolean satisfiability problem (SAT). Any Boolean circuit can be
  turned into an equisatisfiable CNF of linear size via the Tseitin
  encoding (G. S. Tseitin, "On the Complexity of Derivation in
  Propositional Calculus", 1968), so modern SAT solvers read CNF in the
  DIMACS format.
* **Cryptanalysis as SAT.** Writing a cipher's equations as CNF and handing
  them to a SAT solver turns key or state recovery into a SAT problem
  (F. Massacci and L. Marraro, "Logical Cryptanalysis as a SAT Problem",
  Journal of Automated Reasoning, 2000). Solvers specialised for the XOR
  constraints of ciphers have been applied to stream ciphers such as
  Crypto-1, HiTag2 and Bivium (M. Soos, K. Nohl and C. Castelluccia,
  "Extending SAT Solvers to Cryptographic Problems", SAT 2009;
  N. T. Courtois, S. O'Neil and J.-J. Quisquater, "Practical Algebraic
  Attacks on the Hitag2 Stream Cipher", ISC 2009).
* **GNNs on CNF.** GNNs read a CNF through its literal-clause graph, *e.g.*,
  to predict satisfiability (D. Selsam et al., `"Learning a SAT Solver from
  Single-Bit Supervision" <https://arxiv.org/abs/1802.03685>`_, ICLR 2019)
  or to guide a solver's branching on cryptanalysis instances (J. Tönshoff
  and M. Grohe, `"Learning from Algorithm Feedback: One-Shot SAT Solver
  Guidance with GNNs" <https://arxiv.org/abs/2505.16053>`_, ICLR 2026).
  :meth:`from_cnf` builds this graph, and
  :class:`~torch_geometric.contrib.nn.conv.LiteralClauseConv` passes
  messages on it.
"""
import os
from typing import List, Optional, Sequence, Tuple

import torch

from torch_geometric.data import HeteroData
from torch_geometric.utils import coalesce, degree


def literal_index(lit: int) -> int:
    r"""Returns the node index of a DIMACS literal in the literal-clause
    graph built by :meth:`from_cnf`.

    Variable :math:`v \geq 1` occupies the two consecutive nodes
    :math:`2(v-1)` (the positive literal :math:`x_v`) and :math:`2(v-1)+1`
    (the negative literal :math:`\neg x_v`), so a literal and its negation
    always differ only in the lowest bit of their index.

    Args:
        lit (int): A non-zero DIMACS literal, *e.g.*, :obj:`3` or :obj:`-3`.
    """
    if lit == 0:
        raise ValueError("'0' is not a valid DIMACS literal")
    return 2 * (abs(lit) - 1) + int(lit < 0)


def from_cnf(
    clauses: Sequence[Sequence[int]],
    num_vars: Optional[int] = None,
    add_degree_features: bool = True,
) -> HeteroData:
    r"""Converts a Boolean formula in conjunctive normal form (CNF) into its
    literal-clause graph, as used by, *e.g.*, the `"Learning a SAT Solver
    from Single-Bit Supervision" <https://arxiv.org/abs/1802.03685>`_ paper
    (NeuroSAT) and the `"Learning from Algorithm Feedback: One-Shot SAT
    Solver Guidance with GNNs" <https://arxiv.org/abs/2505.16053>`_ paper.

    A CNF formula is a conjunction of clauses, each a disjunction of literals
    (a variable :math:`x_v` or its negation :math:`\neg x_v`).
    The returned :class:`~torch_geometric.data.HeteroData` object holds

    * :obj:`"literal"` nodes: two per variable, ordered so that literal
      :math:`x_v` has index :math:`2(v-1)` and :math:`\neg x_v` has index
      :math:`2(v-1)+1` (see :meth:`literal_index`);
    * :obj:`"clause"` nodes: one per clause, in input order;
    * :obj:`("literal", "in", "clause")` edges: one for every literal
      occurrence (duplicate literals within a clause are merged).

    The pairing of every literal with its negation is implicit in the node
    order, and is used by
    :class:`~torch_geometric.contrib.nn.conv.LiteralClauseConv`.
    Because the number of literal nodes is always even, this pairing is
    preserved when graphs are batched via
    :class:`~torch_geometric.loader.DataLoader`.

    .. code-block:: python

        from torch_geometric.contrib.utils import from_cnf

        # (x1 OR NOT x2) AND (x2 OR x3)
        data = from_cnf([[1, -2], [2, 3]])
        print(data)
        # HeteroData(
        #   literal={ num_nodes=6, x=[6, 1] },
        #   clause={ num_nodes=2, x=[2, 1] },
        #   (literal, in, clause)={ edge_index=[2, 4] }
        # )

    Args:
        clauses (Sequence[Sequence[int]]): The clauses, each a sequence of
            non-zero DIMACS literals (:obj:`v` for :math:`x_v` and :obj:`-v`
            for :math:`\neg x_v`).
        num_vars (int, optional): The number of variables. Variables that do
            not occur in any clause still get literal nodes.
            If set to :obj:`None`, will use the largest variable that occurs.
            (default: :obj:`None`)
        add_degree_features (bool, optional): If set to :obj:`True`, stores
            :math:`\log(1 + \deg)` of every node as its single input feature
            :obj:`x`. (default: :obj:`True`)
    """
    lits: List[int] = []
    clause_ids: List[int] = []
    for i, clause in enumerate(clauses):
        if len(clause) == 0:
            raise ValueError(f"Clause {i} is empty")
        lits.extend(int(lit) for lit in clause)
        clause_ids.extend([i] * len(clause))

    max_var = max((abs(lit) for lit in lits), default=0)
    if num_vars is None:
        num_vars = max_var
    elif num_vars < max_var:
        raise ValueError(f"'num_vars' is {num_vars}, but the formula "
                         f"contains variable {max_var}")

    num_literals, num_clauses = 2 * num_vars, len(clauses)
    edge_index = torch.tensor([[literal_index(lit)
                                for lit in lits], clause_ids],
                              dtype=torch.long).view(2, -1)
    edge_index = coalesce(edge_index, num_nodes=max(num_literals, num_clauses))

    data = HeteroData()
    data['literal'].num_nodes = num_literals
    data['clause'].num_nodes = num_clauses
    data['literal', 'in', 'clause'].edge_index = edge_index
    if add_degree_features:
        data['literal'].x = degree(edge_index[0], num_literals).log1p_()
        data['literal'].x = data['literal'].x.view(-1, 1)
        data['clause'].x = degree(edge_index[1], num_clauses).log1p_()
        data['clause'].x = data['clause'].x.view(-1, 1)
    return data


def parse_dimacs(text: str) -> Tuple[List[List[int]], int]:
    r"""Parses a formula in the DIMACS CNF format.

    Comment lines (starting with :obj:`c`) are skipped, clauses may span
    several lines and are terminated by :obj:`0`, and a trailing :obj:`%`
    line (as found in SATLIB files) ends the formula.

    Args:
        text (str): The content of a DIMACS CNF file.

    Returns:
        The list of clauses and the number of variables declared in the
        :obj:`p cnf <num_vars> <num_clauses>` header.
    """
    num_vars: Optional[int] = None
    clauses: List[List[int]] = []
    clause: List[int] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('c'):
            continue
        if line.startswith('%'):
            break
        if line.startswith('p'):
            tokens = line.split()
            if len(tokens) != 4 or tokens[1] != 'cnf':
                raise ValueError(f"Invalid DIMACS header '{line}'")
            num_vars = int(tokens[2])
            continue
        for token in line.split():
            lit = int(token)
            if lit == 0:
                clauses.append(clause)
                clause = []
            else:
                clause.append(lit)
    if clause:  # Tolerate a missing final '0'.
        clauses.append(clause)
    if num_vars is None:
        raise ValueError("Missing DIMACS header 'p cnf <vars> <clauses>'")
    return clauses, num_vars


def from_dimacs(path: str, add_degree_features: bool = True) -> HeteroData:
    r"""Reads a DIMACS CNF file and converts it into its literal-clause graph
    via :meth:`from_cnf`.

    Args:
        path (str): The path to the :obj:`.cnf` file.
        add_degree_features (bool, optional): If set to :obj:`True`, stores
            :math:`\log(1 + \deg)` of every node as its input feature.
            (default: :obj:`True`)
    """
    with open(os.path.expanduser(path)) as f:
        clauses, num_vars = parse_dimacs(f.read())
    return from_cnf(clauses, num_vars, add_degree_features)
