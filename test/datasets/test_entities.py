import gzip

import pytest

from torch_geometric.datasets import Entities
from torch_geometric.testing import withPackage


@withPackage('rdflib', 'pandas')
@pytest.mark.parametrize('hetero', [False, True])
def test_entities_distinct_rdf_terms(tmp_path, hetero):
    raw = tmp_path / 'aifb' / 'raw'
    raw.mkdir(parents=True)
    triples = ('<http://example.org/a> <http://example.org/p> '
               '<http://example.org/topic> .\n'
               '<http://example.org/b> <http://example.org/p> '
               '"http://example.org/topic"^^'
               '<http://www.w3.org/2001/XMLSchema#string> .\n')
    with gzip.open(raw / 'aifb_stripped.nt.gz', 'wt') as stream:
        stream.write(triples)
    rows = ['1\thttp://example.org/a\tA\n', '2\thttp://example.org/b\tB\n']
    for filename, values in [('completeDataset.tsv', rows),
                             ('trainingSet.tsv', rows[:1]),
                             ('testSet.tsv', rows[1:])]:
        (raw / filename).write_text('id\tperson\tlabel_affiliation\n' +
                                    ''.join(values))

    data = Entities(str(tmp_path), 'AIFB', hetero=hetero)[0]
    assert data.num_nodes == 4
    assert data.num_edges == 4
    if hetero:
        destinations = data['v', '0', 'v'].edge_index[1]
    else:
        destinations = data.edge_index[1, data.edge_type == 0]
    # A URI and a typed literal with the same text are different RDF nodes.
    assert destinations.unique().numel() == 2
    assert data.train_idx.numel() == data.test_idx.numel() == 1
    assert data.train_idx.item() != data.test_idx.item()
    assert data.train_y.item() != data.test_y.item()
