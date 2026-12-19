from torch_geometric.graphgym.utils.agg_runs import name_to_dict


def test_run_parameter_types_do_not_depend_on_order():
    expected = {'layers': 2, 'lr': 0.01}
    assert name_to_dict('run-layers=2-lr=0.01') == expected
    assert name_to_dict('run-lr=0.01-layers=2') == expected
    assert name_to_dict('run-model=gcn') == {'model': 'gcn'}
