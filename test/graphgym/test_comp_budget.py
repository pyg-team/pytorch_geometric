import pytest

from torch_geometric.graphgym.config import cfg, set_cfg
from torch_geometric.graphgym.utils import match_baseline_cfg
from torch_geometric.testing import withPackage


@pytest.fixture(autouse=True)
def reset_cfg():
    yield
    set_cfg(cfg)


@withPackage('yacs', 'pytorch_lightning')
@pytest.mark.parametrize('task', ['node', 'edge', 'graph'])
def test_match_baseline_cfg_default_head(task):
    dataset = {'task': task}
    baseline = {'dataset': dataset, 'gnn': {'layers_mp': 2, 'dim_inner': 16}}
    config = {'dataset': dataset, 'gnn': {'layers_mp': 4, 'dim_inner': 16}}

    out = match_baseline_cfg(config, baseline, verbose=False)

    # Deeper model needs fewer hidden channels to match the baseline, and only
    # `dim_inner` is modified:
    dim_inner = out['gnn'].pop('dim_inner')
    assert isinstance(dim_inner, int)
    assert 0 < dim_inner < 16
    assert out == {'dataset': {'task': task}, 'gnn': {'layers_mp': 4}}


@withPackage('yacs', 'pytorch_lightning')
def test_match_baseline_cfg_without_gnn():
    baseline = {'gnn': {'head': 'node', 'dim_inner': 32}}
    config = {'dataset': {'task': 'node'}}

    out = match_baseline_cfg(config, baseline, verbose=False)

    assert out == {'dataset': {'task': 'node'}, 'gnn': {'dim_inner': 32}}
