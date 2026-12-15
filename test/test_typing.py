import pytest

from torch_geometric.typing import EdgeTypeStr


def test_edge_type_str():
    edge_type_str = EdgeTypeStr('a__links__b')
    assert isinstance(edge_type_str, str)
    assert edge_type_str == 'a__links__b'
    assert edge_type_str.to_tuple() == ('a', 'links', 'b')

    edge_type_str = EdgeTypeStr('a', 'b')
    assert isinstance(edge_type_str, str)
    assert edge_type_str == 'a__to__b'
    assert edge_type_str.to_tuple() == ('a', 'to', 'b')

    edge_type_str = EdgeTypeStr(('a', 'b'))
    assert isinstance(edge_type_str, str)
    assert edge_type_str == 'a__to__b'
    assert edge_type_str.to_tuple() == ('a', 'to', 'b')

    edge_type_str = EdgeTypeStr('a', 'links', 'b')
    assert isinstance(edge_type_str, str)
    assert edge_type_str == 'a__links__b'
    assert edge_type_str.to_tuple() == ('a', 'links', 'b')

    edge_type_str = EdgeTypeStr(('a', 'links', 'b'))
    assert isinstance(edge_type_str, str)
    assert edge_type_str == 'a__links__b'
    assert edge_type_str.to_tuple() == ('a', 'links', 'b')

    with pytest.raises(ValueError, match="invalid edge type"):
        EdgeTypeStr('a', 'b', 'c', 'd')

    with pytest.raises(ValueError, match="Cannot convert the edge type"):
        EdgeTypeStr('a__b__c__d').to_tuple()


@pytest.mark.parametrize('version', ['0.10.0', '0.11.0.dev20261214+pt215cpu'])
def test_ignored_extensions(tmp_path, version):
    import subprocess
    import sys

    # Importing an installed but ABI-incompatible extension could crash the
    # interpreter. Simulate packages that fail if PyG tries to import them.
    for name in ('torch_scatter', 'torch_sparse', 'torch_cluster',
                 'torch_spline_conv'):
        (tmp_path / f'{name}.py').write_text("raise SystemExit(1)")
    (tmp_path / 'pyg_lib.py').write_text(f"__version__ = {version!r}")
    subprocess.run([
        sys.executable, '-c', """
import sys
import warnings
sys.path.insert(0, sys.argv[1])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    import torch_geometric.typing as typing
    from torch_geometric.testing import has_package
assert not typing.WITH_PYG_LIB and not has_package('pyg_lib')
assert any('pyg-lib>=0.11.0' in str(w.message) and
           sys.argv[2] in str(w.message) for w in caught)
for module in typing.LEGACY_EXTENSIONS:
    assert module not in sys.modules
    assert not has_package(module)
    assert any(module.replace('_', '-') in str(w.message) and
               'ignored by PyG' in str(w.message) for w in caught)
""",
        str(tmp_path), version
    ], check=True)
