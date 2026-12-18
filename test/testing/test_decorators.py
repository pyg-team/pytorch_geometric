from packaging.version import Version

import torch_geometric.typing
from torch_geometric.testing import disableExtensions, has_package


def test_pyg_lib_package_name():
    for name in ['pyg_lib', 'pyg-lib']:
        assert has_package(name) == torch_geometric.typing.WITH_PYG_LIB
        assert has_package(
            f'{name}>=0.11.0') == torch_geometric.typing.WITH_PYG_LIB


def test_enable_extensions():
    try:
        import pyg_lib
    except (ImportError, OSError):
        assert not torch_geometric.typing.WITH_PYG_LIB
    else:
        version = Version(pyg_lib.__version__)
        supported = version >= torch_geometric.typing.MIN_PYG_LIB_VERSION
        assert torch_geometric.typing.WITH_PYG_LIB == supported

    assert not torch_geometric.typing.WITH_TORCH_SCATTER
    assert not torch_geometric.typing.WITH_TORCH_SPARSE


@disableExtensions
def test_disable_extensions():
    assert not torch_geometric.typing.WITH_PYG_LIB
    assert not torch_geometric.typing.WITH_TORCH_SCATTER
    assert not torch_geometric.typing.WITH_TORCH_SPARSE
