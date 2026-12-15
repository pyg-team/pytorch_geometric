from packaging.version import Version

import torch_geometric.typing
from torch_geometric.testing import disableExtensions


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
