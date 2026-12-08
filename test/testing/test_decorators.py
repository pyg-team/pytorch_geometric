import types

import torch

import torch_geometric
import torch_geometric.typing
from torch_geometric.testing import disableExtensions, onlyTPU, withDevice


def test_enable_extensions():
    try:
        import pyg_lib  # noqa
        assert torch_geometric.typing.WITH_PYG_LIB
    except (ImportError, OSError):
        assert not torch_geometric.typing.WITH_PYG_LIB

    try:
        import torch_scatter  # noqa
        assert torch_geometric.typing.WITH_TORCH_SCATTER
    except (ImportError, OSError):
        assert not torch_geometric.typing.WITH_TORCH_SCATTER

    try:
        import torch_sparse  # noqa
        assert torch_geometric.typing.WITH_TORCH_SPARSE
    except (ImportError, OSError):
        assert not torch_geometric.typing.WITH_TORCH_SPARSE


@disableExtensions
def test_disable_extensions():
    assert not torch_geometric.typing.WITH_PYG_LIB
    assert not torch_geometric.typing.WITH_TORCH_SCATTER
    assert not torch_geometric.typing.WITH_TORCH_SPARSE


def test_only_tpu(monkeypatch):
    monkeypatch.setattr(torch_geometric, 'is_tpu_available', lambda: False)

    @onlyTPU
    def fn_disabled():
        pass

    assert fn_disabled.pytestmark[0].args == (True, )

    monkeypatch.setattr(torch_geometric, 'is_tpu_available', lambda: True)

    @onlyTPU
    def fn_enabled():
        pass

    assert fn_enabled.pytestmark[0].args == (False, )


def test_with_device_tpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch_geometric, 'is_mps_available', lambda: False)
    monkeypatch.setattr(torch_geometric, 'is_xpu_available', lambda: False)
    monkeypatch.setattr(torch_geometric, 'is_tpu_available', lambda: True)
    monkeypatch.setattr(
        torch,
        'device',
        lambda spec: types.SimpleNamespace(type=str(spec).split(':', 1)[0]),
    )
    monkeypatch.delenv('TORCH_DEVICE', raising=False)

    @withDevice
    def fn(device):
        return device

    params = fn.pytestmark[0].args[1]
    assert [p.id for p in params] == ['cpu', 'tpu']
