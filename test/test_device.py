import importlib
import types

import torch

from torch_geometric import device as get_device
from torch_geometric import is_tpu_available


def test_is_tpu_available_with_accelerator(monkeypatch):
    tpu_dev = types.SimpleNamespace(type='tpu')
    cuda_dev = types.SimpleNamespace(type='cuda')

    def fake_accelerator(dev):
        return types.SimpleNamespace(
            current_accelerator=lambda check_available=False: dev, )

    monkeypatch.setattr(torch, 'accelerator', fake_accelerator(tpu_dev),
                        raising=False)
    assert is_tpu_available() is True

    monkeypatch.setattr(torch, 'accelerator', fake_accelerator(cuda_dev),
                        raising=False)
    assert is_tpu_available() is False

    monkeypatch.setattr(torch, 'accelerator', fake_accelerator(None),
                        raising=False)
    assert is_tpu_available() is False


def test_is_tpu_available_fallback(monkeypatch):
    monkeypatch.delattr(torch, 'accelerator', raising=False)
    monkeypatch.delattr(torch, 'tpu', raising=False)
    assert is_tpu_available() is False

    monkeypatch.setattr(
        torch,
        'tpu',
        types.SimpleNamespace(is_available=lambda: True),
        raising=False,
    )
    assert is_tpu_available() is True

    monkeypatch.setattr(
        torch,
        'tpu',
        types.SimpleNamespace(is_available=lambda: False),
        raising=False,
    )
    assert is_tpu_available() is False


def test_device_auto(monkeypatch):
    device_mod = importlib.import_module('torch_geometric.device')
    assert get_device('cpu') == torch.device('cpu')

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(device_mod, 'is_mps_available', lambda: False)
    monkeypatch.setattr(device_mod, 'is_xpu_available', lambda: False)
    monkeypatch.setattr(device_mod, 'is_tpu_available', lambda: False)
    assert get_device('auto') == torch.device('cpu')

    monkeypatch.setattr(device_mod, 'is_tpu_available', lambda: True)
    monkeypatch.setattr(
        torch,
        'device',
        lambda spec: types.SimpleNamespace(type=str(spec)),
    )
    assert get_device('auto').type == 'tpu'
