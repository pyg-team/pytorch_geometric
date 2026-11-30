import pytest
import torch

import torch_geometric.typing
from torch_geometric.nn import GPSConv, SAGEConv
from torch_geometric.typing import SparseTensor
from torch_geometric.utils import to_torch_csc_tensor


@pytest.mark.parametrize('attn_type', ['multihead', 'performer'])
@pytest.mark.parametrize('norm', [None, 'batch_norm', 'layer_norm'])
def test_gps_conv(norm, attn_type):
    x = torch.randn(4, 16)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
    batch = torch.tensor([0, 0, 1, 1])
    adj1 = to_torch_csc_tensor(edge_index, size=(4, 4))

    conv = GPSConv(16, conv=SAGEConv(16, 16), heads=4, norm=norm,
                   attn_type=attn_type)
    conv.reset_parameters()
    assert str(conv) == (f'GPSConv(16, conv=SAGEConv(16, 16, aggr=mean), '
                         f'heads=4, attn_type={attn_type})')

    out = conv(x, edge_index)
    assert out.size() == (4, 16)
    assert torch.allclose(conv(x, adj1.t()), out, atol=1e-6)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        adj2 = SparseTensor.from_edge_index(edge_index, sparse_sizes=(4, 4))
        assert torch.allclose(conv(x, adj2.t()), out, atol=1e-6)

    out = conv(x, edge_index, batch)
    assert out.size() == (4, 16)
    assert torch.allclose(conv(x, adj1.t(), batch), out, atol=1e-6)

    if torch_geometric.typing.WITH_TORCH_SPARSE:
        assert torch.allclose(conv(x, adj2.t(), batch), out, atol=1e-6)


@pytest.mark.parametrize('bias_type', ['bool', 'float'])
def test_gps_conv_attention_bias(bias_type):
    x = torch.randn(6, 16)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    batch = torch.tensor([0, 0, 1, 1, 1, 1])
    conv = GPSConv(16, conv=None, heads=4, norm=None)
    conv.eval()

    if bias_type == 'bool':
        attn_bias = torch.zeros(8, 4, 4, dtype=torch.bool)
        attn_bias[:, :, 1] = True
    else:
        attn_bias = torch.zeros(8, 4, 4)
        attn_bias[:, :, 1] = float('-inf')

    out = conv(x, edge_index, batch, attn_bias=attn_bias)
    out_without_bias = conv(x, edge_index, batch)

    assert out.size() == (6, 16)
    assert not torch.allclose(out, out_without_bias)


def test_gps_conv_shared_attention_bias():
    x = torch.randn(4, 16)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    attn_bias = torch.zeros(4, 4)
    attn_bias[:, 0] = float('-inf')
    conv = GPSConv(16, conv=None, heads=4, norm=None)

    out = conv(x, edge_index, attn_bias=attn_bias)

    assert out.size() == (4, 16)


def test_gps_conv_performer_attention_bias():
    x = torch.randn(4, 16)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    attn_bias = torch.zeros(4, 4)
    conv = GPSConv(16, conv=None, heads=4, norm=None, attn_type='performer')

    with pytest.raises(ValueError, match="not supported for 'performer'"):
        conv(x, edge_index, attn_bias=attn_bias)
