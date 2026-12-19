import torch
from torch.nn import Parameter

from torch_geometric.explain import Explainer, GNNExplainer, PGExplainer
from torch_geometric.explain.algorithm.utils import (
    clear_masks,
    set_hetero_masks,
    set_masks,
)
from torch_geometric.nn import GCNConv, HeteroConv, SAGEConv, to_hetero


class HeteroModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = HeteroConv({
            ('paper', 'to', 'paper'):
            GCNConv(-1, 32),
            ('author', 'to', 'paper'):
            SAGEConv((-1, -1), 32),
            ('paper', 'to', 'author'):
            SAGEConv((-1, -1), 32),
        })

        self.conv2 = HeteroConv({
            ('paper', 'to', 'paper'):
            GCNConv(-1, 32),
            ('author', 'to', 'paper'):
            SAGEConv((-1, -1), 32),
            ('paper', 'to', 'author'):
            SAGEConv((-1, -1), 32),
        })


class GraphSAGE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), 32)
        self.conv2 = SAGEConv((-1, -1), 32)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        return self.conv2(x, edge_index)


def test_set_clear_mask(hetero_data):
    edge_mask_dict = {
        ('paper', 'to', 'paper'): torch.ones(200),
        ('author', 'to', 'paper'): torch.ones(100),
        ('paper', 'to', 'author'): torch.ones(100),
    }

    model = HeteroModel()

    set_hetero_masks(model, edge_mask_dict, hetero_data.edge_index_dict)
    for edge_type in hetero_data.edge_types:
        # Check that masks are correctly set:
        assert torch.allclose(model.conv1.convs[edge_type]._edge_mask,
                              edge_mask_dict[edge_type])
        assert model.conv1.convs[edge_type].explain

    clear_masks(model)
    for edge_type in hetero_data.edge_types:
        assert model.conv1.convs[edge_type]._edge_mask is None
        assert not model.conv1.convs[edge_type].explain

    model = to_hetero(GraphSAGE(), hetero_data.metadata(), debug=False)

    set_hetero_masks(model, edge_mask_dict, hetero_data.edge_index_dict)
    for edge_type in hetero_data.edge_types:
        # Check that masks are correctly set:
        str_edge_type = '__'.join(edge_type)
        assert torch.allclose(model.conv1[str_edge_type]._edge_mask,
                              edge_mask_dict[edge_type])
        assert model.conv1[str_edge_type].explain

    clear_masks(model)
    for edge_type in hetero_data.edge_types:
        str_edge_type = '__'.join(edge_type)
        assert model.conv1[str_edge_type]._edge_mask is None
        assert not model.conv1[str_edge_type].explain


def test_set_clear_parameter_mask(data):
    torch.manual_seed(12345)
    model = GraphSAGE()
    _ = model(data.x, data.edge_index)

    param_mask = Parameter(torch.ones(data.num_edges))
    set_masks(model, param_mask, data.edge_index)
    assert '_edge_mask' in model.conv1._parameters
    assert isinstance(model.conv1._edge_mask, Parameter)

    clear_masks(model)
    assert '_edge_mask' not in model.conv1._parameters
    assert model.conv1._edge_mask is None

    # Assigning a non-Parameter tensor directly after a Parameter mask must
    # preserve autograd gradients without detaching:
    set_masks(model, param_mask, data.edge_index)
    tensor_mask = torch.ones(data.num_edges, requires_grad=True)
    set_masks(model, tensor_mask, data.edge_index, apply_sigmoid=False)
    assert '_edge_mask' not in model.conv1._parameters

    out = model(data.x, data.edge_index).sum()
    out.backward()
    assert tensor_mask.grad is not None
    assert tensor_mask.grad.abs().sum() > 0

    clear_masks(model)


def test_pg_explainer_after_gnn_explainer():
    torch.manual_seed(12345)
    x = torch.randn(3, 8)
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    model = GraphSAGE()
    _ = model(x, edge_index)

    model_config = dict(
        mode='multiclass_classification',
        task_level='node',
        return_type='raw',
    )
    gnn_explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=2),
        explanation_type='model',
        edge_mask_type='object',
        model_config=model_config,
    )
    gnn_explainer(x, edge_index, index=0)

    pg_algorithm = PGExplainer(epochs=1, edge_size=0.0, edge_ent=0.0)
    Explainer(
        model=model,
        algorithm=pg_algorithm,
        explanation_type='phenomenon',
        edge_mask_type='object',
        model_config=model_config,
    )
    with torch.no_grad():
        target = model(x, edge_index).argmax(dim=-1)
    pg_algorithm.train(0, model, x, edge_index, target=target, index=0)
    grad_norm = sum(p.grad.abs().sum().item()
                    for p in pg_algorithm.mlp.parameters()
                    if p.grad is not None)
    assert grad_norm > 0
