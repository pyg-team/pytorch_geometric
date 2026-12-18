"""Link prediction with Neural Common Neighbor on Cora.

One GCN layer encodes the full training graph. NCNLinkPredictor then pools
common neighbors on that same graph. This is a usage example. It does not
reproduce the paper's Hits@K table.
"""
import os.path as osp

import torch

import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv, NCNLinkPredictor, common_neighbor_adj
from torch_geometric.utils import coalesce, negative_sampling, to_undirected


def positive_exclusion_graph(message_edge_index, labeled, num_nodes):
    """Undirected edges that training negatives must not reuse.

    ``message_edge_index`` is the message-passing graph. Each entry of
    ``labeled`` is ``(edge_label_index, edge_label)``. Only true labels are
    kept, so split negatives stay eligible. Both directions are returned.
    """
    parts = []
    if message_edge_index.numel() > 0:
        parts.append(message_edge_index)
    for index, label in labeled:
        if index.numel() == 0 or label.numel() == 0:
            continue
        pos = index[:, label.reshape(-1).bool()]
        if pos.numel() > 0:
            parts.append(pos)
    if not parts:
        return message_edge_index.new_empty(2, 0)
    undirected = to_undirected(torch.cat(parts, dim=1), num_nodes=num_nodes)
    return coalesce(undirected, num_nodes=num_nodes)


class Net(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv = GCNConv(in_channels, hidden_channels)
        self.predictor = NCNLinkPredictor(hidden_channels, hidden_channels)

    def forward(self, x, edge_index, edge_label_index, adj):
        z = self.conv(x, edge_index).relu()
        return self.predictor(z, edge_index, edge_label_index, adj=adj)


def main():
    from sklearn.metrics import roc_auc_score

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    transform = T.Compose([
        T.NormalizeFeatures(),
        T.ToDevice(device),
        T.RandomLinkSplit(
            num_val=0.05,
            num_test=0.1,
            is_undirected=True,
            # Hold scored training edges out of the message-passing graph.
            disjoint_train_ratio=0.2,
            add_negative_train_samples=False,
        ),
    ])
    path = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data',
                    'Planetoid')
    dataset = Planetoid(path, name='Cora', transform=transform)
    train_data, val_data, test_data = dataset[0]

    model = Net(dataset.num_features, 64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.BCEWithLogitsLoss()

    num_nodes = train_data.num_nodes
    train_adj = common_neighbor_adj(train_data.edge_index, num_nodes)
    val_adj = common_neighbor_adj(val_data.edge_index, num_nodes)
    test_adj = common_neighbor_adj(test_data.edge_index, num_nodes)
    # Message passing omits the supervised edges. Negatives must still avoid
    # those edges, plus every validation and test positive.
    known_edges = positive_exclusion_graph(
        train_data.edge_index,
        (
            (train_data.edge_label_index, train_data.edge_label),
            (val_data.edge_label_index, val_data.edge_label),
            (test_data.edge_label_index, test_data.edge_label),
        ),
        num_nodes,
    )

    def train():
        model.train()
        optimizer.zero_grad()
        neg_edge_index = negative_sampling(
            edge_index=known_edges,
            num_nodes=num_nodes,
            num_neg_samples=train_data.edge_label_index.size(1),
            method='sparse',
        )
        edge_label_index = torch.cat(
            [train_data.edge_label_index, neg_edge_index],
            dim=-1,
        )
        edge_label = torch.cat([
            train_data.edge_label,
            train_data.edge_label.new_zeros(neg_edge_index.size(1)),
        ], dim=0)
        out = model(train_data.x, train_data.edge_index, edge_label_index,
                    train_adj)
        loss = criterion(out, edge_label)
        loss.backward()
        optimizer.step()
        return loss

    @torch.no_grad()
    def evaluate(data, adj):
        model.eval()
        out = model(data.x, data.edge_index, data.edge_label_index, adj)
        out = out.view(-1).sigmoid()
        return roc_auc_score(data.edge_label.cpu().numpy(), out.cpu().numpy())

    best_val_auc = final_test_auc = 0
    for epoch in range(1, 101):
        loss = train()
        val_auc = evaluate(val_data, val_adj)
        test_auc = evaluate(test_data, test_adj)
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            final_test_auc = test_auc
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Val: {val_auc:.4f}, '
              f'Test: {test_auc:.4f}')

    print(f'Final Test AUC: {final_test_auc:.4f}')


if __name__ == '__main__':
    main()
