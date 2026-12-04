"""Train a Proxy-Purifier on cached node-level teacher targets.

Run from the repository root:
    python examples/contrib/proxy_purifier.py

Expected output:
    Held-out purified embedding shape: (1, 32)

This CPU demo uses a randomly initialized, frozen GCN and synthetic teacher
targets. For real data, supply embeddings from your trained graph encoder
and cached teacher embeddings aligned to the same training nodes.
"""

import torch
from torch.nn.functional import normalize

from torch_geometric.contrib.nn import KnowledgeCompressionLoss, ProxyPurifier
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected


def main():
    torch.manual_seed(42)
    x = torch.randn(64, 8)
    edges = to_undirected(torch.stack([torch.arange(63), torch.arange(1, 64)]))
    encoder = GCNConv(8, 16).eval().requires_grad_(False)
    with torch.no_grad():
        graph = encoder(x, edges)
        # Stand-in for cached text embeddings of the training nodes.
        teacher = normalize(x[:-1] @ torch.randn(8, 32))

    purifier = ProxyPurifier(graph_dim=16, text_dim=32, hidden_dim=32)
    objective = KnowledgeCompressionLoss()
    optimizer = torch.optim.Adam(purifier.parameters(), lr=0.01)
    for _ in range(100):
        optimizer.zero_grad()
        loss = objective(purifier(graph[:-1]), teacher)
        loss.backward()
        optimizer.step()

    purifier.eval()
    with torch.no_grad():
        embedding = purifier(graph[-1:])
    print(f'Held-out purified embedding shape: {tuple(embedding.shape)}')


if __name__ == '__main__':
    main()
