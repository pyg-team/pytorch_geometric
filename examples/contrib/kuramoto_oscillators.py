"""Simulates the classical Kuramoto model on ``KarateClub`` using
`torch_geometric.contrib.nn.conv.KuramotoConv`, and recovers an unknown
coupling strength from a simulated final state by gradient descent.

Usage:

    python examples/contrib/kuramoto_oscillators.py

With the default arguments (seed 0), a CPU run prints

    Initial order parameter r: 0.1661
    Weak coupling (K=0.05) order parameter r: 0.2541
    Strong coupling (K=1.00) order parameter r: 0.9364

and recovers the coupling strength 1.5038 (true value 1.5, loss 4.51e-06) in
the inverse problem.
"""
import argparse
import math
import time

import torch
import torch.nn.functional as F

import torch_geometric
from torch_geometric.contrib.nn.conv import KuramotoConv
from torch_geometric.datasets import KarateClub

parser = argparse.ArgumentParser()
parser.add_argument('--time', type=float, default=10.0,
                    help='Integration time of the forward simulations')
parser.add_argument('--step_size', type=float, default=0.1,
                    help='Step size of the forward simulations')
parser.add_argument('--weak_coupling', type=float, default=0.05,
                    help='Coupling strength K of the weak-coupling run')
parser.add_argument('--strong_coupling', type=float, default=1.0,
                    help='Coupling strength K of the strong-coupling run')
parser.add_argument('--true_coupling', type=float, default=1.5,
                    help='Coupling to recover in the inverse problem')
parser.add_argument('--steps', type=int, default=120,
                    help='Optimization steps of the inverse problem')
parser.add_argument('--lr', type=float, default=0.05,
                    help='Learning rate of the inverse problem')
parser.add_argument('--seed', type=int, default=0, help='Random seed')
args = parser.parse_args()
if args.steps < 1:
    parser.error('--steps must be at least 1')
for name in ['time', 'step_size', 'lr']:
    if not (math.isfinite(getattr(args, name)) and getattr(args, name) > 0):
        parser.error(f'--{name} must be positive and finite')
for name in ['weak_coupling', 'strong_coupling', 'true_coupling']:
    if not math.isfinite(getattr(args, name)):
        parser.error(f'--{name} must be finite')

torch_geometric.seed_everything(args.seed)
data = KarateClub()[0]

# Spread initial phases around the circle and draw natural frequencies:
x0 = torch.rand(data.num_nodes, 1) * (2 * math.pi)
omega = 0.5 * torch.randn(data.num_nodes, 1)


def order_parameter(phases: torch.Tensor) -> float:
    """Returns the phase order parameter r = |mean(exp(i * x))|."""
    return float(torch.abs(torch.exp(1j * phases).mean()))


print(f'Initial order parameter r: {order_parameter(x0):.4f}')
for label, k in [('Weak', args.weak_coupling),
                 ('Strong', args.strong_coupling)]:
    conv = KuramotoConv(1, coupling=k, time=args.time,
                        step_size=args.step_size, attention=False,
                        add_self_loops=False)
    with torch.no_grad():
        phases = conv(x0, data.edge_index, omega=omega)
    print(f'{label} coupling (K={k:.2f}) order parameter r: '
          f'{order_parameter(phases):.4f}')

# Inverse problem: recover an unknown coupling scale from the final phases.
start = time.time()
sim = KuramotoConv(1, coupling=1.0, time=1.0, step_size=0.1, attention=False,
                   add_self_loops=False)
true_weights = torch.full((data.num_edges, ), args.true_coupling)
with torch.no_grad():
    target = sim(x0, data.edge_index, edge_weight=true_weights, omega=omega)

scale = torch.nn.Parameter(torch.tensor(0.2))
optimizer = torch.optim.Adam([scale], lr=args.lr)
for _ in range(args.steps):
    optimizer.zero_grad()
    pred = sim(x0, data.edge_index, edge_weight=scale.expand(data.num_edges),
               omega=omega)
    loss = F.mse_loss(pred, target)
    loss.backward()
    optimizer.step()

elapsed = time.time() - start
with torch.no_grad():
    pred = sim(x0, data.edge_index, edge_weight=scale.expand(data.num_edges),
               omega=omega)
    loss = F.mse_loss(pred, target)
print(f'Inverse problem ({args.steps} steps in {elapsed:.2f}s): '
      f'true={args.true_coupling:.4f}, '
      f'recovered={float(scale.detach()):.4f}, '
      f'loss={float(loss.detach()):.2e}')
