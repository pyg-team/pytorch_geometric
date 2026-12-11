"""Trains `torch_geometric.contrib.nn.models.KuramotoGNN` for semi-supervised
node classification on a Planetoid dataset (Cora, CiteSeer or PubMed), with
the public split.

Usage (reading the Planetoid files requires SciPy, `pip install scipy`):

    # Built-in RK4 solver (no extra dependencies):
    python examples/contrib/kuramoto_gnn.py --dataset Cora

    # Choose the device instead of the automatic choice (GPU if available):
    python examples/contrib/kuramoto_gnn.py --device cpu

    # Adaptive solver of the paper, and adjoint differentiation (both require
    # `pip install torchdiffeq`):
    python examples/contrib/kuramoto_gnn.py --method dopri5
    python examples/contrib/kuramoto_gnn.py --adjoint

    # Sparse adjacency inputs: native PyTorch CSR, or a `torch_sparse`
    # `SparseTensor` (requires the `torch_sparse` package):
    python examples/contrib/kuramoto_gnn.py --sparse
    python examples/contrib/kuramoto_gnn.py --sparse-backend torch_sparse

Each epoch logs the training loss and the train/validation accuracies, as
well as the test accuracy of the epoch with the best validation accuracy so
far. After training, the script restores the weights of that epoch and
evaluates them again, which gives the reported result, and prints the median
time per epoch. Pass `--checkpoint model.pt` to also save the restored
weights together with the configuration. Pass `--seed 0` to seed
initialization and dropout; GPU reductions may still be nondeterministic.
Without a seed, results vary. With `--dataset Cora --seed 0`, our runs
(PyTorch 2.10) ended with

    Restored model: Val: 0.8180, Test: 0.8150    # On a CPU.
    Restored model: Val: 0.8140, Test: 0.8160    # On an NVIDIA A30 GPU.

Other hardware and library versions may give slightly different numbers.

To reload a saved checkpoint for evaluation (also on a CPU-only machine):

    checkpoint = torch.load('model.pt', map_location='cpu')
    model = KuramotoGNN(**checkpoint['model_kwargs'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()  # Disable dropout.

To check that the reloaded model's decisions do not depend on the step size
of a fixed-step solver (such as the default 'rk4'), compare it with a copy
that uses half the step size, on the CPU (`data = dataset[0]` loaded as in
this script, without `--sparse` or `--sparse-backend`):

    kwargs = checkpoint['model_kwargs']
    fine = KuramotoGNN(**dict(kwargs, step_size=kwargs['step_size'] / 2))
    fine.load_state_dict(checkpoint['state_dict'])
    fine.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        out_fine = fine(data.x, data.edge_index)
    agree = (out.argmax(-1) == out_fine.argmax(-1)).float().mean()
    diff = (out - out_fine).abs().max()

An agreement near 1 suggests that the decisions are insensitive to the step
size; compare the logits (`diff`) when numerical accuracy matters.
"""
import argparse
import os.path as osp
import time

import torch
import torch.nn.functional as F

import torch_geometric
import torch_geometric.transforms as T
from torch_geometric.contrib.nn.models import KuramotoGNN
from torch_geometric.datasets import Planetoid
from torch_geometric.logging import init_wandb, log

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='Cora',
                    choices=['Cora', 'CiteSeer', 'PubMed'])
parser.add_argument('--hidden_channels', type=int, default=64)
parser.add_argument('--heads', type=int, default=8)
parser.add_argument('--coupling', type=float, default=1.0)
parser.add_argument('--time', type=float, default=8.0,
                    help='Integration time, i.e., the continuous depth')
parser.add_argument('--method', type=str, default='rk4',
                    help="'euler', 'rk4', or any 'torchdiffeq' method")
parser.add_argument('--step_size', type=float, default=1.0)
parser.add_argument(
    '--adjoint', action='store_true',
    help='Use adjoint differentiation (lower memory, more computation; '
    'requires the torchdiffeq package)')
parser.add_argument('--lr', type=float, default=0.01)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--seed', type=int, default=None,
                    help='Seed initialization and dropout for reproducibility')
parser.add_argument(
    '--device', type=str, default='auto',
    help="Device to train on, e.g., 'cpu' or 'cuda' ('auto' picks an "
    'available accelerator, otherwise the CPU)')
parser.add_argument(
    '--sparse', action='store_true',
    help='Use a native PyTorch CSR adjacency matrix (same as '
    '--sparse-backend torch), which saves memory on small graphs such as '
    'Cora but is not necessarily faster than edge_index (on Cora, native CSR '
    'training was slower than edge lists); avoid it on large graphs, because '
    'whenever sparse values require gradients (as with attention), their '
    'gradients need dense N x N storage')
parser.add_argument(
    '--sparse-backend', choices=['torch', 'torch_sparse'], default=None,
    help="Use a sparse adjacency matrix of this backend: 'torch' (native "
    "PyTorch CSR, as --sparse) or 'torch_sparse' (a torch_sparse "
    'SparseTensor; requires the torch_sparse package)')
parser.add_argument(
    '--checkpoint', type=str, default=None,
    help='Save the weights of the best validation epoch and '
    'the configuration to this path')
parser.add_argument('--wandb', action='store_true', help='Track experiment')
args = parser.parse_args()
if args.epochs <= 0:
    parser.error('--epochs must be positive')
if args.sparse and args.sparse_backend == 'torch_sparse':
    parser.error('--sparse selects native PyTorch CSR; pass '
                 '--sparse-backend torch_sparse without --sparse')
# The backend is chosen explicitly and never falls back to another one:
sparse_backend = 'torch' if args.sparse else args.sparse_backend
if (sparse_backend == 'torch_sparse'
        and not torch_geometric.typing.WITH_TORCH_SPARSE):
    parser.error("--sparse-backend torch_sparse requires the 'torch_sparse' "
                 'package')
if args.seed is not None:
    torch_geometric.seed_everything(args.seed)

device = torch_geometric.device(args.device)

init_wandb(name=f'KuramotoGNN-{args.dataset}', time=args.time,
           coupling=args.coupling, epochs=args.epochs,
           hidden_channels=args.hidden_channels, lr=args.lr, device=device)

path = osp.join(osp.dirname(osp.realpath(__file__)), '..', '..', 'data',
                'Planetoid')
transform = [T.NormalizeFeatures()]
# A sparse adjacency matrix lets `KuramotoConv` evaluate the coupling term via
# a single sparse-dense matrix product per solver stage, which avoids storing
# per-edge messages for backpropagation:
if sparse_backend == 'torch':
    transform.append(T.ToSparseTensor(layout=torch.sparse_csr))
elif sparse_backend == 'torch_sparse':
    # Without a layout, `ToSparseTensor` returns a `SparseTensor`, since
    # `torch_sparse` is installed (checked above):
    transform.append(T.ToSparseTensor())
dataset = Planetoid(path, args.dataset, transform=T.Compose(transform))
data = dataset[0].to(device)
adj = data.edge_index if sparse_backend is None else data.adj_t
input_names = {
    None: 'edge_index',
    'torch': 'native PyTorch CSR',
    'torch_sparse': 'torch_sparse SparseTensor',
}
print(f'Adjacency input: {input_names[sparse_backend]} '
      f'({type(adj).__name__})')

model_kwargs = {
    'in_channels': dataset.num_features,
    'hidden_channels': args.hidden_channels,
    'out_channels': dataset.num_classes,
    'coupling': args.coupling,
    'time': args.time,
    'input_dropout': 0.5,
    'dropout': 0.5,
    'method': args.method,
    'step_size': args.step_size,
    'heads': args.heads,
    'adjoint': args.adjoint,
}
model = KuramotoGNN(**model_kwargs).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)


def train():
    """Runs one full-batch training step and returns the training loss."""
    model.train()
    optimizer.zero_grad()
    out = model(data.x, adj)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def test():
    """Returns the train, validation and test accuracies, in this order."""
    model.eval()
    pred = model(data.x, adj).argmax(dim=-1)

    accs = []
    for mask in [data.train_mask, data.val_mask, data.test_mask]:
        accs.append(int((pred[mask] == data.y[mask]).sum()) / int(mask.sum()))
    return accs


def state_dict_copy():
    """Returns a copy of the model weights that training does not change."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


times = []
best_val_acc = -1.0
test_acc = 0.0
best_state = state_dict_copy()
for epoch in range(1, args.epochs + 1):
    start = time.time()
    loss = train()
    train_acc, val_acc, tmp_test_acc = test()
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        test_acc = tmp_test_acc
        best_state = state_dict_copy()
    log(Epoch=epoch, Loss=loss, Train=train_acc, Val=val_acc, Test=test_acc)
    times.append(time.time() - start)

# Restore the weights of the best validation epoch, such that the final model
# is the one whose test accuracy is reported:
model.load_state_dict(best_state)
train_acc, val_acc, test_acc = test()
print(f'Restored model: Val: {val_acc:.4f}, Test: {test_acc:.4f}')
if args.checkpoint is not None:
    torch.save(
        {
            'state_dict': best_state,
            'model_kwargs': model_kwargs,
            'args': vars(args),
        }, args.checkpoint)
    print(f'Saved checkpoint to {args.checkpoint}')
print(f'Median time per epoch: {torch.tensor(times).median():.4f}s')
