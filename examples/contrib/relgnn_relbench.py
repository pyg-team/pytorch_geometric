r"""Trains :class:`~torch_geometric.contrib.nn.models.RelGNN` on a RelBench
binary classification task, *e.g.*, :obj:`rel-f1/driver-dnf`.

Paper: "RelGNN: Composite Message Passing for Relational Deep Learning"
(ICML 2025), https://arxiv.org/abs/2502.06784
Official implementation: https://github.com/snap-stanford/RelGNN

As in the official implementation, every row is encoded by a PyTorch Frame
:class:`ResNet` over its columns (text columns embedded by GloVe) plus a
relative time encoding, and :class:`NeighborLoader` samples one subgraph per
row of the task table that only contains rows up to its cutoff time. Model
and sampling defaults are the official configuration for
:obj:`rel-f1/driver-dnf`. The official repository releases no training
script for RelGNN, so training follows the RelBench recipe (Adam, 10 epochs
of at most 2,000 steps, model selection on validation ROC-AUC). The
learning rate was selected on validation data out of 0.005, 0.001, 0.0005
and 0.0001.

Requirements::

    pip install "relbench>=2,<3" pytorch-frame==0.2.3 sentence-transformers
    pip install pyg-lib -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html

From the root of the PyG checkout::

    # Train with ten seeds.
    python -m examples.contrib.relgnn_relbench --seeds 0 1 2 3 4 5 6 7 8 9

    # Keep the authors' weights fixed and vary the sampling seed.
    CKPT=$(python -c "from huggingface_hub import hf_hub_download; \
    print(hf_hub_download('tianlangchen/RelGNN', 'rel-f1_driver-dnf.pth'))")
    python -m examples.contrib.relgnn_relbench --official_checkpoint "$CKPT" \
        --seeds 0 1 2 3 4

As in the official implementation, the first run caches the column types and
the materialized tables in :obj:`--cache_dir`, and later runs reuse them.

Test ROC-AUC on :obj:`rel-f1/driver-dnf` (Apple M2 CPU, about 7 minutes per
seed, :obj:`relbench==2.1.2`, :obj:`pytorch-frame==0.2.3`):

* Training, seeds 0 to 9: 0.7153 ± 0.0137 (0.7529 in the paper).
* The released checkpoint, seeds 0 to 4 of neighbor sampling: 0.7556 ±
  0.0014.

These results come from a cache created on 1 December 2026. A cache created
on another day gives somewhat different results after training, since pandas
completes the times of day in :obj:`races.time` with the date of that day.

With the authors' weights, the model reproduces the published result;
trained with the recipe above, it falls short of it.
"""
import argparse
import copy
import json
import os
import re
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from relbench.base import TaskType
from relbench.datasets import get_dataset
from relbench.modeling.graph import (
    get_node_train_table_input,
    make_pkey_fkey_graph,
)
from relbench.modeling.nn import HeteroEncoder, HeteroTemporalEncoder
from relbench.modeling.utils import get_stype_proposal
from relbench.tasks import get_task
from torch import Tensor
from torch_frame import stype
from torch_frame.config.text_embedder import TextEmbedderConfig
from torch_frame.data.stats import StatType
from tqdm import tqdm

from torch_geometric.contrib.nn.models import RelGNN
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader
from torch_geometric.seed import seed_everything
from torch_geometric.typing import WITH_PT24


class GloveTextEmbedding:
    r"""Embeds text columns with GloVe word embeddings, as in the official
    implementation.
    """
    def __init__(self, device: Optional[torch.device] = None) -> None:
        self.device = device
        self.model = None

    def __call__(self, sentences: List[str]) -> Tensor:
        # Cached tables already contain their text embeddings.
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(
                'sentence-transformers/average_word_embeddings_glove.6B.300d',
                device=self.device,
            )
        return torch.from_numpy(self.model.encode(sentences))


class Model(torch.nn.Module):
    r"""Table encoders, relative time encoders and :class:`RelGNN`, arranged
    as in the official implementation.
    """
    def __init__(self, data: HeteroData, col_stats_dict: Dict,
                 entity_table: str, channels: int, num_layers: int,
                 heads: int) -> None:
        super().__init__()
        self.entity_table = entity_table
        self.encoder = HeteroEncoder(
            channels=channels,
            node_to_col_names_dict={
                node_type: data[node_type].tf.col_names_dict
                for node_type in data.node_types
            },
            node_to_col_stats=col_stats_dict,
        )
        self.temporal_encoder = HeteroTemporalEncoder(
            node_types=[
                node_type for node_type in data.node_types
                if 'time' in data[node_type]
            ],
            channels=channels,
        )
        self.gnn = RelGNN(channels, channels, 1, num_layers, data.metadata(),
                          target_node_type=entity_table, heads=heads)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.encoder.reset_parameters()
        self.temporal_encoder.reset_parameters()
        self.gnn.reset_parameters()

    def forward(self, batch: HeteroData) -> Tensor:
        r"""Returns one logit per seed row at its prediction time."""
        seed_time = batch[self.entity_table].seed_time
        x_dict = self.encoder(batch.tf_dict)
        # The same past race can have a different age for each prediction.
        rel_time_dict = self.temporal_encoder(seed_time, batch.time_dict,
                                              batch.batch_dict)
        for node_type, rel_time in rel_time_dict.items():
            x_dict[node_type] = x_dict[node_type] + rel_time

        out = self.gnn(x_dict, batch.edge_index_dict)
        return out[:seed_time.size(0)].view(-1)  # Seed nodes come first.


def train(model: Model, loader: NeighborLoader,
          optimizer: torch.optim.Optimizer, device: torch.device,
          max_steps: int) -> float:
    r"""Trains for up to one epoch and returns the mean loss per seed row."""
    model.train()
    loss_accum = count_accum = 0
    total = min(len(loader), max_steps)
    for step, batch in enumerate(tqdm(loader, total=total, desc='Train')):
        if step >= max_steps:
            break
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch)
        loss = F.binary_cross_entropy_with_logits(
            pred, batch[model.entity_table].y.float())
        loss.backward()
        optimizer.step()
        loss_accum += loss.item() * pred.numel()
        count_accum += pred.numel()
    return loss_accum / count_accum


@torch.no_grad()
def test(model: Model, loader: NeighborLoader,
         device: torch.device) -> np.ndarray:
    r"""Returns probabilities in task-table order for an unshuffled loader."""
    model.eval()
    preds = [model(batch.to(device)).sigmoid().cpu() for batch in loader]
    return torch.cat(preds, dim=0).numpy()


def convert_official_key(key: str) -> str:
    r"""Maps a parameter name of the official :obj:`RelGNN_Model` to
    :class:`Model`. Encoders and normalization layers share the same names.
    """
    if key.startswith('head.lins.0.'):  # The official head is a one-layer MLP.
        return 'gnn.head.' + key[len('head.lins.0.'):]
    match = re.match(r'gnn\.convs\.(\d+)\.convs\.<(.*)>\.(.*)$', key)
    if match is None:
        return key
    layer, route, param = match.groups()
    parts = route.split('___')
    if parts[0] == 'dim-dim':  # `(src, rel, dst)`:
        route = '___'.join(parts[1:])
    else:  # `(mid, rel_dst, dst, src, rev_rel_src, mid)`:
        _, mid, rel_dst, dst, src, rev_rel_src, _ = parts
        route = '___'.join([src, rev_rel_src, mid, rel_dst, dst])
    param = re.sub(r'^final_proj\.', 'lin.', param)
    param = re.sub(r'^aggr_conv\.', 'fuse.', param)
    param = re.sub(r'^(lin_key|lin_query|lin_value|lin_skip)\.', r'attn.\1.',
                   param)
    return f'gnn.convs.{layer}.convs.<{route}>.{param}'


def main() -> None:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset', type=str, default='rel-f1')
    parser.add_argument('--task', type=str, default='driver-dnf')
    parser.add_argument('--channels', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--heads', type=int, default=1)
    parser.add_argument(
        '--num_neighbors', type=int, nargs='+', default=[128, 64],
        help='Neighbors to sample per edge type at each hop. '
        'A composite route spans two hops.')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--max_steps_per_epoch', type=int, default=2000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument(
        '--cache_dir', type=str,
        default=os.path.expanduser('~/.cache/relbench_examples'))
    parser.add_argument(
        '--official_checkpoint', type=str, default=None,
        help='Only evaluate this checkpoint of the official implementation')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():  # As in the official implementation.
        torch.set_num_threads(1)

    dataset = get_dataset(args.dataset, download=True)
    task = get_task(args.dataset, args.task, download=True)
    if task.task_type != TaskType.BINARY_CLASSIFICATION:
        raise ValueError(f"This example only supports binary classification "
                         f"tasks (got '{task.task_type}')")

    # `get_db()` cuts the database at the test timestamp. As in the official
    # implementation, column types are proposed from random rows after
    # `seed_everything(42)`, and the column types and materialized tables are
    # cached in `--cache_dir`. The cache also keeps the input fixed from one
    # run to the next: pandas completes times without a date, such as
    # `races.time` in `rel-f1`, with the date on which it parses them.
    db = dataset.get_db()
    seed_everything(42)
    cache_dir = os.path.join(args.cache_dir, args.dataset)
    stypes_path = os.path.join(cache_dir, 'stypes.json')
    try:
        with open(stypes_path) as f:
            col_to_stype_dict = {
                table: {
                    col: stype(s)
                    for col, s in col_to_stype.items()
                }
                for table, col_to_stype in json.load(f).items()
            }
    except FileNotFoundError:
        col_to_stype_dict = get_stype_proposal(db)
        os.makedirs(cache_dir, exist_ok=True)
        with open(stypes_path, 'w') as f:
            json.dump(col_to_stype_dict, f, indent=2, default=str)
    # pytorch-frame 0.2.3 reads the cached tables with `torch.load`, which
    # since PyTorch 2.6 only accepts allowlisted types. The cache contains
    # column types, statistic types, and NumPy scalars and data types:
    if WITH_PT24:
        torch.serialization.add_safe_globals([
            stype,
            StatType,
            np.dtype,
            np.int32(0).__reduce__()[0],  # Unpickles NumPy scalars.
            *[
                type(np.dtype(t))
                for t in [bool, np.int32, np.int64, np.float32, np.float64]
            ],
        ])
    data, col_stats_dict = make_pkey_fkey_graph(
        db,
        col_to_stype_dict=col_to_stype_dict,
        text_embedder_cfg=TextEmbedderConfig(
            text_embedder=GloveTextEmbedding(device=device), batch_size=256),
        cache_dir=os.path.join(cache_dir, 'materialized'),
    )

    # Every row of a task table is a seed with its own cutoff time:
    loader_dict: Dict[str, NeighborLoader] = {}
    for split in ['train', 'val', 'test']:
        table_input = get_node_train_table_input(table=task.get_table(split),
                                                 task=task)
        loader_dict[split] = NeighborLoader(
            data,
            num_neighbors=args.num_neighbors,
            time_attr='time',
            input_nodes=table_input.nodes,
            input_time=table_input.time,
            transform=table_input.transform,
            batch_size=args.batch_size,
            shuffle=split == 'train',
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
        )

    def get_model() -> Model:
        return Model(data, col_stats_dict, task.entity_table, args.channels,
                     args.num_layers, args.heads).to(device)

    if args.official_checkpoint is not None:
        model = get_model()
        state_dict = torch.load(args.official_checkpoint, map_location=device,
                                weights_only=True)
        model.load_state_dict({
            convert_official_key(k): v
            for k, v in state_dict.items()
        })

    val_table = task.get_table('val')
    metrics = []
    for seed in args.seeds:
        seed_everything(seed)
        if args.official_checkpoint is None:
            model = get_model()
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            best_val, best_state_dict = -float('inf'), None
            for epoch in range(1, args.epochs + 1):
                loss = train(model, loader_dict['train'], optimizer, device,
                             args.max_steps_per_epoch)
                val_pred = test(model, loader_dict['val'], device)
                val_auc = task.evaluate(val_pred, val_table)['roc_auc']
                print(f'Seed: {seed}, Epoch: {epoch:02d}, Loss: {loss:.4f}, '
                      f'Val ROC-AUC: {val_auc:.4f}')
                if val_auc >= best_val:
                    best_val = val_auc
                    best_state_dict = copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state_dict)

        val_pred = test(model, loader_dict['val'], device)
        val_auc = task.evaluate(val_pred, val_table)['roc_auc']
        test_pred = test(model, loader_dict['test'], device)
        test_auc = task.evaluate(test_pred)['roc_auc']
        print(f'Seed: {seed}, Val ROC-AUC: {val_auc:.4f}, '
              f'Test ROC-AUC: {test_auc:.4f}')
        metrics.append((val_auc, test_auc))

    for split, values in zip(['Val', 'Test'], np.array(metrics).T):
        std = values.std(ddof=1) if len(values) > 1 else 0.0
        print(f'{split} ROC-AUC over {len(values)} seed(s): '
              f'{values.mean():.4f} ± {std:.4f}')


if __name__ == '__main__':
    main()
