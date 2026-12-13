"""Compare learned and tabular aggregation on RelBench's rel-f1/driver-top3.

Will a driver qualify in the top three in the next 30 days? Both models
see only earlier qualifying positions for that driver. A driver may appear
at several cutoffs, so each query has its own neighborhood.

    pip install "relbench>=3.1" pandas
    python examples/relbench_aggregation.py

For the optional tabular baseline, use Python 3.12 or later:

    pip install "scikit-link>=0.2" lightgbm
    python examples/relbench_aggregation.py --tabular

Both models use the official temporal splits and ROC AUC.
"""
import argparse

import pandas as pd
import torch
from relbench import load_dataset
from torch import Tensor
from torch.nn import Linear, ReLU, Sequential

from torch_geometric.nn.aggr import DeepSetsAggregation


def history(queries: pd.DataFrame,
            results: pd.DataFrame) -> tuple[Tensor, Tensor, int]:
    """Group past results by query, preserving rows with no history.

    >>> dates = pd.date_range('2000-01-01', periods=3)
    >>> queries = pd.DataFrame({'driverId': [1, 1, 2], 'date': dates})
    >>> results = pd.DataFrame({'driverId': [1, 1], 'date': dates[:2],
    ...                         'position': [4, 2]})
    >>> x, index, size = history(queries, results)
    >>> index.tolist(), size
    ([1], 3)
    >>> (10 * x[:, 0]).tolist(), x[:, 1].expm1().tolist()  # Position and age.
    ([4.0], [1.0])
    """
    pairs = queries.assign(query=range(len(queries))).merge(
        results, on='driverId', suffixes=('_cutoff', '_event'))
    past = pairs[pairs.date_event < pairs.date_cutoff]
    age = (past.date_cutoff - past.date_event).dt.total_seconds() / 86400
    x = torch.tensor(past.position.to_numpy(), dtype=torch.float)
    days = torch.tensor(age.to_numpy(), dtype=torch.float)
    index = torch.tensor(past['query'].to_numpy(), dtype=torch.long)
    # Scale positions and compress the long tail of elapsed times.
    return torch.stack([x / 10, days.log1p()], dim=-1), index, len(queries)


def train_deep_sets(queries, results, y):
    model = DeepSetsAggregation(
        local_nn=Sequential(Linear(2, 32), ReLU(), Linear(32, 16)),
        global_nn=Sequential(Linear(16, 32), ReLU(), Linear(32, 1)),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    target = torch.tensor(y, dtype=torch.float)
    x, index, size = history(queries[0], results)
    for _ in range(100):
        optimizer.zero_grad()
        logits = model(x, index, dim_size=size).view(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, target)
        loss.backward()
        optimizer.step()

    model.eval()
    for frame in queries[1:]:
        x, index, size = history(frame, results)
        with torch.no_grad():
            logits = model(x, index, dim_size=size)
        yield logits.view(-1).sigmoid().numpy()


def train_tabular(queries, results, y):
    from lightgbm import LGBMClassifier
    from sklearn.pipeline import make_pipeline
    from sklink import Database
    from sklink.feature_extraction import RelationalFeaturizer

    drivers = results[['driverId']].drop_duplicates()
    db = Database(
        tables={
            'drivers': drivers,
            'qualifying': results
        },
        primary_keys={
            'drivers': 'driverId',
            'qualifying': None
        },
        relationships=[('qualifying.driverId', 'drivers.driverId')],
        time_columns={'qualifying': 'date'},
    )
    # Compute aggregates such as mean and last position at each query date.
    features = RelationalFeaturizer(db, entity='drivers', time='date',
                                    handle_unknown_entity='empty')
    classifier = LGBMClassifier(random_state=42, verbosity=-1)
    model = make_pipeline(features, classifier)
    model.fit(queries[0], y)
    for frame in queries[1:]:
        yield model.predict_proba(frame)[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tabular', action='store_true',
                        help='Also run scikit-link with LightGBM')
    args = parser.parse_args()

    torch.manual_seed(42)
    dataset = load_dataset('rel-f1')
    task = dataset.load_task('driver-top3')
    results = dataset.get_db().table_dict['qualifying'].df
    results = results[['driverId', 'date', 'position']]
    train, val, test = (task.get_table(s) for s in ('train', 'val', 'test'))
    queries = [t.df[['driverId', 'date']] for t in (train, val, test)]
    y = train.df[task.target_col].to_numpy()

    models = {'Deep Sets': train_deep_sets}
    if args.tabular:
        models['scikit-link + LightGBM'] = train_tabular
    for name, predict in models.items():
        val_pred, test_pred = predict(queries, results, y)
        val_auc = task.evaluate(val_pred, val)['roc_auc']
        test_auc = task.evaluate(test_pred)['roc_auc']
        print(f'{name} ROC AUC: Val {val_auc:.4f}, Test {test_auc:.4f}')


if __name__ == '__main__':
    main()
