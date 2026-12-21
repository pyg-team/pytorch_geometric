from typing import Dict, List, Optional, Tuple

import pytest
import torch
from torch import Tensor

from torch_geometric.data import FeatureStore, TensorAttr
from torch_geometric.loader.utils import (
    filter_custom_hetero_store,
    filter_custom_store,
    index_select,
)
from torch_geometric.testing import MyFeatureStore, MyGraphStore


class _StrictIndexFeatureStore(FeatureStore):
    r"""Feature store that indexes tensors directly so out-of-bounds indices
    raise :class:`IndexError` (matching cuGraph / local tensor stores).
    """
    def __init__(self) -> None:
        super().__init__()
        self.store: Dict[Tuple[object, Optional[str]], Tensor] = {}

    def _put_tensor(self, tensor: Tensor, attr: TensorAttr) -> bool:
        self.store[(attr.group_name, attr.attr_name)] = tensor
        return True

    def _get_tensor(self, attr: TensorAttr) -> Optional[Tensor]:
        tensor = self.store[(attr.group_name, attr.attr_name)]
        return tensor if attr.index is None else tensor[attr.index]

    def _remove_tensor(self, attr: TensorAttr) -> bool:
        return self.store.pop((attr.group_name, attr.attr_name),
                              None) is not None

    def _get_tensor_size(self, attr: TensorAttr) -> Optional[Tuple[int, ...]]:
        tensor = self.store.get((attr.group_name, attr.attr_name))
        return tuple(tensor.size()) if tensor is not None else None

    def get_all_tensor_attrs(self) -> List[TensorAttr]:
        return [
            self._tensor_attr_cls.cast(group_name=g, attr_name=a)
            for g, a in self.store.keys()
        ]


def test_index_select():
    x = torch.randn(3, 5)
    index = torch.tensor([0, 2])
    assert torch.equal(index_select(x, index), x[index])
    assert torch.equal(index_select(x, index, dim=-1), x[..., index])


def test_index_select_out_of_range():
    with pytest.raises(IndexError, match="out of range"):
        index_select(torch.randn(3, 5), torch.tensor([0, 2, 3]))


def test_filter_custom_store_with_edge_features():
    graph_store = MyGraphStore()
    graph_store.put_edge_index(
        (torch.tensor([3, 4, 5]), torch.tensor([0, 1, 2])),
        edge_type=('n', 'r', 'n'),
        layout='coo',
        size=(6, 6),
    )

    feature_store = _StrictIndexFeatureStore()
    feature_store.put_tensor(
        torch.tensor([10, 20, 30]),
        group_name=('n', 'r', 'n'),
        attr_name='edge_attr',
        index=None,
    )
    feature_store.put_tensor(
        torch.tensor([1, 2, 3, 4, 5, 6]),
        group_name='n',
        attr_name='x',
        index=None,
    )

    # More nodes (6) than edges (3): indexing edge features with `node`
    # ([0, 1, 3, 4]) would raise IndexError.
    data = filter_custom_store(
        feature_store,
        graph_store,
        node=torch.tensor([0, 1, 3, 4]),
        row=torch.tensor([2, 3]),
        col=torch.tensor([0, 1]),
        edge=torch.tensor([1, 2]),
    )

    assert data.num_nodes == 4
    assert torch.equal(data.edge_index, torch.tensor([[2, 3], [0, 1]]))
    assert torch.equal(data.x, torch.tensor([1, 2, 4, 5]))
    assert torch.equal(data.edge_attr, torch.tensor([20, 30]))

    # Edge permutation remaps sampled edge IDs into original edge order:
    perm = torch.tensor([2, 0, 1])
    data_perm = filter_custom_store(
        feature_store,
        graph_store,
        node=torch.tensor([0, 1, 3, 4]),
        row=torch.tensor([2, 3]),
        col=torch.tensor([0, 1]),
        edge=torch.tensor([0, 2]),
        perm=perm,
    )
    assert torch.equal(data_perm.edge_attr, torch.tensor([30, 20]))

    # When `edge` is None, edge features are skipped rather than fetching all:
    data_no_edge = filter_custom_store(
        feature_store,
        graph_store,
        node=torch.tensor([0, 1, 3, 4]),
        row=torch.tensor([2, 3]),
        col=torch.tensor([0, 1]),
        edge=None,
    )
    assert data_no_edge.num_nodes == 4
    assert torch.equal(data_no_edge.x, torch.tensor([1, 2, 4, 5]))
    assert 'edge_attr' not in data_no_edge


def test_filter_custom_hetero_store_with_edge_features():
    edge_type = ('a', 'to', 'b')
    graph_store = MyGraphStore()
    graph_store.put_edge_index(
        (torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2])),
        edge_type=edge_type,
        layout='coo',
        size=(5, 4),
    )

    feature_store = MyFeatureStore()
    feature_store.put_tensor(torch.arange(5), group_name='a', attr_name='x',
                             index=None)
    feature_store.put_tensor(torch.arange(10, 14), group_name='b',
                             attr_name='x', index=None)
    feature_store.put_tensor(torch.tensor([100, 200,
                                           300]), group_name=edge_type,
                             attr_name='edge_attr', index=None)

    data = filter_custom_hetero_store(
        feature_store,
        graph_store,
        node_dict={
            'a': torch.tensor([0, 2, 4]),
            'b': torch.tensor([1, 3])
        },
        row_dict={edge_type: torch.tensor([0, 1])},
        col_dict={edge_type: torch.tensor([0, 1])},
        edge_dict={edge_type: torch.tensor([0, 2])},
        perm_dict={edge_type: torch.tensor([2, 1, 0])},
    )

    assert data['a'].num_nodes == 3
    assert data['b'].num_nodes == 2
    assert torch.equal(data['a'].x, torch.tensor([0, 2, 4]))
    assert torch.equal(data['b'].x, torch.tensor([11, 13]))
    assert torch.equal(data[edge_type].edge_attr, torch.tensor([300, 100]))
