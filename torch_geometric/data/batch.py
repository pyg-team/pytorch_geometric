import inspect
from collections.abc import Sequence
from typing import Any, List, Optional, Tuple, Type, Union

import numpy as np
import torch
from torch import Tensor
from typing_extensions import Self

from torch_geometric.data.collate import collate
from torch_geometric.data.data import BaseData, Data
from torch_geometric.data.dataset import IndexType
from torch_geometric.data.separate import separate
from torch_geometric.data.storage import E_KEYS, N_KEYS
from torch_geometric.typing import TensorFrame
from torch_geometric.utils import cumsum, select


class DynamicInheritance(type):
    # A meta class that sets the base class of a `Batch` object, e.g.:
    # * `Batch(Data)` in case `Data` objects are batched together
    # * `Batch(HeteroData)` in case `HeteroData` objects are batched together
    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        base_cls = kwargs.pop('_base_cls', Data)

        if issubclass(base_cls, Batch):
            new_cls = base_cls
        else:
            name = f'{base_cls.__name__}{cls.__name__}'

            # NOTE `MetaResolver` is necessary to resolve metaclass conflict
            # problems between `DynamicInheritance` and the metaclass of
            # `base_cls`. In particular, it creates a new common metaclass
            # from the defined metaclasses.
            class MetaResolver(type(cls), type(base_cls)):  # type: ignore
                pass

            if name not in globals():
                globals()[name] = MetaResolver(name, (cls, base_cls), {})
            new_cls = globals()[name]

        params = list(inspect.signature(base_cls.__init__).parameters.items())
        for i, (k, v) in enumerate(params[1:]):
            if k == 'args' or k == 'kwargs':
                continue
            if i < len(args) or k in kwargs:
                continue
            if v.default is not inspect.Parameter.empty:
                continue
            kwargs[k] = None

        return super(DynamicInheritance, new_cls).__call__(*args, **kwargs)


class DynamicInheritanceGetter:
    def __call__(self, cls: Type, base_cls: Type) -> Self:
        return cls(_base_cls=base_cls)


class Batch(metaclass=DynamicInheritance):
    r"""A data object describing a batch of graphs as one big (disconnected)
    graph.
    Inherits from :class:`torch_geometric.data.Data` or
    :class:`torch_geometric.data.HeteroData`.
    In addition, single graphs can be identified via the assignment vector
    :obj:`batch`, which maps each node to its respective graph identifier.

    :pyg:`PyG` allows modification to the underlying batching procedure by
    overwriting the :meth:`~Data.__inc__` and :meth:`~Data.__cat_dim__`
    functionalities.
    The :meth:`~Data.__inc__` method defines the incremental count between two
    consecutive graph attributes.
    By default, :pyg:`PyG` increments attributes by the number of nodes
    whenever their attribute names contain the substring :obj:`index`
    (for historical reasons), which comes in handy for attributes such as
    :obj:`edge_index` or :obj:`node_index`.
    However, note that this may lead to unexpected behavior for attributes
    whose names contain the substring :obj:`index` but should not be
    incremented.
    To make sure, it is best practice to always double-check the output of
    batching.
    Furthermore, :meth:`~Data.__cat_dim__` defines in which dimension graph
    tensors of the same attribute should be concatenated together.
    """
    @classmethod
    def from_data_list(
        cls,
        data_list: List[BaseData],
        follow_batch: Optional[List[str]] = None,
        exclude_keys: Optional[List[str]] = None,
    ) -> Self:
        r"""Constructs a :class:`~torch_geometric.data.Batch` object from a
        list of :class:`~torch_geometric.data.Data` or
        :class:`~torch_geometric.data.HeteroData` objects.
        The assignment vector :obj:`batch` is created on the fly.
        In addition, creates assignment vectors for each key in
        :obj:`follow_batch`.
        Will exclude any keys given in :obj:`exclude_keys`.
        """
        first = data_list[0]
        batch, slice_dict, inc_dict = collate(
            cls,
            data_list=data_list,
            increment=True,
            add_batch=not isinstance(first, Batch),
            follow_batch=follow_batch,
            exclude_keys=exclude_keys,
        )

        batch._num_graphs = len(data_list)  # type: ignore
        batch._slice_dict = slice_dict  # type: ignore
        batch._inc_dict = inc_dict  # type: ignore

        # Collation stacks scalars, losing the distinction between graph
        # labels and node or edge attributes of length one.
        if isinstance(first, Data) and 'ptr' in batch._store:
            scalar_keys = {
                k
                for k, v in first._store.items()
                if k in slice_dict and (isinstance(v, (int, float)) or (
                    isinstance(v, Tensor) and v.dim() == 0))
            }
            if scalar_keys:
                batch._scalar_keys = scalar_keys  # type: ignore

        return batch

    def get_example(self, idx: int) -> BaseData:
        r"""Gets the :class:`~torch_geometric.data.Data` or
        :class:`~torch_geometric.data.HeteroData` object at index :obj:`idx`.
        The :class:`~torch_geometric.data.Batch` object must have been created
        via :meth:`from_data_list` in order to be able to reconstruct the
        initial object.
        """
        if not hasattr(self, '_slice_dict'):
            raise RuntimeError(
                "Cannot reconstruct 'Data' object from 'Batch' because "
                "'Batch' was not created via 'Batch.from_data_list()'")

        data = separate(
            cls=self.__class__.__bases__[-1],
            batch=self,
            idx=idx,
            slice_dict=self._slice_dict,
            inc_dict=self._inc_dict,
            decrement=True,
        )

        return data

    def index_select(self, idx: IndexType) -> List[BaseData]:
        r"""Creates a subset of :class:`~torch_geometric.data.Data` or
        :class:`~torch_geometric.data.HeteroData` objects from specified
        indices :obj:`idx`.
        Indices :obj:`idx` can be a slicing object, *e.g.*, :obj:`[2:5]`, a
        list, a tuple, or a :obj:`torch.Tensor` or :obj:`np.ndarray` of type
        long or bool.
        The :class:`~torch_geometric.data.Batch` object must have been created
        via :meth:`from_data_list` in order to be able to reconstruct the
        initial objects.
        """
        index: Sequence[int]
        if isinstance(idx, slice):
            index = list(range(self.num_graphs)[idx])

        elif isinstance(idx, Tensor) and idx.dtype == torch.long:
            index = idx.flatten().tolist()

        elif isinstance(idx, Tensor) and idx.dtype == torch.bool:
            index = idx.flatten().nonzero(as_tuple=False).flatten().tolist()

        elif isinstance(idx, np.ndarray) and idx.dtype == np.int64:
            index = idx.flatten().tolist()

        elif isinstance(idx, np.ndarray) and idx.dtype == bool:
            index = idx.flatten().nonzero()[0].flatten().tolist()

        elif isinstance(idx, Sequence) and not isinstance(idx, str):
            index = idx

        else:
            raise IndexError(
                f"Only slices (':'), list, tuples, torch.tensor and "
                f"np.ndarray of dtype long or bool are valid indices (got "
                f"'{type(idx).__name__}')")

        return [self.get_example(i) for i in index]

    def __getitem__(self, idx: Union[int, np.integer, str, IndexType]) -> Any:
        if (isinstance(idx, (int, np.integer))
                or (isinstance(idx, Tensor) and idx.dim() == 0)
                or (isinstance(idx, np.ndarray) and np.isscalar(idx))):
            return self.get_example(idx)  # type: ignore
        elif isinstance(idx, str) or (isinstance(idx, tuple)
                                      and isinstance(idx[0], str)):
            # Accessing attributes or node/edge types:
            return super().__getitem__(idx)  # type: ignore
        else:
            return self.index_select(idx)

    def to_data_list(self) -> List[BaseData]:
        r"""Reconstructs the list of :class:`~torch_geometric.data.Data` or
        :class:`~torch_geometric.data.HeteroData` objects from the
        :class:`~torch_geometric.data.Batch` object.
        The :class:`~torch_geometric.data.Batch` object must have been created
        via :meth:`from_data_list` in order to be able to reconstruct the
        initial objects.
        """
        return [self.get_example(i) for i in range(self.num_graphs)]

    def _size_key(self, kind: str) -> Optional[str]:
        # Follow storage's inference order, excluding generated batch vectors.
        keys = N_KEYS if kind == 'node' else E_KEYS
        fallback = None
        for key in self._slice_dict:
            if not isinstance(self._store.get(key), (Tensor, TensorFrame)):
                continue
            if key in keys:
                return key
            if fallback is None and kind in key:
                fallback = key
        return fallback

    def _subgraph(self, subset: Tensor) -> Tuple[Self, Tensor]:
        data, edge_mask = super()._subgraph(subset)  # type: ignore
        if (not isinstance(subset, Tensor) or subset.dtype != torch.bool
                or subset.dim() != 1 or 'ptr' not in self
                or not isinstance(getattr(self, '_slice_dict', None), dict)
                or not isinstance(getattr(self, '_inc_dict', None), dict)):
            return data, edge_mask

        # A transform may have invalidated the original slices.
        ptr = self.ptr.cpu()
        edges = self._slice_dict.get('edge_index')
        if (subset.numel() != int(ptr[-1])
                or ('edge_index' in self) != (edges is not None)):
            return data, edge_mask
        if edges is not None and edge_mask.numel() != int(edges[-1]):
            return data, edge_mask

        # Boolean masks retain graph order, including empty graphs.
        data._slice_dict = self._slice_dict.copy()
        data._inc_dict = self._inc_dict.copy()
        data.ptr = cumsum(subset.to(self.ptr))[self.ptr]
        node_ptr = data.ptr.to(device='cpu', copy=True)
        scalar_keys = getattr(self, '_scalar_keys', ())
        if edges is not None:
            edge_ptr = cumsum(edge_mask.long())[edges.to(edge_mask.device)]
            edge_ptr = edge_ptr.to(edges)
            incs = self._inc_dict.get('edge_index')
            num_graphs = ptr.numel() - 1
            if isinstance(incs, Tensor) and incs.shape[:1] == (num_graphs, ):
                # Custom increments can repeat the node offset for both rows.
                offsets = incs.reshape(num_graphs, -1)
                old = ptr[:-1, None].to(incs).expand_as(offsets)
                if torch.equal(offsets, old):
                    new = node_ptr[:-1, None].to(incs).expand_as(offsets)
                    data._inc_dict['edge_index'] = new.reshape_as(incs)

        # Without connectivity, edge attributes can still break ties.
        edge_slices = edges
        if edges is None and 'num_edges' not in self._store:
            key = self._size_key('edge')
            candidate = self._slice_dict.get(key)
            if (key not in scalar_keys and isinstance(candidate, Tensor)
                    and candidate.shape == ptr.shape
                    and int(candidate[-1]) == edge_mask.numel()):
                edge_slices = candidate

        # Reuse the selection made by Data unless the per-graph slices
        # resolve an ambiguity that the total lengths alone cannot.
        for key, slices in self._slice_dict.items():
            if key not in self._store:
                continue
            value = self._store[key]
            # Data starts with a shallow copy. Read raw storage here since
            # custom accessors may return a new view on every lookup.
            changed = data._store[key] is not value
            mask = None
            if key == 'edge_index':
                mask = edge_mask
            elif (changed and isinstance(value, (Tensor, TensorFrame))
                  and isinstance(slices, Tensor) and slices.dim() == 1):
                was_node = self.is_node_attr(key)
                if was_node or self.is_edge_attr(key):
                    size = subset.numel() if was_node else edge_mask.numel()
                    if int(slices[-1]) != size:  # Replaced after collation.
                        continue
                    node = torch.equal(slices, ptr.to(slices))
                    edge = edge_slices is not None and torch.equal(
                        slices, edge_slices.to(slices))
                    node_only = edge_slices is not None and not edge
                    if (node and (was_node or node_only)
                            and key not in scalar_keys):
                        mask = subset
                    elif edge and edges is not None and key not in scalar_keys:
                        mask = edge_mask

                    if mask is not None and (mask is subset) != was_node:
                        dim = self.__cat_dim__(key, value)
                        data._store[key] = select(value, mask, dim=dim)

            if mask is not None:
                boundaries = node_ptr if mask is subset else edge_ptr
                data._slice_dict[key] = boundaries.to(slices)
            elif changed:
                data._store[key] = value

            # Only adjust auxiliary vectors created by follow_batch.
            batch_key, ptr_key = f'{key}_batch', f'{key}_ptr'
            if (ptr_key in self._store and ptr_key not in self._slice_dict
                    and batch_key in self._store
                    and batch_key not in self._slice_dict):
                batch = self._store[batch_key]
                pointer = self._store[ptr_key]
                if mask is None:
                    data._store[ptr_key] = pointer
                    data._store[batch_key] = batch
                elif (isinstance(batch, Tensor) and batch.shape == mask.shape
                      and isinstance(pointer, Tensor)
                      and torch.equal(pointer, slices.to(pointer))):
                    data._store[ptr_key] = boundaries.to(pointer, copy=True)
                    data._store[batch_key] = batch[mask]

        key = self._size_key('node')
        if (hasattr(self, '_num_nodes') or key is None
                or not torch.equal(data._slice_dict[key].cpu(), node_ptr)):
            data._num_nodes = node_ptr.diff().tolist()

        return data, edge_mask

    @property
    def num_graphs(self) -> int:
        """Returns the number of graphs in the batch."""
        if hasattr(self, '_num_graphs'):
            return self._num_graphs
        elif hasattr(self, 'ptr'):
            return self.ptr.numel() - 1
        elif hasattr(self, 'batch'):
            return int(self.batch.max()) + 1
        else:
            raise ValueError("Can not infer the number of graphs")

    @property
    def batch_size(self) -> int:
        r"""Alias for :obj:`num_graphs`."""
        return self.num_graphs

    def __len__(self) -> int:
        return self.num_graphs

    def __reduce__(self) -> Any:
        state = self.__dict__.copy()
        return DynamicInheritanceGetter(), self.__class__.__bases__, state
