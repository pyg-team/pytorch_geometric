# PyG extension migration

This branch exercises [pyg-lib #751](https://github.com/pyg-team/pyg-lib/pull/751) and [#752](https://github.com/pyg-team/pyg-lib/pull/752) together.
Install the wheel built from #752, which includes #751. The goal is to run PyG's tensor paths with only PyTorch and pyg-lib as native dependencies.

The audit covers the four packages in [PyG #10716](https://github.com/pyg-team/pytorch_geometric/issues/10716).
It maps each legacy dispatcher operation to its replacement, excluding the shared CUDA version query.
The APIs use pyg-lib names and signatures. Existing code that calls the legacy packages directly still needs to switch imports and adapt arguments.

## Operator coverage

| Source                                                                   | Legacy operations                                                              | Replacement and PyG use                                                                                                                                                          |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [torch-scatter](https://github.com/rusty1s/pytorch_scatter/tree/f514c10) | Scatter sum, mean, min, max and product                                        | `pyg_lib.ops.scatter_*` and `scatter`. PyG uses the extension for CUDA reductions and argmax where applicable, keeping native PyTorch paths for other cases.                     |
| torch-scatter                                                            | COO and CSR sum, mean, min, max and gather                                     | `pyg_lib.ops.segment_*_coo`, `segment_*_csr`, `gather_coo`, `gather_csr`. PyG's `segment` consumes CSR pointers.                                                                 |
| [torch-sparse](https://github.com/rusty1s/pytorch_sparse/tree/ef897d8)   | SpMM sum, mean, min and max                                                    | `pyg_lib.ops.spmm` returns values. `torch.ops.pyg.spmm` also returns extrema indices. `EdgeIndex` supports batched inputs and gradients through edge weights and dense features. |
| torch-sparse                                                             | `non_diag_mask`, `relabel`, `relabel_one_hop`                                  | `pyg_lib.ops.non_diag_mask` and the two `pyg_lib.sampler` relabel functions are available for direct use.                                                                        |
| torch-sparse                                                             | `sample_adj`, `ego_k_hop_sample_adj`, `hgt_sample`                             | Same names under `pyg_lib.sampler`. Used by the legacy `NeighborSampler`, ShaDow and HGT loaders.                                                                                |
| torch-sparse                                                             | `neighbor_sample`, `hetero_neighbor_sample`, `hetero_temporal_neighbor_sample` | Homogeneous and heterogeneous neighbor sampling support induced subgraphs. Temporal sampling uses time-sorted neighborhoods and disjoint batches.                                |
| torch-sparse                                                             | `saint_subgraph`, `random_walk`                                                | GraphSAINT uses `pyg_lib.sampler.subgraph` and `random_walk`. CSR offsets map back to the original edges.                                                                        |
| torch-sparse                                                             | `ind2ptr`, `ptr2ind`                                                           | PyTorch conversions via `torch_geometric.index.index2ptr` and `ptr2index`.                                                                                                       |
| torch-sparse                                                             | `partition`, `partition2`                                                      | `pyg_lib.partition.metis` supports node and edge weights. `ClusterData` removes loops and duplicates only for partitioning and retains the original graph for batches.           |
| [torch-cluster](https://github.com/rusty1s/pytorch_cluster/tree/e9a855c) | `grid`, `graclus`, `neighbor_sampler`, `knn`, `radius`, `nearest`, `fps`       | `pyg_lib.ops.grid_cluster`, `graclus_cluster`, `edge_sample`, `knn`, `radius`, `nearest` and `fps`.                                                                              |
| torch-cluster                                                            | `random_walk`                                                                  | Node2Vec uses biased walks. `dropout_path` uses traversed edge IDs to distinguish parallel edges.                                                                                |
| [torch-spline-conv](https://github.com/rusty1s/pytorch_spline_conv)      | `spline_basis`, `spline_weighting`                                             | `SplineConv` uses the corresponding pyg-lib operators with autograd.                                                                                                             |

## Remaining work

- [ ] Decide whether to support the optional `torch_sparse::mt_partition` backend. The old package required `WITH_MTMETIS=1`. Regular METIS has no equivalent worker-count option.
- [ ] Add per-example tensor ratios to `fps`. The current pyg-lib operator takes one scalar for the batch.
- [ ] Check and restore the remaining torch-cluster CUDA dtypes. FP16 is missing from FPS, nearest and weighted Graclus. Integer inputs are missing from grid clustering and weighted Graclus.
- [ ] Decide how to support callers of `torch_sparse.SparseTensor` and its storage API. Examples include collation, `ToSparseTensor`, `utils.spmm`, GCN and GAT adjacency operations, DimeNet and IBMB. Keep the optional dependency for these callers.
- [ ] Evaluate induced sampling for disjoint, temporal and distributed batches separately. The current induced path is local and non-disjoint. Induced edges have no per-hop ordering for `trim_to_layer`.
- [ ] Exercise the legacy fallback paths with `torch-sparse` and `torch-scatter` installed alongside pyg-lib before removing any compatibility code.

### Compatibility

PyG checks for the new operations in `torch_geometric/typing.py`. If a kernel is absent, existing PyTorch or legacy extension paths remain available where supported.
For partitioning, use a pyg-lib build that exposes `pyg_lib.partition.WITH_METIS` or install torch-sparse.
Earlier pyg-lib builds can corrupt memory during graph coarsening, even on a triangle. The [upstream fix](https://github.com/KarypisLab/METIS/commit/36262adecaa9720a4417a67124428061c367fd3f) is included in #752.

## Reproduce the integration checks

Use a PyG test environment with PyTorch 2.15, the #752 wheel and none of the four legacy packages.
Run from the PyG repository root in Bash. This subset excludes dataset downloads and Apple MPS.

```bash
python -m pytest -o addopts='' -q -m 'not dataset' -k 'not mps' \
  test/loader/test_{hgt_loader,neighbor_loader,link_neighbor_loader,neighbor_sampler,shadow,cluster,graph_saint}.py \
  test/sampler test/test_edge_index.py test/utils/test_{dropout,scatter,segment,softmax}.py \
  test/nn/models/test_node2vec.py test/nn/aggr/test_basic.py \
  test/nn/conv/test_spline_conv.py test/nn/pool/test_{voxel_grid,graclus,knn,pool}.py \
  test/nn/unpool/test_knn_interpolate.py test/transforms/test_{knn_graph,radius_graph}.py
```

Repeat with just #751 and with no native extensions to check feature detection and expected skips.
For native operator tests, run `python -m pytest -o addopts='' -q test` in the corresponding pyg-lib checkout after building it.
