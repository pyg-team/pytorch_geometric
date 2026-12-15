# PyG extension migration

PyG 2.9 uses PyTorch and, for compiled operators, optional `pyg-lib>=0.11.0`.
PyG ignores installed copies of `torch-scatter`, `torch-sparse`, `torch-cluster` and `torch-spline-conv` and emits a deprecation warning for each one. They can stay installed for other projects.
PyG still works without pyg-lib. The stable minimum is 0.11.0. For testing before release, the first compatible nightly is `0.11.0.dev20261215`. PyG warns and disables older builds.

The audit covers the four packages in [PyG #10716](https://github.com/pyg-team/pytorch_geometric/issues/10716).
The merged [pyg-lib #751](https://github.com/pyg-team/pyg-lib/pull/751) and [#752](https://github.com/pyg-team/pyg-lib/pull/752) supply the new kernels.
The table maps legacy native operations to their replacements, excluding the shared CUDA version query.

## Migrating application code

- Use `EdgeIndex` or a PyTorch sparse tensor in place of `torch_sparse.SparseTensor`. The legacy Python object and its storage API are outside this migration.
- Use `EdgeIndex.to_sparse()` in place of `EdgeIndex.to_sparse_tensor()`. The `ToSparseTensor` transform now returns native transposed CSR by default and COO for multidimensional edge features.
- Use a two-row edge index for utilities such as `homophily` and `assortativity`, and for grouping multiple relations with `to_hetero_with_bases`. These paths still expect edge indices when using PyTorch tensors.
- Reprocess saved data containing legacy sparse objects or convert it to native tensors in the original environment.
- For direct extension calls, update imports and check the arguments and return values of the corresponding pyg-lib operations.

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
- [ ] Evaluate induced sampling for disjoint, temporal and distributed batches separately. The current induced path is local and non-disjoint. Induced edges have no per-hop ordering for `trim_to_layer`.

For partitioning, use a pyg-lib build that exposes `pyg_lib.partition.WITH_METIS`.
The [upstream METIS fix](https://github.com/KarypisLab/METIS/commit/36262adecaa9720a4417a67124428061c367fd3f) for memory corruption on small graphs is included in #752.

## Reproduce the integration checks

Use a PyG test environment with PyTorch 2.15 and a pyg-lib wheel built from [the merged source](https://github.com/pyg-team/pyg-lib/commit/e5a3aedb20c753bc56269860e3a5a6a133c84c5d) or a subsequent release.
For nightly testing with PyTorch 2.15 on CPU, install the wheel separately from the stable `extensions` extra.

```bash
python -m pip install --pre "pyg-lib>=0.11.0.dev20261215" -f https://data.pyg.org/whl/nightly/torch-2.15.0+cpu.html
```

Run from the PyG repository root in Bash. This subset excludes dataset downloads. It runs on CPU and available accelerators.

```bash
python -m pytest -o addopts='' -q -m 'not dataset' \
  test/loader/test_{hgt_loader,neighbor_loader,link_neighbor_loader,neighbor_sampler,shadow,cluster,graph_saint}.py \
  test/sampler test/test_edge_index.py test/utils/test_{dropout,scatter,segment,softmax}.py \
  test/nn/models/test_node2vec.py test/nn/aggr/test_basic.py \
  test/nn/conv/test_spline_conv.py test/nn/pool/test_{voxel_grid,graclus,knn,pool}.py \
  test/nn/unpool/test_knn_interpolate.py test/transforms/test_{knn_graph,radius_graph}.py \
  test/data/test_{batch,data,graph_store,hetero_data,storage}.py test/test_typing.py test/testing \
  test/transforms/test_to_sparse_tensor.py test/nn/models/test_{dimenet,gnnff}.py \
  test/nn/{conv/test_pan_conv,pool/test_pan_pool}.py test/nn/aggr/test_{attention,multi,variance_preserving}.py \
  test/loader/test_{utils,ibmb_loader}.py test/utils/test_{spmm,sparse}.py \
  test/nn/conv/test_{x_conv,gravnet_conv,edge_conv,hgt_conv}.py test/llm/test_rag_loader.py \
  test/utils/test_{trim_to_layer,hetero,convert}.py test/transforms/test_rooted_subgraph.py \
  test/distributed/test_dist_neighbor_sampler.py
```

Repeat without pyg-lib to check fallback behavior. The import test in `test/test_typing.py` simulates an outdated pyg-lib build and all four retired packages.
For native operator tests, run `python -m pytest -o addopts='' -q test` in the corresponding pyg-lib checkout after building it.
