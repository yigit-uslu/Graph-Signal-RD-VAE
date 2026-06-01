# Phase 2 — Model Layer

**Date:** 2026-05-10
**Phase:** P2 (encoder, decoder, full Graph-Signal VAE; multi-hop densified subgraph).

## What was changed and why

Built the Graph-Signal VAE end-to-end: a 2-GCN encoder with TopK pooling and
a Gaussian bottleneck, a 2-GCN decoder reconstructing on the full graph, and
the p_v-weighted KL loss from doc §6.1. Added a configurable
`subgraph_hop_radius` (`p`) hyperparameter — generalises the doc §9.6
self-loops fix into a multi-hop densification of the post-pool subgraph.

## Files modified or created

| Path | Purpose |
|---|---|
| [src/gsvae/models/__init__.py](../../src/gsvae/models/__init__.py) | Re-exports `Encoder`, `Decoder`, `GraphSignalVAE`. |
| [src/gsvae/models/encoder.py](../../src/gsvae/models/encoder.py) | Encoder: GCN×2 (full graph) → `TopKPooling(nonlinearity='sigmoid')` → GCN (post-pool subgraph) → Linear heads. Subgraph extraction via custom `_extract_subgraph` that bypasses PyG's `subgraph` (whose relabeling does not preserve `perm` order). |
| [src/gsvae/models/decoder.py](../../src/gsvae/models/decoder.py) | Decoder: per-node `Linear` lift → unpool (`index_copy` to scatter back to N positions) → GCN×2 (full graph) → `Linear` out. |
| [src/gsvae/models/graph_signal_vae.py](../../src/gsvae/models/graph_signal_vae.py) | `GraphSignalVAE`: composes encoder + decoder, exposes `forward`, `reparameterize`, `loss`. Loss = `MSE(x_rec, x) + β · mean_v(p_v · KL_v)`. |
| [src/gsvae/data/datasets.py](../../src/gsvae/data/datasets.py) (modified) | Added `subgraph_hop_radius: int = 1`; computes `(I+A)^p` once at `__init__`; exposes `dataset.edge_index_p`, `dataset.edge_weight_p`, `dataset.N`. **Cache filename does not include `p`** — signals don't depend on it. |
| [configs/model/default.yaml](../../configs/model/default.yaml) (modified) | Added `subgraph_hop_radius: 1`. |
| [tests/test_powered_adjacency.py](../../tests/test_powered_adjacency.py) | 7 tests for `(I+A)^p`. |
| [tests/test_model_shapes.py](../../tests/test_model_shapes.py) | 6 tests: forward shapes (parametrized over both graph builders), pool ratio, denser subgraph at higher `p`, score range across seeds, `z` dimension. |
| [tests/test_loss.py](../../tests/test_loss.py) | 6 tests: total = rec + β·feat, KL=0 at `N(0, I)`, closed-form match, perfect-rec ⇒ rec=0, score-doubling, finite-loss. |
| [tests/test_pool_gradient.py](../../tests/test_pool_gradient.py) | 3 tests: pool weight receives gradient, gradient responds to β, full-backward-finite. |

## Design decisions

### 1. Multi-hop densification of the post-pool subgraph (`subgraph_hop_radius`)

Following user request, the encoder's `enc3` operates on the **`p`-hop induced subgraph**:

`adjacency seen by enc3 = C (I + A)^p Cᵀ`

where `C ∈ {0,1}^{N'×N}` is the TopK selection matrix and `(I+A)^p` is the precomputed densified adjacency on the full graph.

- `p=1` (default): `C(I+A)Cᵀ = CACᵀ + I_{N'}`, i.e., the standard subgraph with self-loops — exactly the doc §9.6 fix.
- `p=2, 3, …`: adds multi-hop connectivity within retained nodes; robust to the empty-edge pathology when `pool_ratio` is small.

Self-loops are baked into `(I+A)^p` (the `I^p` term contributes 1's on the diagonal), so `enc3` is constructed with `add_self_loops=False` to avoid double-counting.

### 2. Custom `_extract_subgraph` instead of `pyg.utils.subgraph`

PyG's `subgraph(subset, ..., relabel_nodes=True)` relabels nodes by sorting `subset`, which does not match the order of `perm` in `h_pool`. Our `_extract_subgraph`:
1. Replicates the single-graph `edge_index_p` across `B` copies, offset by `N_per_graph`.
2. Builds an explicit relabel map: `relabel[perm[i]] = i`.
3. Filters edges where both endpoints are retained, then relabels using the map.

Result: `edge_pool_p`'s indices align row-for-row with `h_pool`. Verified by `test_higher_p_yields_more_subgraph_edges`.

### 3. Sigmoid nonlinearity in TopKPooling (not the PyG default)

PyG 2.7's `TopKPooling` defaults to `nonlinearity='tanh'`, giving scores in `(-1, 1)`. The doc's spike-and-slab loss (`L_feat = sum_v p_v · KL_v` with `p_v ∈ [0,1]`) is incompatible with negative `p_v`. Encoder explicitly passes `nonlinearity='sigmoid'`. **This was caught as a bug during smoke testing**, see "Bug encountered and fixed" below.

### 4. Loss averaging conventions match doc §9.2 reference code

- `loss_rec = F.mse_loss(x_rec, x, reduction='mean')` — per-element mean.
- `loss_feat = (score * kl_per_node).mean()` — mean over retained nodes (across the batch).

This keeps the doc's β grid (`{1e-4, 3e-4, …, 30}`) calibrated. Switching either to `sum` would shift the effective β by `O(B·N)`.

### 5. Densified adjacency lives on the dataset

Per Q-decision: `dataset.edge_index_p` is computed once in `__init__` (cheap dense matrix-power on N=100). The model takes these tensors at construction time and registers them as **non-persistent buffers** (state_dict doesn't carry the graph topology, since that's the dataset's responsibility).

### 6. Decoder uses `index_copy` for the unpool step

Rather than `H[perm] = h` (in-place __setitem__), we use `H = H.index_copy(0, perm, h)` for clearer autograd semantics and resilience to upcoming PyTorch versions that may tighten in-place restrictions.

## Verification results (all pass)

```
$ pytest tests/ -v
... 45 passed in 3.15s ...
```

Smoke check (full doc-default config, CUDA):

| Metric | Value |
|---|---|
| Dataset (N=100, K=15) | 994 original edges, 1094 `(I+A)^1` edges |
| Model params | 20,065 |
| Forward time (first call) | 310 ms |
| Score range at init | [0.4984, 0.5009] |
| Loss after 3 steps (β=1.0) | total 0.175, rec 0.149, feat 0.026 (decreasing) |
| Peak GPU memory | 79.9 MB |

## Bug encountered and fixed (Rule 6)

**Symptom:** smoke check showed `score` range `[-0.015, -0.001]` — outside the `[0,1]` interval the doc's spike-and-slab loss assumes.

**Root cause:** PyG 2.7's `TopKPooling` defaults to `nonlinearity='tanh'`. Inspected via `inspect.getsource(TopKPooling.__init__)`. Negative scores make `loss_feat = score · KL` negative for some retained nodes, which cannot be interpreted as "expected description cost under stochastic node selection."

**Reproducer:** `tests/test_model_shapes.py::test_score_is_in_unit_interval_across_seeds` — sweeps 5 seeds and asserts `score ∈ [0, 1]`. Failed at seed 1 with range `[-0.0401, 0.0356]`.

**Fix:** explicit `nonlinearity='sigmoid'` in encoder's `TopKPooling` constructor.

**Verification:** test now passes for all 5 seeds; smoke check shows `score ∈ [0.4984, 0.5009]` (sigmoid-of-near-zero, as expected at init).

This guards against a class of failure that doesn't manifest at the seed-0
luck-based test value range. The reproducer test is permanent.

## Edge cases worth tests in later phases (Rule 4)

- **β-annealing in P3.** During the first epoch, β ramps from 0 to target.
  At β=0, `loss_feat` doesn't contribute to `total`, but the gradient still
  flows to `pool.select.weight` only via `h_pool = score · h[perm]` (the
  reconstruction path). Add a test in P3 that pool gradient is non-zero at β=0
  too (just smaller, since only the rec path drives it).
- **Posterior collapse at very large β.** Doc §9.6 warns this can happen.
  P3's smoke run at β=30 should verify the model doesn't NaN; if it does,
  add gradient clipping (`clip_grad_norm_(params, 1.0)` is already in the
  doc's training recipe).
- **Multi-graph batches with varying retained counts.** TopKPooling rounds
  `pool_ratio · N` per graph; mixed-N batches would require careful pool
  treatment. Not relevant since our dataset has fixed `N` per split, but
  flagged for any future extension to variable-N graphs.
- **CUDA determinism.** Some `scatter_add` / `subgraph` ops are non-deterministic
  on GPU. P3/P4 tests that rely on bit-exact reproducibility should call
  `torch.use_deterministic_algorithms(True)` and accept the perf cost, or
  loosen tolerances.

## Open question for P3

The training script will need to:
1. Read `cfg.data.graph.kwargs` (DictConfig) and convert to a plain Python
   dict before passing to `BandlimitedGraphSignalDataset`.
2. Construct `model = GraphSignalVAE(..., edge_index_p=ds.edge_index_p, ...)` —
   needs `ds.edge_index_p` to be on the right device. Either move dataset
   tensors to device *before* constructing the model, or move the model to
   device *after* construction (PyTorch handles buffer movement).

Both are mechanical; flagged so P3 picks them up.

## Path of this summary

[docs/agent_summaries/p2_model.md](p2_model.md)
