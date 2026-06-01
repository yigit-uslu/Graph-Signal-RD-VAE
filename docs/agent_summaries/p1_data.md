# Phase 1 — Data Layer

**Date:** 2026-05-10
**Phase:** P1 (graph builders, bandlimited signal generator, PyG dataset).

## What was changed and why

Built the data layer that supplies bandlimited graph signals to the VAE:
a configurable graph builder (two implementations), a bandlimited-signal
generator, and a PyG `InMemoryDataset` that ties them together. Tests cover
correctness (signals genuinely lie in the K-dimensional eigenspan), validation
(bad inputs raise), reproducibility (same seed → identical samples), and
cache hygiene (filename encodes every signal-affecting parameter).

## Files modified or created

| Path | Purpose |
|---|---|
| [src/gsvae/data/__init__.py](../../src/gsvae/data/__init__.py) | Re-exports the public surface (`BandlimitedGraphSignalDataset`, `build_graph`, `bandlimited`). |
| [src/gsvae/data/graphs.py](../../src/gsvae/data/graphs.py) | `build_graph(name, **kwargs)` factory. Two builders: `sensor` (pygsp `Sensor(N, seed)`) and `nngraph_knn` (uniform-random 2D points + `NNGraph(X, NNtype="knn", k=k)`). Both call `compute_fourier_basis()` before returning; both warn on disconnected output. |
| [src/gsvae/data/signals.py](../../src/gsvae/data/signals.py) | `bandlimited(U_K, n_samples, rng) -> np.ndarray` of shape `(n_samples, N)`, float32. `x = U_K @ alpha`, `alpha ~ N(0, I_K)`. Validates inputs. |
| [src/gsvae/data/datasets.py](../../src/gsvae/data/datasets.py) | `BandlimitedGraphSignalDataset(InMemoryDataset)`. Per-sample `Data` carries `x`, `edge_index`, `edge_weight`, `num_nodes`. Graph-level constants (`U_K`, `eigenvalues`, `leverage`) are dataset-level instance attrs. Cache filename encodes every param that affects contents (graph kwargs, K, n_samples, signal_seed, split). |
| [tests/conftest.py](../../tests/conftest.py) | Pytest config holder (currently empty; future fixtures will land here). |
| [tests/test_signals.py](../../tests/test_signals.py) | 7 tests for `bandlimited`. |
| [tests/test_dataset.py](../../tests/test_dataset.py) | 16 tests (10 unique × 2 graph builders parametrized + 6 single-builder) for the dataset. |
| [configs/data/sensor_N100_K15.yaml](../../configs/data/sensor_N100_K15.yaml) | Updated: removed bogus `k_neighbors: 8` (not a real `Sensor` kwarg in pygsp 0.5.1); restructured to `graph: {name, kwargs: {...}}` so it maps cleanly to the dataset constructor's `graph_name` + `graph_kwargs` args. |
| [configs/data/nngraph_N100_K15.yaml](../../configs/data/nngraph_N100_K15.yaml) | New: alternative graph builder config selecting `nngraph_knn` with `k=8`, matching the doc's literal `k=8` intent. |

## Design decisions

- **Dataset-level (not per-sample) graph attrs.** `U_K`, `eigenvalues`, and
  `leverage` are stored on the dataset object itself (`ds.U_K`), recomputed
  cheaply in `__init__` from the deterministic graph builder. Reasoning:
  these tensors are identical across thousands of samples; attaching them to
  every `Data` would either explode memory or break PyG batching, depending
  on how PyG's collate function infers their leading-dim semantics.
  Eval code in P4 will read `loader.dataset.U_K` directly.
- **Cache filename encodes all params** (e.g. `train_sensor_N100_seed0_K15_n2000_seed42.pt`).
  Changing any signal-affecting parameter yields a fresh cache; no risk of
  reading stale data after a config edit. PyG's `processed_paths` infrastructure
  uses this filename, so cache invalidation is automatic.
- **Per-split RNG seed offsets** (train: +0, val: +1, test: +2). Same
  `signal_seed` produces non-overlapping signals across splits, while staying
  fully deterministic. Verified by `test_splits_have_distinct_signals`.
- **Modern NumPy `Generator` API** instead of legacy `RandomState`. Tests use
  `np.random.default_rng(seed)` everywhere.
- **Two graph builders, not one.** Per Q4 (graph variability: configurable),
  both `sensor` and `nngraph_knn` are first-class. Tests parametrize over both
  for the cases where they should behave equivalently
  (length, shapes, leverage definition, bandlimitedness end-to-end).
- **Eager graph build in `__init__`.** Graph build + Fourier basis is <1s for
  N <= 1000, but is required to populate `U_K` etc. and to validate `K <= N`.
  We accept rebuilding the graph on every dataset instantiation even when the
  cache is hit (small constant cost; alternative would require persisting
  `U_K` separately and synchronizing it with the cache).

## Verification results (all pass)

```
$ pytest tests/ -v
collected 23 items
tests/test_dataset.py::test_length_and_data_shapes[sensor]               PASSED
tests/test_dataset.py::test_length_and_data_shapes[nngraph_knn]          PASSED
tests/test_dataset.py::test_graph_level_attrs[sensor]                    PASSED
tests/test_dataset.py::test_graph_level_attrs[nngraph_knn]               PASSED
tests/test_dataset.py::test_leverage_matches_definition[sensor]          PASSED
tests/test_dataset.py::test_leverage_matches_definition[nngraph_knn]     PASSED
tests/test_dataset.py::test_signals_lie_in_span_of_U_K[sensor]           PASSED
tests/test_dataset.py::test_signals_lie_in_span_of_U_K[nngraph_knn]      PASSED
tests/test_dataset.py::test_splits_have_distinct_signals                 PASSED
tests/test_dataset.py::test_same_split_same_seed_reproducible            PASSED
tests/test_dataset.py::test_cache_filename_depends_on_K                  PASSED
tests/test_dataset.py::test_cache_filename_depends_on_signal_seed        PASSED
tests/test_dataset.py::test_validates_K_le_N                             PASSED
tests/test_dataset.py::test_validates_split                              PASSED
tests/test_dataset.py::test_validates_n_samples                          PASSED
tests/test_dataset.py::test_validates_K_positive                         PASSED
tests/test_signals.py::test_shape_and_dtype                              PASSED
tests/test_signals.py::test_lies_in_span_of_U_K                          PASSED
tests/test_signals.py::test_reproducible_for_same_seed                   PASSED
tests/test_signals.py::test_different_seeds_produce_different_signals    PASSED
tests/test_signals.py::test_validates_n_samples                          PASSED
tests/test_signals.py::test_validates_K_at_least_one                     PASSED
tests/test_signals.py::test_validates_2d_input                           PASSED
======================== 23 passed in 2.84s ========================
```

Smoke check at full doc-default scale (N=100, K=15, n_samples=2000):

| Builder | Build+process | n_edges | Max bandlimitedness residual | Cache size |
|---|---|---|---|---|
| `sensor` | 0.17 s | 994 | 6.65e-07 | 39.7 MB |
| `nngraph_knn` | 0.18 s | 946 | 6.12e-07 | 37.8 MB |

(Cache size is dominated by `edge_index` / `edge_weight` duplicated across
2000 `Data` objects — a PyG architectural choice. ~120 MB total for all three
splits per builder; well within budget.)

## Bug encountered and fixed (Rule 6)

Initial pytest run failed with `ImportError: attempted relative import with
no known parent package` because `tests/test_dataset.py` did
`from .conftest import GRAPH_PARAMS`, but `tests/` is not a Python package
(no `__init__.py`, by pytest convention).

**Fix:** Inlined `GRAPH_PARAMS` into `test_dataset.py`. `conftest.py` now
holds only fixture definitions (currently none); module-level constants live
with the tests that consume them. No `tests/__init__.py` was added — keeping
`tests/` a non-package preserves pytest's standard rootdir-based discovery.

## Doc-vs-implementation note

§5 of [rd_analysis_updated.md](rd_analysis_updated.md) writes the graph as
`pygsp.graphs.Sensor(N=100, k=8, seed=0)`. **pygsp 0.5.1's `Sensor` does not
accept a `k` parameter** (signature: `Sensor(N, Nc, regular, n_try, distribute,
connected=True, seed)`). The literal `k=8` was a wrong-version artifact in the
doc. P1 resolves this two ways:

- The `sensor` builder uses `Sensor(N, seed)` and lets pygsp's internal logic
  determine edge density (~10 mean degree at N=100, comparable to k=8).
- The `nngraph_knn` builder honors the `k=8` intent literally, by sampling
  uniform random 2D points and constructing `NNGraph(X, NNtype="knn", k=k)`.

Either is appropriate for the R-D experiment; choose via `data=...` at the
Hydra command line.

## Edge cases worth tests in later phases (Rule 4)

These cross layer boundaries; flagged here so the appropriate phase picks
them up.

- **Batch-level graph attrs in P4 evaluation.** When a `DataLoader` collates
  multiple `Data` objects, the `edge_index` is concatenated and re-indexed.
  Eval code that reads `loader.dataset.U_K` (single graph) and `data.x`
  (batched) needs to handle the batch-vs-graph distinction. Add a test in
  P4 that batches > 1 sample and verifies per-sample MSE is computed correctly.
- **Disconnected graph warning path.** `build_graph` warns but doesn't error;
  no test currently triggers the warning (both default builders are connected).
  Add a test in P2/P3 if we ever introduce a parameterization that can produce
  disconnected output.
- **Bandlimitedness numerical tolerance.** The smoke check measured
  ~6e-7 residual at N=100 in float32. For larger N (or if we ever support
  float64), the tolerance in `test_signals_lie_in_span_of_U_K` and
  `test_lies_in_span_of_U_K` may need re-tuning. Currently 1e-3 / 1e-4
  respectively, which is comfortable.

## Path of this summary

[docs/agent_summaries/p1_data.md](p1_data.md)
