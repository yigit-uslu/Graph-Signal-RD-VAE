# Phase 0 — Scaffold

**Date:** 2026-05-10
**Phase:** P0 (project scaffold; no model code).

## What was changed and why

Set up the project so the next four phases (data → model → training → eval) can
land without further structural decisions, while guaranteeing that the existing
`graph-signal-diffusion` conda env's torch / torch_geometric / numpy / scipy /
matplotlib versions stay frozen.

Key constraints encoded in P0:

- **Torch stack is conda-managed, not pip-managed.** `pyproject.toml` lists only
  `hydra-core` and `omegaconf` under `[project] dependencies`. The torch stack
  is documented in `environment.yml` (pinned exact versions copied from
  `docs/agent_summaries/portable_environment_template_2026-05-10.md`). This
  makes accidental `pip install -e .` a no-op against torch et al.
- **`scripts/install.sh` uses `--no-deps` twice** — once for `pygsp==0.5.1`
  (the only new dependency this project needs), once for the editable
  `gsvae` install. This is belt-and-braces over the empty `dependencies` list.
- **All shell entry points source `scripts/_preamble.sh`**, which exports
  `LD_LIBRARY_PATH` to load the env's own `libstdc++` (provides
  `GLIBCXX_3.4.29` / `CXXABI_1.3.15`). Hardcoded path
  `~/miniconda3/envs/graph-signal-diffusion/lib` is used to survive
  non-interactive shells where `$CONDA_PREFIX` is unset.
- **Hydra config groups (`data/`, `model/`, `train/`, `sweep/`)** so future
  changes (different graph, different β grid) are config edits, not code edits.

## Files modified or created

| Path | Purpose |
|---|---|
| [environment.yml](../../environment.yml) | Documents the conda env with exact pins from the portable template; adds `pygsp==0.5.1`. **Not** used to mutate the existing env on this machine. |
| [pyproject.toml](../../pyproject.toml) | Declares the `gsvae` package. `dependencies` is intentionally minimal (hydra-core, omegaconf) so pip cannot touch torch / PyG / numpy / scipy / matplotlib / pygsp. Pytest config lives here too (testpaths=tests, strict-markers, slow marker). |
| [scripts/_preamble.sh](../../scripts/_preamble.sh) | Single source of truth for the `LD_LIBRARY_PATH` runtime fix. Sourced by every other script. Errors out if the env lib dir is missing. |
| [scripts/install.sh](../../scripts/install.sh) | One-time bootstrapper. Sources preamble; runs `pip install --no-deps pygsp==0.5.1` then `pip install --no-deps -e .`; verifies imports + CUDA. Idempotent. |
| [configs/config.yaml](../../configs/config.yaml) | Top-level Hydra entry. Composes data + model + train + sweep groups. Sets `seed=42`, `device=cuda`, output dirs under `outputs/<date>/<time>/`. |
| [configs/data/sensor_N100_K15.yaml](../../configs/data/sensor_N100_K15.yaml) | PyGSP sensor graph (N=100, k=8, seed=0); bandlimited signals (K=15); 2000/500/500 split. |
| [configs/model/default.yaml](../../configs/model/default.yaml) | Architecture knobs from §6.1 / §9.2: in_channels=1, hidden=64, latent_dim=16, pool_ratio=0.2 (→ N'=20). |
| [configs/train/default.yaml](../../configs/train/default.yaml) | Adam lr=1e-3, batch_size=64, epochs=300, warmup_epochs=50, grad_clip=1.0; checkpoint best by val total loss. |
| [configs/sweep/beta12.yaml](../../configs/sweep/beta12.yaml) | The 12-value β grid from §6.2: 1e-4 → 30. |
| [src/gsvae/__init__.py](../../src/gsvae/__init__.py) | Package marker; exposes `__version__ = "0.0.1"`. |
| [src/gsvae/utils/__init__.py](../../src/gsvae/utils/__init__.py) | Subpackage marker. |
| [src/gsvae/utils/seeding.py](../../src/gsvae/utils/seeding.py) | `set_seed(seed, *, deterministic=False)` for Python / NumPy / PyTorch (CPU + CUDA). Optional cuDNN deterministic mode. |
| [src/gsvae/utils/io.py](../../src/gsvae/utils/io.py) | `write_json` (atomic, via `.tmp` + rename), `read_json`, `write_csv` (DictWriter, refuses empty rows). |
| [README.md](../../README.md) | Quickstart: `bash scripts/install.sh`; preamble pattern; phase status. |
| [.gitignore](../../.gitignore) | `data/`, `outputs/`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `multirun/`, `.hydra/`, IDE detritus. |
| `tests/` | Empty directory created so the pytest `testpaths` warning is silenced; will be populated in P1. |

## Design decisions (worth re-reading)

- **No torch-stack pins in `pyproject.toml`.** Documented in code comments and
  in this doc. Future-me / collaborators must remember that conda owns the
  stack; pyproject.toml is for project-internal deps only.
- **Hardcoded env lib path in the preamble** (per portable_environment_template
  rationale). Resilient to `conda run` and non-interactive shells; cost is one
  `ENV_NAME` env var override if the env name ever changes.
- **`pygsp==0.5.1` pinned exactly** in both `environment.yml` and
  `scripts/install.sh`. Loose pinning could trigger numpy/scipy upgrades on a
  fresh env build.
- **Hydra's default `outputs/<date>/<time>/` layout** is kept — no custom
  override beyond setting `hydra.run.dir`. JSON/CSV artefacts (per Q3) will
  land alongside checkpoints in that per-run directory.
- **Hydra `sweep` group is data, not a multirun directive.** P3 will read
  `cfg.sweep.betas` and iterate manually, so we control checkpoint paths and
  history aggregation. Hydra multirun (`--multirun`) remains available if we
  want it later but is not the chosen path.

## Verification results (all pass)

1. `bash scripts/install.sh` — exit 0; pygsp 0.5.1 installed, gsvae 0.0.1
   editable; final import check prints
   `torch=2.10.0+cu128 / torch_geometric=2.7.0 / pygsp=0.5.1 / gsvae=0.0.1 / cuda_available=True`.
   PyG companion `UserWarning` lines emitted as documented; no errors.
2. `pytest --collect-only` — config loads from `pyproject.toml`; 0 tests
   collected (expected at P0; the `tests/` dir is empty).
3. Hydra composition test:
   ```python
   from hydra import initialize, compose
   with initialize(version_base=None, config_path='configs'):
       cfg = compose(config_name='config')
   ```
   resolves the full tree (data + model + train + sweep + top-level seed/device).

## Edge cases worth tests in later phases (Rule 4)

These don't need tests in P0 because they cross layer boundaries; flagged here
so the appropriate phase picks them up.

- **Non-existent env name in preamble**: `_preamble.sh` errors out cleanly when
  the env lib dir is missing. Add a smoke test in P3 (or a CI lint) that
  invokes `ENV_NAME=does-not-exist source scripts/_preamble.sh` and confirms
  exit 1.
- **`set_seed` reproducibility**: P1 should test that two consecutive
  `set_seed(0)` + dataset construction produce identical first-batch tensors.
- **`write_json` atomicity**: P3/P4 should test that a crash mid-write leaves
  the destination either absent or fully valid (the `.tmp` + `rename` pattern
  guarantees this; worth one test).
- **`write_csv` schema mismatch**: rows whose keys diverge from `fieldnames`
  silently drop columns under `csv.DictWriter`. P4 should pass `extrasaction='raise'` or equivalent if metric schemas are critical; revisit during eval.

## Path of this summary

[docs/agent_summaries/p0_scaffold.md](docs/agent_summaries/p0_scaffold.md)
