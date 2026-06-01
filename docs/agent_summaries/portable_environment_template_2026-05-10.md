# Portable `graph-signal-diffusion` Environment Template

**Date:** 2026-05-10
**Purpose:** Document a reusable `environment.yml` + per-script preamble pattern so the working `graph-signal-diffusion` stack (PyTorch / matplotlib / PyG combo) can be replicated in *other* projects on the same machine, with room for additional packages, while preserving the GLIBCXX/CXXABI loader fix.

---

## What this is

A drop-in template for spinning up a new conda env in any sibling project that needs the same `torch 2.10.0 + cu128` / `matplotlib 3.10.x` / `PyG 2.7` stack, plus a minimal bash preamble that ensures the env's `libstdc++` is loaded at runtime.

This is **not** a replacement for [`docs/GLIBCXX_LIBRARY_FIX.md`](../GLIBCXX_LIBRARY_FIX.md) — that doc explains *why* the loader fix exists. This doc is the *applied recipe* for new projects.

---

## Why a template was needed

When reusing the same stack in another project we want to avoid:

1. **Re-debugging the loader issue** — Ubuntu 20.04's system `/lib/x86_64-linux-gnu/libstdc++.so.6` lacks `GLIBCXX_3.4.29` (numpy/pandas/protobuf trigger) and `CXXABI_1.3.15` (matplotlib trigger).
2. **Drifting versions** — small bumps in torch/PyG companion wheels can break compatibility (PyG companions are pinned to `+pt28cu128` and lag torch 2.10).
3. **Per-script preamble divergence** — multiple ad-hoc forms of the `LD_LIBRARY_PATH` export across scripts.

The template solves these by pinning exact working versions and standardising the preamble.

---

## The `environment.yml` snippet

```yaml
# environment.yml — graph-signal-diffusion stack template
name: graph-signal-diffusion
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.11

  # Loader-fix anchor: provides GLIBCXX_3.4.29 + CXXABI_1.3.15.
  # Conda-forge build is required (defaults channel ships an old version).
  - libstdcxx-ng>=13.2.0
  - libgcc-ng>=13.2.0

  # Build/runtime tools you'll almost certainly want
  - pip
  - setuptools
  - wheel

  # Anything else that is *purely* conda-installable can live here, e.g.:
  # - jupyterlab
  # - hydra-core

  - pip:
      # --- PyTorch 2.10.0 + CUDA 12.8 ---
      # The trailing `--index-url` line applies to the entries above it.
      - --index-url https://download.pytorch.org/whl/cu128
      - torch==2.10.0+cu128
      - torchvision
      - torchaudio

      # --- PyG core (works with the torch above) ---
      - --extra-index-url https://pypi.org/simple
      - torch-geometric==2.7.0

      # --- PyG companion wheels (built against torch 2.8 / cu128) ---
      # These are intentionally older than torch 2.10. They fail to import
      # at runtime; the project falls back to native PyTorch ops. If you
      # don't need scatter/sparse/cluster/spline at all, drop this block.
      - --find-links https://data.pyg.org/whl/torch-2.8.0+cu128.html
      - pyg-lib==0.5.0+pt28cu128
      - torch-scatter==2.1.2+pt28cu128
      - torch-sparse==0.6.18+pt28cu128
      - torch-cluster==1.6.3+pt28cu128
      - torch-spline-conv==1.2.2+pt28cu128

      # --- Scientific stack pinned to what's running ---
      - matplotlib==3.10.8
      - numpy==2.4.2
      - pandas==3.0.0
      - scipy==1.17.0

      # --- Add your project-specific extras here ---
      # - wandb
      # - lightning
      # - omegaconf
```

### Build / update commands

```bash
# Fresh build
conda env create -f environment.yml

# Update an existing env in-place
conda env update -f environment.yml --prune
```

---

## The per-script preamble

Drop this block at the top of every bash launcher (training, evaluation, baseline-comparison) before any Python invocation:

```bash
# Force the env's libstdc++ to load (provides CXXABI_1.3.15 / GLIBCXX_3.4.29).
# Use a hardcoded env path because $CONDA_PREFIX can resolve to base under
# `conda run`, cron, or sub-shells that didn't inherit activation.
ENV_NAME="${ENV_NAME:-graph-signal-diffusion}"
export LD_LIBRARY_PATH="${HOME}/miniconda3/envs/${ENV_NAME}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Live example of the pattern in this repo: [`scripts/wra/diffusion/sophisticated_oarfish_9/compare_baselines.sh`](../../scripts/wra/diffusion/sophisticated_oarfish_9/compare_baselines.sh) lines 28–32.

### Why hardcoded env path, not `${CONDA_PREFIX}`

When a launcher is invoked with `conda run -n <env> bash script.sh`, from cron, or from a sub-shell that didn't inherit activation, `$CONDA_PREFIX` may be unset or point at the *base* env. The hardcoded path eliminates that ambiguity. The override is harmless when the env *is* properly activated.

---

## Adapting to a new project

| Change                              | Action                                                                        |
| ----------------------------------- | ----------------------------------------------------------------------------- |
| New env name                        | Update `name:` in `environment.yml` *and* `ENV_NAME` in the preamble.         |
| Different CUDA version              | Swap both `cu128` URLs and the `==2.10.0+cu128` tag together — must match.    |
| Skip PyG entirely                   | Delete the `torch-geometric` line and the entire companion-wheel block.       |
| Add more packages                   | Append to the `pip:` block or, if available on conda-forge, the conda block.  |
| Different host OS (Ubuntu 22.04+)   | Verify with `strings /lib/x86_64-linux-gnu/libstdc++.so.6 \| grep GLIBCXX_3.4.29` — if present, the preamble is optional (but harmless). |

---

## Verified versions (snapshot)

Recorded by running the preamble + `conda run -n graph-signal-diffusion python -c "import …; print(__version__)"` on 2026-05-10:

| Package      | Version            |
| ------------ | ------------------ |
| python       | 3.11.14            |
| torch        | 2.10.0+cu128       |
| CUDA runtime | 12.8 (available)   |
| matplotlib   | 3.10.8             |
| torch-geometric | 2.7.0           |
| pyg-lib      | 0.5.0+pt28cu128    |
| torch-scatter | 2.1.2+pt28cu128   |
| torch-sparse | 0.6.18+pt28cu128   |
| torch-cluster | 1.6.3+pt28cu128   |
| torch-spline-conv | 1.2.2+pt28cu128 |
| numpy        | 2.4.2              |
| pandas       | 3.0.0              |
| scipy        | 1.17.0             |
| libstdcxx-ng | 15.2.0 (conda-forge) |

The PyG companion wheels (`+pt28cu128`) are intentionally older than the active torch version (`2.10`); they emit non-fatal `UserWarning` lines about `_version_cuda.so` and the project falls back to native PyTorch implementations (e.g. [`src/graph_signal_diffusion/models/components/graph_conv.py`](../../src/graph_signal_diffusion/models/components/graph_conv.py)). This is acceptable behaviour.

---

## Edge cases / verification checklist

When validating a fresh build of this template in a new project, run each of:

1. **Loader smoke test (without preamble)** — `conda run -n <env> python -c "import numpy"` should fail with `GLIBCXX_3.4.29 not found`. This is the failure mode that proves the preamble is required.
2. **Loader smoke test (with preamble)** — same command after `export LD_LIBRARY_PATH=...` should succeed silently.
3. **Matplotlib symbol** — `python -c "import matplotlib.pyplot as plt; plt.figure()"` exercises `CXXABI_1.3.15`.
4. **Torch + CUDA** — `python -c "import torch; print(torch.cuda.is_available())"` returns `True`.
5. **PyG warns but does not raise** — `python -c "import torch_geometric"` prints `UserWarning` lines but exits 0. If it raises, the companion-wheel pins are mismatched.
6. **Activated vs `conda run`** — both should work with the preamble; only `conda activate <env> && python …` works *without* the preamble.

---

## Files in this repo this doc points to

- [`docs/GLIBCXX_LIBRARY_FIX.md`](../GLIBCXX_LIBRARY_FIX.md) — root-cause write-up (uses older `rrm_wandb` env, but the diagnosis section still applies).
- [`scripts/wra/diffusion/sophisticated_oarfish_9/compare_baselines.sh`](../../scripts/wra/diffusion/sophisticated_oarfish_9/compare_baselines.sh) — canonical example of the preamble in use.
- [`scripts/wra/diffusion/abiding_potoo_545/compare_baselines.sh`](../../scripts/wra/diffusion/abiding_potoo_545/compare_baselines.sh) — second example showing the same preamble for the older sub-experiment.

---

## Design decisions

- **Conda for python + libstdcxx-ng only; pip for everything else.** Conda-forge's torch builds lag the official wheels and don't ship the cu128 variants we need. Mixing channels is the trade-off.
- **Hardcoded env path in preamble over `$CONDA_PREFIX`.** Resilient to non-activated launches; cost is one extra `ENV_NAME` line per script.
- **Pinned exact versions, not ranges.** The PyG companion / torch combination is fragile; loose pins risk reintroducing the `_version_cuda.so` issue in a *fatal* form rather than the current warning-only form.
- **No conda activate.d hook.** Per-script preamble is sufficient and avoids hidden state — the user explicitly chose simplicity over auto-activation magic.

---

## Files modified / created

- **Created:** `docs/agent_summaries/portable_environment_template_2026-05-10.md` (this file).

No code or `environment.yml` changes were applied to this repo — the template is documentation only, intended for copy-paste into new projects.
