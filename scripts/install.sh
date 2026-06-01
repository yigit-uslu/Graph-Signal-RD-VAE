#!/usr/bin/env bash
# scripts/install.sh — one-time bootstrapper for the gsvae project.
#
# Adds two things to the existing graph-signal-diffusion conda env:
#   1. pygsp (graph signal generation library), with --no-deps so numpy/scipy
#      are not version-bumped.
#   2. The gsvae package itself in editable mode, with --no-deps so torch /
#      torch_geometric / hydra-core / omegaconf are not touched.
#
# Idempotent: re-running is a no-op for already-satisfied installs.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck source=./_preamble.sh
source "${SCRIPT_DIR}/_preamble.sh"

ENV_NAME="${ENV_NAME:-graph-signal-diffusion}"

echo "[install] Installing pygsp into ${ENV_NAME} (--no-deps)"
conda run -n "${ENV_NAME}" --no-capture-output \
    pip install --no-deps "pygsp==0.5.1"

echo "[install] Installing gsvae in editable mode (--no-deps)"
conda run -n "${ENV_NAME}" --no-capture-output \
    pip install --no-deps -e "${REPO_ROOT}"

echo "[install] Verifying imports"
conda run -n "${ENV_NAME}" --no-capture-output python -c "
import torch, torch_geometric, pygsp, gsvae
print(f'torch            = {torch.__version__}')
print(f'torch_geometric  = {torch_geometric.__version__}')
print(f'pygsp            = {pygsp.__version__}')
print(f'gsvae            = {gsvae.__version__}')
print(f'cuda_available   = {torch.cuda.is_available()}')
"

echo "[install] Done."
