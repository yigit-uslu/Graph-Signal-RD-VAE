#!/usr/bin/env bash
# scripts/train_sweep.sh — runs the full β sweep via Hydra.
# Pass-through arguments are forwarded to Hydra (e.g., to override config values):
#     bash scripts/train_sweep.sh sweep.betas=[1e-3,1.0]
#     bash scripts/train_sweep.sh train.epochs=100

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck source=./_preamble.sh
source "${SCRIPT_DIR}/_preamble.sh"

ENV_NAME="${ENV_NAME:-graph-signal-diffusion}"

cd "${REPO_ROOT}"
conda run -n "${ENV_NAME}" --no-capture-output \
    python "${SCRIPT_DIR}/train_sweep.py" "$@"
