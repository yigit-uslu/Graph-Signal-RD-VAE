#!/usr/bin/env bash
# scripts/evaluate.sh — run P4 evaluation on a P3 run dir.
# Forwards $@ to Hydra so overrides like
#     bash scripts/evaluate.sh eval.run_dir=outputs/.../...
#                              eval.n_z_samples=10
# work end-to-end.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck source=./_preamble.sh
source "${SCRIPT_DIR}/_preamble.sh"

ENV_NAME="${ENV_NAME:-graph-signal-diffusion}"

cd "${REPO_ROOT}"
conda run -n "${ENV_NAME}" --no-capture-output \
    python "${SCRIPT_DIR}/evaluate.py" "$@"
