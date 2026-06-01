#!/usr/bin/env bash
# scripts/smoke_test.sh — single-β training health check.
# Sources _preamble.sh (LD_LIBRARY_PATH fix), then runs the Python smoke test
# inside the graph-signal-diffusion conda env.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck source=./_preamble.sh
source "${SCRIPT_DIR}/_preamble.sh"

ENV_NAME="${ENV_NAME:-graph-signal-diffusion}"

cd "${REPO_ROOT}"
conda run -n "${ENV_NAME}" --no-capture-output \
    python "${SCRIPT_DIR}/smoke_test.py"
