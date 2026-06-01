#!/usr/bin/env bash
# scripts/_preamble.sh — runtime loader fix for the graph-signal-diffusion env.
#
# Source this file before any Python invocation:
#   source scripts/_preamble.sh
#
# It exports LD_LIBRARY_PATH so the env's own libstdc++ is loaded (provides
# GLIBCXX_3.4.29 / CXXABI_1.3.15). Without this, numpy / matplotlib / torch
# fail to import on Ubuntu 20.04. See:
#   docs/agent_summaries/portable_environment_template_2026-05-10.md
#
# A hardcoded env path is used because $CONDA_PREFIX may be unset or point
# at base under `conda run`, cron, or non-interactive sub-shells.

ENV_NAME="${ENV_NAME:-graph-signal-diffusion}"
ENV_LIB_DIR="${HOME}/miniconda3/envs/${ENV_NAME}/lib"

if [[ ! -d "${ENV_LIB_DIR}" ]]; then
    echo "[preamble] ERROR: env lib dir not found: ${ENV_LIB_DIR}" >&2
    echo "[preamble] Either the env name is wrong or conda is in a different prefix." >&2
    return 1 2>/dev/null || exit 1
fi

export LD_LIBRARY_PATH="${ENV_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
