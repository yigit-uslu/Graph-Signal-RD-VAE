---
name: graph-signal-diffusion-python
description: 
  Use this skill whenever you need to run Python code in this repo (especially unit tests). Always run Python commands inside the Conda environment named "graph-signal-diffusion" using either `conda run -n graph-signal-diffusion ...` or `conda activate graph-signal-diffusion` immediately followed by the Python/test command(s). Never run repo Python scripts/tests with system Python.
license: MIT
---

# Graph-Signal-Diffusion Python Execution

## Goal
Ensure **all Python script execution and all test runs** happen inside the Conda environment **graph-signal-diffusion**.

## When to use this skill
Use this skill whenever you are about to run any of the following:
- `python ...` (any script, module execution, REPL, one-liners)
- unit tests / test suites (e.g., `pytest`, `unittest`, `python -m pytest`, `python -m unittest`)
- repo scripts such as `./scripts/test.py`, `./scripts/*.py`, `./tools/*.py`, etc.

## Hard requirements (MUST)
1. **MUST run Python in `graph-signal-diffusion`** for any script/test execution.
2. **MUST prefer** the single-command form when possible:
   - `conda run -n graph-signal-diffusion <command>`
3. If you choose activation (interactive/multi-step workflows), you **MUST** run:
   - `conda activate graph-signal-diffusion`
   - then the Python/test command(s) **immediately after**, in the same terminal session.
4. **MUST NOT** run `python`, `pytest`, or any test command outside `graph-signal-diffusion`.
5. **MUST source `scripts/_preamble.sh` before any Python invocation** (interactive shell, ad-hoc one-liner, or anything not already wrapped by a launcher in `scripts/`). It exports `LD_LIBRARY_PATH` so the env's own `libstdc++` is loaded — without it, `numpy` / `matplotlib` / `torch` fail to import with `GLIBCXX_3.4.29 not found` on Ubuntu 20.04. Rationale and full template: [docs/agent_summaries/portable_environment_template_2026-05-10.md](../../../docs/agent_summaries/portable_environment_template_2026-05-10.md).

## Preferred command patterns

### Single command (preferred)
Use this when you can express the action as one command. Always source the preamble first (see Hard requirement #5):

- Source the preamble once per shell session:
  - `source scripts/_preamble.sh`

- Run a script:
  - `conda run -n graph-signal-diffusion python ./scripts/test.py`

- Run pytest:
  - `conda run -n graph-signal-diffusion pytest`
  - or `conda run -n graph-signal-diffusion python -m pytest`

- Run unittest:
  - `conda run -n graph-signal-diffusion python -m unittest`
  - or `conda run -n graph-signal-diffusion python -m unittest discover -s tests`

### Two-step (acceptable for multi-command sessions)
Use this when you’ll run multiple commands and want the environment to stay active:

1) `source scripts/_preamble.sh`
2) `conda activate graph-signal-diffusion`
3) `python ./scripts/test.py`  (or `pytest`, etc.)

## Pre-flight check (only if needed)
If there’s any indication `graph-signal-diffusion` might not exist or conda isn’t available, verify first:
- `conda info --envs`

If `graph-signal-diffusion` is missing, **stop** and ask the user how to provision it (do not guess).

## Anti-patterns (DO NOT)
- `python ./scripts/test.py`  (without `conda run` or prior `conda activate graph-signal-diffusion`)
- `pytest` (without being in `graph-signal-diffusion`)
- Using a global/system interpreter just because it is selected in VS Code.
- Running any Python invocation without first sourcing `scripts/_preamble.sh` — the import will fail with `GLIBCXX_3.4.29 not found` and you will waste time debugging the env.

## Notes for VS Code terminals
- `conda run -n graph-signal-diffusion ...` is the most robust because it doesn’t depend on shell initialization state.
- If activation fails due to shell init, fall back to `conda run -n graph-signal-diffusion ...`.
