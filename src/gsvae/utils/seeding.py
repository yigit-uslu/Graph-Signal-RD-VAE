"""Deterministic seeding across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python's `random`, NumPy, and PyTorch (CPU + CUDA) RNGs.

    Args:
        seed: Non-negative integer seed.
        deterministic: If True, also enable cuDNN deterministic mode and
            disable benchmark autotuning. Slower but produces bit-identical
            results across runs (modulo non-deterministic CUDA ops).
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    import numpy as np
    np.random.seed(seed)

    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
