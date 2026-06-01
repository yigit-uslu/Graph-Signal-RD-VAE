"""JSON and CSV write helpers used by training and evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


def write_json(path: str | Path, payload: Mapping[str, Any], *, indent: int = 2) -> Path:
    """Atomically write a JSON file. Returns the resolved path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=indent, sort_keys=False)
        f.write("\n")
    tmp.replace(path)
    return path


def read_json(path: str | Path) -> Any:
    """Load a JSON file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    fieldnames: list[str] | None = None,
) -> Path:
    """Write rows to a CSV file. If fieldnames is None, use keys from the first row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_list = list(rows)
    if not rows_list:
        raise ValueError(f"refusing to write empty CSV: {path}")
    if fieldnames is None:
        fieldnames = list(rows_list[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_list)
    return path
