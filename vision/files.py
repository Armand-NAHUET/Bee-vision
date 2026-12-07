"""Small file utilities."""

import csv
from pathlib import Path


def write_csv(path, rows):
    """Write a list of dicts as CSV (UTF-8 with BOM, so Excel reads accents correctly)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_weights(weights):
    """Check that a weights file exists (a plain name such as 'yolo26n.pt' will be downloaded)."""
    if isinstance(weights, Path) and not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
