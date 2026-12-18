"""Paths, config and data loading shared by the train, predict and evaluate scripts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "classifier" / "data"
CONFIG = ROOT / "config" / "classifier.json"


def load_config(path: Path | str = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_split(name: str) -> list[dict]:
    """Rows of one generated split (train, val, dev or test)."""
    path = DATA / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python classifier/data/generate.py first")
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["amount"] = float(row["amount"])
    return rows
