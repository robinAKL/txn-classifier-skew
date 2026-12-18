"""Tests for the transaction classifier exercise.

They need torch and a trained checkpoint; without them they are skipped so
the assessor's own suite still runs on a machine without torch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from classifier.categories import CATEGORIES  # noqa: E402
from classifier.common import load_config  # noqa: E402
from classifier.predict import load_model, predict, route  # noqa: E402

CONFIG = load_config()
CHECKPOINT = ROOT / CONFIG["checkpoint"]
SCHEMA = json.loads((ROOT / "schemas" / "classification.schema.json").read_text(encoding="utf-8"))

needs_checkpoint = pytest.mark.skipif(
    not CHECKPOINT.exists(), reason="train a checkpoint first: python classifier/train.py --name base"
)


def _schema_categories() -> set[str]:
    found: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            cat = node.get("category")
            if isinstance(cat, dict) and "enum" in cat:
                found.update(cat["enum"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(SCHEMA)
    return found


def test_every_category_is_a_schema_category():
    assert set(CATEGORIES) <= _schema_categories()


@needs_checkpoint
def test_checkpoint_predicts_schema_categories_with_a_confidence():
    model, categories = load_model(CONFIG["checkpoint"])
    preds = predict(model, categories, ["COUNTDOWN", "MERIDIAN ENERGY DIRECT DEBIT", ""])
    assert len(preds) == 3
    for p in preds:
        assert p["category"] in CATEGORIES
        assert 0.0 <= p["confidence"] <= 1.0


def test_threshold_routes_low_confidence_rows_to_review():
    threshold = CONFIG["threshold"]
    assert route({"category": "transport", "confidence": threshold}, threshold) == "auto"
    assert route({"category": "transport", "confidence": threshold - 0.01}, threshold) == "review"
