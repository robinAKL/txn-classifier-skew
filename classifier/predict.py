"""Load a checkpoint and pre-fill categories.

A prediction below the confidence threshold is routed to manual review
instead of being accepted.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from classifier.model import TxnClassifier, batch  # noqa: E402
from classifier.text import model_text  # noqa: E402


def load_model(path: Path | str) -> tuple[TxnClassifier, list[str]]:
    saved = torch.load(Path(ROOT, path), map_location="cpu")
    model = TxnClassifier(saved["buckets"], saved["dim"], len(saved["categories"]), saved["dropout"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved["categories"]


def predict(model: TxnClassifier, categories: list[str], descriptions: list[str]) -> list[dict]:
    """One {category, confidence} per description, as printed on the statement."""
    texts = [model_text(d) for d in descriptions]
    with torch.no_grad():
        ids, offsets = batch(texts, model.buckets)
        probs = torch.softmax(model(ids, offsets), dim=1)
    conf, idx = probs.max(dim=1)
    return [
        {"category": categories[i], "confidence": round(c, 4)}
        for i, c in zip(idx.tolist(), conf.tolist())
    ]


def route(prediction: dict, threshold: float, exclusion_threshold: float | None = None) -> str:
    """'auto' to accept the pre-fill, 'review' to send the row to a person.

    `exclusion_threshold`, when given, replaces `threshold` for predictions
    of categories that are not living expenses.
    """
    from classifier.categories import NOT_LIVING, SAVINGS_GIVING

    limit = threshold
    if exclusion_threshold is not None and prediction["category"] in NOT_LIVING + SAVINGS_GIVING:
        limit = exclusion_threshold
    return "auto" if prediction["confidence"] >= limit else "review"
