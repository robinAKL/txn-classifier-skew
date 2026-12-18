"""Turn a transaction description into the text the model reads.

Training reads the CSV path's descriptions; the review page sends whatever
the statement printed. Both go through `model_text`.
"""

from __future__ import annotations


def model_text(description: str) -> str:
    """Lower-case the description and collapse whitespace."""
    return " ".join(str(description or "").lower().split())
