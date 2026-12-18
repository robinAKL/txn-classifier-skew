"""Compare evaluated runs side by side.

Reads every reports/<run>_<split>.json written by evaluate.py and prints one
row per run and source. Also writes reports/compare_<split>.md.

Usage:
    python classifier/compare.py              # dev
    python classifier/compare.py --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classifier.common import load_config  # noqa: E402
from classifier.evaluate import headline  # noqa: E402

COLUMNS = (
    ("review_rate", "review", "max_review_rate", "<="),
    ("unseen_review_rate", "unseen review", None, None),
    ("unseen_accuracy", "unseen acc", None, None),
    ("auto_accepted_accuracy", "auto-accepted acc", "min_auto_accepted_accuracy", ">="),
    ("living_error_pct", "living-expense error %", "max_living_error_pct", "<="),
    ("costly_auto_rows", "costly auto rows", None, None),
)


def _cell(value, limit, op) -> str:
    if value is None:
        return "-"
    text = f"{value:.3f}" if isinstance(value, float) else str(value)
    if limit is None:
        return text
    ok = value <= limit if op == "<=" else value >= limit
    return text if ok else f"**{text}** x"


def table(split: str) -> str:
    config = load_config()
    reports = sorted((ROOT / "reports").glob(f"*_{split}.json"))
    if not reports:
        return f"No reports for {split}. Run classifier/evaluate.py --split {split} first."
    head = "| run | source | " + " | ".join(c[1] for c in COLUMNS) + " |"
    lines = [head, "|" + " --- |" * (len(COLUMNS) + 2)]
    for path in reports:
        run = path.name[: -len(f"_{split}.json")]
        flat = headline(json.loads(path.read_text(encoding="utf-8")))
        for source in ("csv", "pdf"):
            cells = [
                _cell(flat.get(f"{source}/{key}"), config.get(limit) if limit else None, op)
                for key, _, limit, op in COLUMNS
            ]
            lines.append(f"| {run} | {source} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev", choices=("dev", "test"))
    args = parser.parse_args()
    text = table(args.split)
    print(text)
    out = ROOT / "reports" / f"compare_{args.split}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"# Runs on {args.split}\n\nBold with x: misses the done criterion in config/classifier.json.\n\n{text}\n", encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
