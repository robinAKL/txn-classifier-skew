"""Evaluate a checkpoint on the CSV and PDF wording of the same transactions.

Usage:
    python classifier/evaluate.py                       # dev split, checkpoint from config
    python classifier/evaluate.py --checkpoint checkpoints/fixed.pt --split test

Records one MLflow run per evaluation (experiment 'evaluate'): the
checkpoint, split and threshold as parameters, the headline numbers per
wording as metrics, and the full report as reports/<run>_<split>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "assessor"))

from classifier.common import load_config, load_split  # noqa: E402
from classifier.predict import load_model, predict, route  # noqa: E402
from classifier.tracking import mlflow, use_experiment  # noqa: E402

SOURCES = {"csv": "csv_description", "pdf": "pdf_description"}


def _rate(hits: int, total: int) -> float:
    return round(hits / total, 4) if total else 0.0


def classification_metrics(rows: list[dict], preds: list[dict], routes: list[str]) -> dict:
    """Accuracy, review rate and the most common mistakes for one source."""
    correct = [p["category"] == r["category"] for r, p in zip(rows, preds)]
    auto = [i for i, rt in enumerate(routes) if rt == "auto"]
    out = {
        "rows": len(rows),
        "accuracy": _rate(sum(correct), len(rows)),
        "review_rate": _rate(routes.count("review"), len(rows)),
        "auto_accepted_accuracy": _rate(sum(correct[i] for i in auto), len(auto)),
        "by_merchant_group": {},
        "top_confusions": [],
    }
    for group, label in (("A", "seen"), ("B", "unseen")):
        idx = [i for i, r in enumerate(rows) if r["merchant_group"].startswith(group)]
        out["by_merchant_group"][label] = {
            "rows": len(idx),
            "accuracy": _rate(sum(correct[i] for i in idx), len(idx)),
            "review_rate": _rate(sum(routes[i] == "review" for i in idx), len(idx)),
        }
    mistakes = Counter(
        (r["category"], p["category"]) for r, p, ok in zip(rows, preds, correct) if not ok
    )
    out["top_confusions"] = [
        {"true": t, "predicted": pr, "rows": n} for (t, pr), n in mistakes.most_common(5)
    ]
    return out


def living_expense_impact(rows: list[dict], preds: list[dict], routes: list[str], months: float) -> dict:
    """How far the model moves the lender's monthly living-expense figure.

    TODO: finish this during the exercise.

    The figure the lender relies on is the monthly sum of outflows whose
    category counts as a living expense. compute_summary.effective_include
    decides which categories count. Compute it twice:

    - from the true labels, and
    - from what the reviewer would end up with: the model's category for
      rows routed 'auto', and the true category for rows routed 'review'
      (a person fixes those).

    Return at least {"true_monthly", "model_monthly", "error_pct",
    "costly_auto_rows"} (auto-accepted rows on the wrong side of the
    living-expense line) and the categories that carry most of the dollar
    error. Each run records error_pct and costly_auto_rows in MLflow.
    """
    raise NotImplementedError("living_expense_impact is not written yet")


def evaluate(checkpoint: str, split: str, config: dict) -> dict:
    model, categories = load_model(checkpoint)
    rows = load_split(split)
    report = {
        "checkpoint": checkpoint,
        "split": split,
        "threshold": config["threshold"],
        "exclusion_threshold": config.get("exclusion_threshold"),
        "sources": {},
    }
    for source, column in SOURCES.items():
        preds = predict(model, categories, [r[column] for r in rows])
        routes = [route(p, config["threshold"], config.get("exclusion_threshold")) for p in preds]
        metrics = classification_metrics(rows, preds, routes)
        try:
            metrics["living_expense"] = living_expense_impact(rows, preds, routes, config["statement_months"])
        except NotImplementedError as exc:
            metrics["living_expense"] = {"todo": str(exc)}
        report["sources"][source] = metrics
    return report


def print_report(report: dict) -> None:
    print(f"{report['checkpoint']} on {report['split']} (threshold {report['threshold']})")
    for source, m in report["sources"].items():
        seen, unseen = m["by_merchant_group"]["seen"], m["by_merchant_group"]["unseen"]
        print(
            f"  {source.upper()}: accuracy {m['accuracy']:.3f}  review rate {m['review_rate']:.3f}  "
            f"auto-accepted accuracy {m['auto_accepted_accuracy']:.3f}"
        )
        print(
            f"       seen merchants: acc {seen['accuracy']:.3f} review {seen['review_rate']:.3f} | "
            f"unseen: acc {unseen['accuracy']:.3f} review {unseen['review_rate']:.3f}"
        )
        for c in m["top_confusions"][:3]:
            print(f"       {c['rows']:>3} x {c['true']} -> {c['predicted']}")
        print(f"       living expense: {m['living_expense']}")


def headline(report: dict) -> dict[str, float]:
    """The numbers worth comparing across runs, flat, one per wording."""
    out = {}
    for source, m in report["sources"].items():
        seen, unseen = m["by_merchant_group"]["seen"], m["by_merchant_group"]["unseen"]
        out[f"{source}/accuracy"] = m["accuracy"]
        out[f"{source}/review_rate"] = m["review_rate"]
        out[f"{source}/auto_accepted_accuracy"] = m["auto_accepted_accuracy"]
        out[f"{source}/unseen_accuracy"] = unseen["accuracy"]
        out[f"{source}/unseen_review_rate"] = unseen["review_rate"]
        out[f"{source}/seen_review_rate"] = seen["review_rate"]
        le = m["living_expense"]
        if "error_pct" in le:
            out[f"{source}/living_error_pct"] = le["error_pct"]
        if "costly_auto_rows" in le:
            out[f"{source}/costly_auto_rows"] = le["costly_auto_rows"]
    return out


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=config["checkpoint"])
    parser.add_argument("--split", default="dev", choices=("dev", "test"))
    args = parser.parse_args()
    report = evaluate(args.checkpoint, args.split, config)
    print_report(report)
    run = Path(args.checkpoint).stem
    out = ROOT / "reports" / f"{run}_{args.split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    use_experiment("evaluate")
    with mlflow.start_run(run_name=f"{run} {args.split} @{config['threshold']}"):
        mlflow.log_params({"checkpoint": args.checkpoint, "split": args.split, "threshold": config["threshold"]})
        mlflow.log_metrics(headline(report))
        mlflow.log_artifact(str(out))
    print(f"wrote {out.relative_to(ROOT)}; run recorded in MLflow (experiment 'evaluate')")


if __name__ == "__main__":
    main()
