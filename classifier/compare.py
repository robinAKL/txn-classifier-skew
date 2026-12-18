"""Compare evaluated runs side by side.

Reads every reports/<run>_<split>.json written by evaluate.py (and
reports/cv.json if cross-validation was run) and writes:

- a Markdown table per split, printed and saved as reports/compare_<split>.md;
- reports/dashboard.html, one page with every split and the
  cross-validation results as tables and bars, coloured against the done
  criteria in config/classifier.json. Open it in a browser.

Usage:
    python classifier/compare.py              # prints dev, writes the dashboard
    python classifier/compare.py --split test
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classifier.common import load_config  # noqa: E402
from classifier.evaluate import headline  # noqa: E402

# key, label, config key of the limit, direction, bar scale (value that fills the bar)
COLUMNS = (
    ("review_rate", "review rate", "max_review_rate", "<=", 1.0),
    ("unseen_review_rate", "unseen review rate", None, None, 1.0),
    ("unseen_accuracy", "unseen accuracy", None, None, 1.0),
    ("auto_accepted_accuracy", "auto-accepted accuracy", "min_auto_accepted_accuracy", ">=", 1.0),
    ("living_error_pct", "living-expense error %", "max_living_error_pct", "<=", 10.0),
    ("costly_auto_rows", "costly auto rows", None, None, 40.0),
)


def load_runs(split: str) -> list[tuple[str, dict]]:
    """(label, flat metrics) per evaluated run; the label carries the threshold it was routed with."""
    runs = []
    for path in sorted((ROOT / "reports").glob(f"*_{split}.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        run = path.name[: -len(f"_{split}.json")]
        label = f"{run} (threshold {report.get('threshold')})"
        runs.append((label, headline(report)))
    return runs


def passes(value, limit, op) -> bool | None:
    if value is None or limit is None:
        return None
    return value <= limit if op == "<=" else value >= limit


def fmt(value) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def markdown(split: str, config: dict) -> str:
    runs = load_runs(split)
    if not runs:
        return f"No reports for {split}. Run classifier/evaluate.py --split {split} first."
    lines = ["| run | source | " + " | ".join(c[1] for c in COLUMNS) + " |", "|" + " --- |" * (len(COLUMNS) + 2)]
    for run, flat in runs:
        for source in ("csv", "pdf"):
            cells = []
            for key, _, limit_key, op, _ in COLUMNS:
                value = flat.get(f"{source}/{key}")
                ok = passes(value, config.get(limit_key) if limit_key else None, op)
                cells.append(f"**{fmt(value)}** x" if ok is False else fmt(value))
            lines.append(f"| {run} | {source} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _bar(value, scale: float, ok: bool | None, limit=None) -> str:
    if value is None:
        return '<span class="na">not computed</span>'
    width = max(0.0, min(1.0, float(value) / scale)) * 100
    colour = {True: "pass", False: "fail", None: "info"}[ok]
    marker = ""
    if limit is not None:
        marker = f'<i class="limit" style="left:{min(1.0, limit / scale) * 100:.1f}%"></i>'
    return f'<div class="bar"><b class="{colour}" style="width:{width:.1f}%"></b>{marker}</div><span>{fmt(value)}</span>'


def split_section(split: str, config: dict) -> str:
    runs = load_runs(split)
    if not runs:
        return f"<h2>{split}</h2><p class='na'>No reports yet: run classifier/evaluate.py --split {split}.</p>"
    head = "".join(f"<th>{html.escape(c[1])}</th>" for c in COLUMNS)
    rows = []
    verdicts = []
    for run, flat in runs:
        for source in ("csv", "pdf"):
            cells, all_ok = [], True
            for key, _, limit_key, op, scale in COLUMNS:
                value = flat.get(f"{source}/{key}")
                limit = config.get(limit_key) if limit_key else None
                ok = passes(value, limit, op)
                all_ok &= ok is not False and not (limit_key and value is None)
                cells.append(f"<td>{_bar(value, scale, ok, limit)}</td>")
            rows.append(f"<tr><td>{html.escape(run)}</td><td>{source.upper()}</td>{''.join(cells)}</tr>")
            verdicts.append((run, source, all_ok))
    summary = " ".join(
        f'<span class="chip {"pass" if ok else "fail"}">{html.escape(run)} {src.upper()}: '
        f'{"meets" if ok else "misses"} the criteria</span>'
        for run, src, ok in verdicts
    )
    return (
        f"<h2>{split}</h2><p>{summary}</p>"
        f"<table><tr><th>run</th><th>source</th>{head}</tr>{''.join(rows)}</table>"
    )


def cv_section() -> str:
    path = ROOT / "reports" / "cv.json"
    if not path.exists():
        return ""
    cv = json.loads(path.read_text(encoding="utf-8"))
    metrics = cv["metrics"]
    head = "".join(f"<th>{html.escape(m)}</th>" for m in metrics)
    rows = []
    for name, summary in cv["variants"].items():
        cells = []
        for m in metrics:
            mean, sd = summary[m]
            scale = 20.0 if "costly" in m else 1.0
            cells.append(f"<td>{_bar(mean, scale, None)}<small> ± {sd:.3f}</small></td>")
        rows.append(f"<tr><td>{html.escape(name)}</td>{''.join(cells)}</tr>")
    return (
        f"<h2>Cross-validation on unseen merchants</h2><p>{html.escape(cv['note'])}</p>"
        f"<table><tr><th>variant</th>{head}</tr>{''.join(rows)}</table>"
    )


def dashboard(config: dict) -> str:
    criteria = (
        f"review rate ≤ {config['max_review_rate']}, living-expense error ≤ {config['max_living_error_pct']}%, "
        f"auto-accepted accuracy ≥ {config['min_auto_accepted_accuracy']}"
    )
    body = "".join(split_section(s, config) for s in ("dev", "test")) + cv_section()
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Classifier runs</title>
<style>
body {{ font: 14px/1.45 system-ui, sans-serif; margin: 24px; color: #1f2328; }}
h1 {{ font-size: 20px; margin: 0 0 4px; }} h2 {{ font-size: 16px; margin: 28px 0 8px; }}
p {{ margin: 4px 0 10px; color: #57606a; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border-bottom: 1px solid #d0d7de; padding: 6px 8px; text-align: left; vertical-align: middle; }}
th {{ font-weight: 600; font-size: 12px; color: #57606a; }}
td span, td small {{ font-variant-numeric: tabular-nums; }}
.bar {{ position: relative; display: inline-block; width: 90px; height: 10px; background: #eaeef2;
        border-radius: 3px; margin-right: 6px; vertical-align: middle; }}
.bar b {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 3px; }}
.bar .limit {{ position: absolute; top: -3px; bottom: -3px; width: 2px; background: #1f2328; }}
.pass {{ background: #2da44e; }} .fail {{ background: #cf222e; }} .info {{ background: #8c959f; }}
.chip {{ display: inline-block; color: #fff; border-radius: 10px; padding: 1px 8px; margin: 2px 4px 2px 0; font-size: 12px; }}
.na {{ color: #8c959f; }}
</style></head><body>
<h1>Classifier runs</h1>
<p>Done criteria (config/classifier.json): {html.escape(criteria)}. Green meets a criterion, red misses it,
grey has no target; the black tick marks the limit. Generated {datetime.now():%Y-%m-%d %H:%M}.
Training curves are in TensorBoard (runs/).</p>
{body}
</body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev", choices=("dev", "test"))
    args = parser.parse_args()
    config = load_config()
    text = markdown(args.split, config)
    print(text)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / f"compare_{args.split}.md").write_text(
        f"# Runs on {args.split}\n\nBold with x: misses the done criterion in config/classifier.json.\n\n{text}\n",
        encoding="utf-8",
    )
    (reports / "dashboard.html").write_text(dashboard(config), encoding="utf-8")
    print(f"\nwrote reports/compare_{args.split}.md and reports/dashboard.html (open it in a browser)")


if __name__ == "__main__":
    main()
