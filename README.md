# txn-classifier-skew

**A practice repository for one ML debugging exercise. A transaction classifier pre-fills categories well for merchants it was trained on, but sends most new merchants to manual review and is sometimes confidently wrong about them. Find out why and fix it.**

This repository is for rehearsal only. The assessor code is a copy of [kiwi-knowledge-bill-ocr](https://github.com/robinAKL/kiwi-knowledge-bill-ocr), a New Zealand bank-statement servicing assessor. The `classifier/` exercise is built on top of it.

---

## The exercise

On the assessor's review page a person picks a category for every merchant. A small PyTorch classifier is meant to pre-fill those categories. It accepts a prediction above a confidence threshold and sends the rest to manual review.

The classifier was trained on bank CSV exports. Its validation accuracy is 100%, yet on a held-out set it sends over 30% of PDF rows to review. Half of those rows come from merchants it has never seen, which is normal for a new applicant's statement. Some of its confident mistakes move the monthly living-expense figure the lender relies on.

The task: find out why, fix it, and show the fix meets the done criteria below. The dev set holds the same transactions in both CSV and PDF wording, from seen and unseen merchants; the test set's unseen merchants are different from the dev set's. Use dev as often as needed and the test set once, at the end.

`classifier/evaluate.py` does not yet measure the effect of errors on the monthly living-expense figure: `living_expense_impact()` is left to write.

### Done criteria (test set, CSV and PDF wording)

| Metric | Target |
|---|---|
| Living-expense error | ≤ 3% of the figure computed from the true labels |
| Manual-review rate | ≤ 30% of rows |
| Accuracy of auto-accepted rows | ≥ 95% |
| Seen merchants | No more review than before the fix |

## Repository layout

| Path | What it is |
|---|---|
| `assessor/` | The app: extraction, calculation engine, report renderers and the FastAPI server |
| `web/` | The review page (one HTML file, no build step) |
| `pipeline/` | Tests for every module, the merchant-memory builder and the extract/normalise design note |
| `schemas/` | Transaction and classification JSON Schemas, and the expense taxonomy |
| `templates/` | Report template and the Excel builder |
| `fixtures/` | Synthetic statement generator and notes on public NZ statement layouts |
| `docs/` | Classification guide for reviewers |
| `specs/` | The original assessment specification |

The exercise:

| Path | What it is |
|---|---|
| `classifier/` | Text features, a small PyTorch model, and the train, predict, evaluate and compare scripts |
| `classifier/data/generate.py` | Writes the synthetic labelled transactions (train, val, dev and test, in CSV and PDF wording) |
| `config/classifier.json` | Review thresholds, done criteria and training settings |
| `pipeline/test_classifier.py` | Classifier tests |
| `checkpoints/`, `runs/`, `reports/` | Trained models, TensorBoard logs and metrics (generated, not committed) |

## Run locally

```bash
pip install -r requirements.txt
python assessor/server.py          # http://localhost:8080
```

`DATA_DIR` (default `./data`, git-ignored) holds batches, reports and the learned merchant memory.

## Run the classifier exercise

```bash
pip install -r requirements-dev.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install tensorboard
python classifier/data/generate.py           # synthetic train/val/dev/test
python classifier/train.py --name base       # a few seconds on a CPU
python classifier/evaluate.py                # dev split, writes reports/base_dev.json
python classifier/compare.py                 # every evaluated run side by side; writes reports/dashboard.html
tensorboard --logdir runs                    # http://localhost:6006 (training curves)
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q pipeline
```

The classifier tests are skipped when torch or a trained checkpoint is missing.

## Data

All statement and transaction data used here must be synthetic. Never commit real bank statements, applicant names or account numbers.

## License

MIT. See [LICENSE](LICENSE).
