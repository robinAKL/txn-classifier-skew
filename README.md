# txn-classifier-skew

**A practice repository for one ML debugging exercise. A transaction classifier is trained on bank CSV exports and fails on PDF statements. Find out why and fix it.**

This repository is for rehearsal only. The code in it is a copy of [kiwi-knowledge-bill-ocr](https://github.com/robinAKL/kiwi-knowledge-bill-ocr), a New Zealand bank-statement servicing assessor. The classifier exercise described below will be added on top of that code.

---

## The exercise

The assessor reads two kinds of input:

| Input | How a transaction description looks |
|---|---|
| Bank CSV export | Rebuilt from a template, for example `TFR TO J SMITH` or `AA INSURANCE DIRECT DEBIT` |
| Text PDF statement | The bank's own raw wording, with card numbers, dates, times and branch names left in |

A small classifier that is trained only on CSV text can learn template words such as `TFR TO` as shortcuts. On PDF text those shortcuts are gone. The visible symptoms are:

- **More rows go to manual review.** The model is less confident, so many more rows fall below the review threshold.
- **The lender's figure moves.** Transfers and repayments that are mislabelled as living expenses inflate the monthly living-expense figure the lender relies on.

The exercise does the following:

1. Reproduce the gap. The dev set holds the same transactions in both CSV and PDF wording.
2. Measure each error by its dollar effect on the monthly living-expense figure, not by accuracy.
3. Separate the competing causes:
   - shortcut features from the CSV template
   - input mismatch between the CSV and PDF paths
   - poor calibration on PDF text
   - merchants the model has never seen
4. Choose a fix and give the trade-offs. The options are to unify the model input, augment the training data, retrain on labelled PDFs, or lower the threshold.
5. Retrain briefly and compare runs in TensorBoard. Check the done criteria once on a held-out test set, then add a regression test.

### Done criteria

| Metric | Target |
|---|---|
| Living-expense error on the PDF test set | ≤ 3% of the figure computed from the true labels |
| Manual-review rate on the PDF test set | ≤ 30% of rows |
| CSV test set | Neither metric is worse than before the fix |
| Input consistency | A test proves that one transaction yields the same model input from the CSV and PDF paths |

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

Planned for the exercise, not yet added:

| Path | What it will hold |
|---|---|
| `classifier/` | Text features, a small PyTorch model, and the train, predict and evaluate scripts |
| `classifier/data/` | Synthetic labelled transactions (train, val, dev and test, in CSV and PDF wording) and the script that generates them |
| `config/classifier.json` | Review threshold, done criteria and checkpoint path |
| `checkpoints/`, `runs/` | Trained models and their TensorBoard logs |

## Run locally

```bash
pip install -r requirements.txt
python assessor/server.py          # http://localhost:8080
```

`DATA_DIR` (default `./data`, git-ignored) holds batches, reports and the learned merchant memory.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q pipeline
```

## Data

All statement and transaction data used here must be synthetic. Never commit real bank statements, applicant names or account numbers.

## License

MIT. See [LICENSE](LICENSE).
