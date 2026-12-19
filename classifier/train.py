"""Train the classifier on CSV-worded transactions.

Records the run in MLflow (experiment 'train': settings, loss and validation
accuracy per epoch) and writes the weights to checkpoints/<name>.pt.

Usage:  python classifier/train.py --name base
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from classifier.categories import CATEGORIES, INDEX  # noqa: E402
from classifier.common import load_config, load_split  # noqa: E402
from classifier.model import TxnClassifier, batch, optimisers  # noqa: E402
from classifier.text import model_text  # noqa: E402
from classifier.tracking import mlflow, use_experiment  # noqa: E402


def accuracy(model: TxnClassifier, texts: list[str], labels: list[int]) -> float:
    model.eval()
    with torch.no_grad():
        ids, offsets = batch(texts, model.buckets)
        pred = model(ids, offsets).argmax(dim=1)
    return (pred == torch.tensor(labels)).float().mean().item()


def train(name: str, config: dict) -> Path:
    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    train_rows, val_rows = load_split("train"), load_split("val")
    train_x = [model_text(r["csv_description"]) for r in train_rows]
    train_y = [INDEX[r["category"]] for r in train_rows]
    val_x = [model_text(r["csv_description"]) for r in val_rows]
    val_y = [INDEX[r["category"]] for r in val_rows]

    model = TxnClassifier(config["buckets"], config["dim"], len(CATEGORIES), config["dropout"])
    opts = optimisers(model, config["lr"])
    loss_fn = nn.CrossEntropyLoss()
    hparams = {k: config[k] for k in ("dim", "dropout", "epochs", "batch_size", "lr", "seed")}
    use_experiment("train")
    mlflow.start_run(run_name=name)
    mlflow.log_params({**hparams, "buckets": config["buckets"], "text": model_text.__name__, "train_rows": len(train_x)})

    order = list(range(len(train_x)))
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        random.shuffle(order)
        total = 0.0
        for start in range(0, len(order), config["batch_size"]):
            idx = order[start:start + config["batch_size"]]
            ids, offsets = batch([train_x[i] for i in idx], model.buckets)
            loss = loss_fn(model(ids, offsets), torch.tensor([train_y[i] for i in idx]))
            for opt in opts:
                opt.zero_grad()
            loss.backward()
            for opt in opts:
                opt.step()
            total += loss.item() * len(idx)
        val_acc = accuracy(model, val_x, val_y)
        mlflow.log_metrics({"train_loss": total / len(order), "val_accuracy": val_acc}, step=epoch)
        print(f"epoch {epoch}: train loss {total / len(order):.4f}  val accuracy {val_acc:.3f}")

    path = ROOT / "checkpoints" / f"{name}.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "categories": list(CATEGORIES),
            "buckets": config["buckets"],
            "dim": config["dim"],
            "dropout": config["dropout"],
            "hparams": hparams,
        },
        path,
    )
    mlflow.set_tag("checkpoint", path.relative_to(ROOT).as_posix())
    mlflow.pytorch.log_model(model, name="model", serialization_format="pickle", pip_requirements=["torch"])
    # logged so the model can be registered from the MLflow UI
    mlflow.end_run()
    print(f"saved {path.relative_to(ROOT)}; run '{name}' recorded in MLflow (experiment 'train')")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="base", help="run and checkpoint name")
    args = parser.parse_args()
    train(args.name, load_config())


if __name__ == "__main__":
    main()
