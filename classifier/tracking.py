"""Where runs are recorded: a local MLflow store in the repository folder.

Runs go to mlflow.db (run data) and mlruns/ (artifacts). Browse them with:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

then open http://localhost:5000.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
import mlflow.pytorch  # noqa: E402,F401  (mlflow.pytorch.log_model in train.py)

# The checkpoint is our own model, saved and loaded only here; keep MLflow's
# generic pickle-format warning out of the console.
logging.getLogger("mlflow.pytorch").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"


def use_experiment(name: str) -> None:
    """Point MLflow at the local store and select (or create) an experiment."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT / "mlruns" / name).as_uri())
    mlflow.set_experiment(name)
