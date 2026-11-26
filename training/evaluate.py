"""
Standalone Evaluation and Metrics Generator Module.
Loads saved models, runs test inference, and generates detailed evaluation reports.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, Any
import pandas as pd
import numpy as np

from config import SAVED_MODELS_DIR, EVAL_RESULTS_DIR, CLASSES
from models.gnn_model import GraphNeuralNetwork
from models.baseline_models import BaselineSuite
from training.dataset_loader import DatasetLoader
from training.train import evaluate_predictions
from utils.helpers import get_logger, load_json, save_json

logger = get_logger("Evaluator")

def run_evaluation() -> Dict[str, Any]:
    """Run full evaluation on the test set using saved model weights."""
    gnn_path = SAVED_MODELS_DIR / "gnn_model.pkl"
    baselines_path = SAVED_MODELS_DIR / "baseline_models.pkl"

    if not gnn_path.exists() or not baselines_path.exists():
        logger.warning("Saved model checkpoints not found. Running training pipeline first...")
        from training.train import run_training_pipeline
        return run_training_pipeline()

    gnn = GraphNeuralNetwork.load(str(gnn_path))
    baselines = BaselineSuite.load(str(baselines_path))

    loader = DatasetLoader()
    samples = loader.load_dataset()
    graph_list, X_tab, y, _ = loader.prepare_graph_and_tabular_data(samples)
    splits = loader.get_train_val_test_splits(graph_list, X_tab, y)

    test_graphs = splits["test"]["graphs"]
    X_test_tab = splits["test"]["X_tab"]
    test_y = splits["test"]["y"]

    # GNN Test
    gnn_preds = [gnn.predict(g)["predicted_index"] for g in test_graphs]
    gnn_eval = evaluate_predictions(test_y, np.array(gnn_preds))

    # Baseline Test
    baseline_preds = baselines.predict(X_test_tab)
    eval_results = {
        "GNN_JumpingKnowledge": gnn_eval
    }
    for name, res in baseline_preds.items():
        eval_results[name] = evaluate_predictions(test_y, res["predictions"])

    return eval_results

if __name__ == "__main__":
    results = run_evaluation()
    print("Evaluation completed successfully.")
