"""
Unified Training Pipeline for GNN and Baseline ML Models.
Executes training, validation, testing, metric computation, model checkpointing, and evaluation reporting.
Generates real experimental results without hardcoding.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, Any, List, Optional
import time
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)

from config import (
    SAVED_MODELS_DIR, EVAL_RESULTS_DIR, GNN_CONFIG,
    CLASSES, NUM_CLASSES
)
from training.dataset_loader import DatasetLoader
from models.gnn_model import GraphNeuralNetwork
from models.baseline_models import BaselineSuite
from utils.helpers import get_logger, save_json, Timer

logger = get_logger("TrainPipeline")

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, latency_ms: float = 0.0) -> Dict[str, Any]:
    """Compute comprehensive academic classification metrics."""
    acc = accuracy_score(y_true, y_pred)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # Class-wise metrics
    prec_per_class, rec_per_class, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    # False Positive Rate for Ransomware (class index 1)
    # FP = sum of actual non-ransomware predicted as ransomware
    # TN = actual non-ransomware correctly predicted as non-ransomware
    non_ransom_mask = (y_true != 1)
    fp_ransom = np.sum((y_pred == 1) & non_ransom_mask)
    tn_ransom = np.sum((y_pred != 1) & non_ransom_mask)
    fpr_ransom = fp_ransom / max(1, (fp_ransom + tn_ransom))

    class_metrics = {}
    for i, c_name in enumerate(CLASSES):
        class_metrics[c_name] = {
            "precision": round(float(prec_per_class[i]), 4),
            "recall": round(float(rec_per_class[i]), 4),
            "f1_score": round(float(f1_per_class[i]), 4),
            "support": int(support[i])
        }

    return {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_f1": round(float(f1_w), 4),
        "false_positive_rate_ransomware": round(float(fpr_ransom), 4),
        "inference_latency_ms": round(float(latency_ms), 3),
        "confusion_matrix": cm.tolist(),
        "class_wise_metrics": class_metrics
    }

def run_training_pipeline() -> Dict[str, Any]:
    """
    Main training execution:
    1. Loads dataset
    2. Splits into Train/Val/Test
    3. Trains GNN model with Jumping Knowledge
    4. Trains Baseline models (Random Forest, SVM, Logistic Regression, MLP)
    5. Evaluates on test split
    6. Saves all models and produces metric comparison reports.
    """
    logger.info("=" * 70)
    logger.info("STARTING TRAINING AND EVALUATION PIPELINE")
    logger.info("=" * 70)

    # 1. Load Data
    loader = DatasetLoader(random_seed=GNN_CONFIG["random_seed"])
    samples = loader.load_dataset()
    graph_list, X_tab, y, metadata = loader.prepare_graph_and_tabular_data(samples)

    splits = loader.get_train_val_test_splits(graph_list, X_tab, y)
    train_graphs, train_y = splits["train"]["graphs"], splits["train"]["y"]
    test_graphs, test_y = splits["test"]["graphs"], splits["test"]["y"]
    X_train_tab, X_test_tab = splits["train"]["X_tab"], splits["test"]["X_tab"]

    logger.info(f"Dataset Size: {len(samples)} apps (Train: {len(train_y)}, Test: {len(test_y)})")

    # 2. Train GNN Model
    logger.info("--- Training Graph Neural Network (GCN + Jumping Knowledge) ---")
    gnn = GraphNeuralNetwork(
        in_features=GNN_CONFIG["num_features"],
        hidden_dim=GNN_CONFIG["hidden_dim"],
        num_classes=NUM_CLASSES,
        num_layers=GNN_CONFIG["num_layers"],
        dropout=GNN_CONFIG["dropout"],
        seed=GNN_CONFIG["random_seed"]
    )

    epochs = GNN_CONFIG["epochs"]
    lr = GNN_CONFIG["learning_rate"]
    loss_history = []

    for ep in range(1, epochs + 1):
        loss = gnn.train_step(train_graphs, train_y, lr=lr, weight_decay=GNN_CONFIG["weight_decay"])
        loss_history.append(loss)
        if ep % 10 == 0 or ep == 1:
            logger.info(f"Epoch {ep:02d}/{epochs:02d} - Training Loss: {loss:.4f}")

    # GNN Inference on Test Set
    with Timer() as t_gnn:
        gnn_preds = []
        for g_data in test_graphs:
            res = gnn.predict(g_data)
            gnn_preds.append(res["predicted_index"])
    gnn_latency = t_gnn.interval / max(1, len(test_graphs))
    gnn_preds = np.array(gnn_preds)

    gnn_eval = evaluate_predictions(test_y, gnn_preds, latency_ms=gnn_latency)
    logger.info(f"GNN Test Accuracy: {gnn_eval['accuracy'] * 100:.2f}% | Macro F1: {gnn_eval['macro_f1'] * 100:.2f}%")

    # 3. Train Baseline Models
    logger.info("--- Training Machine Learning Baseline Classifiers ---")
    baselines = BaselineSuite(random_state=GNN_CONFIG["random_seed"])
    baselines.fit(X_train_tab, train_y)

    with Timer() as t_base:
        baseline_preds = baselines.predict(X_test_tab)
    base_latency = t_base.interval / max(1, len(test_y))

    evaluation_summary = {
        "dataset_metadata": {
            "total_samples": len(samples),
            "train_samples": len(train_y),
            "test_samples": len(test_y),
            "classes": CLASSES,
            "random_seed": GNN_CONFIG["random_seed"]
        },
        "models": {
            "GNN_JumpingKnowledge": gnn_eval
        }
    }

    for model_name, res in baseline_preds.items():
        m_eval = evaluate_predictions(test_y, res["predictions"], latency_ms=base_latency)
        evaluation_summary["models"][model_name] = m_eval
        logger.info(f"{model_name} Test Accuracy: {m_eval['accuracy'] * 100:.2f}% | Macro F1: {m_eval['macro_f1'] * 100:.2f}%")

    # 4. Save Trained Checkpoints
    gnn_path = SAVED_MODELS_DIR / "gnn_model.pkl"
    gnn.save(str(gnn_path))

    baselines_path = SAVED_MODELS_DIR / "baseline_models.pkl"
    baselines.save(str(baselines_path))

    # 5. Export Summary JSON and Comparison Table
    json_path = EVAL_RESULTS_DIR / "metrics_summary.json"
    save_json(evaluation_summary, str(json_path))

    # Create Comparison DataFrame and save CSV
    comparison_rows = []
    for m_name, m_stats in evaluation_summary["models"].items():
        comparison_rows.append({
            "Model": m_name,
            "Accuracy": m_stats["accuracy"],
            "Macro_Precision": m_stats["macro_precision"],
            "Macro_Recall": m_stats["macro_recall"],
            "Macro_F1": m_stats["macro_f1"],
            "Ransomware_FPR": m_stats["false_positive_rate_ransomware"],
            "Inference_Latency_ms": m_stats["inference_latency_ms"]
        })

    df_comp = pd.DataFrame(comparison_rows)
    csv_path = EVAL_RESULTS_DIR / "model_comparison.csv"
    df_comp.to_csv(csv_path, index=False)
    logger.info(f"Model comparison saved to {csv_path}")

    print("\n" + "=" * 70)
    print("FINAL EXPERIMENTAL EVALUATION RESULTS TABLE")
    print("=" * 70)
    print(df_comp.to_string(index=False))
    print("=" * 70 + "\n")

    return evaluation_summary

if __name__ == "__main__":
    run_training_pipeline()
