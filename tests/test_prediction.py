"""
Integration Tests for End-to-End Prediction and Explainability Pipeline.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from preprocessing.graph_builder import APICallGraphBuilder
from models.gnn_model import GraphNeuralNetwork
from explainability.graph_explainer import GraphExplainer
from config import SAVED_MODELS_DIR

def test_end_to_end_pipeline():
    # 1. Simulate extracted APIs for a ransomware application
    apis = [
        "android.app.Service.onStartCommand",
        "android.os.Environment.getExternalStorageDirectory",
        "javax.crypto.Cipher",
        "java.io.FileOutputStream",
        "java.io.File.delete",
        "android.app.admin.DevicePolicyManager.lockNow"
    ]
    edges = [
        ("android.app.Service.onStartCommand", "javax.crypto.Cipher"),
        ("javax.crypto.Cipher", "java.io.FileOutputStream"),
        ("java.io.FileOutputStream", "java.io.File.delete"),
        ("android.app.Service.onStartCommand", "android.app.admin.DevicePolicyManager.lockNow")
    ]

    # 2. Build Call Graph
    builder = APICallGraphBuilder()
    G = builder.build_graph(apis, edges)
    gnn_data = builder.convert_to_gnn_data(G)

    # 3. Load trained GNN model
    model_path = SAVED_MODELS_DIR / "gnn_model.pkl"
    assert model_path.exists(), "Trained GNN model checkpoint must exist"
    model = GraphNeuralNetwork.load(str(model_path))

    # 4. Predict
    prediction = model.predict(gnn_data)
    assert prediction["predicted_class"] in ["Benign", "Ransomware", "Other_Malware"]
    assert 0.0 <= prediction["confidence"] <= 1.0

    # 5. Explain
    explainer = GraphExplainer(model, steps=10)
    explanation = explainer.explain_prediction(G, gnn_data)

    assert "target_class" in explanation
    assert "top_influential_nodes" in explanation
    assert "top_influential_edges" in explanation
    assert "explanation_narrative" in explanation
    assert len(explanation["top_influential_nodes"]) > 0
