"""
Unit Tests for Graph Neural Network Architecture and Checkpointing.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import numpy as np
from models.gnn_model import GraphNeuralNetwork
from config import NUM_CLASSES

def test_gnn_forward_pass():
    gnn = GraphNeuralNetwork(in_features=11, hidden_dim=32, num_classes=NUM_CLASSES, num_layers=2)
    N = 5
    X = np.random.randn(N, 11).astype(np.float32)
    A_norm = np.eye(N, dtype=np.float32)

    probs, cache = gnn.forward_graph(X, A_norm)
    assert probs.shape == (NUM_CLASSES,)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-5)
    assert "h_jk" in cache
    # Jumping knowledge dimension = 2 layers * 32 * 2 (mean+max) = 128
    assert cache["h_jk"].shape == (128,)

def test_gnn_predict():
    gnn = GraphNeuralNetwork(in_features=11, hidden_dim=32, num_classes=NUM_CLASSES, num_layers=2)
    N = 4
    graph_data = {
        "X": np.random.randn(N, 11).astype(np.float32),
        "A_norm": np.eye(N, dtype=np.float32)
    }
    result = gnn.predict(graph_data)
    assert "predicted_class" in result
    assert "confidence" in result
    assert "risk_level" in result
    assert "marketplace_recommendation" in result

def test_gnn_save_and_load(tmp_path):
    gnn = GraphNeuralNetwork(in_features=11, hidden_dim=32, num_classes=NUM_CLASSES, num_layers=2)
    save_file = tmp_path / "test_gnn.pkl"
    gnn.save(str(save_file))
    assert save_file.exists()

    loaded_gnn = GraphNeuralNetwork.load(str(save_file))
    assert loaded_gnn.hidden_dim == gnn.hidden_dim
    assert loaded_gnn.num_layers == gnn.num_layers
    assert np.allclose(loaded_gnn.W_fc1, gnn.W_fc1)
