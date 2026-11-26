"""
Unit Tests for API Call Graph Builder and Structural Metrics.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import networkx as nx
from preprocessing.graph_builder import APICallGraphBuilder

def test_build_graph():
    builder = APICallGraphBuilder()
    apis = [
        "android.app.Activity.onCreate",
        "javax.crypto.Cipher",
        "java.io.FileOutputStream"
    ]
    edges = [
        ("android.app.Activity.onCreate", "javax.crypto.Cipher"),
        ("javax.crypto.Cipher", "java.io.FileOutputStream")
    ]

    G = builder.build_graph(apis, edges)
    assert G.number_of_nodes() == 3
    assert G.number_of_edges() == 2
    assert "javax.crypto.Cipher" in G

    # Check node attributes
    d = G.nodes["javax.crypto.Cipher"]
    assert d["category"] == "CRYPTO"
    assert d["in_degree"] == 1
    assert d["out_degree"] == 1

def test_convert_to_gnn_data():
    builder = APICallGraphBuilder()
    apis = [
        "android.app.Activity.onCreate",
        "javax.crypto.Cipher"
    ]
    edges = [("android.app.Activity.onCreate", "javax.crypto.Cipher")]
    G = builder.build_graph(apis, edges)

    gnn_data = builder.convert_to_gnn_data(G)
    assert "X" in gnn_data
    assert "A_norm" in gnn_data
    assert "node_list" in gnn_data
    assert gnn_data["X"].shape[0] == 2
    assert gnn_data["A_norm"].shape == (2, 2)
