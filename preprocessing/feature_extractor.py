"""
Feature Engineering Module for Graph-level and Tabular Baseline Models.
Extracts structural graph descriptors, API category distributions, and permission vectors.
"""

from typing import Dict, List, Any
import numpy as np
import networkx as nx

from config import CATEGORY_LIST, API_CATEGORIES
from preprocessing.graph_builder import APICallGraphBuilder

class FeatureExtractor:
    """Extracts fixed-length feature vectors for ML baseline classifiers."""

    def __init__(self):
        self.categories = CATEGORY_LIST

    def extract_tabular_features(self, G: nx.DiGraph, permissions: List[str] = None) -> np.ndarray:
        """
        Extract a comprehensive 24-dimensional feature vector summarizing:
        - 1. Graph structural topology (6 features)
        - 2. API category proportions & counts (7 + 7 = 14 features)
        - 3. Permission indicators (4 high-risk permissions)
        """
        if permissions is None:
            permissions = []

        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()

        if n_nodes == 0:
            return np.zeros(24, dtype=np.float32)

        # 1. Structural features
        density = float(nx.density(G))
        avg_degree = float(2.0 * n_edges / n_nodes)
        G_undir = G.to_undirected()
        num_components = float(nx.number_connected_components(G_undir))
        clustering = float(nx.average_clustering(G_undir))

        in_degrees = [d for _, d in G.in_degree()]
        out_degrees = [d for _, d in G.out_degree()]
        max_in_deg = float(max(in_degrees)) if in_degrees else 0.0
        max_out_deg = float(max(out_degrees)) if out_degrees else 0.0

        structural_feats = [
            float(n_nodes),
            float(n_edges),
            density,
            avg_degree,
            clustering,
            num_components
        ]

        # 2. Category Counts & Proportions
        cat_counts = {cat: 0 for cat in self.categories}
        for _, d in G.nodes(data=True):
            cat = d.get("category", "SYSTEM_BENIGN")
            if cat in cat_counts:
                cat_counts[cat] += 1

        counts_list = [float(cat_counts[cat]) for cat in self.categories]
        proportions_list = [float(cat_counts[cat] / n_nodes) for cat in self.categories]

        # 3. High-Risk Permissions (Binary flags)
        perm_str = " ".join(permissions).upper()
        has_admin = 1.0 if ("DEVICE_ADMIN" in perm_str or "BIND_DEVICE_ADMIN" in perm_str) else 0.0
        has_storage = 1.0 if ("WRITE_EXTERNAL_STORAGE" in perm_str or "MANAGE_EXTERNAL_STORAGE" in perm_str) else 0.0
        has_overlay = 1.0 if ("SYSTEM_ALERT_WINDOW" in perm_str or "ACTION_MANAGE_OVERLAY_PERMISSION" in perm_str) else 0.0
        has_boot = 1.0 if ("RECEIVE_BOOT_COMPLETED" in perm_str) else 0.0

        permission_feats = [has_admin, has_storage, has_overlay, has_boot]

        vector = structural_feats + counts_list + proportions_list + permission_feats
        return np.array(vector, dtype=np.float32)

    @staticmethod
    def get_feature_names() -> List[str]:
        """Names of extracted tabular features."""
        struct_names = ["num_nodes", "num_edges", "density", "avg_degree", "clustering_coeff", "num_components"]
        count_names = [f"count_{cat.lower()}" for cat in CATEGORY_LIST]
        prop_names = [f"ratio_{cat.lower()}" for cat in CATEGORY_LIST]
        perm_names = ["perm_device_admin", "perm_write_storage", "perm_system_overlay", "perm_boot_completed"]
        return struct_names + count_names + prop_names + perm_names
