
"""
Explainable AI (XAI) Module for Graph Neural Networks.

Uses sparse edge masks to identify important API nodes, critical call
edges, and suspicious subgraphs without allocating dense N x N matrices.
"""

from typing import Dict, List, Any, Optional

import numpy as np
import networkx as nx
from scipy import sparse

from config import CLASSES, MITRE_MAPPING
from models.gnn_model import GraphNeuralNetwork
from utils.helpers import get_logger

logger = get_logger("GraphExplainer")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (
        1.0 + np.exp(-np.clip(x, -15.0, 15.0))
    )


class GraphExplainer:
    """
    Explainability engine that identifies influential graph edges
    and nodes responsible for a GNN prediction.

    Uses sparse CSR matrices to reduce memory consumption.
    """

    def __init__(
        self,
        model: GraphNeuralNetwork,
        steps: int = 30,
        lr: float = 0.05
    ):
        self.model = model
        self.steps = steps
        self.lr = lr

    def explain_prediction(
        self,
        G: nx.DiGraph,
        graph_data: Dict[str, Any],
        target_class_idx: Optional[int] = None
    ) -> Dict[str, Any]:

        X = graph_data["X"]
        A_norm = graph_data["A_norm"]
        node_list = graph_data["node_list"]

        N = X.shape[0]

        baseline_probs, _ = self.model.forward_graph(
            X, A_norm
        )

        if target_class_idx is None:
            target_class_idx = int(
                np.argmax(baseline_probs)
            )

        target_class_name = CLASSES[target_class_idx]

        if N <= 1:
            return {
                "target_class": target_class_name,
                "target_probability": round(
                    float(baseline_probs[target_class_idx]), 4
                ),
                "important_nodes": [],
                "important_edges": [],
                "top_influential_nodes": [],
                "top_influential_edges": [],
                "mitre_techniques": [],
                "mitre_attck_mappings": [],
                "explanation_text": (
                    "Graph contains insufficient nodes "
                    "for structural attribution."
                ),
                "explanation_narrative": (
                    "Graph contains insufficient nodes "
                    "for structural attribution."
                )
            }

        # Convert adjacency to sparse CSR format.
        A_csr = sparse.csr_matrix(
            A_norm, dtype=np.float32
        )

        A_csr.eliminate_zeros()

        # Keep only positive adjacency entries, matching
        # the original implementation's edge template.
        A_csr.data = (
            A_csr.data > 0
        ).astype(np.float32)

        A_csr.eliminate_zeros()

        # Each stored value represents one existing edge.
        nnz = A_csr.nnz

        if nnz == 0:
            return {
                "target_class": target_class_name,
                "target_probability": round(
                    float(baseline_probs[target_class_idx]), 4
                ),
                "important_nodes": [],
                "important_edges": [],
                "top_influential_nodes": [],
                "top_influential_edges": [],
                "mitre_techniques": [],
                "mitre_attck_mappings": [],
                "explanation_text": (
                    "No graph edges were available for attribution."
                ),
                "explanation_narrative": (
                    "No graph edges were available for attribution."
                )
            }

        # Sparse edge mask parameters.
        M_logits = np.ones(nnz, dtype=np.float32)

        # Build edge coordinate information.
        rows = np.repeat(
            np.arange(N),
            np.diff(A_csr.indptr)
        )

        cols = A_csr.indices

        # Optimize only edges among the first 15 nodes,
        # preserving the original numerical-gradient strategy.
        selected_edges = []

        for edge_idx, (i, j) in enumerate(zip(rows, cols)):
            if (
                i < min(N, 15)
                and j < min(N, 15)
                and i != j
            ):
                selected_edges.append(edge_idx)

        selected_edges = np.asarray(
            selected_edges, dtype=np.int64
        )

        # Create sparse mask using the adjacency structure.
        def create_sparse_mask(mask_values):

            return sparse.csr_matrix(
                (
                    mask_values.astype(np.float32),
                    A_csr.indices.copy(),
                    A_csr.indptr.copy()
                ),
                shape=A_csr.shape
            )

        # Optimize edge importance.
        for step in range(self.steps):

            mask_values = sigmoid(M_logits)

            edge_mask = create_sparse_mask(
                mask_values
            )

            probs, _ = self.model.forward_graph(
                X,
                A_csr,
                edge_mask=edge_mask
            )

            p_target = probs[target_class_idx]

            grad_M = np.zeros_like(M_logits)

            delta = 0.05

            # Numerical gradient only for selected real edges.
            for edge_idx in selected_edges:

                perturbed_values = mask_values.copy()

                perturbed_values[edge_idx] = np.clip(
                    perturbed_values[edge_idx] + delta,
                    0.0,
                    1.0
                )

                perturbed_mask = create_sparse_mask(
                    perturbed_values
                )

                p_pert, _ = self.model.forward_graph(
                    X,
                    A_csr,
                    edge_mask=perturbed_mask
                )

                grad_M[edge_idx] = (
                    p_pert[target_class_idx] - p_target
                ) / delta

            # Gradient ascent with sparsity regularization.
            sparsity_reg = 0.01 * mask_values

            M_logits += self.lr * (
                grad_M - sparsity_reg
            )

        # Final sparse edge importance mask.
        final_values = sigmoid(M_logits)

        final_mask = create_sparse_mask(
            final_values
        )

        # Map graph nodes to matrix indices.
        node_to_idx = {
            node: idx
            for idx, node in enumerate(node_list)
        }

        # Map sparse matrix coordinates to stored data positions.
        edge_to_data_idx = {}

        for i in range(N):
            start = A_csr.indptr[i]
            end = A_csr.indptr[i + 1]

            for data_idx in range(start, end):
                j = A_csr.indices[data_idx]
                edge_to_data_idx[(i, j)] = data_idx

        # Extract important graph edges.
        important_edges = []

        for u, v in G.edges():

            if u not in node_to_idx or v not in node_to_idx:
                continue

            i = node_to_idx[u]
            j = node_to_idx[v]

            data_idx = edge_to_data_idx.get((i, j))

            if data_idx is None:
                continue

            score = float(final_values[data_idx])

            important_edges.append({
                "source": u,
                "target": v,
                "importance_score": round(score, 4)
            })

        important_edges = sorted(
            important_edges,
            key=lambda x: x["importance_score"],
            reverse=True
        )[:10]

        # Calculate node importance using sparse row and column sums.
        node_scores: Dict[str, float] = {}

        for node, idx in node_to_idx.items():

            node_data = G.nodes[node]

            base_risk = float(
                node_data.get("risk_weight", 0.1)
            )

            outgoing_score = float(
                final_mask.getrow(idx).sum()
            )

            incoming_score = float(
                final_mask.getcol(idx).sum()
            )

            incident_score = (
                outgoing_score + incoming_score
            )

            node_scores[node] = round(
                incident_score * 0.6 + base_risk * 0.4,
                4
            )

        top_nodes = sorted(
            [
                {
                    "api": node,
                    "importance_score": score,
                    "category": G.nodes[node].get(
                        "category", "SYSTEM_BENIGN"
                    )
                }
                for node, score in node_scores.items()
            ],
            key=lambda x: x["importance_score"],
            reverse=True
        )[:8]

        # Map suspicious categories to MITRE ATT&CK.
        detected_categories = set(
            item["category"]
            for item in top_nodes
            if item["category"] != "SYSTEM_BENIGN"
        )

        mitre_list = []

        for category in detected_categories:

            if category in MITRE_MAPPING:
                mitre_list.append(
                    MITRE_MAPPING[category]
                )

        # Generate human-readable explanation.
        narrative = self._generate_narrative(
            target_class_name,
            top_nodes,
            important_edges,
            mitre_list
        )

        return {
            "target_class": target_class_name,
            "target_probability": round(
                float(baseline_probs[target_class_idx]), 4
            ),
            "top_influential_nodes": top_nodes,
            "top_influential_edges": important_edges,
            "mitre_attck_mappings": mitre_list,
            "explanation_narrative": narrative
        }

    def _generate_narrative(
        self,
        predicted_class: str,
        top_nodes: List[Dict[str, Any]],
        top_edges: List[Dict[str, Any]],
        mitre_list: List[Dict[str, Any]]
    ) -> str:

        """Generate a structured security explanation."""

        if predicted_class == "Benign":

            return (
                "The application was classified as BENIGN. "
                "The API Call Graph exhibits standard Android "
                "application lifecycle behavior and framework "
                "services. No suspicious behavioral patterns "
                "were identified by the GNN model."
            )

        elif predicted_class == "Ransomware":

            top_apis_str = ", ".join([
                f"`{node['api'].split('.')[-1]}` "
                f"({node['category']})"
                for node in top_nodes[:4]
            ])

            edge_str = ""

            if top_edges:

                first_edge = top_edges[0]

                source_name = (
                    first_edge["source"].split(".")[-1]
                )

                target_name = (
                    first_edge["target"].split(".")[-1]
                )

                edge_str = (
                    "The highest-ranked call edge connects "
                    f"`{source_name}` to `{target_name}`."
                )

            mitre_str = " ".join([
                (
                    f"Technique {item.get('technique_id', 'Unknown')} "
                    f"({item.get('technique_name', 'Unknown')}): "
                    f"{item.get('description', '')}"
                )
                for item in mitre_list[:2]
            ])

            return (
                "The application was classified as RANSOMWARE "
                "by the graph-based model. "
                f"Important API nodes include: {top_apis_str}. "
                f"{edge_str} "
                f"MITRE ATT&CK attribution: {mitre_str}"
            )

        else:

            return (
                "The application was classified as OTHER MALWARE. "
                "The GNN model identified suspicious API behavior "
                "that may be associated with malicious activity. "
                "However, the detected patterns did not establish "
                "the specific ransomware classification."
            )
