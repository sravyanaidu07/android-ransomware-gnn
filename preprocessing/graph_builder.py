
"""
API Call Graph Construction Module.
Builds directed API Call Graphs (NetworkX DiGraph) and formats them
for Graph Neural Networks using memory-efficient sparse matrices.
"""

from typing import Dict, List, Tuple, Any
import networkx as nx
import numpy as np
from scipy import sparse

from preprocessing.api_extractor import APIExtractor
from config import GNN_CONFIG
from utils.helpers import get_logger

logger = get_logger("GraphBuilder")


class APICallGraphBuilder:
    """Construct and manage directed API Call Graphs."""

    def __init__(self):
        self.api_extractor = APIExtractor()

    def build_graph(
        self,
        api_calls: List[str],
        call_edges: List[Tuple[str, str]],
        graph_type: str = "Static Function Call Graph (S-FCG)"
    ) -> nx.DiGraph:

        G = nx.DiGraph(graph_type=graph_type)

        unique_apis = sorted(set(api_calls))

        risk_weights = {
            "CRYPTO": 0.9,
            "FILE_IO": 0.8,
            "DEVICE_ADMIN_LOCK": 0.95,
            "NETWORK_C2": 0.7,
            "PROCESS_EVASION": 0.75,
            "TELEPHONY_SMS": 0.65,
            "SYSTEM_BENIGN": 0.1
        }

        for api in unique_apis:
            category = self.api_extractor.categorize_api(api)
            weight = risk_weights.get(category, 0.1)

            G.add_node(
                api,
                name=api,
                category=category,
                risk_weight=weight,
                is_sensitive=(category != "SYSTEM_BENIGN")
            )

        edge_counts: Dict[Tuple[str, str], int] = {}

        for src, dst in call_edges:
            if src in G and dst in G and src != dst:
                edge_counts[(src, dst)] = (
                    edge_counts.get((src, dst), 0) + 1
                )

        for (src, dst), count in edge_counts.items():
            G.add_edge(src, dst, weight=count, label="calls")

        in_degrees = dict(G.in_degree())
        out_degrees = dict(G.out_degree())
        centralities = nx.degree_centrality(G) if len(G) > 0 else {}

        for node in G.nodes():
            G.nodes[node]["in_degree"] = in_degrees.get(node, 0)
            G.nodes[node]["out_degree"] = out_degrees.get(node, 0)
            G.nodes[node]["centrality"] = round(
                centralities.get(node, 0.0), 4
            )

        logger.info(
            f"Built {graph_type}: {G.number_of_nodes()} nodes, "
            f"{G.number_of_edges()} edges."
        )

        return G

    def compute_graph_statistics(self, G: nx.DiGraph) -> Dict[str, Any]:

        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()

        if n_nodes == 0:
            return {
                "num_nodes": 0,
                "num_edges": 0,
                "density": 0.0,
                "avg_degree": 0.0,
                "num_components": 0,
                "clustering_coefficient": 0.0,
                "is_dag": True,
                "category_distribution": {}
            }

        density = nx.density(G)
        avg_degree = (2.0 * n_edges) / n_nodes

        G_undir = G.to_undirected()
        num_components = nx.number_connected_components(G_undir)
        clustering_coeff = nx.average_clustering(G_undir)
        is_dag = nx.is_directed_acyclic_graph(G)

        cat_counts: Dict[str, int] = {}

        for _, data in G.nodes(data=True):
            cat = data.get("category", "SYSTEM_BENIGN")
            cat_counts[cat] = cat_counts.get(cat, 0) + 1

        return {
            "num_nodes": n_nodes,
            "num_edges": n_edges,
            "density": round(density, 5),
            "avg_degree": round(avg_degree, 3),
            "num_components": num_components,
            "clustering_coefficient": round(clustering_coeff, 4),
            "is_dag": is_dag,
            "category_distribution": cat_counts
        }

    def convert_to_gnn_data(self, G: nx.DiGraph) -> Dict[str, Any]:
        """
        Convert NetworkX graph into GNN data.

        X: Node feature matrix [N, D]
        A_norm: Sparse normalized adjacency matrix [N, N]
        edge_index: Edge pairs [2, E]
        node_list: API signatures in row order
        """

        nodes = list(G.nodes())
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        n_nodes = len(nodes)

        if n_nodes == 0:
            dim = GNN_CONFIG["num_features"]

            return {
                "X": np.zeros((1, dim), dtype=np.float32),
                "A_norm": sparse.eye(
                    1, dtype=np.float32, format="csr"
                ),
                "edge_index": np.zeros((2, 0), dtype=np.int64),
                "node_list": ["empty_node"],
                "num_nodes": 1,
                "num_edges": 0
            }

        # 1. Build node feature matrix
        X = []

        for node in nodes:
            data = G.nodes[node]

            cat_vec = self.api_extractor.get_category_vector(
                data.get("category", "SYSTEM_BENIGN")
            )

            in_deg = float(data.get("in_degree", 0))
            out_deg = float(data.get("out_degree", 0))
            cent = float(data.get("centrality", 0.0))
            is_sens = (
                1.0 if data.get("is_sensitive", False) else 0.0
            )

            features = cat_vec + [
                in_deg,
                out_deg,
                cent,
                is_sens
            ]

            X.append(features)

        X_mat = np.asarray(X, dtype=np.float32)

        # 2. Build sparse adjacency matrix with self-loops
        rows = []
        cols = []

        edges_src = []
        edges_dst = []

        for u, v in G.edges():
            i = node_to_idx[u]
            j = node_to_idx[v]

            # Undirected message passing for GCN
            rows.extend([i, j])
            cols.extend([j, i])

            edges_src.append(i)
            edges_dst.append(j)

        # Add self-loops
        rows.extend(range(n_nodes))
        cols.extend(range(n_nodes))

        values = np.ones(len(rows), dtype=np.float32)

        A_hat = sparse.coo_matrix(
            (values, (rows, cols)),
            shape=(n_nodes, n_nodes),
            dtype=np.float32
        ).tocsr()

        # Remove duplicate entries and keep binary adjacency
        A_hat.sum_duplicates()
        A_hat.data[:] = 1.0

        # 3. Symmetric normalization:
        # A_norm = D^(-1/2) * A_hat * D^(-1/2)
        degrees = np.asarray(
            A_hat.sum(axis=1)
        ).flatten()

        deg_inv_sqrt = np.power(degrees, -0.5)
        deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0.0

        A_norm = A_hat.multiply(
            deg_inv_sqrt[:, np.newaxis]
        )

        A_norm = A_norm.multiply(
            deg_inv_sqrt[np.newaxis, :]
        ).tocsr()

        # 4. Edge index
        edge_index = np.asarray(
            [edges_src, edges_dst],
            dtype=np.int64
        )

        logger.info(
            f"Converted graph to sparse GNN data: "
            f"{n_nodes} nodes, {G.number_of_edges()} edges."
        )

        return {
            "X": X_mat,
            "A_norm": A_norm.astype(np.float32),
            "edge_index": edge_index,
            "node_list": nodes,
            "num_nodes": n_nodes,
            "num_edges": G.number_of_edges()
        }
