"""
API Call Graph Construction Module.
Builds directed API Call Graphs (NetworkX DiGraph) and formats them for Graph Neural Networks.
Computes graph structural metrics, node attributes, edge weights, and normalized Laplacians.
"""

from typing import Dict, List, Tuple, Any, Optional
import networkx as nx
import numpy as np

from preprocessing.api_extractor import APIExtractor
from config import NUM_CATEGORIES, GNN_CONFIG
from utils.helpers import get_logger

logger = get_logger("GraphBuilder")

class APICallGraphBuilder:
    """Constructs and manages directed API Call Graphs from extracted application methods."""

    def __init__(self):
        self.api_extractor = APIExtractor()

    def build_graph(
        self,
        api_calls: List[str],
        call_edges: List[Tuple[str, str]],
        graph_type: str = "Static Function Call Graph (S-FCG)"
    ) -> nx.DiGraph:
        """
        Build a directed NetworkX graph representing caller-to-callee API interactions.
        Assigns category, risk weight, and structural attributes to every node.
        """
        G = nx.DiGraph(graph_type=graph_type)

        # 1. Add all unique API nodes
        unique_apis = sorted(list(set(api_calls)))
        for api in unique_apis:
            category = self.api_extractor.categorize_api(api)
            # Calculate base risk weight for the category
            risk_weights = {
                "CRYPTO": 0.9,
                "FILE_IO": 0.8,
                "DEVICE_ADMIN_LOCK": 0.95,
                "NETWORK_C2": 0.7,
                "PROCESS_EVASION": 0.75,
                "TELEPHONY_SMS": 0.65,
                "SYSTEM_BENIGN": 0.1
            }
            weight = risk_weights.get(category, 0.1)

            G.add_node(
                api,
                name=api,
                category=category,
                risk_weight=weight,
                is_sensitive=(category != "SYSTEM_BENIGN")
            )

        # 2. Add edges with frequency weights
        edge_counts: Dict[Tuple[str, str], int] = {}
        for src, dst in call_edges:
            if src in G and dst in G and src != dst:
                edge_counts[(src, dst)] = edge_counts.get((src, dst), 0) + 1

        for (src, dst), count in edge_counts.items():
            G.add_edge(src, dst, weight=count, label="calls")

        # 3. Compute and annotate structural node metrics
        in_degrees = dict(G.in_degree())
        out_degrees = dict(G.out_degree())
        centralities = nx.degree_centrality(G) if len(G) > 0 else {}

        for node in G.nodes():
            G.nodes[node]["in_degree"] = in_degrees.get(node, 0)
            G.nodes[node]["out_degree"] = out_degrees.get(node, 0)
            G.nodes[node]["centrality"] = round(centralities.get(node, 0.0), 4)

        logger.info(f"Built {graph_type}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        return G

    def compute_graph_statistics(self, G: nx.DiGraph) -> Dict[str, Any]:
        """Compute comprehensive topological metrics of the API graph."""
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
        # Convert to undirected for connected components & clustering
        G_undir = G.to_undirected()
        num_components = nx.number_connected_components(G_undir)
        clustering_coeff = nx.average_clustering(G_undir)
        is_dag = nx.is_directed_acyclic_graph(G)

        # Category breakdown
        cat_counts: Dict[str, int] = {}
        for _, d in G.nodes(data=True):
            cat = d.get("category", "SYSTEM_BENIGN")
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
        Convert a NetworkX DiGraph into tensor/matrix representation for GNN processing:
        - X: Node feature matrix [N, D]
        - A_norm: Symmetric normalized adjacency matrix [N, N] (Kipf & Welling GCN formulation)
        - edge_index: [2, E] edge pairs
        - node_list: mapping from row index to API signature
        """
        nodes = list(G.nodes())
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        n_nodes = len(nodes)

        if n_nodes == 0:
            # Handle empty graph edge case
            dim = GNN_CONFIG["num_features"]
            return {
                "X": np.zeros((1, dim), dtype=np.float32),
                "A_norm": np.eye(1, dtype=np.float32),
                "edge_index": np.zeros((2, 0), dtype=np.int64),
                "node_list": ["empty_node"],
                "num_nodes": 1,
                "num_edges": 0
            }

        # 1. Build Node Feature Matrix X [N, D]
        # Feature vector: [one_hot_category (7), in_degree, out_degree, centrality, is_sensitive]
        X = []
        for node in nodes:
            d = G.nodes[node]
            cat_vec = self.api_extractor.get_category_vector(d.get("category", "SYSTEM_BENIGN"))
            in_deg = float(d.get("in_degree", 0))
            out_deg = float(d.get("out_degree", 0))
            cent = float(d.get("centrality", 0.0))
            is_sens = 1.0 if d.get("is_sensitive", False) else 0.0

            feats = cat_vec + [in_deg, out_deg, cent, is_sens]
            X.append(feats)

        X_mat = np.array(X, dtype=np.float32)

        # 2. Build Adjacency Matrix A with Self-Loops (A_hat = A + I)
        A = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        edges_src = []
        edges_dst = []

        for u, v in G.edges():
            i = node_to_idx[u]
            j = node_to_idx[v]
            A[i, j] = 1.0
            A[j, i] = 1.0 # Undirected message passing for GCN
            edges_src.append(i)
            edges_dst.append(j)

        # Self-loops
        A_hat = A + np.eye(n_nodes, dtype=np.float32)

        # Degree matrix D_hat^(-1/2)
        degrees = np.sum(A_hat, axis=1)
        deg_inv_sqrt = np.power(degrees, -0.5)
        deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0.0
        D_inv_sqrt = np.diag(deg_inv_sqrt)

        # Symmetric normalization: A_norm = D^(-1/2) * A_hat * D^(-1/2)
        A_norm = D_inv_sqrt @ A_hat @ D_inv_sqrt

        edge_index = np.array([edges_src, edges_dst], dtype=np.int64)

        return {
            "X": X_mat,
            "A_norm": A_norm.astype(np.float32),
            "edge_index": edge_index,
            "node_list": nodes,
            "num_nodes": n_nodes,
            "num_edges": G.number_of_edges()
        }
