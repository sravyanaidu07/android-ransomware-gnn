
"""
Graph Neural Network (GNN) Architecture with Jumping Knowledge (JK-Net)
for Android Malware Classification.

Supports SciPy sparse adjacency matrices to avoid large dense N x N
memory allocations.
"""

import pickle
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from scipy import sparse

from config import GNN_CONFIG, NUM_CLASSES, CLASSES
from utils.helpers import get_logger

logger = get_logger("GNNModel")


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


def apply_edge_mask(A_norm, edge_mask=None):
    """
    Apply an optional edge mask without converting a sparse adjacency
    matrix into a dense N x N matrix.
    """

    if edge_mask is None:
        return A_norm

    if sparse.issparse(A_norm):
        A_csr = A_norm.tocsr().astype(np.float32)

        if sparse.issparse(edge_mask):
            return A_csr.multiply(edge_mask).tocsr()

        mask = np.asarray(edge_mask)

        if mask.shape != A_csr.shape:
            raise ValueError(
                f"Edge mask shape {mask.shape} does not match "
                f"adjacency shape {A_csr.shape}"
            )

        rows = np.repeat(
            np.arange(A_csr.shape[0]),
            np.diff(A_csr.indptr)
        )

        mask_values = mask[rows, A_csr.indices]

        A_active = sparse.csr_matrix(
            (
                A_csr.data * mask_values,
                A_csr.indices.copy(),
                A_csr.indptr.copy()
            ),
            shape=A_csr.shape
        )

        return A_active

    if sparse.issparse(edge_mask):
        return sparse.csr_matrix(A_norm).multiply(edge_mask).tocsr()

    return np.asarray(A_norm) * np.asarray(edge_mask)


class GNNLayer:
    """Graph Convolutional Network layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.RandomState
    ):
        limit = np.sqrt(6.0 / (in_features + out_features))

        self.W = rng.uniform(
            -limit, limit, (in_features, out_features)
        ).astype(np.float32)

        self.b = np.zeros(out_features, dtype=np.float32)

        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)

    def forward(
        self,
        A_norm,
        H: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:

        H_agg = A_norm @ H
        Z = H_agg @ self.W + self.b
        H_out = relu(Z)

        return Z, H_out


class GraphNeuralNetwork:
    """
    GNN classifier with Jumping Knowledge readout.

    Classes:
    Benign, Ransomware, Other Malware.
    """

    def __init__(
        self,
        in_features: int = GNN_CONFIG["num_features"],
        hidden_dim: int = GNN_CONFIG["hidden_dim"],
        num_classes: int = NUM_CLASSES,
        num_layers: int = GNN_CONFIG["num_layers"],
        dropout: float = GNN_CONFIG["dropout"],
        seed: int = GNN_CONFIG["random_seed"]
    ):

        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.dropout = dropout
        self.seed = seed

        self.rng = np.random.RandomState(seed)

        self.layers: List[GNNLayer] = []

        dim_in = in_features

        for _ in range(num_layers):
            self.layers.append(
                GNNLayer(dim_in, hidden_dim, self.rng)
            )
            dim_in = hidden_dim

        self.jk_dim = num_layers * hidden_dim * 2

        cls_hidden = 32

        lim1 = np.sqrt(6.0 / (self.jk_dim + cls_hidden))

        self.W_fc1 = self.rng.uniform(
            -lim1, lim1, (self.jk_dim, cls_hidden)
        ).astype(np.float32)

        self.b_fc1 = np.zeros(cls_hidden, dtype=np.float32)

        lim2 = np.sqrt(6.0 / (cls_hidden + num_classes))

        self.W_fc2 = self.rng.uniform(
            -lim2, lim2, (cls_hidden, num_classes)
        ).astype(np.float32)

        self.b_fc2 = np.zeros(num_classes, dtype=np.float32)

        self.mW_fc1 = np.zeros_like(self.W_fc1)
        self.vW_fc1 = np.zeros_like(self.W_fc1)
        self.mb_fc1 = np.zeros_like(self.b_fc1)
        self.vb_fc1 = np.zeros_like(self.b_fc1)

        self.mW_fc2 = np.zeros_like(self.W_fc2)
        self.vW_fc2 = np.zeros_like(self.W_fc2)
        self.mb_fc2 = np.zeros_like(self.b_fc2)
        self.vb_fc2 = np.zeros_like(self.b_fc2)

        self.t = 0
        self.is_trained = False

        logger.info(
            f"Initialized GNN with {num_layers} layers "
            f"and JK dimension {self.jk_dim}."
        )

    def forward_graph(
        self,
        X: np.ndarray,
        A_norm,
        edge_mask: Optional[Any] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Forward pass for a single graph.

        X: node feature matrix [N, in_features]
        A_norm: dense or sparse adjacency matrix [N, N]
        edge_mask: optional edge weighting mask
        """

        if X.ndim != 2:
            raise ValueError("X must be a 2-dimensional feature matrix.")

        if X.shape[0] == 0:
            raise ValueError("Graph contains no nodes.")

        if A_norm.shape != (X.shape[0], X.shape[0]):
            raise ValueError(
                "Adjacency matrix dimensions do not match node features."
            )

        A_active = apply_edge_mask(A_norm, edge_mask)

        H = X.astype(np.float32, copy=False)

        layer_outputs = []

        cache = {
            "X": X,
            "A_active": A_active,
            "Zs": [],
            "Hs": [H]
        }

        for layer in self.layers:
            Z, H = layer.forward(A_active, H)

            cache["Zs"].append(Z)
            cache["Hs"].append(H)

            layer_outputs.append(H)

        pooled_components = []

        for H_l in layer_outputs:
            mean_pool = np.mean(H_l, axis=0)
            max_pool = np.max(H_l, axis=0)

            pooled_components.extend([
                mean_pool,
                max_pool
            ])

        h_jk = np.concatenate(
            pooled_components, axis=0
        ).astype(np.float32)

        cache["h_jk"] = h_jk

        z1 = h_jk @ self.W_fc1 + self.b_fc1
        a1 = relu(z1)

        cache["z1"] = z1
        cache["a1"] = a1

        logits = a1 @ self.W_fc2 + self.b_fc2

        probs = softmax(logits)

        cache["probs"] = probs

        return probs, cache

    def train_step(
        self,
        graph_data_list: List[Dict[str, Any]],
        labels: List[int],
        lr: float = 0.005,
        weight_decay: float = 1e-4
    ) -> float:
        """
        Perform one training step using Adam optimization.
        """

        n_samples = len(graph_data_list)

        if n_samples == 0:
            raise ValueError("Cannot train with an empty dataset.")

        if len(labels) != n_samples:
            raise ValueError(
                "Number of labels must match number of graphs."
            )

        self.t += 1
        total_loss = 0.0

        grad_W_fc2 = np.zeros_like(self.W_fc2)
        grad_b_fc2 = np.zeros_like(self.b_fc2)

        grad_W_fc1 = np.zeros_like(self.W_fc1)
        grad_b_fc1 = np.zeros_like(self.b_fc1)

        grad_layer_Ws = [
            np.zeros_like(layer.W) for layer in self.layers
        ]

        grad_layer_bs = [
            np.zeros_like(layer.b) for layer in self.layers
        ]

        for data, y_true in zip(graph_data_list, labels):

            if not 0 <= int(y_true) < self.num_classes:
                raise ValueError(f"Invalid class label: {y_true}")

            X = data["X"]
            A_norm = data["A_norm"]

            probs, cache = self.forward_graph(X, A_norm)

            eps = 1e-9
            loss = -np.log(probs[int(y_true)] + eps)

            total_loss += loss

            d_logits = probs.copy()
            d_logits[int(y_true)] -= 1.0

            grad_W_fc2 += np.outer(
                cache["a1"], d_logits
            )

            grad_b_fc2 += d_logits

            d_a1 = d_logits @ self.W_fc2.T
            d_z1 = d_a1 * relu_grad(cache["z1"])

            grad_W_fc1 += np.outer(
                cache["h_jk"], d_z1
            )

            grad_b_fc1 += d_z1

            d_h_jk = d_z1 @ self.W_fc1.T

            idx_offset = 0

            for l_idx, layer in enumerate(self.layers):

                dim_h = self.hidden_dim

                d_mean = d_h_jk[
                    idx_offset:idx_offset + dim_h
                ]

                d_max = d_h_jk[
                    idx_offset + dim_h:idx_offset + 2 * dim_h
                ]

                idx_offset += 2 * dim_h

                H_l = cache["Hs"][l_idx + 1]
                N = H_l.shape[0]

                dH_mean = np.repeat(
                    d_mean[np.newaxis, :] / max(N, 1),
                    N,
                    axis=0
                )

                dH_max = np.zeros_like(H_l)

                max_indices = np.argmax(H_l, axis=0)

                for feat_col, max_row in enumerate(max_indices):
                    dH_max[max_row, feat_col] += d_max[feat_col]

                dH_total = dH_mean + dH_max

                dZ = dH_total * relu_grad(
                    cache["Zs"][l_idx]
                )

                H_prev = cache["Hs"][l_idx]
                A_active = cache["A_active"]

                H_agg = A_active @ H_prev

                grad_layer_Ws[l_idx] += H_agg.T @ dZ

                grad_layer_bs[l_idx] += np.sum(
                    dZ, axis=0
                )

        grad_W_fc2 = (
            grad_W_fc2 / n_samples
        ) + weight_decay * self.W_fc2

        grad_b_fc2 /= n_samples

        grad_W_fc1 = (
            grad_W_fc1 / n_samples
        ) + weight_decay * self.W_fc1

        grad_b_fc1 /= n_samples

        for i in range(len(self.layers)):

            grad_layer_Ws[i] = (
                grad_layer_Ws[i] / n_samples
            ) + weight_decay * self.layers[i].W

            grad_layer_bs[i] /= n_samples

        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        t = self.t

        def update_param(param, grad, m, v):

            m[:] = beta1 * m + (1.0 - beta1) * grad

            v[:] = beta2 * v + (1.0 - beta2) * (grad ** 2)

            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)

            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        update_param(
            self.W_fc2, grad_W_fc2,
            self.mW_fc2, self.vW_fc2
        )

        update_param(
            self.b_fc2, grad_b_fc2,
            self.mb_fc2, self.vb_fc2
        )

        update_param(
            self.W_fc1, grad_W_fc1,
            self.mW_fc1, self.vW_fc1
        )

        update_param(
            self.b_fc1, grad_b_fc1,
            self.mb_fc1, self.vb_fc1
        )

        for i, layer in enumerate(self.layers):

            update_param(
                layer.W, grad_layer_Ws[i],
                layer.mW, layer.vW
            )

            update_param(
                layer.b, grad_layer_bs[i],
                layer.mb, layer.vb
            )

        self.is_trained = True

        return total_loss / n_samples

    def predict(self, graph_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict malware class, confidence and risk score.
        """

        X = graph_data["X"]
        A_norm = graph_data["A_norm"]

        probs, _ = self.forward_graph(X, A_norm)

        pred_idx = int(np.argmax(probs))
        pred_class = CLASSES[pred_idx]

        confidence = float(probs[pred_idx])

        ransomware_prob = float(probs[1])
        other_malware_prob = float(probs[2])

        total_risk = ransomware_prob + other_malware_prob

        if total_risk < 0.30:
            risk_level = "LOW (CLEAN)"
            recommendation = "APPROVE"

        elif total_risk < 0.65:
            risk_level = "MEDIUM (SUSPICIOUS)"
            recommendation = "MANUAL REVIEW"

        else:
            risk_level = "CRITICAL (THREAT)"
            recommendation = "REJECT"

        return {
            "predicted_class": pred_class,
            "predicted_index": pred_idx,
            "confidence": round(confidence, 4),

            "class_probabilities": {
                CLASSES[i]: round(float(probs[i]), 4)
                for i in range(len(CLASSES))
            },

            "ransomware_probability": round(
                ransomware_prob, 4
            ),

            "total_risk_score": round(total_risk, 4),
            "risk_level": risk_level,
            "marketplace_recommendation": recommendation
        }

    def save(self, filepath: str) -> None:
        """Save model architecture and learned weights."""

        state = {
            "in_features": self.in_features,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "seed": self.seed,
            "jk_dim": self.jk_dim,
            "is_trained": self.is_trained,

            "layers": [
                {"W": layer.W, "b": layer.b}
                for layer in self.layers
            ],

            "W_fc1": self.W_fc1,
            "b_fc1": self.b_fc1,
            "W_fc2": self.W_fc2,
            "b_fc2": self.b_fc2
        }

        with open(filepath, "wb") as f:
            pickle.dump(state, f)

        logger.info(
            f"Model checkpoint saved successfully to {filepath}"
        )

    @classmethod
    def load(cls, filepath: str) -> "GraphNeuralNetwork":
        """Load a saved GNN model."""

        with open(filepath, "rb") as f:
            state = pickle.load(f)

        model = cls(
            in_features=state["in_features"],
            hidden_dim=state["hidden_dim"],
            num_classes=state["num_classes"],
            num_layers=state["num_layers"],
            dropout=state["dropout"],
            seed=state["seed"]
        )

        for i, layer_state in enumerate(state["layers"]):

            model.layers[i].W = layer_state["W"]
            model.layers[i].b = layer_state["b"]

        model.W_fc1 = state["W_fc1"]
        model.b_fc1 = state["b_fc1"]

        model.W_fc2 = state["W_fc2"]
        model.b_fc2 = state["b_fc2"]

        model.is_trained = state.get("is_trained", True)

        logger.info(
            f"Loaded trained GNN checkpoint from {filepath}"
        )

        return model
