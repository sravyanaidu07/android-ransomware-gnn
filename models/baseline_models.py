"""
Machine Learning Baseline Classifiers for Benchmarking against the GNN Model.
Implements Random Forest (Bootstrap Decision Forest), Support Vector Machine (SVM),
Logistic Regression, and K-Nearest Neighbors (KNN).
Fully compatible with Windows Smart App Control and cross-platform execution.
"""

import pickle
from typing import Dict, List, Any, Optional
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from config import CLASSES, NUM_CLASSES
from utils.helpers import get_logger

logger = get_logger("BaselineModels")

class RandomForestEnsemble:
    """
    Bootstrap Forest Classifier implementing Leo Breiman's Random Forest algorithm
    using bagged Decision Trees with feature subsampling ('sqrt').
    """
    def __init__(self, n_estimators: int = 50, max_depth: int = 8, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees: List[DecisionTreeClassifier] = []
        self.rng = np.random.RandomState(random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestEnsemble":
        n_samples = X.shape[0]
        self.trees = []
        for i in range(self.n_estimators):
            # Bootstrap sampling with replacement
            boot_idx = self.rng.choice(n_samples, size=n_samples, replace=True)
            X_boot = X[boot_idx]
            y_boot = y[boot_idx]

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features="sqrt",
                random_state=self.random_state + i
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # Average probability distributions over all trees
        all_probs = [tree.predict_proba(X) for tree in self.trees]
        # Align class probabilities in case a tree didn't see all classes in bootstrap
        aligned_probs = np.zeros((X.shape[0], NUM_CLASSES), dtype=np.float32)
        for t_idx, tree in enumerate(self.trees):
            t_probs = all_probs[t_idx]
            for local_idx, class_val in enumerate(tree.classes_):
                aligned_probs[:, class_val] += t_probs[:, local_idx]
        aligned_probs /= len(self.trees)
        return aligned_probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(X)
        return float(np.mean(preds == y))


class BaselineSuite:
    """Manages baseline machine learning classifiers trained on graph and tabular features."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models: Dict[str, Any] = {
            "Random_Forest": RandomForestEnsemble(
                n_estimators=50, max_depth=8, random_state=random_state
            ),
            "Support_Vector_Machine": SVC(
                kernel="rbf", C=1.0, probability=True, random_state=random_state
            ),
            "Logistic_Regression": LogisticRegression(
                max_iter=500, random_state=random_state
            ),
            "K_Nearest_Neighbors": KNeighborsClassifier(
                n_neighbors=5
            )
        }
        self.is_trained = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit scaler and train all baseline classifiers."""
        logger.info(f"Training baseline suite on {X.shape[0]} samples...")
        X_scaled = self.scaler.fit_transform(X)

        for name, model in self.models.items():
            model.fit(X_scaled, y)
            train_acc = model.score(X_scaled, y)
            logger.info(f"  [{name}] Train Accuracy: {train_acc * 100:.2f}%")

        self.is_trained = True

    def predict(self, X: np.ndarray) -> Dict[str, Dict[str, np.ndarray]]:
        """Generate predictions and probabilities from all baseline classifiers."""
        if not self.is_trained:
            raise RuntimeError("Baseline models are not trained yet.")

        X_scaled = self.scaler.transform(X)
        results = {}
        for name, model in self.models.items():
            preds = model.predict(X_scaled)
            probs = model.predict_proba(X_scaled)
            results[name] = {
                "predictions": preds,
                "probabilities": probs
            }
        return results

    def predict_single(self, feature_vector: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """Predict for a single sample."""
        X = feature_vector.reshape(1, -1)
        preds = self.predict(X)
        output = {}

        for name, res in preds.items():
            pred_idx = int(res["predictions"][0])
            probs = res["probabilities"][0]
            output[name] = {
                "predicted_class": CLASSES[pred_idx],
                "confidence": round(float(probs[pred_idx]), 4),
                "probabilities": {
                    CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))
                }
            }
        return output

    def save(self, filepath: str) -> None:
        """Save baseline models and scaler to pickle."""
        data = {
            "scaler": self.scaler,
            "models": self.models,
            "is_trained": self.is_trained
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"Baseline suite saved to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "BaselineSuite":
        """Load baseline suite from file."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)

        suite = cls()
        suite.scaler = data["scaler"]
        suite.models = data["models"]
        suite.is_trained = data["is_trained"]
        logger.info(f"Baseline suite loaded from {filepath}")
        return suite
