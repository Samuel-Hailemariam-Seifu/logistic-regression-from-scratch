import json
import math
import random
from typing import Any, Dict, List, Optional, Tuple


class LogisticRegression:
    def __init__(
        self,
        learning_rate: float = 0.1,
        epochs: int = 1000,
        batch_size: Optional[int] = None,
        lambda_l2: float = 0.0,
        early_stopping_patience: Optional[int] = None,
        early_stopping_min_delta: float = 1e-6,
        random_seed: Optional[int] = None,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.lambda_l2 = lambda_l2
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.random_seed = random_seed

        self.weights: List[float] = []
        self.bias = 0.0
        self.loss_history: List[float] = []
        self.best_weights: Optional[List[float]] = None
        self.best_bias: Optional[float] = None

    @staticmethod
    def _sigmoid(z: float) -> float:
        if z >= 0:
            exp_neg = math.exp(-z)
            return 1.0 / (1.0 + exp_neg)
        exp_pos = math.exp(z)
        return exp_pos / (1.0 + exp_pos)

    @staticmethod
    def _dot(a: List[float], b: List[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _binary_cross_entropy(y: List[float], probs: List[float]) -> float:
        eps = 1e-15
        n = len(y)
        if n == 0:
            return 0.0
        total = 0.0
        for t, p in zip(y, probs):
            p_clamped = min(max(p, eps), 1.0 - eps)
            total += float(t) * math.log(p_clamped) + (1.0 - float(t)) * math.log(1.0 - p_clamped)
        return -total / n

    def _loss_with_l2(self, y: List[float], probs: List[float]) -> float:
        bce = self._binary_cross_entropy(y, probs)
        if self.lambda_l2 <= 0 or not self.weights:
            return bce
        reg = 0.5 * self.lambda_l2 * sum(w * w for w in self.weights)
        return bce + reg

    def _forward_batch(self, x: List[List[float]]) -> List[float]:
        return [self._sigmoid(self._dot(row, self.weights) + self.bias) for row in x]

    def fit(
        self,
        x: List[List[float]],
        y: List[int],
        x_val: Optional[List[List[float]]] = None,
        y_val: Optional[List[int]] = None,
    ) -> None:
        if not x or not y:
            raise ValueError("Input data cannot be empty.")
        if len(x) != len(y):
            raise ValueError("x and y must have the same number of rows.")
        if x_val is not None and y_val is not None and len(x_val) != len(y_val):
            raise ValueError("x_val and y_val must have the same length.")
        if (x_val is None) != (y_val is None):
            raise ValueError("Provide both x_val and y_val or neither.")

        rng = random.Random(self.random_seed)
        n_samples = len(x)
        n_features = len(x[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.loss_history = []
        self.best_weights = None
        self.best_bias = None

        y_float = [float(t) for t in y]
        y_val_float = [float(t) for t in y_val] if y_val is not None else None

        use_early_stop = (
            self.early_stopping_patience is not None
            and self.early_stopping_patience > 0
            and x_val is not None
            and y_val is not None
        )
        best_val_loss = float("inf")
        no_improve = 0

        batch_size = self.batch_size if self.batch_size else n_samples
        batch_size = max(1, min(batch_size, n_samples))

        for epoch in range(self.epochs):
            indices = list(range(n_samples))
            rng.shuffle(indices)

            for start in range(0, n_samples, batch_size):
                batch_idx = indices[start : start + batch_size]
                bx = [x[i] for i in batch_idx]
                by = [y_float[i] for i in batch_idx]
                m = len(bx)

                grad_w = [0.0] * n_features
                grad_b = 0.0

                for row, target in zip(bx, by):
                    linear_output = self._dot(row, self.weights) + self.bias
                    prediction = self._sigmoid(linear_output)
                    error = prediction - target
                    for j in range(n_features):
                        grad_w[j] += error * row[j]
                    grad_b += error

                for j in range(n_features):
                    grad_w[j] /= m
                    grad_w[j] += self.lambda_l2 * self.weights[j]
                grad_b /= m

                for j in range(n_features):
                    self.weights[j] -= self.learning_rate * grad_w[j]
                self.bias -= self.learning_rate * grad_b

            train_probs = self._forward_batch(x)
            epoch_loss = self._loss_with_l2(y_float, train_probs)
            self.loss_history.append(epoch_loss)

            if use_early_stop and x_val is not None and y_val is not None and y_val_float is not None:
                val_probs = self._forward_batch(x_val)
                val_loss = self._loss_with_l2(y_val_float, val_probs)
                if val_loss < best_val_loss - self.early_stopping_min_delta:
                    best_val_loss = val_loss
                    no_improve = 0
                    self.best_weights = list(self.weights)
                    self.best_bias = self.bias
                else:
                    no_improve += 1
                    if no_improve >= self.early_stopping_patience:
                        break

        if use_early_stop and self.best_weights is not None:
            self.weights = self.best_weights
            self.bias = self.best_bias if self.best_bias is not None else self.bias

    def predict_proba(self, x: List[List[float]]) -> List[float]:
        if not self.weights:
            raise ValueError("Model is not trained. Call fit() before predict_proba().")
        return [self._sigmoid(self._dot(row, self.weights) + self.bias) for row in x]

    def predict(self, x: List[List[float]], threshold: float = 0.5) -> List[int]:
        probabilities = self.predict_proba(x)
        return [1 if prob >= threshold else 0 for prob in probabilities]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "kind": "binary_logistic",
            "weights": list(self.weights),
            "bias": self.bias,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lambda_l2": self.lambda_l2,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LogisticRegression":
        if data.get("kind") != "binary_logistic":
            raise ValueError("Invalid model kind for LogisticRegression.")
        m = cls(
            learning_rate=float(data.get("learning_rate", 0.1)),
            epochs=int(data.get("epochs", 1000)),
            batch_size=data.get("batch_size"),
            lambda_l2=float(data.get("lambda_l2", 0.0)),
        )
        m.weights = [float(w) for w in data["weights"]]
        m.bias = float(data["bias"])
        return m

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "LogisticRegression":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
