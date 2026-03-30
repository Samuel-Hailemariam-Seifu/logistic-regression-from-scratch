import json
import math
import random
from typing import Any, Dict, List, Optional


class SoftmaxRegression:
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

        self._class_labels: List[int] = []
        self.weights: List[List[float]] = []
        self.bias: List[float] = []
        self.n_classes = 0
        self.loss_history: List[float] = []
        self.best_weights: Optional[List[List[float]]] = None
        self.best_bias: Optional[List[float]] = None

    @staticmethod
    def _softmax(logits: List[float]) -> List[float]:
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        if s == 0:
            n = len(logits)
            return [1.0 / n] * n
        return [e / s for e in exps]

    @staticmethod
    def _dot_row_matrix(row: List[float], weights: List[List[float]]) -> List[float]:
        n_classes = len(weights[0])
        out = [0.0] * n_classes
        for j in range(n_classes):
            s = 0.0
            for i, w in enumerate(row):
                s += w * weights[i][j]
            out[j] = s
        return out

    def _forward_logits(self, row: List[float]) -> List[float]:
        logits = self._dot_row_matrix(row, self.weights)
        return [logits[k] + self.bias[k] for k in range(len(logits))]

    def _categorical_cross_entropy(self, y_one_hot: List[List[float]], probs: List[List[float]]) -> float:
        eps = 1e-15
        n = len(y_one_hot)
        if n == 0:
            return 0.0
        total = 0.0
        for y_row, p_row in zip(y_one_hot, probs):
            for yc, pc in zip(y_row, p_row):
                pc_clamped = min(max(pc, eps), 1.0 - eps)
                total += yc * math.log(pc_clamped)
        return -total / n

    def _loss_with_l2(self, y_one_hot: List[List[float]], probs: List[List[float]]) -> float:
        ce = self._categorical_cross_entropy(y_one_hot, probs)
        if self.lambda_l2 <= 0 or not self.weights:
            return ce
        reg = 0.0
        for row in self.weights:
            reg += sum(w * w for w in row)
        return ce + 0.5 * self.lambda_l2 * reg

    def _forward_batch_probs(self, x: List[List[float]]) -> List[List[float]]:
        return [self._softmax(self._forward_logits(row)) for row in x]

    def _to_one_hot(self, y: List[int], n_classes: int) -> List[List[float]]:
        return [[1.0 if c == t else 0.0 for c in range(n_classes)] for t in y]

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
        classes = sorted(set(y))
        self.n_classes = len(classes)
        if self.n_classes < 2:
            raise ValueError("Need at least two distinct classes for softmax.")
        label_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = [label_to_idx[v] for v in y]
        y_val_idx = [label_to_idx[v] for v in y_val] if y_val is not None else None

        self.weights = [[0.0] * self.n_classes for _ in range(n_features)]
        self.bias = [0.0] * self.n_classes
        self.loss_history = []
        self.best_weights = None
        self.best_bias = None

        y_one_hot = self._to_one_hot(y_idx, self.n_classes)
        y_val_one_hot = (
            self._to_one_hot(y_val_idx, self.n_classes) if y_val_idx is not None else None
        )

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

        for _epoch in range(self.epochs):
            indices = list(range(n_samples))
            rng.shuffle(indices)

            for start in range(0, n_samples, batch_size):
                batch_idx = indices[start : start + batch_size]
                bx = [x[i] for i in batch_idx]
                by_oh = [y_one_hot[i] for i in batch_idx]
                m = len(bx)

                grad_w = [[0.0] * self.n_classes for _ in range(n_features)]
                grad_b = [0.0] * self.n_classes

                for row, target_oh in zip(bx, by_oh):
                    logits = self._forward_logits(row)
                    prob = self._softmax(logits)
                    for k in range(self.n_classes):
                        diff = prob[k] - target_oh[k]
                        for i in range(n_features):
                            grad_w[i][k] += diff * row[i]
                        grad_b[k] += diff

                for i in range(n_features):
                    for k in range(self.n_classes):
                        grad_w[i][k] /= m
                        grad_w[i][k] += self.lambda_l2 * self.weights[i][k]
                for k in range(self.n_classes):
                    grad_b[k] /= m

                for i in range(n_features):
                    for k in range(self.n_classes):
                        self.weights[i][k] -= self.learning_rate * grad_w[i][k]
                for k in range(self.n_classes):
                    self.bias[k] -= self.learning_rate * grad_b[k]

            train_probs = self._forward_batch_probs(x)
            epoch_loss = self._loss_with_l2(y_one_hot, train_probs)
            self.loss_history.append(epoch_loss)

            if use_early_stop and x_val is not None and y_val_one_hot is not None:
                val_probs = self._forward_batch_probs(x_val)
                val_loss = self._loss_with_l2(y_val_one_hot, val_probs)
                if val_loss < best_val_loss - self.early_stopping_min_delta:
                    best_val_loss = val_loss
                    no_improve = 0
                    self.best_weights = [list(r) for r in self.weights]
                    self.best_bias = list(self.bias)
                else:
                    no_improve += 1
                    if no_improve >= self.early_stopping_patience:
                        break

        if use_early_stop and self.best_weights is not None:
            self.weights = self.best_weights
            self.bias = self.best_bias if self.best_bias is not None else self.bias

        self._class_labels = list(classes)

    def predict_proba(self, x: List[List[float]]) -> List[List[float]]:
        if not self.weights:
            raise ValueError("Model is not trained. Call fit() before predict_proba().")
        return self._forward_batch_probs(x)

    def predict(self, x: List[List[float]]) -> List[int]:
        probs = self.predict_proba(x)
        labels = self._class_labels if self._class_labels else list(range(self.n_classes))
        result = []
        for p in probs:
            k = max(range(len(p)), key=lambda i: p[i])
            result.append(labels[k])
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "kind": "softmax_multiclass",
            "weights": [list(r) for r in self.weights],
            "bias": list(self.bias),
            "n_classes": self.n_classes,
            "class_labels": list(self._class_labels) if self._class_labels else list(range(self.n_classes)),
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lambda_l2": self.lambda_l2,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SoftmaxRegression":
        if data.get("kind") != "softmax_multiclass":
            raise ValueError("Invalid model kind for SoftmaxRegression.")
        m = cls(
            learning_rate=float(data.get("learning_rate", 0.1)),
            epochs=int(data.get("epochs", 1000)),
            batch_size=data.get("batch_size"),
            lambda_l2=float(data.get("lambda_l2", 0.0)),
        )
        m.weights = [[float(x) for x in row] for row in data["weights"]]
        m.bias = [float(b) for b in data["bias"]]
        m.n_classes = int(data["n_classes"])
        m._class_labels = [int(x) for x in data.get("class_labels", list(range(m.n_classes)))]
        return m

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "SoftmaxRegression":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
