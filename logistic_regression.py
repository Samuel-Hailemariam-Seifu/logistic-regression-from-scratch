import math
from typing import List


class LogisticRegression:
    def __init__(self, learning_rate: float = 0.1, epochs: int = 1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights: List[float] = []
        self.bias = 0.0

    @staticmethod
    def _sigmoid(z: float) -> float:
        # Numerically stable sigmoid.
        if z >= 0:
            exp_neg = math.exp(-z)
            return 1.0 / (1.0 + exp_neg)
        exp_pos = math.exp(z)
        return exp_pos / (1.0 + exp_pos)

    @staticmethod
    def _dot(a: List[float], b: List[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def fit(self, x: List[List[float]], y: List[int]) -> None:
        if not x or not y:
            raise ValueError("Input data cannot be empty.")
        if len(x) != len(y):
            raise ValueError("x and y must have the same number of rows.")

        n_samples = len(x)
        n_features = len(x[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0

        for _ in range(self.epochs):
            grad_w = [0.0] * n_features
            grad_b = 0.0

            for row, target in zip(x, y):
                linear_output = self._dot(row, self.weights) + self.bias
                prediction = self._sigmoid(linear_output)
                error = prediction - target

                for j in range(n_features):
                    grad_w[j] += error * row[j]
                grad_b += error

            for j in range(n_features):
                self.weights[j] -= self.learning_rate * (grad_w[j] / n_samples)
            self.bias -= self.learning_rate * (grad_b / n_samples)

    def predict_proba(self, x: List[List[float]]) -> List[float]:
        if not self.weights:
            raise ValueError("Model is not trained. Call fit() before predict_proba().")
        return [self._sigmoid(self._dot(row, self.weights) + self.bias) for row in x]

    def predict(self, x: List[List[float]], threshold: float = 0.5) -> List[int]:
        probabilities = self.predict_proba(x)
        return [1 if prob >= threshold else 0 for prob in probabilities]
