import json
import math
from typing import Any, Dict, List, Optional, Tuple


class StandardScaler:
    def __init__(self):
        self.mean_: List[float] = []
        self.scale_: List[float] = []
        self._fitted = False

    def fit(self, x: List[List[float]]) -> "StandardScaler":
        if not x or not x[0]:
            raise ValueError("Cannot fit on empty data.")
        n_features = len(x[0])
        self.mean_ = [0.0] * n_features
        self.scale_ = [1.0] * n_features
        for j in range(n_features):
            col = [row[j] for row in x]
            m = sum(col) / len(col)
            var = sum((v - m) ** 2 for v in col) / len(col)
            std = var**0.5
            self.mean_[j] = m
            self.scale_[j] = std if std > 1e-12 else 1.0
        self._fitted = True
        return self

    def transform(self, x: List[List[float]]) -> List[List[float]]:
        if not self._fitted:
            raise ValueError("Scaler is not fitted. Call fit() first.")
        n_features = len(self.mean_)
        out: List[List[float]] = []
        for row in x:
            if len(row) != n_features:
                raise ValueError("Feature count mismatch.")
            out.append([(row[j] - self.mean_[j]) / self.scale_[j] for j in range(n_features)])
        return out

    def fit_transform(self, x: List[List[float]]) -> List[List[float]]:
        return self.fit(x).transform(x)

    def inverse_transform(self, x: List[List[float]]) -> List[List[float]]:
        if not self._fitted:
            raise ValueError("Scaler is not fitted.")
        n_features = len(self.mean_)
        out: List[List[float]] = []
        for row in x:
            out.append([row[j] * self.scale_[j] + self.mean_[j] for j in range(n_features)])
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "kind": "standard_scaler",
            "mean": list(self.mean_),
            "scale": list(self.scale_),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StandardScaler":
        if data.get("kind") != "standard_scaler":
            raise ValueError("Invalid scaler kind.")
        s = cls()
        s.mean_ = [float(m) for m in data["mean"]]
        s.scale_ = [float(sc) for sc in data["scale"]]
        s._fitted = True
        return s

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "StandardScaler":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


def fill_missing_median(x: List[List[float]], numeric_columns: Optional[List[int]] = None) -> Tuple[List[List[float]], List[int]]:
    if not x:
        return x, []
    n_features = len(x[0])
    cols = numeric_columns if numeric_columns is not None else list(range(n_features))
    filled = [list(row) for row in x]
    for j in cols:
        values = [row[j] for row in filled if not math.isnan(row[j])]
        if not values:
            continue
        srt = sorted(values)
        n = len(srt)
        mid = n // 2
        med = srt[mid] if n % 2 == 1 else (srt[mid - 1] + srt[mid]) / 2.0
        for i in range(len(filled)):
            if math.isnan(filled[i][j]):
                filled[i][j] = med
    return filled, cols
