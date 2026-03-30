import json
from typing import Any, Dict, Optional, Tuple, Union

from logistic_regression import LogisticRegression
from preprocessing import StandardScaler
from softmax_regression import SoftmaxRegression

Model = Union[LogisticRegression, SoftmaxRegression]


def save_pipeline(
    model: Model,
    scaler: Optional[StandardScaler],
    path: str,
) -> None:
    payload: Dict[str, Any] = {
        "version": 1,
        "model": model.to_dict(),
        "scaler": scaler.to_dict() if scaler is not None else None,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_pipeline(path: str) -> Tuple[Model, Optional[StandardScaler]]:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    kind = payload["model"].get("kind")
    if kind == "binary_logistic":
        model: Model = LogisticRegression.from_dict(payload["model"])
    elif kind == "softmax_multiclass":
        model = SoftmaxRegression.from_dict(payload["model"])
    else:
        raise ValueError(f"Unknown model kind: {kind!r}")

    scaler = None
    if payload.get("scaler"):
        scaler = StandardScaler.from_dict(payload["scaler"])
    return model, scaler
