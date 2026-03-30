import argparse
import json
import random
from typing import Any, Dict, List, Optional, Tuple

from data import load_csv, train_val_test_split
from logistic_regression import LogisticRegression
from metrics import (
    accuracy_score,
    binary_roc_auc_score,
    confusion_matrix,
    multiclass_f1_macro,
    precision_recall_f1_support,
    roc_auc_multiclass_ovr,
)
from pipeline import save_pipeline
from preprocessing import StandardScaler, fill_missing_median
from softmax_regression import SoftmaxRegression


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _merge_config(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in overrides.items():
        if v is not None:
            out[k] = v
    return out


def generate_synthetic_binary(n_samples: int = 300, seed: int = 42) -> Tuple[List[List[float]], List[int]]:
    rng = random.Random(seed)
    x: List[List[float]] = []
    y: List[int] = []
    for _ in range(n_samples):
        x1 = rng.uniform(-3, 3)
        x2 = rng.uniform(-3, 3)
        noise = rng.uniform(-0.5, 0.5)
        linear_value = 2 * x1 - x2 + 0.5 + noise
        label = 1 if linear_value > 0 else 0
        x.append([x1, x2])
        y.append(label)
    return x, y


def generate_synthetic_multiclass(n_samples: int = 400, seed: int = 42) -> Tuple[List[List[float]], List[int]]:
    rng = random.Random(seed)
    x: List[List[float]] = []
    y: List[int] = []
    for _ in range(n_samples):
        x1 = rng.uniform(-2, 2)
        x2 = rng.uniform(-2, 2)
        if x1 + x2 > 0.8:
            c = 2
        elif x1 - x2 > 0:
            c = 1
        else:
            c = 0
        x.append([x1, x2])
        y.append(c)
    return x, y


def run_from_config(cfg: Dict[str, Any]) -> None:
    mode = str(cfg.get("mode", "binary"))
    synthetic = bool(cfg.get("synthetic", True))
    data_path = cfg.get("data_path")
    label_column = cfg.get("label_column", -1)
    has_header = bool(cfg.get("has_header", True))
    delimiter = str(cfg.get("delimiter", ","))

    scale = bool(cfg.get("scale", True))
    fill_missing = bool(cfg.get("fill_missing", True))

    test_ratio = float(cfg.get("test_ratio", 0.2))
    val_ratio = float(cfg.get("val_ratio", 0.1))
    random_seed = cfg.get("random_seed")
    if random_seed is not None:
        random_seed = int(random_seed)

    lr = float(cfg.get("learning_rate", 0.1))
    epochs = int(cfg.get("epochs", 2000))
    batch_size = cfg.get("batch_size")
    if batch_size is not None:
        batch_size = int(batch_size)
    lambda_l2 = float(cfg.get("lambda_l2", 0.0))
    patience = cfg.get("early_stopping_patience")
    if patience is not None:
        patience = int(patience)
    min_delta = float(cfg.get("early_stopping_min_delta", 1e-6))

    pipeline_out = cfg.get("pipeline_out")
    model_only_out = cfg.get("model_out")

    if synthetic:
        if mode == "multiclass":
            x, y = generate_synthetic_multiclass(seed=random_seed or 42)
        else:
            x, y = generate_synthetic_binary(seed=random_seed or 42)
    else:
        if not data_path:
            raise ValueError("data_path is required when synthetic is false.")
        x, y = load_csv(
            str(data_path),
            label_column=label_column,
            delimiter=delimiter,
            has_header=has_header,
        )

    if fill_missing:
        x, _ = fill_missing_median(x)

    x_train, x_val, x_test, y_train, y_val, y_test = train_val_test_split(
        x, y, test_ratio=test_ratio, val_ratio=val_ratio, random_seed=random_seed
    )

    scaler: Optional[StandardScaler] = None
    if scale:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_val = scaler.transform(x_val)
        x_test = scaler.transform(x_test)

    use_early = patience is not None and patience > 0
    x_val_fit = x_val if use_early else None
    y_val_fit = y_val if use_early else None

    if mode == "multiclass":
        model = SoftmaxRegression(
            learning_rate=lr,
            epochs=epochs,
            batch_size=batch_size,
            lambda_l2=lambda_l2,
            early_stopping_patience=patience,
            early_stopping_min_delta=min_delta,
            random_seed=random_seed,
        )
        model.fit(x_train, y_train, x_val=x_val_fit, y_val=y_val_fit)
        y_pred = model.predict(x_test)
        y_proba = model.predict_proba(x_test)
        labels = sorted(set(y_train + y_val + y_test))
        cm = confusion_matrix(y_test, y_pred, labels)
        f1_macro = multiclass_f1_macro(y_test, y_pred, labels)
        auc = roc_auc_multiclass_ovr(y_test, y_proba, labels)
        acc = accuracy_score(y_test, y_pred)
        print("Mode: multiclass softmax")
        print("Confusion matrix (rows=true, cols=pred):", cm)
        print(f"Accuracy: {acc:.4f}")
        print(f"F1 (macro): {f1_macro:.4f}")
        print(f"ROC-AUC (macro OVR): {auc:.4f}")
    else:
        model = LogisticRegression(
            learning_rate=lr,
            epochs=epochs,
            batch_size=batch_size,
            lambda_l2=lambda_l2,
            early_stopping_patience=patience,
            early_stopping_min_delta=min_delta,
            random_seed=random_seed,
        )
        model.fit(x_train, y_train, x_val=x_val_fit, y_val=y_val_fit)
        y_pred = model.predict(x_test)
        y_score = model.predict_proba(x_test)
        acc = accuracy_score(y_test, y_pred)
        p, r, f1, _ = precision_recall_f1_support(y_test, y_pred, positive_label=1)
        auc = binary_roc_auc_score(y_test, y_score)
        labels_bin = sorted(set(y_train + y_val + y_test))
        cm = confusion_matrix(y_test, y_pred, labels_bin)
        print("Mode: binary logistic")
        print(f"Confusion matrix (rows=true, cols=pred): {cm}")
        print(f"Learned weights: {[round(w, 4) for w in model.weights]}")
        print(f"Learned bias: {round(model.bias, 4)}")
        print(f"Test accuracy: {acc:.4f}")
        print(f"Precision (class 1): {p:.4f}")
        print(f"Recall (class 1): {r:.4f}")
        print(f"F1 (class 1): {f1:.4f}")
        print(f"ROC-AUC: {auc:.4f}")

    if model.loss_history:
        lh = model.loss_history
        print(f"Epochs run: {len(lh)}")
        print(f"Final train loss: {lh[-1]:.6f}")
        if len(lh) >= 2:
            print(f"First epoch loss: {lh[0]:.6f}")

    if pipeline_out:
        save_pipeline(model, scaler, str(pipeline_out))
        print(f"Saved pipeline to {pipeline_out}")
    elif model_only_out:
        model.save(str(model_only_out))
        print(f"Saved model to {model_only_out}")
        if scaler and cfg.get("scaler_out"):
            scaler.save(str(cfg["scaler_out"]))
            print(f"Saved scaler to {cfg['scaler_out']}")


def build_arg_defaults() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Logistic / softmax regression from scratch.")
    p.add_argument("--config", type=str, default=None, help="JSON config file path.")
    p.add_argument("--mode", choices=("binary", "multiclass"), default=None)
    p.add_argument("--synthetic", action="store_true", default=None)
    p.add_argument("--no-synthetic", action="store_true", help="Use CSV from data_path.")
    p.add_argument("--data-path", type=str, default=None)
    p.add_argument("--label-column", default=None, help="Column index or header name.")
    p.add_argument("--delimiter", default=None)
    p.add_argument("--no-header", action="store_true")
    p.add_argument("--scale", action="store_true", default=None)
    p.add_argument("--no-scale", action="store_true")
    p.add_argument("--no-fill-missing", action="store_true")
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lambda-l2", type=float, default=None)
    p.add_argument("--early-stopping-patience", type=int, default=None)
    p.add_argument("--test-ratio", type=float, default=None)
    p.add_argument("--val-ratio", type=float, default=None)
    p.add_argument("--random-seed", type=int, default=None)
    p.add_argument("--pipeline-out", type=str, default=None)
    p.add_argument("--model-out", type=str, default=None)
    p.add_argument("--scaler-out", type=str, default=None)
    return p


def main() -> None:
    parser = build_arg_defaults()
    args = parser.parse_args()

    base: Dict[str, Any] = {}
    if args.config:
        base = _load_config(args.config)

    label_column: Any = base.get("label_column", -1)
    if args.label_column is not None:
        try:
            label_column = int(args.label_column)
        except ValueError:
            label_column = args.label_column

    overrides: Dict[str, Any] = {
        "mode": args.mode,
        "data_path": args.data_path,
        "label_column": label_column,
        "delimiter": args.delimiter if args.delimiter is not None else base.get("delimiter"),
        "has_header": (False if args.no_header else base.get("has_header", True)),
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lambda_l2": args.lambda_l2,
        "early_stopping_patience": args.early_stopping_patience,
        "test_ratio": args.test_ratio,
        "val_ratio": args.val_ratio,
        "random_seed": args.random_seed,
        "pipeline_out": args.pipeline_out,
        "model_out": args.model_out,
        "scaler_out": args.scaler_out,
    }

    if args.synthetic:
        overrides["synthetic"] = True
    if args.no_synthetic:
        overrides["synthetic"] = False

    if args.scale:
        overrides["scale"] = True
    if args.no_scale:
        overrides["scale"] = False

    if args.no_fill_missing:
        overrides["fill_missing"] = False

    cfg = _merge_config(base, overrides)

    if "synthetic" not in cfg:
        cfg["synthetic"] = True
    if "scale" not in cfg:
        cfg["scale"] = True
    if "fill_missing" not in cfg:
        cfg["fill_missing"] = True

    run_from_config(cfg)


if __name__ == "__main__":
    main()
