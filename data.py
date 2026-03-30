import csv
import random
from typing import List, Optional, Tuple, Union


def train_val_test_split(
    x: List[List[float]],
    y: List[int],
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
    random_seed: Optional[int] = None,
) -> Tuple[List[List[float]], List[List[float]], List[List[float]], List[int], List[int], List[int]]:
    if test_ratio < 0 or val_ratio < 0 or test_ratio + val_ratio >= 1:
        raise ValueError("Invalid split ratios; need test_ratio + val_ratio < 1.")
    rng = random.Random(random_seed)
    combined = list(zip(x, y))
    rng.shuffle(combined)
    n = len(combined)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))
    n_train = n - n_test - n_val
    if n_train <= 0:
        raise ValueError("Not enough samples for train/val/test split.")

    test_data = combined[:n_test]
    val_data = combined[n_test : n_test + n_val]
    train_data = combined[n_test + n_val :]

    def unzip(pairs: List[Tuple[List[float], int]]):
        if not pairs:
            return [], []
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        return xs, ys

    x_test, y_test = unzip(test_data)
    x_val, y_val = unzip(val_data)
    x_train, y_train = unzip(train_data)
    return x_train, x_val, x_test, y_train, y_val, y_test


def _parse_float(cell: str) -> float:
    s = cell.strip()
    if s == "" or s.lower() in ("na", "nan", "none"):
        return float("nan")
    return float(s)


def load_csv(
    path: str,
    label_column: Union[int, str] = -1,
    delimiter: str = ",",
    has_header: bool = True,
) -> Tuple[List[List[float]], List[int]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=delimiter)
        rows = list(reader)
    if not rows:
        raise ValueError("CSV is empty.")

    start = 1 if has_header else 0
    header = rows[0] if has_header else None

    if isinstance(label_column, str):
        if header is None:
            raise ValueError("label_column is a name but has_header is False.")
        try:
            label_idx = header.index(label_column)
        except ValueError as e:
            raise ValueError(f"Label column {label_column!r} not in header.") from e
    else:
        label_idx = label_column if label_column >= 0 else len(rows[0]) + label_column

    x: List[List[float]] = []
    y: List[int] = []
    for row in rows[start:]:
        if not row or all(c.strip() == "" for c in row):
            continue
        if len(row) <= label_idx:
            continue
        feature_cells = [c for i, c in enumerate(row) if i != label_idx]
        label_cell = row[label_idx]
        try:
            label = int(float(_parse_float(label_cell)))
        except (ValueError, TypeError):
            continue
        feats: List[float] = []
        for c in feature_cells:
            feats.append(_parse_float(c))
        x.append(feats)
        y.append(label)

    if not x:
        raise ValueError("No valid rows loaded from CSV.")
    n_feat = len(x[0])
    for row in x:
        if len(row) != n_feat:
            raise ValueError("Inconsistent number of features across rows.")
    return x, y
