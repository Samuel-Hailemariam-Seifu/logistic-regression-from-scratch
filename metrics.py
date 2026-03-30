from typing import Dict, List, Tuple


def confusion_matrix(y_true: List[int], y_pred: List[int], labels: List[int]) -> List[List[int]]:
    idx = {lab: i for i, lab in enumerate(labels)}
    n = len(labels)
    mat = [[0] * n for _ in range(n)]
    for a, b in zip(y_true, y_pred):
        if a in idx and b in idx:
            mat[idx[a]][idx[b]] += 1
    return mat


def accuracy_score(y_true: List[int], y_pred: List[int]) -> float:
    if not y_true:
        return 0.0
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)


def precision_recall_f1_support(
    y_true: List[int], y_pred: List[int], positive_label: int = 1
) -> Tuple[float, float, float, int]:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == positive_label and b == positive_label)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a != positive_label and b == positive_label)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == positive_label and b != positive_label)
    support = sum(1 for a in y_true if a == positive_label)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1, support


def binary_roc_auc_score(y_true: List[int], y_score: List[float]) -> float:
    pairs = [(float(s), int(t)) for s, t in zip(y_score, y_true)]
    pos = [p for p in pairs if p[1] == 1]
    neg = [p for p in pairs if p[1] == 0]
    if not pos or not neg:
        return float("nan")

    pairs.sort(key=lambda x: x[0])
    ranks = _average_ranks([p[0] for p in pairs])
    n_pos = len(pos)
    n_neg = len(neg)
    sum_ranks_pos = 0.0
    for i, p in enumerate(pairs):
        if p[1] == 1:
            sum_ranks_pos += ranks[i]
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return auc


def _average_ranks(values: List[float]) -> List[float]:
    n = len(values)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[j + 1] == values[i]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    return ranks


def multiclass_f1_macro(y_true: List[int], y_pred: List[int], labels: List[int]) -> float:
    f1s = []
    for lab in labels:
        p, r, f1, _ = precision_recall_f1_support(
            [1 if t == lab else 0 for t in y_true],
            [1 if p == lab else 0 for p in y_pred],
            positive_label=1,
        )
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0


def roc_auc_multiclass_ovr(
    y_true: List[int], y_proba: List[List[float]], labels: List[int]
) -> float:
    aus: List[float] = []
    label_to_i = {lab: i for i, lab in enumerate(labels)}
    for lab in labels:
        i = label_to_i[lab]
        yt_bin = [1 if t == lab else 0 for t in y_true]
        scores = [p[i] for p in y_proba]
        if len(set(yt_bin)) < 2:
            continue
        auc = binary_roc_auc_score(yt_bin, scores)
        if not (auc != auc):
            aus.append(auc)
    return sum(aus) / len(aus) if aus else float("nan")


def classification_report(
    y_true: List[int], y_pred: List[int], labels: List[int]
) -> Dict[str, Dict[str, float]]:
    report: Dict[str, Dict[str, float]] = {}
    for lab in labels:
        yt = [1 if t == lab else 0 for t in y_true]
        yp = [1 if p == lab else 0 for p in y_pred]
        p, r, f1, sup = precision_recall_f1_support(yt, yp, positive_label=1)
        report[str(lab)] = {"precision": p, "recall": r, "f1-score": f1, "support": float(sup)}
    acc = accuracy_score(y_true, y_pred)
    report["accuracy"] = {"precision": acc, "recall": acc, "f1-score": acc, "support": float(len(y_true))}
    return report
