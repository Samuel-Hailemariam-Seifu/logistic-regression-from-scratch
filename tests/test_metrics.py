import pytest

from metrics import (
    accuracy_score,
    binary_roc_auc_score,
    confusion_matrix,
    multiclass_f1_macro,
    precision_recall_f1_support,
    roc_auc_multiclass_ovr,
)


def test_confusion_matrix_basic():
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    assert cm == [[2, 0], [1, 1]]


def test_precision_recall_f1():
    y_true = [0, 1, 1, 1, 0]
    y_pred = [0, 1, 0, 1, 0]
    p, r, f1, sup = precision_recall_f1_support(y_true, y_pred, positive_label=1)
    assert p == pytest.approx(1.0)
    assert r == pytest.approx(2 / 3)
    assert f1 == pytest.approx(4 / 5)
    assert sup == 3


def test_binary_roc_auc_perfect():
    y_true = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    auc = binary_roc_auc_score(y_true, scores)
    assert auc == pytest.approx(1.0)


def test_multiclass_f1_macro():
    y_true = [0, 1, 2, 0]
    y_pred = [0, 1, 2, 1]
    f1 = multiclass_f1_macro(y_true, y_pred, labels=[0, 1, 2])
    assert 0 <= f1 <= 1


def test_roc_auc_multiclass_ovr():
    y_true = [0, 1, 2]
    y_proba = [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]
    auc = roc_auc_multiclass_ovr(y_true, y_proba, labels=[0, 1, 2])
    assert auc == pytest.approx(1.0)
