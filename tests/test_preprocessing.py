import math

import pytest

from preprocessing import StandardScaler, fill_missing_median


def test_scaler_fit_transform():
    x = [[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]]
    s = StandardScaler()
    xt = s.fit_transform(x)
    for j in range(len(x[0])):
        col = [row[j] for row in xt]
        assert abs(sum(col) / len(col)) < 1e-9


def test_fill_missing_median():
    x = [[1.0, float("nan")], [2.0, 3.0], [3.0, 5.0]]
    filled, _ = fill_missing_median(x)
    assert not math.isnan(filled[0][1])
    assert filled[0][1] == 4.0
