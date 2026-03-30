import pytest

from softmax_regression import SoftmaxRegression


def test_softmax_sums_to_one():
    s = SoftmaxRegression._softmax([1.0, 2.0, 3.0])
    assert sum(s) == pytest.approx(1.0)
    assert all(0 < p < 1 for p in s)


def test_fit_multiclass():
    x = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [2.0, 2.0],
        [2.0, 1.0],
        [1.0, 2.0],
    ]
    y = [0, 0, 0, 2, 2, 2]
    m = SoftmaxRegression(learning_rate=0.3, epochs=3000, random_seed=0)
    m.fit(x, y)
    pred = m.predict(x)
    assert pred == y


def test_save_load_softmax(tmp_path):
    x = [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]
    y = [0, 1, 2]
    m = SoftmaxRegression(learning_rate=0.2, epochs=2000, random_seed=1)
    m.fit(x, y)
    path = tmp_path / "s.json"
    m.save(str(path))
    m2 = SoftmaxRegression.load(str(path))
    assert m2.predict(x) == m.predict(x)
