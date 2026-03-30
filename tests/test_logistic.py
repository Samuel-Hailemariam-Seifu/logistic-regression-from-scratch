import pytest

from logistic_regression import LogisticRegression


def test_sigmoid_extremes():
    assert LogisticRegression._sigmoid(0) == pytest.approx(0.5)
    assert LogisticRegression._sigmoid(100) == pytest.approx(1.0, abs=1e-9)
    assert LogisticRegression._sigmoid(-100) == pytest.approx(0.0, abs=1e-9)


def test_fit_predict_separable():
    x = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [0, 2]]
    y = [0, 0, 0, 1, 1, 1]
    m = LogisticRegression(learning_rate=0.5, epochs=5000, random_seed=0)
    m.fit(x, y)
    pred = m.predict(x)
    assert pred == y


def test_loss_decreases():
    x = [[i * 0.1, i * 0.05] for i in range(20)]
    y = [1 if i > 10 else 0 for i in range(20)]
    m = LogisticRegression(learning_rate=0.2, epochs=100, random_seed=1)
    m.fit(x, y)
    assert len(m.loss_history) == 100
    assert m.loss_history[-1] < m.loss_history[0]


def test_l2_changes_weights():
    x = [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]
    y = [1, 1, 1, 0]
    m0 = LogisticRegression(learning_rate=0.5, epochs=2000, lambda_l2=0.0, random_seed=2)
    m0.fit(x, y)
    m1 = LogisticRegression(learning_rate=0.5, epochs=2000, lambda_l2=1.0, random_seed=2)
    m1.fit(x, y)
    assert m0.weights != m1.weights


def test_save_load_roundtrip(tmp_path):
    x = [[0, 1], [1, 0], [2, 1]]
    y = [0, 1, 1]
    m = LogisticRegression(learning_rate=0.2, epochs=500, random_seed=3)
    m.fit(x, y)
    path = tmp_path / "m.json"
    m.save(str(path))
    m2 = LogisticRegression.load(str(path))
    assert m2.weights == pytest.approx(m.weights, rel=1e-5)
    assert m2.bias == pytest.approx(m.bias, rel=1e-5)
    assert m2.predict(x) == m.predict(x)


def test_early_stopping_restores_best():
    x_tr = [[i * 0.1, 0.0] for i in range(30)]
    y_tr = [1 if i > 15 else 0 for i in range(30)]
    x_val = [[0.5, 0.0], [1.5, 0.0]]
    y_val = [0, 1]
    m = LogisticRegression(
        learning_rate=0.5,
        epochs=5000,
        early_stopping_patience=2,
        random_seed=4,
    )
    m.fit(x_tr, y_tr, x_val=x_val, y_val=y_val)
    assert len(m.loss_history) < 5000
