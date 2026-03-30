import pytest

from logistic_regression import LogisticRegression
from pipeline import load_pipeline, save_pipeline
from preprocessing import StandardScaler


def test_pipeline_roundtrip(tmp_path):
    x = [[0.0, 1.0], [1.0, 0.0]]
    y = [0, 1]
    s = StandardScaler()
    xt = s.fit_transform(x)
    m = LogisticRegression(learning_rate=0.5, epochs=1000, random_seed=0)
    m.fit(xt, y)
    path = tmp_path / "pipe.json"
    save_pipeline(m, s, str(path))
    m2, s2 = load_pipeline(str(path))
    assert s2 is not None
    x2 = s2.transform(x)
    assert m2.predict(x2) == m.predict(xt)
