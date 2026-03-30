import pytest

from data import load_csv, train_val_test_split


def test_train_val_test_split_sizes():
    x = [[i] for i in range(100)]
    y = list(range(100))
    xt, xv, xte, yt, yv, yte = train_val_test_split(
        x, y, test_ratio=0.2, val_ratio=0.1, random_seed=0
    )
    assert len(xt) + len(xv) + len(xte) == 100
    assert len(xte) == 20
    assert len(xv) == 10


def test_load_csv_sample(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("a,b,y\n0,0,0\n1,1,1\n", encoding="utf-8")
    x, y = load_csv(str(p), label_column="y", has_header=True)
    assert x == [[0.0, 0.0], [1.0, 1.0]]
    assert y == [0, 1]
