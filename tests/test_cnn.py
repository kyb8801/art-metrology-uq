import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from artuq.cnn import SmallCNN, make_cscan, make_dataset, softmax, train


def test_dataset_shapes_and_norm():
    X, y = make_dataset(10, seed=0)
    assert X.shape == (30, 1, 32, 32)
    assert set(y) == {0, 1, 2}
    assert abs(X.mean()) < 1e-6
    assert abs(X.std() - 1.0) < 1e-6


def test_cscan_classes_differ():
    rng = np.random.default_rng(0)
    a = np.mean([make_cscan(rng, 0).std() for _ in range(20)])
    b = np.mean([make_cscan(rng, 1).std() for _ in range(20)])
    assert b > a  # defect adds structure


def test_softmax_rows_sum_to_one():
    z = np.random.default_rng(0).standard_normal((8, 3)) * 10
    p = softmax(z)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(p >= 0)


def test_gradient_check_dense():
    """Finite-difference check of the whole net's loss gradient wrt fc weights."""
    rng = np.random.default_rng(0)
    model = SmallCNN(seed=0)
    X, y = make_dataset(2, seed=0)
    X, y = X[:4], y[:4]
    onehot = np.eye(3)[y]

    def loss_fn():
        p = softmax(model.forward(X))
        return -np.mean(np.sum(onehot * np.log(p + 1e-12), axis=1))

    p = softmax(model.forward(X))
    model.backward(p - onehot)
    dense = model.layers[-1]
    g_analytic = dense.gW.copy()

    eps = 1e-5
    for _ in range(5):
        i = rng.integers(dense.W.shape[0])
        j = rng.integers(dense.W.shape[1])
        old = dense.W[i, j]
        dense.W[i, j] = old + eps
        lp = loss_fn()
        dense.W[i, j] = old - eps
        lm = loss_fn()
        dense.W[i, j] = old
        g_num = (lp - lm) / (2 * eps)
        assert abs(g_num - g_analytic[i, j]) < 1e-4 * max(1.0, abs(g_num))


def test_learns_better_than_chance():
    Xtr, ytr = make_dataset(30, seed=0)
    Xte, yte = make_dataset(15, seed=1)
    model = SmallCNN(seed=0)
    train(model, Xtr, ytr, epochs=3, lr=0.02, seed=0)
    acc = (model.predict_proba(Xte).argmax(axis=1) == yte).mean()
    assert acc > 0.6  # chance = 1/3
