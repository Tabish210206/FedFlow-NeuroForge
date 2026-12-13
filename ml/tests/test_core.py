"""Core correctness checks. Run from the ml/ folder:  python tests/test_core.py   (or: python -m pytest -q tests)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedflow.models import MODELS, flatten, unflatten, huber_grad  # noqa: E402
from fedflow.fl import pairwise_masks, gaussian_rdp_epsilon  # noqa: E402


def _loss(model, p, x, y):
    pred, _ = model.forward(p, x)
    r = pred - y
    a = np.abs(r)
    return np.where(a <= 1, 0.5 * r ** 2, a - 0.5).mean()


def _grad_check(name):
    rng = np.random.default_rng(0)
    model = MODELS[name]()
    p = model.init(1)
    lags = rng.normal(size=(5, 12))
    x = model.featurize(lags, rng.random(5), (rng.random(5) > 0.7).astype(float))
    y = rng.normal(size=(5, 4))
    pred, cache = model.forward(p, x)
    g = flatten(model.backward(p, cache, huber_grad(pred, y)[1]))
    v = flatten(p)
    idx = rng.choice(len(v), 40, replace=False)
    num = np.zeros(len(idx))
    for k, i in enumerate(idx):
        for s in (1, -1):
            w = v.copy(); w[i] += s * 1e-5
            num[k] += s * _loss(model, unflatten(w, p), x, y)
        num[k] /= 2e-5
    rel = np.linalg.norm(num - g[idx]) / (np.linalg.norm(num) + np.linalg.norm(g[idx]) + 1e-12)
    return rel


def test_gradients_mlp():
    assert _grad_check("mlp") < 1e-5


def test_gradients_gru():
    assert _grad_check("gru") < 1e-5


def test_secure_aggregation_masks_cancel():
    ids = [0, 1, 2, 3, 4]
    masks = pairwise_masks(ids, dim=100, round_seed=3)
    assert np.allclose(sum(masks.values()), 0.0, atol=1e-9)
    assert all(np.linalg.norm(m) > 1 for m in masks.values())   # each single mask hides its update


def test_privacy_accountant_monotone():
    e1 = gaussian_rdp_epsilon(1.0, 40)
    e2 = gaussian_rdp_epsilon(2.0, 40)
    assert e2 < e1                                               # more noise -> smaller epsilon


if __name__ == "__main__":
    for f in [test_gradients_mlp, test_gradients_gru, test_secure_aggregation_masks_cancel, test_privacy_accountant_monotone]:
        f(); print("ok ", f.__name__)
