import numpy as np
from recsysals.core import ALS

def _fixture():
    rng = np.random.default_rng(0)
    U = rng.normal(0, 1, (20, 3)); V = rng.normal(0, 1, (15, 3)); ratings = []
    for u in range(20):
        for i in range(15):
            if rng.random() < 0.5:
                ratings.append((u, i, float(np.clip(3.5 + U[u] @ V[i] * 0.5, 1, 5))))
    return ratings

def test_als_beats_mean_baseline():
    ratings = _fixture(); model = ALS(rank=3, iters=15).fit(ratings, 20, 15)
    rmse = np.sqrt(np.mean([(r - model.predict(u, i)) ** 2 for u, i, r in ratings]))
    base = np.sqrt(np.mean([(r - model.mu) ** 2 for _, _, r in ratings]))
    assert rmse < base

def test_predictions_clipped():
    model = ALS(rank=3, iters=5).fit(_fixture(), 20, 15)
    assert 1 <= model.predict(0, 0) <= 5

def test_factors_shapes():
    model = ALS(rank=4, iters=3).fit(_fixture(), 20, 15)
    assert model.U.shape == (20, 4) and model.V.shape == (15, 4)
