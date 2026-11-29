import numpy as np
from recsysals.core import make_ratings, ALS, evaluate

def test_ratings_masked():
    R, mask = make_ratings(n_users=10, n_items=8)
    assert R.shape == (10, 8) and (R[~mask] == 0).all()

def test_als_fits_shapes():
    R, mask = make_ratings(n_users=12, n_items=9)
    m = ALS(rank=4, iters=3).fit(R, mask)
    assert m.predict_all().shape == (12, 9)

def test_evaluate_beats_baseline():
    res = evaluate()
    assert res["test_rmse"] < res["mean_baseline_rmse"]
