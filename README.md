# recsys-als

**A recommender system built from scratch — alternating-least-squares matrix factorization in pure NumPy, evaluated with RMSE and precision@k.**

## Features
- ALS implementation from scratch (user/item factor updates with ridge regularization)
- Synthetic ratings generated from known latent factors, so recovery can be measured
- Held-out evaluation: RMSE vs. a global-mean baseline and precision@5
- No recommender libraries — every update step is explicit NumPy

## Architecture
```text
synthetic ratings + mask ─► ALS (alternate U / V ridge solves)
                                  │
held-out ratings ─────────► RMSE + precision@5 vs. mean baseline
```

## Quickstart
```bash
git clone <this-repo-url>
cd recsys-als
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Usage
```python
from recsysals.core import evaluate
evaluate()  # -> {"test_rmse": ..., "mean_baseline_rmse": ..., "precision_at_5": ...}
```

## Results (measured)
Synthetic ratings: 60 users × 40 items, rank-5 ground truth, 35% density, 158 held-out ratings (seed 11):

| Metric | Value |
|---|---:|
| ALS test RMSE | **0.9094** |
| Global-mean baseline RMSE | 1.0230 |
| Precision@5 | 0.1027 |

Tests: 3 passed.

## Limitations
- Synthetic ratings only; no cold-start handling for new users/items
- Explicit-feedback ALS; no implicit-feedback weighting or biases per user/item beyond a global mean
- Dense NumPy loops — fine for demos, not for million-scale catalogs

## Roadmap
- User/item bias terms and implicit-feedback ALS
- Ranking metrics (NDCG, recall@k) and popularity baseline
- Sparse-matrix implementation for scale

## Tech stack
Python, NumPy, pytest. MIT license.
