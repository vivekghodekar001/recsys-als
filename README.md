<p align="center"><img src="assets/banner.png" alt="recsys-als banner" width="100%"></p>

<h1 align="center">recsys-als</h1>
<p align="center"><b>A recommender system built from scratch — alternating-least-squares matrix factorization in pure NumPy, evaluated with RMSE and precision@k.</b></p>

<p align="center">
  <a href="https://github.com/vivekghodekar001/recsys-als/actions/workflows/ci.yml"><img src="https://github.com/vivekghodekar001/recsys-als/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
  <a href="https://recsys-als.vercel.app"><img src="https://img.shields.io/badge/demo-live-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <b>Live demo:</b> <a href="https://recsys-als.vercel.app">https://recsys-als.vercel.app</a></p>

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
git clone https://github.com/vivekghodekar001/recsys-als.git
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

---

<p align="right"><sub>Demo project · synthetic/bundled data · metrics measured from local runs</sub></p>
