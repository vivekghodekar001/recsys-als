<p align="center"><img src="assets/banner.png" alt="recsys-als banner" width="100%"></p>

<h1 align="center">recsys-als</h1>

<p align="center"><strong>Matrix factorization, built from scratch.</strong></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/recsys-als/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://recsys-als.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://recsys-als.vercel.app">https://recsys-als.vercel.app</a></p>

recsys-als implements alternating least squares with user/item biases in pure NumPy and trains it on the real MovieLens 100K dataset (100,000 ratings from 943 users). The web tool recommends real movies from exported item factors: rate a few films and it computes your factor live.

## Dataset

**MovieLens 100K** — Real movie ratings from 943 users on 1,682 movies (GroupLens). Source: https://grouplens.org/datasets/movielens/100k/

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| ALS test RMSE | 0.9154 |
| Mean-baseline RMSE | 1.1155 |
| Held-out ratings | 20000 |
| Latent rank | 20 |

## Features

- ALS with biases and count-scaled regularization
- Held-out RMSE evaluation vs mean baseline
- Cold-start recommendations from user ratings in the browser
- Real MovieLens titles and factors

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/recsys-als.git
cd recsys-als
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Limitations

Explicit-feedback ALS only; no content features or session context. New items need ratings before they can be recommended.

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
