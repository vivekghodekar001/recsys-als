<table align="center"><tr><td><img src="assets/logo.webp" alt="recsys-als logo" width="96"></td><td>

# recsys-als

**Real movies. Real ratings. Your recommendations.**

</td></tr></table>

<p align="center"><img src="assets/banner.png" alt="recsys-als banner" width="100%"></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/recsys-als/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://recsys-als.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://recsys-als.vercel.app">https://recsys-als.vercel.app</a></p>

## Overview

ALS matrix factorization with user/item biases, implemented from scratch in NumPy and trained on MovieLens 100K. The live demo performs a real cold-start fold-in: your star ratings solve a ridge problem against the exported item factors, and every recommendation explains which rated movie drove it.

## Highlights

- ALS-WR with biases, implemented from scratch
- Test RMSE 0.9154 vs 1.1155 mean baseline (20,000 ratings)
- Live cold-start fold-in in the browser
- "Because you rated…" explanations
- Input-first: search 200 real titles and rate any of them

## Architecture

```mermaid
flowchart LR
  A[100K ratings] --> B[ALS training]
  B --> C[Item factors + biases]
  D[Your star ratings] --> E[Ridge fold-in]
  C --> E
  E --> F[Ranked recommendations]
```

## Dataset

| Field | Value |
| --- | --- |
| Name | MovieLens 100K |
| Source | https://grouplens.org/datasets/movielens/100k/ |
| Size | 100000 |
| Notes | Real movie ratings from 943 users on 1,682 movies (GroupLens). |

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| Test RMSE | 0.9154 |
| Mean baseline RMSE | 1.1155 |
| Test ratings | 20000 |
| Latent rank | 20 |

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/recsys-als.git
cd recsys-als
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Usage

```python
from recsysals.core import load_movielens, train_als
ratings, movies = load_movielens()
model = train_als(ratings)
```

## Project structure

```text
recsys-als/
├── src/recsysals/        # core logic (dataset loaders, models, evaluation)
├── scripts/run_demo.py    # end-to-end demo on the real dataset
├── tests/test_core.py     # offline unit tests (no network)
├── index.html             # live interactive demo
├── assets/                # logo + banner
└── Dockerfile             # containerized run
```

## Design

The live demo uses a **Maximalist cinema lounge with bento recommendation cards** interface: a compact tabbed app shell (tool first, results and methods one tap away) so the working tool fits the viewport with minimal scrolling.

## Limitations

1998 ratings; popularity bias remains; new movies need ratings before they can be recommended.

## Roadmap

- Expand automated tests around edge cases
- Add dataset versioning notes when upstream data changes
- Benchmark against one additional baseline

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
