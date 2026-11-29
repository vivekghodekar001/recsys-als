import numpy as np

def make_ratings(n_users=60, n_items=40, rank=5, density=0.35, seed=11):
    # Synthetic ratings from latent factors plus noise, observed via a mask.
    rng = np.random.default_rng(seed)
    U = rng.normal(0, 1, (n_users, rank)); V = rng.normal(0, 1, (n_items, rank))
    full = 3.5 + U @ V.T * 0.5 + rng.normal(0, 0.4, (n_users, n_items))
    full = np.clip(full, 1.0, 5.0)
    mask = rng.random((n_users, n_items)) < density
    return np.where(mask, full, 0.0), mask

class ALS:
    # Alternating least squares matrix factorization, implemented from scratch.
    def __init__(self, rank=5, reg=0.5, iters=30, seed=0):
        self.rank, self.reg, self.iters, self.seed = rank, reg, iters, seed

    def fit(self, R, mask):
        rng = np.random.default_rng(self.seed)
        n_users, n_items = R.shape
        self.U = rng.normal(0, 0.1, (n_users, self.rank))
        self.V = rng.normal(0, 0.1, (n_items, self.rank))
        self.bias = float(R[mask].mean())
        for _ in range(self.iters):
            for u in range(n_users):
                idx = np.where(mask[u])[0]
                A = self.V[idx].T @ self.V[idx] + self.reg * np.eye(self.rank)
                self.U[u] = np.linalg.solve(A, self.V[idx].T @ (R[u, idx] - self.bias))
            for i in range(n_items):
                idx = np.where(mask[:, i])[0]
                A = self.U[idx].T @ self.U[idx] + self.reg * np.eye(self.rank)
                self.V[i] = np.linalg.solve(A, self.U[idx].T @ (R[idx, i] - self.bias))
        return self

    def predict_all(self):
        return self.bias + self.U @ self.V.T

def evaluate(seed=11, k=5):
    R, mask = make_ratings(seed=seed)
    rng = np.random.default_rng(seed + 1)
    test_mask = mask & (rng.random(R.shape) < 0.2)
    train_mask = mask & ~test_mask
    model = ALS().fit(np.where(train_mask, R, 0.0), train_mask)
    P = np.clip(model.predict_all(), 1.0, 5.0)
    rmse = float(np.sqrt(np.mean((R[test_mask] - P[test_mask]) ** 2)))
    base = float(np.sqrt(np.mean((R[test_mask] - R[train_mask].mean()) ** 2)))
    hits = total = 0
    for u in range(R.shape[0]):
        relevant = set(np.where(test_mask[u] & (R[u] >= 4.0))[0])
        if not relevant: continue
        scores = P[u].copy(); scores[train_mask[u]] = -np.inf
        topk = set(np.argsort(scores)[::-1][:k])
        hits += len(topk & relevant); total += k
    return {"test_rmse": round(rmse, 4), "mean_baseline_rmse": round(base, 4),
            "precision_at_5": round(hits / total, 4) if total else 0.0,
            "n_test_ratings": int(test_mask.sum())}
