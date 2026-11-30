"""ALS matrix factorization with user/item biases, trained on real MovieLens 100K ratings."""
import io, urllib.request, zipfile
import numpy as np

ML_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

def load_movielens():
    req = urllib.request.Request(ML_URL, headers={"User-Agent": "Mozilla/5.0"})
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req, timeout=120).read()))
    ratings = []
    for line in z.read("ml-100k/u.data").decode().splitlines():
        u, i, r, _ = line.split("\t"); ratings.append((int(u) - 1, int(i) - 1, float(r)))
    movies = {}
    for line in z.read("ml-100k/u.item").decode("latin-1").splitlines():
        p = line.split("|"); movies[int(p[0]) - 1] = p[1]
    return ratings, movies

class ALS:
    """Alternating least squares with count-scaled regularization (ALS-WR style)."""
    def __init__(self, rank=20, reg=0.1, iters=15, seed=0):
        self.rank, self.reg, self.iters, self.seed = rank, reg, iters, seed
    def fit(self, ratings, n_users, n_items):
        rng = np.random.default_rng(self.seed)
        self.mu = float(np.mean([r for _, _, r in ratings]))
        self.U = rng.normal(0, 0.1, (n_users, self.rank)); self.V = rng.normal(0, 0.1, (n_items, self.rank))
        self.bu = np.zeros(n_users); self.bi = np.zeros(n_items)
        by_u, by_i = {}, {}
        for u, i, r in ratings: by_u.setdefault(u, []).append((i, r)); by_i.setdefault(i, []).append((u, r))
        for _ in range(self.iters):
            for u, rs in by_u.items():
                self.bu[u] = sum(r - self.mu - self.bi[i] - self.U[u] @ self.V[i] for i, r in rs) / (len(rs) + 10)
                A = sum(np.outer(self.V[i], self.V[i]) for i, _ in rs) + self.reg * len(rs) * np.eye(self.rank)
                self.U[u] = np.linalg.solve(A, sum(self.V[i] * (r - self.mu - self.bu[u] - self.bi[i]) for i, r in rs))
            for i, rs in by_i.items():
                self.bi[i] = sum(r - self.mu - self.bu[u] - self.U[u] @ self.V[i] for u, r in rs) / (len(rs) + 10)
                A = sum(np.outer(self.U[u], self.U[u]) for u, _ in rs) + self.reg * len(rs) * np.eye(self.rank)
                self.V[i] = np.linalg.solve(A, sum(self.U[u] * (r - self.mu - self.bu[u] - self.bi[i]) for u, r in rs))
        return self
    def predict(self, u, i):
        return float(np.clip(self.mu + self.bu[u] + self.bi[i] + self.U[u] @ self.V[i], 1, 5))

def evaluate(ratings=None, seed=11):
    if ratings is None: ratings, _ = load_movielens()
    rng = np.random.default_rng(seed); idx = rng.permutation(len(ratings))
    test = [ratings[i] for i in idx[:int(0.2 * len(ratings))]]
    train = [ratings[i] for i in idx[int(0.2 * len(ratings)):]]
    model = ALS().fit(train, 943, 1682)
    rmse = float(np.sqrt(np.mean([(r - model.predict(u, i)) ** 2 for u, i, r in test])))
    base = float(np.sqrt(np.mean([(r - model.mu) ** 2 for _, _, r in test])))
    return {"rmse": round(rmse, 4), "baseline_rmse": round(base, 4), "n_test": len(test)}
