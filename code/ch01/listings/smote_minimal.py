import numpy as np
from sklearn.neighbors import NearestNeighbors

def smote(X_min, n_new, k=5, seed=0):
    """Generate n_new synthetic minority examples (Chawla et al., 2002)."""
    rng = np.random.default_rng(seed)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_min)
    _, idx = nn.kneighbors(X_min)                 # idx[:, 0] is the point itself
    base = rng.integers(0, len(X_min), n_new)      # random minority examples
    neigh = idx[base, rng.integers(1, k + 1, n_new)]   # one of their k neighbours
    gap = rng.random((n_new, 1))                   # random position on the segment
    return X_min[base] + gap * (X_min[neigh] - X_min[base])
