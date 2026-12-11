"""How hard a set of controls is for a k-d tree: the measure ``auto`` uses to choose between a
tree and an exact scan. Both return identical canonical prefixes, so the choice affects speed only.

Column counts predict this poorly: data of low intrinsic dimension (a few latent factors, tight
clusters, columns of very different scales) is easy for a tree whatever its width, while broad
data becomes hard from about a dozen columns. The probe measures it directly and
deterministically (no timing, no randomness): a small tree on a fixed subsample of the controls
answers a fixed set of queries, and the share of the subsample it evaluates exactly is returned.
"""
import numpy as np
from sklearn.neighbors import KDTree

PROBE_CONTROLS = 32768    # controls at evenly spaced positions
PROBE_QUERIES = 256       # queries at evenly spaced positions, offset from the sampled controls
PROBE_DEPTH = 16          # neighbors per query
PROBE_LEAF = 48


def tree_difficulty(points, metric='euclidean'):
    """Mean share of the sampled controls a k-d tree evaluates per query: near 0 when the tree
    prunes well, near 1 when it must examine almost every control. Rows with non-finite values
    are left out; with none left the data is treated as hard (1.0)."""
    points = np.asarray(points, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    n = len(points)
    if n == 0:
        return 1.0
    if points.shape[1] == 0:
        return 0.0
    sample = points[np.linspace(0, n - 1, min(n, PROBE_CONTROLS)).astype(np.intp)]
    queries = points[np.linspace(n // (2 * PROBE_QUERIES), n - 1, min(n, PROBE_QUERIES)).astype(np.intp)]
    tree = KDTree(sample, leaf_size=PROBE_LEAF, metric=metric)
    tree.reset_n_calls()
    tree.query(queries, k=min(PROBE_DEPTH, len(sample)))
    return tree.get_n_calls() / (len(queries) * len(sample))
