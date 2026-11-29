"""Sparse spatial autocorrelation statistics, independent of QGIS."""

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import norm

try:
    from .i18n import tr
except ImportError:  # the numerical routines can also run without the plugin package

    def tr(text):
        return text


def distance_weights(points, mode, k=8, band=0.0, symmetric=True):
    n = len(points)
    tree = cKDTree(points)
    if mode == "knn":
        if not 1 <= k < n:
            raise ValueError(
                tr("The number of neighbours must be at least 1 and smaller than the number of observations.")
            )
        if n * k > 3_000_000:
            raise ValueError(
                tr("The neighbourhood has too many links. Use fewer neighbours or a smaller distance band.")
            )
        _, ids = tree.query(points, k=k + 1)
        rows = np.repeat(np.arange(n), k)
        cols = np.concatenate([a[a != i][:k] for i, a in enumerate(ids)])
        w = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        return w.maximum(w.T).tocsr() if symmetric else w
    if band <= 0:
        band = float(tree.query(points, k=2)[0][:, 1].max())
        band = np.nextafter(band, np.inf)
    if not np.isfinite(band) or band <= 0:
        raise ValueError(tr("A positive distance band is required."))
    if tree.count_neighbors(tree, band) - n > 6_000_000:
        raise ValueError(tr("The neighbourhood has too many links. Use fewer neighbours or a smaller distance band."))
    pairs = tree.query_pairs(band, output_type="ndarray")
    rows = pairs.ravel()
    cols = pairs[:, ::-1].ravel()
    weights = np.ones(len(rows))
    if mode == "inverse":
        d = np.linalg.norm(points[rows] - points[cols], axis=1)
        if (d == 0).any():
            raise ValueError(
                tr(
                    "Inverse distance weights are undefined for features at identical locations. Use a distance band or k nearest neighbours."
                )
            )
        weights = 1 / d
    return sparse.csr_matrix((weights, (rows, cols)), shape=(n, n))


def standardize(w):
    totals = np.asarray(w.sum(axis=1)).ravel()
    return (sparse.diags(np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)) @ w).tocsr()


def weight_sums(w):
    """S0, S1 and S2 of a (possibly asymmetric) sparse weights matrix, as in Cliff and Ord."""
    w = sparse.csr_matrix(w, dtype=float)
    t = (w + w.T).tocsr()
    s0 = float(w.sum())
    s1 = 0.5 * float(t.multiply(t).sum())
    s2 = float(np.sum((np.asarray(w.sum(axis=1)).ravel() + np.asarray(w.sum(axis=0)).ravel()) ** 2))
    return s0, s1, s2


def folded_pseudo_p(sims, observed):
    """GeoDa / PySAL esda pseudo p-value: (M+1)/(R+1) counted in the nearer tail."""
    larger = int(np.count_nonzero(sims >= observed))
    larger = min(larger, len(sims) - larger)
    return (larger + 1) / (len(sims) + 1)


def global_test(x, w, kind, permutations, seed, callback=lambda i: None):
    """Global Moran I or Geary C with both kinds of inference used by GeoDa and PySAL esda.

    Analytical: z under the randomisation assumption and a two-sided normal p-value.
    Permutation: folded, one-sided pseudo p-value, identical in meaning to the local statistics.
    Returns a dict with statistic, expected, variance, z_rand, p_rand, z_sim, p_sim, sims.
    """
    n = len(x)
    z = x - x.mean()
    denom = z @ z
    s0, s1, s2 = weight_sums(w)
    if denom <= 0 or s0 <= 0:
        raise ValueError(tr("The analysis field is constant or the weights matrix has no links."))
    if n < 4:
        raise ValueError(tr("At least four observations are required."))
    n2 = n * n
    s02 = s0 * s0
    k = (np.sum(z**4) / n) / ((denom / n) ** 2)
    if kind == "moran":
        expected = -1 / (n - 1)
        variance = (n * ((n2 - 3 * n + 3) * s1 - n * s2 + 3 * s02) - k * ((n2 - n) * s1 - 2 * n * s2 + 6 * s02)) / (
            (n - 1) * (n - 2) * (n - 3) * s02
        ) - expected**2
        stat = lambda v: float(n * (v @ (w @ v)) / (s0 * denom))
    else:
        expected = 1.0
        degrees = np.asarray(w.sum(axis=0)).ravel() + np.asarray(w.sum(axis=1)).ravel()
        variance = (
            (n - 1) * s1 * (n2 - 3 * n + 3 - (n - 1) * k)
            - 0.25 * (n - 1) * s2 * (n2 + 3 * n - 6 - (n2 - n + 2) * k)
            + s02 * (n2 - 3 - (n - 1) ** 2 * k)
        ) / (n * (n - 2) * (n - 3) * s02)
        stat = lambda v: float((n - 1) * (degrees @ (v * v) - 2 * v @ (w @ v)) / (2 * s0 * denom))
    obs = stat(z)
    z_rand = (obs - expected) / np.sqrt(variance) if variance > 0 else np.nan
    p_rand = float(2 * norm.sf(abs(z_rand))) if np.isfinite(z_rand) else np.nan
    rng = np.random.default_rng(seed)
    sims = np.empty(permutations)
    for i in range(permutations):
        callback(i)
        sims[i] = stat(rng.permutation(z))
    sd = sims.std(ddof=1) if permutations > 1 else 0
    return dict(
        statistic=obs,
        expected=expected,
        variance=variance,
        z_rand=z_rand,
        p_rand=p_rand,
        z_sim=(obs - sims.mean()) / sd if sd > 0 else np.nan,
        p_sim=folded_pseudo_p(sims, obs) if permutations else np.nan,
        sims=sims,
    )


def local_moran(x, w, permutations, seed, callback=lambda i: None):
    """Anselin's local Moran I with the conventions of GeoDa and PySAL esda.

    Values are standardised with the sample variance (n−1), so I_i = (n−1) z_i Σ_j w_ij z_j / Σ z².
    Conditional permutation keeps the focal value fixed and draws the other values without
    replacement. As in esda, one set of random draws is shared by all observations, which
    makes the calculation fast. The pseudo p-value is folded and one-sided: (M+1)/(R+1),
    where M counts the permutations at least as extreme as the observed value in the nearer tail.
    Cluster codes follow GeoDa: 1 High-High, 2 Low-Low, 3 Low-High, 4 High-Low.
    """
    n = len(x)
    z = x - x.mean()
    s2 = np.sum(z * z) / (n - 1)
    if s2 <= 0:
        raise ValueError(tr("The analysis field is constant."))
    w = sparse.csr_matrix(w)
    degree = np.diff(w.indptr)
    kmax = int(degree.max()) if n else 0
    if kmax >= n:
        raise ValueError(tr("The number of neighbours must be at least 1 and smaller than the number of observations."))
    if w.nnz * permutations > 400_000_000 or permutations * kmax > 50_000_000:
        raise ValueError(tr("The permutation workload is too large. Use fewer permutations or neighbours."))
    z = z / np.sqrt(s2)
    lag = w @ z
    obs = z * lag
    p = np.full(n, np.nan)
    expected = np.full(n, np.nan)
    rng = np.random.default_rng(seed)
    # Draws from 0..n-2 without replacement; index j >= i is shifted by one to skip the focal unit.
    draws = np.empty((permutations, kmax), dtype=np.int64)
    for r in range(permutations):
        draws[r] = rng.choice(n - 1, kmax, replace=False)
    for i in range(n):
        callback(i)
        a, b = w.indptr[i : i + 2]
        k = b - a
        if not k:
            continue
        weights = w.data[a:b]
        expected[i] = -z[i] ** 2 * weights.sum() / (n - 1)
        ids = draws[:, :k]
        ids = ids + (ids >= i)
        sims = z[i] * (z[ids] @ weights)
        p[i] = folded_pseudo_p(sims, obs[i])
    quadrant = np.select(
        [(z > 0) & (lag > 0), (z < 0) & (lag < 0), (z < 0) & (lag > 0), (z > 0) & (lag < 0)], [1, 2, 3, 4], 0
    )
    return obs, expected, p, z, lag, quadrant


def gi_star(x, w):
    n = len(x)
    sd = x.std()
    if sd <= 0:
        raise ValueError(tr("The analysis field is constant."))
    s0 = np.asarray(w.sum(axis=1)).ravel()
    s2 = np.asarray(w.multiply(w).sum(axis=1)).ravel()
    denom = sd * np.sqrt(np.maximum(0, (n * s2 - s0 * s0) / (n - 1)))
    valid = denom > np.finfo(float).eps * sd * np.maximum(s0, 1e-300)
    z = np.divide(w @ (x - x.mean()), denom, out=np.full(n, np.nan), where=valid)
    return z, 2 * norm.sf(abs(z))
