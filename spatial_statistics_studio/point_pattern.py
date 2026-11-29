"""Planar point-pattern numerical routines (coordinates in metres, no QGIS dependency)."""

import numpy as np
from scipy.spatial import cKDTree, distance
from scipy.stats import norm


def nearest(points):
    d, j = cKDTree(points).query(points, k=2)
    # With coincident points the first returned index need not be self.
    i = np.arange(len(points))
    use = j[:, 0] == i
    return np.where(use, d[:, 1], d[:, 0]), np.where(use, j[:, 1], j[:, 0])


def nna(points, bounds, area=None):
    n = len(points)
    width, height = np.asarray(bounds[2:]) - bounds[:2]
    area = width * height if area is None else float(area)
    d, j = nearest(points)
    expected = 0.5 * np.sqrt(area / n)
    se = 0.26136 * np.sqrt(area) / n
    z = (d.mean() - expected) / se
    return d, j, expected, z, 2 * norm.sf(abs(z))


def ellipse(points, weights=None, scale=1):
    w = np.ones(len(points)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    center = w @ points
    centered = points - center
    cov = (centered * w[:, None]).T @ centered
    eig, vec = np.linalg.eigh(cov)
    eig, vec = eig[::-1], vec[:, ::-1]
    axes = np.sqrt(np.maximum(eig, 0)) * scale
    direction = float(np.degrees(np.arctan2(vec[0, 0], vec[1, 0])) % 180)
    if np.isclose(eig[0], eig[1], rtol=1e-8, atol=0):
        direction = np.nan
    angle = np.linspace(0, 2 * np.pi, 181)
    ring = center + (np.column_stack((np.cos(angle), np.sin(angle))) * axes) @ vec.T
    return center, axes, direction, ring, float(np.sqrt(np.trace(cov)))


def ripley(points, bounds, radii, correction=True):
    """Translation correction for a rectangular observation window, ordered pairs."""
    width, height = np.asarray(bounds[2:]) - bounds[:2]
    area = width * height
    pairs = cKDTree(points).query_pairs(float(radii[-1]), output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(len(radii))
    delta = np.abs(points[pairs[:, 0]] - points[pairs[:, 1]])
    d = np.hypot(delta[:, 0], delta[:, 1])
    w = area / ((width - delta[:, 0]) * (height - delta[:, 1])) if correction else np.ones(len(d))
    order = np.argsort(d)
    cumulative = np.r_[0.0, np.cumsum(w[order])]
    counts = cumulative[np.searchsorted(d[order], radii, side="right")]
    return 2 * area * counts / (len(points) * (len(points) - 1))


def polygon_ripley(points, area, radii, edge_distances=None):
    """Reduced-sample border estimator; each eligible centre counts all neighbours."""
    tree = cKDTree(points)
    pairs = tree.query_pairs(float(radii[-1]), output_type="ndarray")
    dist = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    result = []
    for r in radii:
        eligible = np.ones(len(points), bool) if edge_distances is None else edge_distances >= r
        m = int(eligible.sum())
        if not m:
            raise ValueError("no interior centres at this radius")
        q = pairs[dist <= r]
        count = eligible[q[:, 0]].sum() + eligible[q[:, 1]].sum()
        result.append(area * count / (m * (len(points) - 1)))
    return np.asarray(result)


def csr(points, bounds, radii, simulations, seed, correction, callback=lambda i: None, window=None):
    def curve(pts):
        k = (
            ripley(pts, bounds, radii, correction)
            if window is None
            else polygon_ripley(pts, window.area, radii, window.edge_distances(pts) if correction else None)
        )
        return np.sqrt(k / np.pi) - radii

    observed = curve(points)
    rng = np.random.default_rng(seed)
    curves = []
    for i in range(simulations):
        callback(i)
        sample = (
            rng.uniform(bounds[:2], bounds[2:], size=points.shape)
            if window is None
            else window.sample(rng, len(points))
        )
        curves.append(curve(sample))
    curves = np.asarray(curves)
    # Exchangeable Monte Carlo test, maximum absolute deviation from CSR reference.
    p = (1 + np.count_nonzero(np.max(np.abs(curves), axis=1) >= np.max(np.abs(observed)))) / (simulations + 1)
    return (
        observed,
        np.quantile(curves, 0.025, axis=0),
        np.quantile(curves, 0.975, axis=0),
        np.median(curves, axis=0),
        p,
    )


def bandwidths(points, auto=True, manual=0, callback=lambda: None):
    n = len(points)
    scale = float(np.sqrt(np.mean(np.var(points, axis=0, ddof=1))))
    if auto and (not np.isfinite(scale) or scale <= 0):
        raise ValueError("zero spread")
    rule = scale * n ** (-1 / 6)
    base = rule if auto else manual
    hs = base * np.array([0.5, 0.75, 1, 1.5, 2])
    scores = np.full(len(hs), np.nan)
    if n <= 4000:
        # Exact leave-one-out log likelihood with log-sum-exp for underflow safety.
        from scipy.special import logsumexp

        scores[:] = 0
        for start in range(0, n, 256):
            callback()
            stop = min(start + 256, n)
            d2 = distance.cdist(points[start:stop], points, "sqeuclidean")
            d2[np.arange(stop - start), np.arange(start, stop)] = np.inf
            for j, h in enumerate(hs):
                scores[j] += np.sum(logsumexp(-d2 / (2 * h * h), axis=1) - np.log((n - 1) * 2 * np.pi * h * h))
        scores /= n
    h = float(hs[np.nanargmax(scores)]) if auto and np.isfinite(scores).any() else float(base)
    return h, hs, scores


def adaptive_bandwidth(points, h, callback=lambda: None):
    tree = cKDTree(points)
    logpilot = np.empty(len(points))
    for start in range(0, len(points), 256):
        callback()
        for j, ids in enumerate(tree.query_ball_point(points[start : start + 256], 4 * h)):
            d2 = np.sum((points[ids] - points[start + j]) ** 2, axis=1)
            logpilot[start + j] = np.log(np.exp(-d2 / (2 * h * h)).sum())
    return h * np.exp(np.clip(-0.5 * (logpilot - logpilot.mean()), np.log(0.25), np.log(4.0)))


def density_grid(points, bandwidth, bounds, cell, callback=lambda i: None):
    """Gaussian event intensity per km², truncated at four bandwidths."""
    h = np.broadcast_to(bandwidth, (len(points),))
    xmin, ymin, xmax, ymax = bounds
    nx, ny = int(np.ceil((xmax - xmin) / cell)), int(np.ceil((ymax - ymin) / cell))
    if nx * ny > 1_000_000 or min(nx, ny) < 1:
        raise ValueError("grid size")
    # Conservative work estimate, protects against accidental enormous jobs.
    widths = np.minimum(nx, np.ceil(8 * h / cell) + 2)
    heights = np.minimum(ny, np.ceil(8 * h / cell) + 2)
    if np.sum(widths * heights) > 250_000_000:
        raise ValueError("grid work")
    grid = np.zeros((ny, nx), dtype=float)
    for i, ((x, y), b) in enumerate(zip(points, h)):
        if i % 64 == 0:
            callback(i)
        ix0 = max(0, int(np.ceil((x - 4 * b - xmin) / cell - 0.5)))
        ix1 = min(nx, int(np.floor((x + 4 * b - xmin) / cell - 0.5)) + 1)
        iy0 = max(0, int(np.ceil((y - 4 * b - ymin) / cell - 0.5)))
        iy1 = min(ny, int(np.floor((y + 4 * b - ymin) / cell - 0.5)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        dx = (xmin + (np.arange(ix0, ix1) + 0.5) * cell - x) ** 2
        dy = (ymin + (np.arange(iy0, iy1) + 0.5) * cell - y) ** 2
        d2 = dy[:, None] + dx[None, :]
        grid[iy0:iy1, ix0:ix1] += np.where(d2 <= 16 * b * b, np.exp(-d2 / (2 * b * b)), 0) * (1e6 / (2 * np.pi * b * b))
    return grid[::-1], ymin + ny * cell
