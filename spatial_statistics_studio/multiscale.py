"""Numerical components of square- and hexagon-grid MAUP sensitivity analysis (no QGIS)."""

import re
import numpy as np
from scipy import sparse
from . import autocorrelation as ac
from .core import adjusted_p

try:
    from .i18n import tr
except ImportError:  # the numerical routines can also run without the plugin package

    def tr(text):
        return text


def scales_from_text(text):
    sizes = sorted(set(float(v) for v in re.split(r"[,;\s]+", text.strip()) if v))
    if not 2 <= len(sizes) <= 8 or not all(np.isfinite(s) and s > 0 for s in sizes):
        raise ValueError(tr("Specify 2–8 distinct positive grid sizes in metres."))
    return sizes


# Centre spacing of a hexagon whose area equals the area of a square with the same nominal size.
HEX_SPACING = np.sqrt(2 / np.sqrt(3))


class Lattice:
    """Square or pointy-top hexagonal tessellation with a metric origin.

    The nominal size is the side of the square. A hexagon of the same nominal size has the same
    area (size²), so counts and densities of the two shapes are directly comparable. Hexagon keys
    are axial coordinates (q, r) with basis vectors (d, 0) and (d/2, d·√3/2), d being the centre spacing.
    """

    def __init__(self, shape, size, origin):
        self.shape = shape
        self.size = float(size)
        self.origin = np.asarray(origin, float)
        if shape == "hexagon":
            self.d = self.size * HEX_SPACING
            self.h = self.d * np.sqrt(3) / 2
            self.radius = self.d / np.sqrt(3)

    def candidates(self, bounds):
        bounds = np.asarray(bounds, float)
        ox, oy = self.origin
        if self.shape == "square":
            lower = np.floor((bounds[:2] - self.origin) / self.size)
            upper = np.ceil((bounds[2:] - self.origin) / self.size)
            if not np.isfinite([lower, upper]).all() or np.max(np.abs([lower, upper])) > 1e8:
                raise ValueError(tr("Grid size is too small for this study extent."))
            total = int(upper[0] - lower[0]) * int(upper[1] - lower[1])
            if total > 30000:
                raise ValueError(tr("More than 30,000 candidate cells in one grid; increase grid size."))
            return [(a, b) for a in range(int(lower[0]), int(upper[0])) for b in range(int(lower[1]), int(upper[1]))]
        r0 = int(np.floor((bounds[1] - oy) / self.h)) - 1
        r1 = int(np.ceil((bounds[3] - oy) / self.h)) + 1
        width = (bounds[2] - bounds[0]) / self.d + 3
        if (r1 - r0) * width > 30000:
            raise ValueError(tr("More than 30,000 candidate cells in one grid; increase grid size."))
        keys = []
        for r in range(r0, r1 + 1):
            q0 = int(np.floor((bounds[0] - ox) / self.d - r / 2)) - 1
            q1 = int(np.ceil((bounds[2] - ox) / self.d - r / 2)) + 1
            keys.extend((q, r) for q in range(q0, q1 + 1))
        return keys

    def centres(self, keys):
        k = np.asarray(keys, dtype=float).reshape(-1, 2)
        if self.shape == "square":
            return self.origin + (k + 0.5) * self.size
        return self.origin + np.column_stack([k[:, 0] * self.d + k[:, 1] * self.d / 2, k[:, 1] * self.h])

    def corners(self, key):
        """Outline in metres, counter-clockwise, without the closing vertex."""
        if self.shape == "square":
            x, y = self.origin + np.asarray(key, float) * self.size
            s = self.size
            return [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]
        cx, cy = self.centres([key])[0]
        angles = np.radians(30 + 60 * np.arange(6))
        return list(zip(cx + self.radius * np.cos(angles), cy + self.radius * np.sin(angles)))

    def locate(self, points):
        p = np.asarray(points, float) - self.origin
        if self.shape == "square":
            return np.floor(p / self.size).astype(np.int64)
        r = p[:, 1] / self.h
        q = p[:, 0] / self.d - r / 2
        s = -q - r
        rq, rr, rs = np.round(q), np.round(r), np.round(s)
        dq, dr, ds = abs(rq - q), abs(rr - r), abs(rs - s)
        fix_q = (dq > dr) & (dq > ds)
        fix_r = ~fix_q & (dr > ds)
        rq = np.where(fix_q, -rr - rs, rq)
        rr = np.where(fix_r, -rq - rs, rr)
        return np.column_stack([rq, rr]).astype(np.int64)

    def steps(self, mode):
        if self.shape == "hexagon":  # Queen and Rook coincide: six neighbours across an edge.
            return [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
        steps = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        return steps + [(1, 1), (1, -1), (-1, 1), (-1, -1)] if mode == "queen" else steps


def grid_limits(bounds, size, origin):
    lower = np.floor((np.asarray(bounds[:2]) - origin) / size)
    upper = np.ceil((np.asarray(bounds[2:]) - origin) / size)
    if not np.isfinite([lower, upper]).all() or np.max(np.abs([lower, upper])) > 1e8:
        raise ValueError(tr("Grid size is too small for this study extent."))
    return lower.astype(np.int64), upper.astype(np.int64)


def assign_counts(points, keys, size, origin, lattice=None):
    """Half-open square cells, nearest-centre hexagons. A point on the outer boundary moves to
    the adjacent cell that has positive area inside the study polygon."""
    lattice = lattice or Lattice("square", size, origin)
    lookup = {tuple(k): i for i, k in enumerate(np.asarray(keys).tolist())}
    counts = np.zeros(len(keys), dtype=np.int64)
    points = np.asarray(points, float)
    if not len(points):
        return counts
    located = lattice.locate(points)
    for xy, ij in zip(points, located):
        j = lookup.get(tuple(int(v) for v in ij))
        if j is None:
            near = [(int(ij[0]) + a, int(ij[1]) + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
            near = [k for k in near if k in lookup]
            if near:
                centres = lattice.centres(near)
                best = int(np.argmin(((centres - xy) ** 2).sum(1)))
                if np.sqrt(((centres[best] - xy) ** 2).sum()) <= lattice.size * 1.5:
                    j = lookup[near[best]]
        if j is None:
            raise ValueError(tr("A point could not be assigned to a positive-area cell."))
        counts[j] += 1
    return counts


def grid_weights(keys, mode, size, k=8, band=0, lattice=None):
    lattice = lattice or Lattice("square", size, (0, 0))
    n = len(keys)
    if mode in ("queen", "rook"):
        lookup = {tuple(a): i for i, a in enumerate(np.asarray(keys).tolist())}
        pairs = [
            (i, lookup[(a + dx, b + dy)])
            for i, (a, b) in enumerate(np.asarray(keys).tolist())
            for dx, dy in lattice.steps(mode)
            if (a + dx, b + dy) in lookup
        ]
        if not pairs:
            return sparse.csr_matrix((n, n), dtype=float)
        i, j = np.asarray(pairs).T
        return sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    if mode == "knn" and k >= n:
        raise ValueError(tr("K must be smaller than the number of cells at every scale."))
    return ac.distance_weights(lattice.centres(keys), mode, k, band, True)


def analyse(values, raw, permutations, seed, fdr=True, row=True, lisa=False, callback=lambda i: None):
    n = len(values)
    degree = np.diff(raw.indptr)
    keep = degree > 0
    out = {
        k: np.full(n, np.nan) for k in ("gi_z", "gi_p", "gi_fdr", "gi_bin", "local_i", "lisa_p", "lisa_fdr", "lisa_cls")
    }
    metrics = dict(
        n_test=int(keep.sum()),
        islands=int((~keep).sum()),
        moran=np.nan,
        moran_p=np.nan,
        geary=np.nan,
        geary_p=np.nan,
        status="ok",
    )
    if keep.sum() < 3 or np.ptp(values[keep]) == 0:
        metrics["status"] = tr("insufficient or constant data")
        return metrics, out, degree
    v = values[keep]
    w = raw[keep][:, keep].tocsr()
    w.sort_indices()
    ww = ac.standardize(w) if row else w
    if ww.nnz * permutations > 200_000_000:
        raise ValueError(
            tr("The global permutation workload exceeds the safety limit. Use fewer permutations or a coarser grid.")
        )
    for kind in ("moran", "geary"):
        r = ac.global_test(v, ww, kind, permutations, seed, callback)
        metrics[kind] = r["statistic"]
        metrics[kind + "_p"] = r["p_sim"]
    g = (w - sparse.diags(w.diagonal()) + sparse.identity(w.shape[0])).tocsr()
    g.eliminate_zeros()
    z, p = ac.gi_star(v, ac.standardize(g) if row else g)
    adj = adjusted_p(p)
    q = adj if fdr else p
    cls = np.where(np.isfinite(z), np.sign(z) * np.select([q <= 0.01, q <= 0.05, q <= 0.10], [3, 2, 1], 0), np.nan)
    for name, a in zip(("gi_z", "gi_p", "gi_fdr", "gi_bin"), (z, p, adj, cls)):
        out[name][keep] = a
    if lisa:
        local, _, p, _, _, quadrant = ac.local_moran(v, ww, permutations, seed, callback)
        adj = adjusted_p(p)
        for name, a in zip(
            ("local_i", "lisa_p", "lisa_fdr", "lisa_cls"),
            (local, p, adj, np.where((adj if fdr else p) <= 0.05, quadrant, 0)),
        ):
            out[name][keep] = a
    return metrics, out, degree


def jaccard(area_a, area_b, intersection):
    union = area_a + area_b - intersection
    return float(np.clip(intersection / union, 0, 1)) if union > 0 else np.nan
