"""Density-based spatial clustering on coordinates (HDBSCAN and OPTICS).

The routines work on projected coordinates in metres or on longitude/latitude
with great-circle distances. Coordinates are never standardised, because both
axes already share the same unit. Only NumPy and SciPy are required.
"""

from dataclasses import dataclass, field
import sys

import numpy as np
from scipy.spatial import ConvexHull, QhullError

try:
    from .core import ModelError, check
    from .i18n import tr
except ImportError:  # allows the module to be loaded on its own in tests
    from core import ModelError, check

    def tr(text):
        return text


EARTH_RADIUS = 6371008.8


def auto_min_size(n):
    """Default minimum cluster size: 1 % of the points, at least 5."""
    return int(max(5, round(0.01 * n)))


def core_distances(distance, min_samples):
    """Distance to the min_samples-th nearest neighbour, the point itself included."""
    n = len(distance.points)
    k = int(min(max(min_samples, 1), n))
    if k == 1:
        return np.zeros(n)
    d, _ = distance.tree.query(distance.points, k=k)
    return distance.metres(d[:, -1])


def mutual_reachability_mst(distance, core, feedback=None, progress=None):
    """Prim's algorithm on the mutual reachability graph, O(n²) time and O(n) memory."""
    n = len(core)
    in_tree = np.zeros(n, bool)
    best = np.full(n, np.inf)
    parent = np.full(n, -1)
    edges = np.empty((max(n - 1, 0), 3))
    current = 0
    for step in range(n - 1):
        if step % 256 == 0:
            check(feedback)
            if progress is not None:
                progress(step / max(n - 1, 1))
        in_tree[current] = True
        reach = np.maximum(np.maximum(distance.row(current), core[current]), core)
        better = ~in_tree & (reach < best)
        best[better] = reach[better]
        parent[better] = current
        candidates = np.where(in_tree, np.inf, best)
        following = int(np.argmin(candidates))
        # Recorded as (previous node, next node) like the reference implementations, so that
        # ties between equal mutual reachability distances are broken in the same way.
        edges[step] = (current, following, best[following])
        current = following
    return edges


def single_linkage(edges, n):
    """Turn MST edges into a SciPy-style linkage matrix (left, right, distance, size)."""
    order = np.argsort(edges[:, 2])
    edges = edges[order]
    parent = np.arange(2 * n - 1)
    size = np.concatenate((np.ones(n, int), np.zeros(n - 1, int)))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    linkage = np.empty((n - 1, 4))
    for i, (a, b, d) in enumerate(edges):
        ra, rb = find(int(a)), find(int(b))
        node = n + i
        parent[ra] = parent[rb] = node
        size[node] = size[ra] + size[rb]
        linkage[i] = (ra, rb, d, size[node])
    return linkage


@dataclass
class CondensedTree:
    parent: np.ndarray
    child: np.ndarray
    lam: np.ndarray
    size: np.ndarray
    n: int

    @property
    def root(self):
        return self.n


def condense(linkage, min_cluster_size):
    n = len(linkage) + 1
    root = 2 * n - 2
    sizes = np.concatenate((np.ones(n), linkage[:, 3]))

    def children(node):
        row = linkage[node - n]
        return int(row[0]), int(row[1]), row[2]

    def leaves(node):
        stack, found = [node], []
        while stack:
            current = stack.pop()
            if current < n:
                found.append(current)
            else:
                left, right, _ = children(current)
                stack.extend((left, right))
        return found

    relabel = {root: n}
    next_label = n + 1
    rows = []
    stack = [root]
    while stack:
        node = stack.pop()
        left, right, d = children(node)
        lam = 1.0 / d if d > 0 else np.inf
        label = relabel[node]
        left_size, right_size = sizes[left], sizes[right]
        if left_size >= min_cluster_size and right_size >= min_cluster_size:
            for side, side_size in ((left, left_size), (right, right_size)):
                relabel[side] = next_label
                rows.append((label, next_label, lam, side_size))
                next_label += 1
                if side >= n:
                    stack.append(side)
        else:
            for side, side_size in ((left, left_size), (right, right_size)):
                if side_size >= min_cluster_size and side >= n:
                    relabel[side] = label
                    stack.append(side)
                else:
                    rows.extend((label, point, lam, 1) for point in leaves(side))
    rows = np.array(rows, dtype=float).reshape(-1, 4)
    return CondensedTree(rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2], rows[:, 3].astype(int), n)


def stabilities(tree):
    clusters = np.unique(tree.parent)
    birth = {tree.root: 0.0}
    for p, c, lam in zip(tree.parent, tree.child, tree.lam):
        if c >= tree.n:
            birth[c] = lam
    stability = dict.fromkeys(clusters, 0.0)
    for p, lam, s in zip(tree.parent, tree.lam, tree.size):
        value = (min(lam, 1e300) - birth[p]) * s
        stability[p] += value
    return stability, birth


def select_clusters(tree, stability, allow_single=False):
    """Excess of mass selection, the default rule of HDBSCAN."""
    stability = dict(stability)
    nodes = sorted(stability, reverse=True)
    if not allow_single:
        nodes = [node for node in nodes if node != tree.root]
    child_clusters = {}
    for p, c in zip(tree.parent, tree.child):
        if c >= tree.n:
            child_clusters.setdefault(p, []).append(c)
    selected = dict.fromkeys(nodes, True)
    for node in nodes:
        kids = child_clusters.get(node, [])
        subtree = sum(stability[k] for k in kids)
        if subtree > stability[node]:
            selected[node] = False
            stability[node] = subtree
        else:
            stack = list(kids)
            while stack:
                k = stack.pop()
                if k in selected:
                    selected[k] = False
                stack.extend(child_clusters.get(k, []))
    return sorted(node for node, keep in selected.items() if keep)


def max_lambdas(tree):
    deaths = np.zeros(tree.child.max() + 1 if len(tree.child) else tree.n + 1)
    np.maximum.at(deaths, tree.parent, np.where(np.isfinite(tree.lam), tree.lam, 0.0))
    finite_max = deaths.copy()
    infinite = ~np.isfinite(tree.lam)
    if infinite.any():
        deaths[tree.parent[infinite]] = np.inf
    return deaths, finite_max


def label_points(tree, selected, allow_single=False):
    parent_of = np.full(tree.child.max() + 1, -1)
    parent_of[tree.child] = tree.parent
    chosen = set(selected)
    labels = np.full(tree.n, -1)
    cluster_label = {node: i for i, node in enumerate(selected)}
    for point in range(tree.n):
        node = parent_of[point]
        while node != -1 and node not in chosen:
            node = parent_of[node] if node < len(parent_of) else -1
        if node in chosen and (node != tree.root or allow_single):
            labels[point] = cluster_label[node]
    return labels


def membership(tree, labels, selected):
    deaths, _ = max_lambdas(tree)
    probabilities = np.zeros(tree.n)
    point_rows = tree.child < tree.n
    lam_of = np.zeros(tree.n)
    lam_of[tree.child[point_rows]] = tree.lam[point_rows]
    for point in range(tree.n):
        if labels[point] < 0:
            continue
        cluster = selected[labels[point]]
        max_lambda = deaths[cluster]
        lam = lam_of[point]
        if max_lambda == 0 or not np.isfinite(lam):
            probabilities[point] = 1.0
        elif not np.isfinite(max_lambda):
            probabilities[point] = 0.0 if np.isfinite(lam) else 1.0
        else:
            probabilities[point] = min(lam, max_lambda) / max_lambda
    return probabilities


def glosh(tree):
    """GLOSH outlier scores (Campello et al. 2015), 0 for typical points and near 1 for outliers."""
    deaths, _ = max_lambdas(tree)
    cluster_rows = np.flatnonzero(tree.child >= tree.n)
    for row in cluster_rows[np.argsort(tree.parent[cluster_rows])[::-1]]:
        child, parent = tree.child[row], tree.parent[row]
        if deaths[child] > deaths[parent]:
            deaths[parent] = deaths[child]
    scores = np.zeros(tree.n)
    for row in np.flatnonzero(tree.child < tree.n):
        point, cluster, lam = tree.child[row], tree.parent[row], tree.lam[row]
        lam_max = deaths[cluster]
        if lam_max == 0 or not np.isfinite(lam):
            scores[point] = 0.0
        elif not np.isfinite(lam_max):
            scores[point] = 1.0
        else:
            scores[point] = (lam_max - lam) / lam_max
    return scores


@dataclass
class Clustering:
    method: str
    labels: np.ndarray
    probabilities: np.ndarray = None
    outlier: np.ndarray = None
    core: np.ndarray = None
    ordering: np.ndarray = None
    reachability: np.ndarray = None
    predecessor: np.ndarray = None
    tree: CondensedTree = None
    selected: list = field(default_factory=list)
    stability: dict = field(default_factory=dict)
    birth: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)

    @property
    def n_clusters(self):
        return int(self.labels.max() + 1) if len(self.labels) else 0


def hdbscan_from_mst(edges, n, min_cluster_size, allow_single=False):
    linkage = single_linkage(edges, n)
    tree = condense(linkage, min_cluster_size)
    stability, birth = stabilities(tree)
    selected = select_clusters(tree, stability, allow_single)
    labels = label_points(tree, selected, allow_single)
    return tree, stability, birth, selected, labels


def hdbscan(distance, min_cluster_size, min_samples, allow_single=False, feedback=None, progress=None):
    n = len(distance.points)
    if n < 3:
        raise ModelError(tr("Clustering needs at least 3 points."))
    min_cluster_size = int(min(max(min_cluster_size, 2), n))
    min_samples = int(min(max(min_samples, 1), n))
    core = core_distances(distance, min_samples)
    edges = mutual_reachability_mst(distance, core, feedback, progress)
    tree, stability, birth, selected, labels = hdbscan_from_mst(edges, n, min_cluster_size, allow_single)
    return Clustering(
        "hdbscan",
        labels,
        membership(tree, labels, selected),
        glosh(tree),
        core,
        tree=tree,
        selected=selected,
        stability=stability,
        birth=birth,
        settings={"min_cluster_size": min_cluster_size, "min_samples": min_samples},
    )


def optics_order(distance, min_samples, feedback=None, progress=None):
    """OPTICS ordering with unlimited radius, following the scikit-learn conventions."""
    n = len(distance.points)
    core = core_distances(distance, min_samples)
    reach = np.full(n, np.inf)
    predecessor = np.full(n, -1)
    processed = np.zeros(n, bool)
    ordering = np.empty(n, int)
    precision = np.finfo(float).precision
    for position in range(n):
        if position % 256 == 0:
            check(feedback)
            if progress is not None:
                progress(position / n)
        candidates = np.flatnonzero(~processed)
        point = candidates[np.argmin(reach[candidates])]
        processed[point] = True
        ordering[position] = point
        if np.isfinite(core[point]):
            unprocessed = np.flatnonzero(~processed)
            if unprocessed.size:
                distances = distance.row(point)[unprocessed]
                candidate = np.around(np.maximum(distances, core[point]), decimals=precision)
                improved = candidate < reach[unprocessed]
                reach[unprocessed[improved]] = candidate[improved]
                predecessor[unprocessed[improved]] = point
    return ordering, reach, predecessor, core


def _extend_region(steep, xward, start, min_samples):
    n = len(steep)
    non_xward = 0
    index = end = start
    while index < n:
        if steep[index]:
            non_xward = 0
            end = index
        elif not xward[index]:
            non_xward += 1
            if non_xward > min_samples:
                break
        else:
            return end
        index += 1
    return end


def _update_sdas(sdas, mib, complement, plot):
    if np.isinf(mib):
        return []
    kept = [sda for sda in sdas if mib <= plot[sda["start"]] * complement]
    for sda in kept:
        sda["mib"] = max(sda["mib"], mib)
    return kept


def _correct_predecessor(plot, predecessor_plot, ordering, start, end):
    while start < end:
        if plot[start] > plot[end]:
            return start, end
        p_end = predecessor_plot[end]
        for i in range(start, end):
            if p_end == ordering[i]:
                return start, end
        end -= 1
    return None


def xi_clusters(reachability, predecessor, ordering, xi, min_samples, min_cluster_size):
    """Steep-area cluster extraction of Ankerst et al. (1999) with the scikit-learn corrections."""
    plot = np.hstack((reachability[ordering], np.inf))
    predecessor_plot = predecessor[ordering]
    complement = 1 - xi
    sdas, clusters = [], []
    index, mib = 0, 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = plot[:-1] / plot[1:]
        steep_up = ratio <= complement
        steep_down = ratio >= 1 / complement
        down = ratio > 1
        up = ratio < 1
    for steep_index in np.flatnonzero(steep_up | steep_down):
        if steep_index < index:
            continue
        mib = max(mib, np.max(plot[index : steep_index + 1]))
        if steep_down[steep_index]:
            sdas = _update_sdas(sdas, mib, complement, plot)
            d_end = _extend_region(steep_down, up, steep_index, min_samples)
            sdas.append({"start": steep_index, "end": d_end, "mib": 0.0})
            index = d_end + 1
            mib = plot[index]
        else:
            sdas = _update_sdas(sdas, mib, complement, plot)
            u_start = steep_index
            u_end = _extend_region(steep_up, down, u_start, min_samples)
            index = u_end + 1
            mib = plot[index]
            found = []
            for sda in sdas:
                c_start, c_end = sda["start"], u_end
                if plot[c_end + 1] * complement < sda["mib"]:
                    continue
                d_max = plot[sda["start"]]
                if d_max * complement >= plot[c_end + 1]:
                    while plot[c_start + 1] > plot[c_end + 1] and c_start < sda["end"]:
                        c_start += 1
                elif plot[c_end + 1] * complement >= d_max:
                    while plot[c_end - 1] > d_max and c_end > u_start:
                        c_end -= 1
                corrected = _correct_predecessor(plot, predecessor_plot, ordering, c_start, c_end)
                if corrected is None:
                    continue
                c_start, c_end = corrected
                if c_end - c_start + 1 < min_cluster_size or c_start > sda["end"] or c_end < u_start:
                    continue
                found.append((c_start, c_end))
            found.reverse()
            clusters.extend(found)
    return clusters


def xi_labels(ordering, clusters):
    labels = np.full(len(ordering), -1)
    label = 0
    for start, end in clusters:
        if not np.any(labels[start : end + 1] != -1):
            labels[start : end + 1] = label
            label += 1
    result = np.empty_like(labels)
    result[ordering] = labels
    return result


def dbscan_labels(ordering, reachability, core, eps):
    """DBSCAN-equivalent labels from an OPTICS ordering, cut at distance eps."""
    far = reachability > eps
    near_core = core <= eps
    labels = np.zeros(len(ordering), int)
    labels[ordering] = np.cumsum(far[ordering] & near_core[ordering]) - 1
    labels[far & ~near_core] = -1
    return labels


def relabel_by_size(labels):
    """Number clusters from the largest (0) to the smallest, noise stays -1."""
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = ids[np.lexsort((ids, -counts))]
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping.get(v, -1) for v in labels]), mapping


def optics(distance, min_samples, extraction, xi=0.05, eps=0.0, min_cluster_size=None, feedback=None, progress=None):
    n = len(distance.points)
    if n < 3:
        raise ModelError(tr("Clustering needs at least 3 points."))
    min_samples = int(min(max(min_samples, 2), n))
    min_cluster_size = int(min(max(min_cluster_size or min_samples, 2), n))
    ordering, reach, predecessor, core = optics_order(distance, min_samples, feedback, progress)
    intervals = []
    if extraction == "xi":
        intervals = xi_clusters(reach, predecessor, ordering, xi, min_samples, min_cluster_size)
        labels = xi_labels(ordering, intervals)
    else:
        if eps <= 0:
            eps = suggest_eps(reach)
        labels = dbscan_labels(ordering, reach, core, eps)
    settings = {
        "min_samples": min_samples,
        "min_cluster_size": min_cluster_size,
        "extraction": extraction,
        "xi": xi,
        "eps": eps,
        "intervals": [tuple(map(int, c)) for c in intervals],
    }
    return Clustering(
        "optics", labels, core=core, ordering=ordering, reachability=reach, predecessor=predecessor, settings=settings
    )


def suggest_eps(reachability):
    """A cut level for OPTICS when none is given: the 90th percentile of finite reachability."""
    finite = reachability[np.isfinite(reachability)]
    return float(np.quantile(finite, 0.9)) if finite.size else 0.0


def adjusted_rand(a, b):
    """Adjusted Rand index. Noise (-1) counts as one group of its own."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n < 2:
        return np.nan
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(table, (ai, bi), 1)

    def pairs(x):
        return (x * (x - 1) / 2).sum()

    index = pairs(table)
    rows, cols = pairs(table.sum(1)), pairs(table.sum(0))
    expected = rows * cols / (n * (n - 1) / 2)
    maximum = (rows + cols) / 2
    if maximum == expected:
        return 1.0
    return float((index - expected) / (maximum - expected))


def co_membership(reference, labels):
    """For every clustered point of the reference, the Jaccard overlap of its cluster mates in another run."""
    reference, labels = np.asarray(reference), np.asarray(labels)
    result = np.full(len(reference), np.nan)
    mask = reference >= 0
    if not mask.any():
        return result
    ref_ids, ref_inv = np.unique(reference, return_inverse=True)
    run_ids, run_inv = np.unique(labels, return_inverse=True)
    table = np.zeros((len(ref_ids), len(run_ids)))
    np.add.at(table, (ref_inv, run_inv), 1)
    ref_size, run_size = table.sum(1), table.sum(0)
    both = table[ref_inv, run_inv]
    jaccard = both / (ref_size[ref_inv] + run_size[run_inv] - both)
    jaccard[labels < 0] = 0.0
    result[mask] = jaccard[mask]
    return result


def local_plane(coords, spherical):
    """Coordinates in metres on a plane, using an equirectangular projection for longitude/latitude."""
    coords = np.asarray(coords, float)
    if not spherical:
        return coords
    lon0, lat0 = np.radians(coords.mean(axis=0))
    lon, lat = np.radians(coords).T
    return np.column_stack(((lon - lon0) * np.cos(lat0), lat - lat0)) * EARTH_RADIUS


def cluster_summary(coords, labels, spherical, probabilities=None, outlier=None, values=None, value_names=()):
    """Descriptive statistics for every cluster and for the noise points."""
    rows = []
    n = len(labels)
    groups = [(int(c), labels == c) for c in sorted(set(labels.tolist())) if c >= 0]
    if (labels < 0).any():
        groups.append((-1, labels < 0))
    for cluster, mask in groups:
        count = int(mask.sum())
        plane = local_plane(coords[mask], spherical)
        centre = plane.mean(axis=0)
        radial = np.linalg.norm(plane - centre, axis=1)
        area = np.nan
        if cluster >= 0 and count >= 3:
            try:
                area = ConvexHull(plane).volume
            except (QhullError, ValueError):
                area = 0.0
        centre_xy = coords[mask].mean(axis=0)
        row = {
            "cluster": cluster,
            "count": count,
            "share": 100 * count / n,
            "centre_x": float(centre_xy[0]),
            "centre_y": float(centre_xy[1]),
            "std_distance": float(np.sqrt(np.mean(radial**2))) if cluster >= 0 else np.nan,
            "max_distance": float(radial.max()) if cluster >= 0 else np.nan,
            "hull_km2": area / 1e6 if np.isfinite(area) else np.nan,
            "density": count / (area / 1e6) if np.isfinite(area) and area > 0 else np.nan,
            "membership": float(np.mean(probabilities[mask])) if probabilities is not None else np.nan,
            "outlier": float(np.mean(outlier[mask])) if outlier is not None else np.nan,
        }
        if values is not None:
            for j, name in enumerate(value_names):
                column = values[mask, j]
                column = column[np.isfinite(column)]
                row[name] = (
                    {
                        "mean": column.mean(),
                        "median": np.median(column),
                        "std": column.std(ddof=1) if len(column) > 1 else np.nan,
                        "min": column.min(),
                        "max": column.max(),
                        "valid": len(column),
                    }
                    if len(column)
                    else {"mean": np.nan, "median": np.nan, "std": np.nan, "min": np.nan, "max": np.nan, "valid": 0}
                )
        rows.append(row)
    return rows


def tree_plot_data(result):
    """Icicle data for the condensed tree: one entry per cluster node with its shrinking width."""
    tree = result.tree
    finite = tree.lam[np.isfinite(tree.lam)]
    top = float(finite.max()) * 1.05 if finite.size else 1.0
    nodes = {}
    for node in sorted(set(tree.parent.tolist())):
        rows = np.flatnonzero(tree.parent == node)
        lam = np.minimum(tree.lam[rows], top)
        order = np.argsort(lam, kind="mergesort")
        width = int(tree.size[rows].sum())
        steps = [(result.birth.get(node, 0.0), width)]
        for row in rows[order]:
            width -= int(tree.size[row])
            steps.append((float(min(tree.lam[row], top)), width))
        compact = []
        for lam_value, w in steps:
            if compact and compact[-1][0] == lam_value:
                compact[-1] = (lam_value, w)
            else:
                compact.append((lam_value, w))
        kids = [int(c) for c in tree.child[rows] if c >= tree.n]
        nodes[int(node)] = {
            "id": int(node),
            "children": kids,
            "steps": compact,
            "size": int(tree.size[rows].sum()),
            "stability": float(result.stability.get(node, 0.0)),
            "birth": float(result.birth.get(node, 0.0)),
        }
    label_of = {node: i for i, node in enumerate(result.selected)}
    for node, data in nodes.items():
        data["label"] = label_of.get(node, -1)

    def place(node, left):
        """Give every node an interval as wide as its size, children centred inside it."""
        data = nodes[node]
        data["x"] = left + data["size"] / 2
        kids = data["children"]
        own = data["size"] - sum(nodes[k]["size"] for k in kids)
        cursor = left + own / 2
        for kid in kids:
            place(kid, cursor)
            cursor += nodes[kid]["size"]

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 2 * len(nodes) + 100))
    try:
        place(tree.root, 0)
    finally:
        sys.setrecursionlimit(old)
    total = nodes[tree.root]["size"]
    return {"nodes": list(nodes.values()), "root": int(tree.root), "width": float(total), "top": top}
