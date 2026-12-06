"""Spatially constrained multivariate clustering (SKATER), independent of QGIS.

SKATER (Assunção, Neves, Câmara and Freitas 2006) builds a minimum spanning tree on the
neighbourhood graph, with the attribute distance of the neighbours as edge cost, and then
removes edges one at a time. Each removal splits one tree in two; the removal that lowers the
total within-cluster sum of squared deviations (SSD) the most is chosen. Every cluster is
therefore a connected group of neighbouring features. The same method drives the Spatially
Constrained Multivariate Clustering tool of ArcGIS Pro and the Skater class of PySAL spopt.

Ties are broken by feature order, so the result does not depend on the sorting routine of the
computer. Only NumPy and SciPy are required.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

try:
    from .core import ModelError, check
    from .i18n import tr
except ImportError:  # allows the module to be loaded on its own in tests
    from core import ModelError, check

    def tr(text):
        return text


def standardize(values):
    """z-scores with the population standard deviation, as in ArcGIS Pro."""
    values = np.asarray(values, float)
    sd = values.std(axis=0)
    if (sd <= 0).any():
        raise ModelError(tr("An analysis field is constant. Remove it, it cannot separate clusters."))
    return (values - values.mean(axis=0)) / sd


def graph_edges(weights):
    """Undirected edges (i < j) of a neighbourhood matrix, whatever its weights."""
    w = sparse.coo_matrix(weights)
    keep = w.row != w.col
    i, j = w.row[keep], w.col[keep]
    a, b = np.minimum(i, j), np.maximum(i, j)
    pairs = np.unique(np.column_stack((a, b)), axis=0)
    return pairs[:, 0], pairs[:, 1]


class _Sets:
    def __init__(self, n):
        self.parent = np.arange(n)

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root


def spanning_forest(n, a, b, cost):
    """Kruskal's algorithm. Equal costs are ordered by the feature numbers, so the tree is reproducible."""
    order = np.lexsort((b, a, cost))
    sets = _Sets(n)
    chosen = []
    for e in order:
        ra, rb = sets.find(int(a[e])), sets.find(int(b[e]))
        if ra != rb:
            sets.parent[max(ra, rb)] = min(ra, rb)
            chosen.append(e)
    chosen = np.asarray(chosen, int)
    return a[chosen], b[chosen]


def _adjacency(n, a, b):
    neighbours = [[] for _ in range(n)]
    for u, v in zip(a.tolist(), b.tolist()):
        neighbours[u].append(v)
        neighbours[v].append(u)
    return [set(x) for x in neighbours]


def _components(n, neighbours):
    labels = np.full(n, -1)
    current = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        labels[start] = current
        stack = [start]
        while stack:
            u = stack.pop()
            for v in neighbours[u]:
                if labels[v] < 0:
                    labels[v] = current
                    stack.append(v)
        current += 1
    return labels, current


def _ssd(count, total, squares):
    return squares - (total @ total) / count if count > 0 else 0.0


@dataclass
class Cut:
    gain: float = -np.inf
    child: int = -1  # the node whose subtree is separated
    parent: int = -1
    nodes: np.ndarray = None  # nodes of the subtree


def best_cut(members, neighbours, z, squares, min_size):
    """Best edge to remove inside one tree, found with subtree sums in O(size) time."""
    root = int(members.min())
    order, parent = [root], {root: -1}
    for u in order:  # breadth-first: parents come before their children
        for v in sorted(neighbours[u]):
            if v not in parent:
                parent[v] = u
                order.append(v)
    order = np.asarray(order)
    position = {int(v): i for i, v in enumerate(order)}
    up = np.array([position.get(parent[int(v)], -1) for v in order])
    count = np.ones(len(order))
    total = z[order].copy()
    square = squares[order].copy()
    for i in range(len(order) - 1, 0, -1):  # children before parents
        p = up[i]
        count[p] += count[i]
        total[p] += total[i]
        square[p] += square[i]
    whole = _ssd(count[0], total[0], square[0])
    if len(order) < 2:
        return Cut(), whole
    rest_count = count[0] - count[1:]
    rest_total = total[0] - total[1:]
    rest_square = square[0] - square[1:]
    inside = square[1:] - np.einsum("ij,ij->i", total[1:], total[1:]) / count[1:]
    outside = rest_square - np.einsum("ij,ij->i", rest_total, rest_total) / rest_count
    gain = whole - inside - outside
    valid = (count[1:] >= min_size) & (rest_count >= min_size)
    if not valid.any():
        return Cut(), whole
    gain = np.where(valid, gain, -np.inf)
    best = gain.max()
    # Equal gains: the subtree whose root has the smallest feature number.
    candidates = np.flatnonzero(gain == best) + 1
    i = int(candidates[np.argmin(order[candidates])])
    subtree = np.zeros(len(order), bool)
    subtree[i] = True
    for j in range(i + 1, len(order)):
        if subtree[up[j]]:
            subtree[j] = True
    return Cut(float(best), int(order[i]), int(order[up[i]]), np.sort(order[subtree])), whole


@dataclass
class Regions:
    labels: np.ndarray  # 0 … k−1, numbered by size
    k: int
    pseudo_f: dict  # number of clusters → pseudo-F statistic
    ssd: dict  # number of clusters → total within-cluster SSD
    total_ss: float
    start: int  # connected parts of the neighbourhood graph
    edges: int  # edges of the neighbourhood graph
    variable_r2: np.ndarray = None
    probability: np.ndarray = None
    notes: list = field(default_factory=list)


def pseudo_f(total_ss, within, n, k):
    if k < 2 or n <= k or within <= 0:
        return np.nan
    return ((total_ss - within) / (k - 1)) / (within / (n - k))


def prune(z, neighbours, initial, n_clusters, min_size, feedback=None, record=None):
    """Remove edges greedily until n_clusters trees remain or no allowed cut is left.

    Returns the labels for the largest number of clusters reached. record(k, labels, within) is
    called after every step, so all smaller solutions can be kept without running again.
    """
    neighbours = [set(x) for x in neighbours]
    squares = np.einsum("ij,ij->i", z, z)
    labels = initial.copy()
    clusters = {}
    for c in range(labels.max() + 1):
        members = np.flatnonzero(labels == c)
        cut, whole = best_cut(members, neighbours, z, squares, min_size)
        clusters[c] = (members, cut, whole)
    k = len(clusters)
    if record is not None:
        record(k, labels, sum(v[2] for v in clusters.values()))
    while k < n_clusters:
        check(feedback)
        # The largest gain over all trees; equal gains go to the tree with the smaller first feature.
        best = max(clusters, key=lambda c: (clusters[c][1].gain, -clusters[c][0][0]))
        members, cut, _ = clusters[best]
        if not np.isfinite(cut.gain):
            break
        neighbours[cut.child].discard(cut.parent)
        neighbours[cut.parent].discard(cut.child)
        rest = np.setdiff1d(members, cut.nodes, assume_unique=True)
        new = k
        labels[cut.nodes] = new
        for c, part in ((best, rest), (new, cut.nodes)):
            part_cut, part_ssd = best_cut(part, neighbours, z, squares, min_size)
            clusters[c] = (part, part_cut, part_ssd)
        k += 1
        if record is not None:
            record(k, labels, sum(v[2] for v in clusters.values()))
    return labels, k


def number_by_size(labels):
    """0 for the largest cluster; equal sizes are ordered by their first feature."""
    ids, first, counts = np.unique(labels, return_index=True, return_counts=True)
    order = ids[np.lexsort((first, -counts))]
    mapping = np.empty(labels.max() + 1, int)
    mapping[order] = np.arange(len(order))
    return mapping[labels]


def skater(
    values,
    weights,
    n_clusters=0,
    min_size=1,
    max_auto=30,
    permutations=0,
    seed=42,
    feedback=None,
    progress=None,
):
    """Spatially constrained clustering of the rows of values.

    n_clusters 0 chooses the number of clusters between 2 and max_auto with the largest pseudo-F
    statistic, as ArcGIS Pro does. permutations > 0 adds the membership probability.
    """
    z = standardize(values)
    n = len(z)
    if n < 3:
        raise ModelError(tr("Clustering needs at least 3 features."))
    min_size = int(max(1, min_size))
    a, b = graph_edges(weights)
    if len(a) == 0:
        raise ModelError(tr("The neighbourhood graph has no links. Choose another spatial relationship."))
    cost = np.sqrt(np.einsum("ij,ij->i", z[a] - z[b], z[a] - z[b]))
    ta, tb = spanning_forest(n, a, b, cost)
    tree = _adjacency(n, ta, tb)
    initial, start = _components(n, tree)
    notes = []
    if start > 1:
        notes.append(
            tr(
                "The neighbourhood graph falls into {0} separate parts (for example islands). Each part is at least "
                "one cluster, because a cluster must be connected."
            ).format(start)
        )
    sizes = np.bincount(initial)
    if (sizes < min_size).any():
        raise ModelError(
            tr(
                "A separate part of the neighbourhood graph has fewer features ({0}) than the minimum cluster size. "
                "Lower the minimum size or choose a neighbourhood that connects every feature."
            ).format(int(sizes.min()))
        )
    if n_clusters and n_clusters < start:
        raise ModelError(
            tr(
                "The neighbourhood graph has {0} separate parts, so at least {0} clusters are needed. Increase the "
                "number of clusters or choose a neighbourhood that connects more features (for example K nearest "
                "neighbours)."
            ).format(start)
        )
    target = n_clusters or max(max_auto, 2)
    target = int(min(max(target, start), n))
    total_ss = float(((z - z.mean(axis=0)) ** 2).sum())
    history = {}

    def record(k, labels, within):
        history[k] = (labels.copy(), float(within))
        if progress is not None:
            progress(0.7 * min(1.0, k / max(target, 1)))

    labels, reached = prune(z, tree, initial, target, min_size, feedback, record)
    ssd = {k: v[1] for k, v in history.items()}
    statistics = {k: pseudo_f(total_ss, w, n, k) for k, w in ssd.items() if k >= 2}
    if n_clusters:
        k = reached
        if reached < n_clusters:
            notes.append(
                tr(
                    "Only {0} clusters could be formed with the minimum cluster size, fewer than the {1} requested."
                ).format(reached, n_clusters)
            )
    else:
        finite = {key: value for key, value in statistics.items() if np.isfinite(value)}
        if not finite:
            raise ModelError(tr("No split into at least two clusters is possible with these settings."))
        best = max(finite.values())
        k = min(key for key, value in finite.items() if value == best)
    labels = number_by_size(history[k][0])
    variable_r2 = np.empty(z.shape[1])
    for v in range(z.shape[1]):
        column = z[:, v]
        within = sum(((column[labels == c] - column[labels == c].mean()) ** 2).sum() for c in range(k))
        variable_r2[v] = 1 - within / ((column - column.mean()) ** 2).sum()
    probability = None
    if permutations:
        probability = membership_probability(
            z, a, b, initial, labels, k, min_size, permutations, seed, feedback, progress
        )
    return Regions(labels, k, statistics, ssd, total_ss, start, len(a), variable_r2, probability, notes)


def membership_probability(z, a, b, initial, labels, k, min_size, permutations, seed, feedback=None, progress=None):
    """Share of runs on random spanning trees in which a feature stays with the core of its cluster.

    Each run builds a spanning tree of the same neighbourhood graph with random edge order and prunes
    it to k clusters with the same rule. For every final cluster the run label held by most of its
    members is its core; a feature counts as stable in that run if it carries that label.
    """
    rng = np.random.default_rng(seed)
    n = len(z)
    stable = np.zeros(n)
    for r in range(permutations):
        check(feedback)
        ta, tb = spanning_forest(n, a, b, rng.random(len(a)))
        run, _ = prune(z, _adjacency(n, ta, tb), initial, k, min_size)
        for c in range(k):
            members = np.flatnonzero(labels == c)
            values, counts = np.unique(run[members], return_counts=True)
            core = values[np.argmax(counts)]
            stable[members] += run[members] == core
        if progress is not None:
            progress(0.7 + 0.3 * (r + 1) / permutations)
    return stable / permutations
