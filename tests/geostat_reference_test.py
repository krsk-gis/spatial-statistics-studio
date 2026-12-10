"""Checks the geostatistics core (spatial_statistics_studio/geostat.py) against PyKrige, GSTools and direct formulas.

Runs without QGIS:
    pip install numpy scipy pykrige gstools
    python tests/geostat_reference_test.py
Exit code 0 = all passed.
"""

import sys
import traceback
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_statistics_studio import geostat as gs  # noqa: E402

failures = []


def check(label, function):
    try:
        function()
        print(f"  OK    {label}")
    except Exception:
        failures.append(label)
        print(f"  FAIL  {label}\n" + traceback.format_exc())


def close(a, b, rtol=1e-7, atol=1e-9, label=""):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
        worst = np.nanmax(np.abs(a - b)) if a.shape == b.shape else "shape"
        raise AssertionError(f"{label} differs, largest difference {worst}")


rng = np.random.default_rng(7)
N = 150
XY = rng.uniform(0, 5000, size=(N, 2)) + [730000, 96000]
TRUE = gs.Variogram("exponential", 0.05, 1.0, 2000.0)
Z = 20 + np.linalg.cholesky(TRUE.cov(cdist(XY, XY)) + 1e-9 * np.eye(N)) @ rng.standard_normal(N)
TARGETS = rng.uniform(0, 5000, size=(40, 2)) + [730000, 96000]


# ----------------------------------------------------------------------- empirical variogram


def empirical_vs_gstools():
    import gstools

    edges = np.linspace(0, 2500, 11)
    for estimator in ("matheron", "cressie"):
        mine = gs.empirical(XY, Z, 2500, 10, estimator)
        centre, gamma, counts = gstools.vario_estimate(
            XY.T, Z, edges, estimator=estimator, return_counts=True, mesh_type="unstructured"
        )
        close(mine.omni.pairs, counts, 0, 0, "pair counts " + estimator)
        close(mine.omni.gamma, gamma, 1e-10, 1e-12, "gamma " + estimator)


def empirical_brute_force():
    mine = gs.empirical(XY, Z, 2500, 10, directions=(0, 45, 90, 135), tolerance=22.5, map_cells=9)
    i, j = np.triu_indices(N, 1)
    d = XY[j] - XY[i]
    h = np.hypot(d[:, 0], d[:, 1])
    dz2 = (Z[j] - Z[i]) ** 2
    azimuth = np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 180
    for angle in (0, 45, 90, 135):
        diff = np.abs((azimuth - angle + 90) % 180 - 90)
        use = (diff <= 22.5) & (h <= 2500)
        k = np.minimum((h[use] / 250).astype(int), 9)
        n = np.bincount(k, minlength=10)
        g = np.bincount(k, dz2[use], minlength=10) / (2 * np.maximum(n, 1))
        close(mine.directions[angle].pairs, n, 0, 0, f"pairs {angle}")
        close(np.where(n > 0, mine.directions[angle].gamma, 0), np.where(n > 0, g, 0), 1e-12, 1e-12, f"gamma {angle}")
    # variogram map: the centre cell holds the shortest pairs, the map is point-symmetric
    close(mine.map_pairs, mine.map_pairs[::-1, ::-1], 0, 0, "map symmetry")
    cell = 2 * 2500 / 9
    box = (np.abs(d[:, 0]) < 2500) & (np.abs(d[:, 1]) < 2500)
    ix = ((d[box, 0] + 2500) / cell).astype(int)
    iy = ((d[box, 1] + 2500) / cell).astype(int)
    count = np.zeros((9, 9))
    np.add.at(count, (iy, ix), 1)
    np.add.at(count, (8 - iy, 8 - ix), 1)
    close(mine.map_pairs, count, 0, 0, "map counts")


# ----------------------------------------------------------------------- models and fitting


def matern_vs_gstools():
    import gstools

    h = np.linspace(0, 6000, 61)
    for nu in (0.5, 1.5, 2.5, 0.8):
        model = gstools.Matern(dim=2, var=1.0, len_scale=1000.0, nu=nu)
        # GSTools scales the distance by √ν/ℓ, the practical range is where the correlation is 0.05.
        practical = gs.matern_scale(nu) * 1000.0 / np.sqrt(nu)
        close(gs.correlation("matern", h, practical, nu), model.correlation(h), 1e-8, 1e-10, f"Matérn ν={nu}")
        close(gs.correlation("matern", practical, practical, nu), 0.05, 1e-8, 0, "practical range")
    # ν = 0.5 is the exponential model. Its practical range uses the factor 3 (95.02% of the sill, as in
    # PyKrige and ArcGIS Pro) instead of −ln 0.05 = 2.996, so the two curves differ by less than 0.001.
    close(gs.correlation("matern", h, 3000.0, 0.5), gs.correlation("exponential", h, 3000.0), 0, 1e-3, "ν=0.5")


def fit_vs_direct_least_squares():
    series = gs.empirical(XY, Z, 2500, 12).omni
    for model in ("spherical", "exponential", "gaussian"):
        for weighting in gs.WEIGHTINGS:
            got = gs.fit(series, model, weighting, 2500).variogram
            h, g, n = series.lag, series.gamma, series.pairs.astype(float)

            def res(x):
                gm = x[0] + x[1] * (1 - gs.correlation(model, h, x[2]))
                if weighting == "cressie":
                    return np.sqrt(n) * (g / gm - 1)
                w = {"npairs_h2": n / h**2, "npairs": n, "equal": np.ones_like(n)}[weighting]
                return np.sqrt(w) * (g - gm)

            ours = np.sum(res([got.nugget, got.psill, got.range]) ** 2)
            best = np.inf
            for r0 in (300, 800, 1500, 3000):
                s = least_squares(
                    res, [0.01, g.max(), r0], bounds=([0, 1e-9, 1], [g.max(), 4 * g.max(), 10000]), x_scale="jac"
                )
                best = min(best, 2 * s.cost)
            if ours > best * (1 + 1e-6) + 1e-14:
                raise AssertionError(f"{model}/{weighting}: objective {ours} > reference {best}")


def fit_vs_gstools():
    import gstools

    series = gs.empirical(XY, Z, 2500, 12).omni
    got = gs.fit(series, "spherical", "npairs", 2500).variogram
    model = gstools.Spherical(dim=2)
    # GSTools passes weights to curve_fit as 1/sigma, so √N gives the N-weighted objective.
    model.fit_variogram(series.lag, series.gamma, nugget=True, weights=np.sqrt(series.pairs))
    close([got.nugget, got.psill, got.range], [model.nugget, model.var, model.len_scale], 0.02, 1e-6, "spherical fit")

    def objective(v):
        return np.sum(series.pairs * (series.gamma - v.gamma(series.lag)) ** 2)

    reference = gs.Variogram("spherical", model.nugget, model.var, model.len_scale)
    if objective(got) > objective(reference) * (1 + 1e-9):
        raise AssertionError(f"objective {objective(got)} > GSTools {objective(reference)}")


def fit_recovers_known_model():
    # Large sample from a known model: the fitted range should be near the truth.
    rng2 = np.random.default_rng(11)
    xy = rng2.uniform(0, 8000, size=(900, 2))
    true = gs.Variogram("spherical", 0.1, 1.0, 2500.0)
    z = np.linalg.cholesky(true.cov(cdist(xy, xy)) + 1e-9 * np.eye(900)) @ rng2.standard_normal(900)
    series = gs.empirical(xy, z, 4000, 20).omni
    got = gs.fit(series, "spherical", "npairs_h2", 4000).variogram
    if not (1800 < got.range < 3300 and got.nugget < 0.35):
        raise AssertionError(f"recovered {got}")


# ----------------------------------------------------------------------- kriging


def pykrige_function(variogram):
    return lambda params, h: variogram.gamma(h)


def ordinary_global_vs_pykrige():
    from pykrige.ok import OrdinaryKriging

    for model in ("spherical", "exponential", "matern"):
        v = gs.Variogram(model, 0.05, 1.0, 1800.0, nu=1.2)
        ok = OrdinaryKriging(
            XY[:, 0],
            XY[:, 1],
            Z,
            variogram_model="custom",
            variogram_parameters=[],
            variogram_function=pykrige_function(v),
        )
        ref_z, ref_s = ok.execute("points", TARGETS[:, 0], TARGETS[:, 1])
        got = gs.Kriging(XY, Z, v, "ordinary", neighbours=0).predict(TARGETS)
        close(got.value, ref_z, 1e-7, 1e-8, f"OK value {model}")
        close(got.variance, ref_s, 1e-6, 1e-8, f"OK variance {model}")


def ordinary_local_vs_pykrige():
    from pykrige.ok import OrdinaryKriging

    v = gs.Variogram("spherical", 0.05, 1.0, 1800.0)
    ok = OrdinaryKriging(
        XY[:, 0], XY[:, 1], Z, variogram_model="custom", variogram_parameters=[], variogram_function=pykrige_function(v)
    )
    ref_z, ref_s = ok.execute("points", TARGETS[:, 0], TARGETS[:, 1], n_closest_points=12, backend="loop")
    got = gs.Kriging(XY, Z, v, "ordinary", neighbours=12).predict(TARGETS)
    close(got.value, ref_z, 1e-7, 1e-8, "local OK value")
    close(got.variance, ref_s, 1e-6, 1e-8, "local OK variance")


def anisotropy_vs_pykrige():
    from pykrige.ok import OrdinaryKriging

    for azimuth, ratio in ((30.0, 0.5), (120.0, 0.25)):
        v = gs.Variogram("exponential", 0.05, 1.0, 1800.0, angle=azimuth, ratio=ratio)
        iso = gs.Variogram("exponential", 0.05, 1.0, 1800.0)
        # PyKrige: angle counter-clockwise from the x axis, scaling = major / minor.
        ok = OrdinaryKriging(
            XY[:, 0],
            XY[:, 1],
            Z,
            variogram_model="custom",
            variogram_parameters=[],
            variogram_function=pykrige_function(iso),
            anisotropy_angle=90.0 - azimuth,
            anisotropy_scaling=1 / ratio,
        )
        ref_z, ref_s = ok.execute("points", TARGETS[:, 0], TARGETS[:, 1])
        got = gs.Kriging(XY, Z, v, "ordinary", neighbours=0).predict(TARGETS)
        close(got.value, ref_z, 1e-7, 1e-8, f"anisotropic OK value {azimuth}")
        close(got.variance, ref_s, 1e-6, 1e-8, f"anisotropic OK variance {azimuth}")


def universal_vs_pykrige():
    from pykrige.uk import UniversalKriging

    v = gs.Variogram("spherical", 0.05, 1.0, 1800.0)
    uk = UniversalKriging(
        XY[:, 0],
        XY[:, 1],
        Z,
        variogram_model="custom",
        variogram_parameters=[],
        variogram_function=pykrige_function(v),
        drift_terms=["regional_linear"],
    )
    ref_z, ref_s = uk.execute("points", TARGETS[:, 0], TARGETS[:, 1])
    got = gs.Kriging(XY, Z, v, "universal1", neighbours=0).predict(TARGETS)
    close(got.value, ref_z, 1e-6, 1e-7, "UK value")
    close(got.variance, ref_s, 1e-5, 1e-7, "UK variance")


def dense(xy, z, v, targets, order, mean=None):
    """Textbook kriging system solved directly for one target at a time."""
    out_z, out_v = [], []
    c = v.cov(cdist(xy, xy))
    centre = xy.mean(axis=0)
    for t in targets:
        c0 = v.cov(np.hypot(*(xy - t).T))
        if order is None:
            lam = np.linalg.solve(c, c0)
            out_z.append(mean + lam @ (z - mean))
            out_v.append(v.sill - lam @ c0)
            continue
        f = gs.drift_matrix((xy - centre) / 1000.0, order)
        f0 = gs.drift_matrix((t[None] - centre) / 1000.0, order)[0]
        p = f.shape[1]
        a = np.block([[c, f], [f.T, np.zeros((p, p))]])
        sol = np.linalg.solve(a, np.r_[c0, f0])
        out_z.append(sol[: len(z)] @ z)
        out_v.append(v.sill - sol[: len(z)] @ c0 - sol[len(z) :] @ f0)
    return np.array(out_z), np.array(out_v)


def all_methods_vs_dense():
    v = gs.Variogram("gaussian", 0.1, 1.0, 1500.0)
    for method, order in (("ordinary", 0), ("simple", None), ("universal1", 1), ("universal2", 2)):
        mean = 20.0
        ref_z, ref_v = dense(XY, Z, v, TARGETS, order, mean)
        got = gs.Kriging(XY, Z, v, method, neighbours=0, mean=mean).predict(TARGETS)
        close(got.value, ref_z, 1e-6, 1e-7, method + " value")
        close(got.variance, ref_v, 1e-5, 1e-7, method + " variance")
        # Local with every point as a neighbour must equal the global solution.
        local = gs.Kriging(XY, Z, v, method, neighbours=N - 1, mean=mean).predict(TARGETS)
        brute = [
            dense(
                XY[np.argsort(np.hypot(*(XY - t).T))[: N - 1]],
                Z[np.argsort(np.hypot(*(XY - t).T))[: N - 1]],
                v,
                t[None],
                order,
                mean,
            )
            for t in TARGETS
        ]
        close(local.value, [b[0][0] for b in brute], 1e-6, 1e-7, method + " local value")
        close(local.variance, [b[1][0] for b in brute], 1e-5, 1e-7, method + " local variance")


def exact_interpolation():
    v = gs.Variogram("spherical", 0.2, 1.0, 1800.0)
    got = gs.Kriging(XY, Z, v, "ordinary", neighbours=16).predict(XY[:10])
    close(got.value, Z[:10], 1e-6, 1e-6, "value at data points")
    close(got.variance, np.zeros(10), 0, 1e-6, "variance at data points")


def radius_and_minimum():
    v = gs.Variogram("spherical", 0.0, 1.0, 1800.0)
    far = np.array([[XY[:, 0].max() + 50000, XY[:, 1].max() + 50000]])
    got = gs.Kriging(XY, Z, v, "ordinary", neighbours=12, radius=1000, min_points=3).predict(np.vstack([TARGETS, far]))
    if not np.isnan(got.value[-1]) or got.neighbours[-1] != 0:
        raise AssertionError("a target without neighbours must stay empty")
    # Targets with fewer than k points in the radius equal kriging with exactly those points.
    t = TARGETS[:5]
    for i, target in enumerate(t):
        d = np.hypot(*(XY - target).T)
        use = np.argsort(d)[:12]
        use = use[d[use] <= 1000]
        if len(use) >= 3:
            ref_z, ref_v = dense(XY[use], Z[use], v, target[None], 0)
            close(got.value[i], ref_z[0], 1e-6, 1e-7, "radius value")
            close(got.variance[i], ref_v[0], 1e-5, 1e-7, "radius variance")


def loo_vs_brute_force():
    v = gs.Variogram("exponential", 0.05, 1.0, 1800.0)
    for method, order in (("ordinary", 0), ("simple", None), ("universal1", 1)):
        for k in (0, 10):
            cv = gs.Kriging(XY, Z, v, method, neighbours=k, mean=20.0).cross_validate()
            ref_z, ref_v = [], []
            for i in range(N):
                others = np.delete(np.arange(N), i)
                if k:
                    others = others[np.argsort(np.hypot(*(XY[others] - XY[i]).T), kind="stable")[:k]]
                a, b = dense(XY[others], Z[others], v, XY[i][None], order, 20.0)
                ref_z.append(a[0])
                ref_v.append(b[0])
            close(cv.value, ref_z, 1e-6, 1e-7, f"LOO value {method} k={k}")
            close(cv.variance, ref_v, 1e-5, 1e-7, f"LOO variance {method} k={k}")


def duplicates_are_merged():
    xy = np.vstack([XY, XY[:3]])
    z = np.r_[Z, Z[:3] + 1]
    merged, values, inverse, counts = gs.merge_duplicates(xy, z)
    if len(merged) != N or counts.max() != 2:
        raise AssertionError("duplicates not merged")
    close(values[inverse[:3]], Z[:3] + 0.5, 1e-12, 1e-12, "mean of duplicates")


def variogram_round_trip():
    v = gs.Variogram("matern", 0.1, 2.0, 1234.0, 0.7, 45.0, 0.5, 1)
    w = gs.Variogram.from_dict(v.as_dict())
    if v != w:
        raise AssertionError(f"{v} != {w}")


def anisotropy_hint_finds_direction():
    rng3 = np.random.default_rng(3)
    xy = rng3.uniform(0, 8000, size=(700, 2))
    true = gs.Variogram("exponential", 0.02, 1.0, 3000.0, angle=60.0, ratio=0.35)
    u = gs.rotate(xy, 60.0, 0.35)
    z = np.linalg.cholesky(true.cov(cdist(u, u)) + 1e-9 * np.eye(700)) @ rng3.standard_normal(700)
    emp = gs.empirical(xy, z, 3500, 14, directions=(0, 45, 90, 135))
    base = gs.fit(emp.omni, "exponential", "npairs_h2", 3500).variogram
    ranges, azimuth, ratio = gs.anisotropy_hint(emp, base, "npairs_h2", 3500)
    if azimuth not in (45.0, 90.0) or not ratio < 0.8:
        raise AssertionError(f"hint {azimuth} {ratio} {ranges}")


for name, function in list(globals().items()):
    if (
        callable(function)
        and function.__module__ == "__main__"
        and name
        not in (
            "check",
            "close",
            "pykrige_function",
            "dense",
        )
    ):
        check(name, function)
print("FAILED: " + ", ".join(failures) if failures else "All geostatistics reference checks passed.")
sys.exit(1 if failures else 0)
