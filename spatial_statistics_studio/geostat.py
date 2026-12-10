"""Geostatistics: empirical variograms, variogram models and kriging (coordinates in metres, no QGIS dependency).

Conventions
-----------
* Every variogram model has a nugget, a partial sill and a *practical range*: the distance at which the model
  reaches 95% of its partial sill (the spherical model reaches the sill exactly at the range). This is the
  convention of ArcGIS Pro and of the PyKrige exponential and spherical models, so ranges of different models
  can be compared directly.
* Geometric anisotropy is described by the azimuth of the major axis (degrees clockwise from grid north,
  0–180) and the ratio of the minor to the major range (0–1]. Distances are measured after rotating the
  coordinates onto the axes and stretching the minor axis by 1/ratio, so the range of the model is the range
  along the major axis.
* Kriging uses the covariance form C(h) = partial sill · ρ(h) for h > 0 and C(0) = nugget + partial sill. A
  prediction at a data location therefore reproduces the observed value (exact interpolator), everywhere else
  the nugget counts as unexplained small-scale variation, as in PyKrige, gstat and ArcGIS Pro.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import linalg
from scipy.optimize import brentq, least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import gamma as gamma_function, kv

from .core import ModelError, check

try:
    from .i18n import tr
except ImportError:  # pragma: no cover

    def tr(text):
        return text


MODELS = ("spherical", "exponential", "gaussian", "matern")
METHODS = ("ordinary", "simple", "universal1", "universal2")
WEIGHTINGS = ("npairs_h2", "cressie", "npairs", "equal")
ESTIMATORS = ("matheron", "cressie")
DRIFT_TERMS = {"simple": None, "ordinary": 0, "universal1": 1, "universal2": 2}
PRACTICAL = 0.05  # correlation left at the practical range
MAX_POINTS = 20000  # pairwise variogram work grows with n²
MAX_GLOBAL = 1500  # kriging with every point in one system (cost grows with n² per cell)
MAX_CELLS = 1_000_000


def model_names():
    return {
        "spherical": tr("Spherical"),
        "exponential": tr("Exponential"),
        "gaussian": tr("Gaussian"),
        "matern": tr("Matérn"),
    }


# --------------------------------------------------------------------------- models


def matern_correlation(t, nu):
    """Matérn correlation 2^(1−ν)/Γ(ν) · t^ν · K_ν(t) for t = h / scale, with ρ(0) = 1."""
    t = np.asarray(t, float)
    out = np.ones_like(t)
    positive = t > 0
    tp = t[positive]
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        value = 2.0 ** (1.0 - nu) / gamma_function(nu) * tp**nu * kv(nu, tp)
    # K_ν overflows near zero (limit 1) and underflows far away (limit 0).
    value = np.where(np.isfinite(value), value, np.where(tp < 1, 1.0, 0.0))
    out[positive] = np.clip(value, 0.0, 1.0)
    return out


_matern_scales = {}


def matern_scale(nu):
    """The t at which the Matérn correlation falls to 0.05: practical range = scale · t."""
    key = round(float(nu), 10)
    if key not in _matern_scales:
        _matern_scales[key] = brentq(lambda t: matern_correlation(np.array([t]), key)[0] - PRACTICAL, 1e-6, 200.0)
    return _matern_scales[key]


def correlation(model, h, practical_range, nu=1.5):
    r = np.asarray(h, float) / practical_range
    if model == "spherical":
        return np.where(r < 1, 1 - 1.5 * r + 0.5 * r**3, 0.0)
    if model == "exponential":
        return np.exp(-3.0 * r)
    if model == "gaussian":
        return np.exp(-3.0 * r * r)
    if model == "matern":
        return matern_correlation(r * matern_scale(nu), nu)
    raise ValueError(model)


@dataclass
class Variogram:
    model: str
    nugget: float
    psill: float
    range: float
    nu: float = 1.5
    angle: float = 0.0
    ratio: float = 1.0
    detrend: int = -1  # polynomial order removed before fitting, -1 = none

    @property
    def sill(self):
        return self.nugget + self.psill

    def gamma(self, h):
        h = np.asarray(h, float)
        return np.where(h > 0, self.nugget + self.psill * (1 - correlation(self.model, h, self.range, self.nu)), 0.0)

    def cov(self, h):
        h = np.asarray(h, float)
        value = self.psill * correlation(self.model, np.where(np.isfinite(h), h, 0.0), self.range, self.nu)
        value = np.where(np.isfinite(h), value, 0.0)
        return value + np.where(h == 0, self.nugget, 0.0)

    def as_dict(self):
        out = {
            "model": self.model,
            "nugget": float(self.nugget),
            "partial_sill": float(self.psill),
            "range_m": float(self.range),
            "anisotropy_azimuth": float(self.angle),
            "anisotropy_ratio": float(self.ratio),
            "trend_order": int(self.detrend),
        }
        if self.model == "matern":
            out["nu"] = float(self.nu)
        return out

    @classmethod
    def from_dict(cls, data):
        try:
            model = str(data["model"]).lower()
            values = cls(
                model,
                float(data["nugget"]),
                float(data["partial_sill"]),
                float(data["range_m"]),
                float(data.get("nu", 1.5)),
                float(data.get("anisotropy_azimuth", 0.0)),
                float(data.get("anisotropy_ratio", 1.0)),
                int(data.get("trend_order", -1)),
            )
        except (KeyError, TypeError, ValueError) as ex:
            raise ModelError(tr("The variogram model file is incomplete or invalid ({0}).").format(ex)) from ex
        values.check()
        return values

    def check(self):
        if self.model not in MODELS:
            raise ModelError(tr("Unknown variogram model: {0}.").format(self.model))
        if not (
            np.isfinite([self.nugget, self.psill, self.range, self.nu, self.angle, self.ratio]).all()
            and self.nugget >= 0
            and self.psill >= 0
            and self.sill > 0
            and self.range > 0
            and 0 < self.ratio <= 1
            and 0.05 <= self.nu <= 20
        ):
            raise ModelError(
                tr(
                    "Invalid variogram parameters. The nugget and the partial sill must not be negative and not both "
                    "zero, the range must be positive and the anisotropy ratio between 0 and 1."
                )
            )
        return self


# --------------------------------------------------------------------------- coordinates


def rotate(coords, angle, ratio):
    """Coordinates along the major axis (azimuth `angle`) and the stretched minor axis."""
    t = np.radians(angle)
    x, y = coords[:, 0], coords[:, 1]
    major = x * np.sin(t) + y * np.cos(t)
    minor = (x * np.cos(t) - y * np.sin(t)) / ratio
    return np.column_stack([major, minor])


def drift_matrix(uv, order):
    if order is None:
        return np.zeros((len(uv), 0))
    columns = [np.ones(len(uv))]
    if order >= 1:
        columns += [uv[:, 0], uv[:, 1]]
    if order >= 2:
        columns += [uv[:, 0] ** 2, uv[:, 0] * uv[:, 1], uv[:, 1] ** 2]
    return np.column_stack(columns)


def detrend(coords, z, order):
    """OLS residuals of a polynomial trend in the coordinates, its R² and the fitted trend."""
    if order is None or order < 0:
        return z.copy(), np.nan, np.full(len(z), z.mean())
    centre = coords.mean(axis=0)
    scale = max(float(coords.std(axis=0).max()), 1e-9)
    x = drift_matrix((coords - centre) / scale, order)
    if len(z) <= x.shape[1] + 2:
        raise ModelError(tr("Too few points for the chosen trend surface."))
    beta = np.linalg.lstsq(x, z, rcond=None)[0]
    fitted = x @ beta
    residual = z - fitted
    total = np.sum((z - z.mean()) ** 2)
    return residual, (1 - np.sum(residual**2) / total) if total > 0 else np.nan, fitted


def merge_duplicates(coords, z):
    """Averages observations at the same location (to 1 µm). Returns coordinates, values, index, counts."""
    keys = np.round(coords, 6)
    unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = np.asarray(inverse).ravel()
    values = np.bincount(inverse, z) / counts
    xy = np.column_stack([np.bincount(inverse, coords[:, k]) / counts for k in range(2)])
    return xy, values, inverse, counts


def default_max_distance(coords):
    span = coords.max(axis=0) - coords.min(axis=0)
    return 0.5 * float(np.hypot(*span))


# --------------------------------------------------------------------------- empirical variogram


@dataclass
class Series:
    lag: np.ndarray  # mean distance of the pairs in each lag class (NaN when empty)
    gamma: np.ndarray
    pairs: np.ndarray


@dataclass
class Empirical:
    edges: np.ndarray
    omni: Series
    directions: dict = field(default_factory=dict)  # azimuth -> Series
    map_gamma: np.ndarray = None
    map_pairs: np.ndarray = None
    map_half: float = 0.0
    total_pairs: int = 0


class _Accumulator:
    def __init__(self, lags):
        self.count = np.zeros(lags)
        self.h = np.zeros(lags)
        self.square = np.zeros(lags)
        self.root = np.zeros(lags)
        self.lags = lags

    def add(self, k, h, dz):
        n = self.lags
        self.count += np.bincount(k, minlength=n)
        self.h += np.bincount(k, h, minlength=n)
        self.square += np.bincount(k, dz * dz, minlength=n)
        self.root += np.bincount(k, np.sqrt(np.abs(dz)), minlength=n)

    def series(self, estimator):
        n = self.count
        with np.errstate(invalid="ignore", divide="ignore"):
            lag = np.where(n > 0, self.h / n, np.nan)
            if estimator == "cressie":
                gamma = np.where(n > 0, (self.root / n) ** 4 / (0.457 + 0.494 / n + 0.045 / n**2) / 2, np.nan)
            else:
                gamma = np.where(n > 0, self.square / (2 * n), np.nan)
        return Series(lag, gamma, n.astype(np.int64))


def empirical(
    coords,
    z,
    max_distance,
    lags,
    estimator="matheron",
    directions=(),
    tolerance=22.5,
    map_cells=0,
    feedback=None,
    report=None,
):
    """Semivariogram in `lags` equal lag classes up to `max_distance` (pairs counted once).

    directions: azimuths (degrees clockwise from north) of directional variograms, each with ± tolerance.
    map_cells: odd number of cells per side of the variogram map (0 = no map), covering ±max_distance.
    """
    n = len(z)
    if n < 3:
        raise ModelError(tr("At least three points with a value are required."))
    if n > MAX_POINTS:
        raise ModelError(
            tr(
                "The variogram compares every pair of points, so it supports at most {0} points. Use a sample of "
                "the layer (for example Random selection) or aggregate the points."
            ).format(MAX_POINTS)
        )
    if not max_distance > 0 or lags < 1:
        raise ModelError(tr("The maximum distance and the number of lags must be positive."))
    width = max_distance / lags
    omni = _Accumulator(lags)
    directional = {float(a): _Accumulator(lags) for a in directions}
    if map_cells:
        cell = 2 * max_distance / map_cells
        map_square = np.zeros(map_cells * map_cells)
        map_count = np.zeros(map_cells * map_cells)
    total = 0
    block = max(1, 1_000_000 // max(n, 1))
    x, y = coords[:, 0], coords[:, 1]
    for start in range(0, n - 1, block):
        check(feedback)
        stop = min(n - 1, start + block)
        rows = np.arange(start, stop)
        dx = x[None, start + 1 :] - x[rows, None]
        dy = y[None, start + 1 :] - y[rows, None]
        dz = z[None, start + 1 :] - z[rows, None]
        upper = np.arange(start + 1, n)[None, :] > rows[:, None]
        h = np.hypot(dx, dy)
        inside = upper & (h <= max_distance)
        hh, ddz = h[inside], dz[inside]
        total += len(hh)
        k = np.minimum((hh / width).astype(np.int64), lags - 1)
        omni.add(k, hh, ddz)
        if directional:
            ddx, ddy = dx[inside], dy[inside]
            azimuth = np.degrees(np.arctan2(ddx, ddy)) % 180.0
            for angle, acc in directional.items():
                difference = np.abs((azimuth - angle + 90.0) % 180.0 - 90.0)
                use = difference <= tolerance
                acc.add(k[use], hh[use], ddz[use])
        if map_cells:
            box = upper & (np.abs(dx) < max_distance) & (np.abs(dy) < max_distance)
            mx, my, mz = dx[box], dy[box], dz[box] ** 2
            for sign in (1, -1):
                ix = np.clip(((sign * mx + max_distance) / cell).astype(np.int64), 0, map_cells - 1)
                iy = np.clip(((sign * my + max_distance) / cell).astype(np.int64), 0, map_cells - 1)
                index = iy * map_cells + ix
                map_square += np.bincount(index, mz, minlength=map_cells * map_cells)
                map_count += np.bincount(index, minlength=map_cells * map_cells)
        if report is not None:
            report(stop / max(n - 1, 1))
    result = Empirical(
        np.linspace(0, max_distance, lags + 1),
        omni.series(estimator),
        {a: acc.series(estimator) for a, acc in directional.items()},
        total_pairs=int(total),
    )
    if map_cells:
        with np.errstate(invalid="ignore", divide="ignore"):
            result.map_gamma = np.where(map_count > 0, map_square / (2 * map_count), np.nan).reshape(
                map_cells, map_cells
            )
        # Every pair adds its lag vector and the opposite one, so a cell counts the vectors that fall into it.
        result.map_pairs = map_count.reshape(map_cells, map_cells).astype(np.int64)
        result.map_half = float(max_distance)
    return result


# --------------------------------------------------------------------------- fitting


@dataclass
class Fit:
    variogram: Variogram
    wsse: float
    aic: float
    classes: int
    parameters: int
    limits: tuple = ()  # parameters that stopped at the upper end of their search interval


def fit(series, model, weighting="npairs_h2", max_distance=None, fixed=None):
    """Weighted least-squares fit of a variogram model to an empirical series.

    weighting: npairs_h2 = N/h² (gstat default), cressie = N/γ(h)² (Cressie 1985), npairs = N, equal = 1.
    fixed: optional dict of parameters kept at a given value (nugget, psill, range, nu).
    """
    fixed = dict(fixed or {})
    use = (series.pairs > 0) & np.isfinite(series.gamma) & np.isfinite(series.lag)
    h, g, n = series.lag[use], series.gamma[use], series.pairs[use].astype(float)
    names = ["nugget", "psill", "range"] + (["nu"] if model == "matern" else [])
    free = [name for name in names if name not in fixed]
    if len(h) < max(3, len(free)):
        raise ModelError(
            tr(
                "Too few lag classes with point pairs to fit a variogram model. Increase the maximum distance or the "
                "number of lags."
            )
        )
    g_scale = max(float(np.max(g)), 1e-300)
    h_scale = float(max_distance or np.max(h))
    h_safe = np.maximum(h, h_scale * 1e-6)
    scale = {"nugget": g_scale, "psill": g_scale, "range": h_scale, "nu": 1.0}
    lower = {"nugget": 0.0, "psill": 1e-9, "range": 1e-3, "nu": 0.2}
    upper = {"nugget": 1.0, "psill": 4.0, "range": 4.0, "nu": 5.0}

    def full(x):
        values = dict(fixed)
        values.update({name: x[i] * scale[name] for i, name in enumerate(free)})
        return values

    def model_gamma(values):
        rho = correlation(model, h, values["range"], values.get("nu", 1.5))
        return values["nugget"] + values["psill"] * (1 - rho)

    def residuals(x):
        gm = model_gamma(full(x))
        if weighting == "cressie":
            return np.sqrt(n) * (g / np.maximum(gm, g_scale * 1e-9) - 1)
        weight = {"npairs_h2": n / (h_safe / h_scale) ** 2, "npairs": n, "equal": np.ones_like(n)}[weighting]
        return np.sqrt(weight) * (g - gm) / g_scale

    starts = []
    g0 = float(np.min(g[: max(1, len(g) // 5)])) / g_scale
    for r0 in (0.2, 0.5, 1.0):
        for nug in (0.0, min(0.9, 0.5 * g0)):
            start = {"nugget": nug, "psill": max(1.0 - nug, 0.05), "range": r0, "nu": 1.0}
            starts.append([start[name] for name in free])
    if model == "matern" and "nu" in free:
        starts += [[*s[:-1], 2.5] for s in starts[:: len(starts) // 2]]
    lo = [lower[name] for name in free]
    hi = [upper[name] for name in free]
    best = None
    for x0 in starts:
        x0 = np.clip(x0, np.add(lo, 1e-9), np.subtract(hi, 1e-9))
        try:
            solution = least_squares(residuals, x0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=2000)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or solution.cost < best.cost:
            best = solution
    if best is None:
        raise ModelError(tr("The variogram model could not be fitted."))
    values = full(best.x)
    limits = tuple(
        name for name in free if name in ("range", "nu") and values[name] >= 0.999 * upper[name] * scale[name]
    )
    for name in ("nugget",):
        if name in free and values[name] < 1e-9 * g_scale:
            values[name] = 0.0  # numerical zero from the bounded optimiser
    wsse = float(2 * best.cost)
    if weighting != "cressie":
        wsse *= g_scale**2  # back to the units of γ² (only the ranking between models matters)
    m = len(h)
    aic = m * np.log(max(wsse, 1e-300) / m) + 2 * len(free)
    variogram = Variogram(model, values["nugget"], values["psill"], values["range"], values.get("nu", 1.5))
    return Fit(variogram, wsse, float(aic), m, len(free), limits)


def fit_all(series, weighting, max_distance, models=MODELS):
    fits = {}
    for model in models:
        try:
            fits[model] = fit(series, model, weighting, max_distance)
        except ModelError:
            continue
    if not fits:
        raise ModelError(tr("No variogram model could be fitted."))
    return fits


def anisotropy_hint(empirical_result, base, weighting, max_distance):
    """Range of the base model in every direction (nugget, sill and shape kept). Returns (ranges, azimuth, ratio)."""
    ranges = {}
    fixed = {"nugget": base.nugget, "psill": base.psill}
    if base.model == "matern":
        fixed["nu"] = base.nu
    for angle, series in empirical_result.directions.items():
        try:
            ranges[angle] = fit(series, base.model, weighting, max_distance, fixed).variogram.range
        except ModelError:
            continue
    if len(ranges) < 2:
        return ranges, np.nan, np.nan
    major = max(ranges, key=ranges.get)
    across = (major + 90.0) % 180.0
    minor = ranges.get(across, min(ranges.values()))
    return ranges, float(major), float(min(1.0, minor / ranges[major]))


# --------------------------------------------------------------------------- kriging


@dataclass
class Prediction:
    value: np.ndarray
    variance: np.ndarray
    neighbours: np.ndarray


class Kriging:
    """Ordinary, simple or universal kriging with a global or a k-nearest neighbourhood.

    coords and targets are in metres. Duplicated locations must be merged first (merge_duplicates).
    """

    def __init__(self, coords, z, variogram, method="ordinary", neighbours=16, radius=0.0, min_points=1, mean=None):
        if method not in METHODS:
            raise ValueError(method)
        self.variogram = variogram.check()
        self.method = method
        self.order = DRIFT_TERMS[method]
        self.z = np.asarray(z, float)
        n = len(self.z)
        self.origin = coords.mean(axis=0)
        self.u = rotate(coords - self.origin, variogram.angle, variogram.ratio)
        self.drift_scale = max(float(np.abs(self.u).max()), 1e-9)
        self.p = drift_matrix(self.u[:1], self.order).shape[1]
        self.mean = float(self.z.mean() if mean is None else mean) if method == "simple" else 0.0
        self.radius = float(radius) if radius and radius > 0 else np.inf
        self.k = n if neighbours <= 0 or neighbours >= n else int(neighbours)
        self.global_ = self.k >= n and not np.isfinite(self.radius)
        self.min_points = max(int(min_points), self.p + 1, 1)
        if n < self.p + 2 or self.k < self.p + 1:
            raise ModelError(
                tr("Too few points or neighbours for the chosen kriging method. Increase the number of neighbours.")
            )
        if n > MAX_GLOBAL and self.global_:
            raise ModelError(
                tr(
                    "Kriging with all points in one system supports at most {0} points. Choose a number of neighbours "
                    "(for example 16)."
                ).format(MAX_GLOBAL)
            )
        self.jitter = 1e-10 * variogram.sill
        if self.global_:
            self.matrix = self._system(self.u)
            try:
                self.lu = linalg.lu_factor(self.matrix, check_finite=False)
            except (ValueError, linalg.LinAlgError) as ex:
                raise ModelError(tr("The kriging system is singular. Check for duplicated locations.")) from ex
        else:
            self.tree = cKDTree(self.u)

    def _drift(self, u):
        return drift_matrix(u / self.drift_scale, self.order)

    def _system(self, u):
        n = len(u)
        size = n + self.p
        matrix = np.zeros((size, size))
        matrix[:n, :n] = self.variogram.cov(cdist(u, u)) + self.jitter * np.eye(n)
        if self.p:
            f = self._drift(u)
            matrix[:n, n:] = f
            matrix[n:, :n] = f.T
        return matrix

    def _transform(self, targets):
        return rotate(np.asarray(targets, float) - self.origin, self.variogram.angle, self.variogram.ratio)

    def _residual(self):
        return self.z - self.mean

    def predict(self, targets, feedback=None, report=None, chunk=None):
        t = self._transform(targets)
        m = len(t)
        value = np.full(m, np.nan)
        variance = np.full(m, np.nan)
        count = np.zeros(m, dtype=np.int64)
        size = self.k + self.p
        if chunk is None:
            chunk = max(64, 2_000_000 // (len(self.z) + self.p)) if self.global_ else max(64, 3_000_000 // size**2)
        for start in range(0, m, chunk):
            check(feedback)
            part = slice(start, min(m, start + chunk))
            if self.global_:
                value[part], variance[part] = self._global(t[part])
                count[part] = len(self.z)
            else:
                d, idx = self.tree.query(t[part], k=self.k, distance_upper_bound=self.radius)
                if self.k == 1:
                    d, idx = d[:, None], idx[:, None]
                value[part], variance[part], count[part] = self._local(t[part], d, idx)
            if report is not None:
                report(part.stop / m)
        return Prediction(value, variance, count)

    def _global(self, t):
        n = len(self.z)
        rhs = np.zeros((n + self.p, len(t)))
        rhs[:n] = self.variogram.cov(cdist(self.u, t))
        if self.p:
            rhs[n:] = self._drift(t).T
        solution = linalg.lu_solve(self.lu, rhs, check_finite=False)
        weights = solution[:n]
        value = self.mean + weights.T @ self._residual()
        variance = self.variogram.sill - np.sum(weights * rhs[:n], axis=0) - np.sum(solution[n:] * rhs[n:], axis=0)
        return value, np.maximum(variance, 0.0)

    def _local(self, t, d, idx):
        n = len(self.z)
        m, k = idx.shape
        p = self.p
        valid = np.isfinite(d) & (idx < n)
        safe = np.where(valid, idx, 0)
        count = valid.sum(axis=1)
        u = self.u[safe]  # m, k, 2
        diff = u[:, :, None, :] - u[:, None, :, :]
        c = self.variogram.cov(np.hypot(diff[..., 0], diff[..., 1]))
        c += self.jitter * np.eye(k)[None]
        pair = valid[:, :, None] & valid[:, None, :]
        c = np.where(pair, c, 0.0)
        idle = ~valid
        c[:, np.arange(k), np.arange(k)] = np.where(idle, 1.0, c[:, np.arange(k), np.arange(k)])
        a = np.zeros((m, k + p, k + p))
        a[:, :k, :k] = c
        b = np.zeros((m, k + p))
        b[:, :k] = np.where(valid, self.variogram.cov(np.where(valid, d, np.inf)), 0.0)
        if p:
            f = self._drift(u.reshape(-1, 2)).reshape(m, k, p) * valid[:, :, None]
            a[:, :k, k:] = f
            a[:, k:, :k] = np.transpose(f, (0, 2, 1))
            b[:, k:] = self._drift(t)
        try:
            solution = np.linalg.solve(a, b[..., None])[..., 0]
        except np.linalg.LinAlgError:
            solution = np.stack([np.linalg.lstsq(a[i], b[i], rcond=None)[0] for i in range(m)])
        weights = solution[:, :k] * valid
        residual = self._residual()[safe]
        value = self.mean + np.sum(weights * residual, axis=1)
        variance = self.variogram.sill - np.sum(weights * b[:, :k], axis=1) - np.sum(solution[:, k:] * b[:, k:], axis=1)
        enough = count >= self.min_points
        value = np.where(enough, value, np.nan)
        variance = np.where(enough, np.maximum(variance, 0.0), np.nan)
        return value, variance, count

    def cross_validate(self, feedback=None, report=None):
        """Leave-one-out prediction at every data location with the same neighbourhood."""
        n = len(self.z)
        if self.global_:
            check(feedback)
            inverse = linalg.lu_solve(self.lu, np.eye(n + self.p), check_finite=False)
            rhs = np.zeros(n + self.p)
            rhs[:n] = self._residual()
            diagonal = np.diag(inverse)[:n]
            # Dubrule (1983): the leave-one-out error and variance follow from the inverse of the full system.
            error = (inverse @ rhs)[:n] / diagonal
            if report is not None:
                report(1.0)
            return Prediction(self.z - error, 1.0 / diagonal - self.jitter, np.full(n, n - 1))
        value = np.full(n, np.nan)
        variance = np.full(n, np.nan)
        count = np.zeros(n, dtype=np.int64)
        k = min(self.k + 1, n)
        chunk = max(64, 3_000_000 // (self.k + self.p) ** 2)
        for start in range(0, n, chunk):
            check(feedback)
            rows = np.arange(start, min(n, start + chunk))
            d, idx = self.tree.query(self.u[rows], k=k, distance_upper_bound=self.radius)
            keep = idx != rows[:, None]
            order = np.argsort(~keep, axis=1, kind="stable")[:, : k - 1]
            d = np.take_along_axis(d, order, axis=1)
            idx = np.take_along_axis(idx, order, axis=1)
            if d.shape[1] < self.k:  # every point is a neighbour: pad to the system size
                pad = self.k - d.shape[1]
                d = np.hstack([d, np.full((len(rows), pad), np.inf)])
                idx = np.hstack([idx, np.full((len(rows), pad), n)])
            value[rows], variance[rows], count[rows] = self._local(self.u[rows], d, idx)
            if report is not None:
                report(rows[-1] / max(n - 1, 1))
        return Prediction(value, variance, count)


def cv_metrics(observed, predicted, variance):
    """Cross-validation summary. Residual = observed − predicted."""
    ok = np.isfinite(predicted) & np.isfinite(variance)
    o, p, v = observed[ok], predicted[ok], variance[ok]
    residual = o - p
    se = np.sqrt(np.maximum(v, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        standardised = np.where(se > 0, residual / se, np.nan)
    total = np.sum((o - o.mean()) ** 2) if len(o) else np.nan
    return {
        "n": int(ok.sum()),
        "me": float(residual.mean()) if len(o) else np.nan,
        "rmse": float(np.sqrt(np.mean(residual**2))) if len(o) else np.nan,
        "mae": float(np.mean(np.abs(residual))) if len(o) else np.nan,
        "mse_std": float(np.nanmean(standardised)) if len(o) else np.nan,
        "rmsse": float(np.sqrt(np.nanmean(standardised**2))) if len(o) else np.nan,
        "mean_se": float(np.mean(se)) if len(o) else np.nan,
        "r2": float(1 - np.sum(residual**2) / total) if len(o) and total > 0 else np.nan,
        "corr": float(np.corrcoef(o, p)[0, 1]) if len(o) > 2 and np.std(p) > 0 else np.nan,
    }


def nice_cell(span, cells=250):
    """A round pixel size (1, 2, 2.5 or 5 × 10^k) giving about `cells` pixels along the longer side."""
    raw = max(float(span), 1e-9) / cells
    power = 10 ** np.floor(np.log10(raw))
    for step in (1, 2, 2.5, 5, 10):
        if step * power >= raw:
            return float(step * power)
    return float(10 * power)
