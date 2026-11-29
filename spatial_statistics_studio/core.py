"""Numerical routines independent of QGIS."""

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy import linalg, sparse, stats
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import expit, gammaln, xlogy

try:
    from .i18n import tr
except ImportError:  # the numerical routines can also run without the plugin package

    def tr(text):
        return text


class ModelError(ValueError):
    pass


class Cancelled(Exception):
    pass


@dataclass
class Result:
    columns: dict
    metrics: dict
    tables: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    predict: object = None
    model: dict = field(default_factory=dict)


def check(feedback):
    if feedback is not None and feedback.isCanceled():
        raise Cancelled()


def progress(feedback, value, message=None):
    check(feedback)
    if feedback is not None:
        feedback.setProgress(value)
        if message:
            feedback.pushInfo(message)


class Design:
    def __init__(self, values, intercept=True, scale=True):
        n, p = values.shape
        size = p + int(intercept)
        if n <= size + 1:
            raise ModelError(tr("Too few valid observations (n={0}, parameters={1}).").format(n, size))
        self.intercept = intercept
        deviation = values.std(axis=0)
        if np.any(deviation == 0):
            raise ModelError(tr("At least one explanatory variable is constant."))
        self.mean = values.mean(axis=0) if scale and intercept else np.zeros(p)
        self.scale = deviation if scale else np.ones(p)
        self.x = self.transform(values)
        if np.linalg.matrix_rank(self.x) < size:
            raise ModelError(tr("The explanatory variables are exactly or numerically collinear."))
        # beta_original = conversion @ beta_computational
        self.conversion = np.diag(np.r_[1.0, 1 / self.scale] if intercept else 1 / self.scale)
        if intercept:
            self.conversion[0, 1:] = -self.mean / self.scale

    def transform(self, values):
        x = (values - self.mean) / self.scale
        return np.column_stack((np.ones(len(x)), x)) if self.intercept else x


def validate_y(y, family):
    if np.ptp(y) == 0:
        raise ModelError(tr("The dependent variable is constant in the valid observations."))
    if family == "logistic" and not np.isin(y, [0, 1]).all():
        raise ModelError(tr("The binary logistic model needs a 0/1 dependent variable."))
    if family in ("poisson", "nb") and (np.any(y < 0) or np.any(y != np.floor(y))):
        raise ModelError(tr("The count model needs a non-negative integer dependent variable."))


def mean_response(eta, family):
    if family == "gaussian":
        return eta
    if family == "logistic":
        return expit(eta)
    with np.errstate(over="ignore"):
        return np.exp(eta)


def moments(eta, family, alpha):
    if family == "logistic":
        mu = expit(eta)
        information = expit(eta) * expit(-eta)
        return mu, information, information
    mu = mean_response(eta, family)
    if family == "nb":
        inflation = 1 + alpha * mu
        return mu, mu / inflation, mu * inflation
    return mu, mu, mu


def loglik(y, eta, family, alpha=1.0):
    if family == "logistic":
        return np.where(y == 1, -np.logaddexp(0.0, -eta), -np.logaddexp(0.0, eta))
    if family == "nb":
        size = 1 / alpha
        z = eta + np.log(alpha)
        constant = gammaln(y + size) - gammaln(size) - gammaln(y + 1.0)
        return constant - size * np.logaddexp(0.0, z) - y * np.logaddexp(0.0, -z)
    return y * eta - mean_response(eta, family) - gammaln(y + 1.0)


def deviance(y, eta, family, alpha=1.0):
    if family == "gaussian":
        return (y - eta) ** 2
    fitted = loglik(y, eta, family, alpha)
    if family == "logistic":
        return -2 * fitted
    if family == "poisson":
        saturated = xlogy(y, y) - y - gammaln(y + 1.0)
    else:
        size = 1 / alpha
        saturated = (
            gammaln(y + size)
            - gammaln(size)
            - gammaln(y + 1.0)
            + xlogy(y, y / (y + size))
            + size * np.log(size / (y + size))
        )
    return np.maximum(0.0, 2 * (saturated - fitted))


def solve_information(x, weight, rhs=None):
    matrix = (x.T * weight) @ x
    try:
        factor = linalg.cho_factor(matrix, check_finite=False)
        # Near-singular local designs produce unstable coefficients and variances.
        diag = np.abs(np.diag(factor[0]))
        if diag.min() <= diag.max() * 1e-8:
            raise linalg.LinAlgError()
        if rhs is None:
            rhs = np.eye(x.shape[1])
        return linalg.cho_solve(factor, rhs, check_finite=False)
    except linalg.LinAlgError as ex:
        raise ModelError(tr("Singular model. Check the variables or increase the bandwidth.")) from ex


def fit_weighted(x, y, offset, weight, family, max_iter=100, tolerance=1e-8, alpha=1.0):
    if family == "gaussian":
        inv = solve_information(x, weight)
        beta = inv @ (x.T @ (weight * (y - offset)))
        return beta, inv, np.ones_like(y), np.ones_like(y)
    if family == "logistic" and np.ptp(y[weight > 0]) == 0:
        raise ModelError(tr("The dependent variable has only one class in the local sample."))
    if family != "logistic" and not np.any((weight > 0) & (y > 0)):
        raise ModelError(tr("Every observed count is zero in the local sample."))
    beta = np.zeros(x.shape[1])
    eta = offset.copy()
    current = weight @ loglik(y, eta, family, alpha)
    for _ in range(max_iter):
        mu, info, _ = moments(eta, family, alpha)
        score = y - mu
        if family == "nb":
            score /= 1 + alpha * mu
        step = solve_information(x, weight * info, x.T @ (weight * score))
        factor = 1.0
        for _ in range(30):
            updated = beta + factor * step
            target = x @ updated + offset
            objective = weight @ loglik(y, target, family, alpha)
            if np.isfinite(objective) and objective >= current - 1e-10 * (1 + abs(current)):
                break
            factor *= 0.5
        else:
            raise ModelError(tr("The iterative fit could not increase the log-likelihood."))
        eta_change = np.max(np.abs(target - eta))
        beta, eta, current = updated, target, objective
        if eta_change <= tolerance:
            _, info, variance = moments(eta, family, alpha)
            return beta, solve_information(x, weight * info), info, variance
    raise ModelError(tr("The fit did not converge. Check for separation, the sample or the iteration limit."))


def information_criteria(minus_twice_ll, k, n, bic=True):
    aic = minus_twice_ll + 2 * k
    return {
        "AIC": aic,
        "AICc": aic + 2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.inf,
        **({"BIC": minus_twice_ll + k * np.log(n)} if bic else {}),
    }


def gaussian_minus_twice_ll(y, fitted):
    variance = np.mean((y - fitted) ** 2)
    return len(y) * (np.log(2 * np.pi * max(variance, np.finfo(float).tiny)) + 1)


def prediction_metrics(y, predicted, family, threshold=0.5):
    result = {
        "RMSE": np.sqrt(np.mean((y - predicted) ** 2)),
        "MAE": np.mean(np.abs(y - predicted)),
    }
    if family == "logistic":
        probability = np.clip(predicted, 1e-15, 1 - 1e-15)
        result["Log loss"] = -np.mean(xlogy(y, probability) + xlogy(1 - y, 1 - probability))
        result["Brier score"] = result["RMSE"] ** 2
        result[tr("Accuracy")] = np.mean((predicted >= threshold) == y)
        positive = y == 1
        count = positive.sum()
        rest = len(y) - count
        if count and rest:
            result["ROC AUC"] = (stats.rankdata(predicted)[positive].sum() - count * (count + 1) / 2) / (count * rest)
            result[tr("Sensitivity")] = np.mean(predicted[positive] >= threshold)
            result[tr("Specificity")] = np.mean(predicted[~positive] < threshold)
    return result


def vif(values):
    corr = np.atleast_2d(np.corrcoef(values, rowvar=False))
    try:
        return np.maximum(1.0, np.diag(linalg.inv(corr)))
    except linalg.LinAlgError:
        return np.full(values.shape[1], np.inf)


def ols_tests(x, residual):
    n, p = x.shape
    jb = stats.jarque_bera(residual)
    squared = residual**2
    total = np.sum((squared - squared.mean()) ** 2)
    koenker = np.nan
    if total > 0 and p > 1:
        aux = x @ np.linalg.lstsq(x, squared, rcond=None)[0]
        koenker = max(0.0, n * (1 - np.sum((squared - aux) ** 2) / total))
    return {
        "Jarque–Bera p": jb.pvalue,
        "Koenker–Breusch–Pagan": koenker,
        "Koenker–Breusch–Pagan p": stats.chi2.sf(koenker, p - 1),
    }


def coefficient_table(names, beta, covariance, df, alpha, vifs=None):
    se = np.sqrt(np.maximum(0.0, np.diag(covariance)))
    test = stats.norm if df is None else stats.t(df)
    statistic = np.divide(beta, se, out=np.full(len(beta), np.nan), where=se > 0)
    critical = test.ppf(1 - alpha / 2)
    return (
        [tr("Variable"), tr("Coefficient"), "SE", tr("t or z"), "p", tr("CI lower"), tr("CI upper"), "VIF"],
        list(
            zip(
                names,
                beta,
                se,
                statistic,
                2 * test.sf(np.abs(statistic)),
                beta - critical * se,
                beta + critical * se,
                vifs if vifs is not None else [None] * len(beta),
            )
        ),
    )


def global_fit(
    x,
    y,
    offset,
    values,
    names,
    design,
    family,
    robust=False,
    level=0.05,
    max_iter=100,
    tolerance=1e-8,
    alpha=1.0,
    threshold=0.5,
):
    validate_y(y, family)
    n, p = x.shape
    beta, inv, info, variance = fit_weighted(x, y, offset, np.ones(n), family, max_iter, tolerance, alpha)
    eta = x @ beta + offset
    fitted = mean_response(eta, family)
    resid = y - fitted
    leverage = np.einsum("ij,jk,ik->i", x, inv, x) * info
    metrics = {tr("Valid observations"): n, tr("Parameters"): p, **prediction_metrics(y, fitted, family, threshold)}
    cols = {"srl_fit": fitted, "srl_resid": resid, "srl_hat": leverage}
    notes = []
    if family == "gaussian":
        ss = resid @ resid
        tss = np.sum((y - y.mean()) ** 2) if design.intercept else y @ y
        metrics.update(
            {
                "R²" if design.intercept else tr("R² (uncentred)"): 1 - ss / tss,
                tr("Adjusted R²"): 1 - (ss / (n - p)) / (tss / (n - int(design.intercept))),
                tr("Residual standard deviation"): np.sqrt(ss / (n - p)),
            }
        )
        if design.intercept:
            metrics.update(ols_tests(x, resid))
        df = n - p
        scale = ss / df
        cov = inv * scale
        protection = np.maximum(1 - leverage, 1e-12)
        if robust:
            scores = x * (resid / protection)[:, None]
            cov = inv @ (scores.T @ scores) @ inv
            notes.append(tr("Standard errors of the global coefficients are HC3 robust estimates."))
        cols["srl_stdres"] = resid / np.sqrt(np.maximum(scale * protection, np.finfo(float).tiny))
        cols["srl_cook"] = cols["srl_stdres"] ** 2 * leverage / (p * protection)
        twice = gaussian_minus_twice_ll(y, fitted)
        metrics.update(information_criteria(twice, p + 1, n))
        if design.intercept:
            explained = max(0.0, tss - ss)
            if p > 1 and scale > 0:
                f_value = explained / ((p - 1) * scale)
                metrics["F"] = f_value
                metrics["F p (klasszikus)"] = stats.f.sf(f_value, p - 1, df)
    else:
        df = None
        cov = inv
        if robust:
            score = resid if family != "nb" else resid / (1 + alpha * fitted)
            scores = x * score[:, None]
            cov = inv @ (scores.T @ scores) @ inv * n / (n - p)
            notes.append(
                tr("Standard errors of the global coefficients come from the sandwich estimator with HC1 correction.")
            )
        ll = loglik(y, eta, family, alpha).sum()
        metrics.update(information_criteria(-2 * ll, p, n))
        dev = deviance(y, eta, family, alpha)
        pearson = resid / np.sqrt(np.maximum(variance, np.finfo(float).tiny))
        cols.update({"srl_devres": np.sign(resid) * np.sqrt(dev), "srl_pear": pearson})
        metrics.update({tr("Deviance"): dev.sum(), "Pearson χ² / df": pearson @ pearson / (n - p)})
        if design.intercept:
            null_x = np.ones((n, 1))
            null_beta, *_ = fit_weighted(null_x, y, offset, np.ones(n), family, max_iter, tolerance, alpha)
            null_eta = null_beta[0] + offset
            null_ll = loglik(y, null_eta, family, alpha).sum()
            lr = max(0.0, 2 * (ll - null_ll))
            metrics.update(
                {
                    tr("McFadden pseudo-R²"): 1 - ll / null_ll,
                    "Likelihood-ratio χ²": lr,
                    "Likelihood-ratio p": stats.chi2.sf(lr, p - 1) if p > 1 else np.nan,
                }
            )
        if family == "logistic":
            cols["srl_class"] = (fitted >= threshold).astype(float)
    original = design.conversion @ beta
    cov = design.conversion @ cov @ design.conversion.T
    vifs = list(vif(values)) if design.intercept else [None] * values.shape[1]
    if design.intercept:
        vifs.insert(0, None)

    def predict(new_x, new_offset, _):
        eta_new = new_x @ beta + new_offset
        return mean_response(eta_new, family), None

    return Result(
        cols,
        metrics,
        {tr("Global coefficients"): coefficient_table(names, original, cov, df, level, vifs)},
        notes,
        predict,
        {"coefficients": original.tolist(), "covariance": cov.tolist()},
    )


class Distances:
    """Coordinates are projected metres or longitude/latitude in degrees."""

    def __init__(self, coordinates, spherical=False):
        self.input = np.asarray(coordinates)
        self.spherical = spherical
        self.points = self.encode(coordinates)
        self.tree = cKDTree(self.points)

    def encode(self, coords):
        coords = np.asarray(coords)
        if not self.spherical:
            return coords
        lon, lat = np.radians(coords).T
        return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))

    def metres(self, chord):
        if self.spherical:
            return 2 * 6371008.8 * np.arcsin(np.clip(chord / 2, 0, 1))
        return chord

    def from_metres(self, distance):
        if self.spherical:
            return 2 * np.sin(min(distance / 6371008.8, np.pi) / 2)
        return distance

    def row(self, index):
        return self.metres(cdist(self.points[index : index + 1], self.points)[0])

    def new_row(self, coords):
        point = self.encode([coords])
        return self.metres(cdist(point, self.points)[0])

    def limits(self, neighbours):
        d, _ = self.tree.query(self.points, k=neighbours)
        maximum = np.linalg.norm(np.ptp(self.points, axis=0))
        return float(self.metres(d[:, -1]).max()), float(self.metres(maximum))


def spatial_weights(distance, mode, k=8, band=0.0, symmetric=True):
    n = len(distance.points)
    if n < 2:
        raise ModelError(tr("Too few observations for the spatial weights matrix."))
    if mode == "knn":
        k = min(k, n - 1)
        if n * k > 6_000_000:
            raise ModelError(tr("k is too large for this sample. Reduce the number of neighbours."))
        _, indices = distance.tree.query(distance.points, k=k + 1)
        rows = np.repeat(np.arange(n), k)
        cols = np.asarray([neighbours[neighbours != i][:k] for i, neighbours in enumerate(indices)]).ravel()
    else:
        if band <= 0:
            raise ModelError(tr("The distance band weights need a positive distance."))
        radius = distance.from_metres(band)
        neighbours = distance.tree.count_neighbors(distance.tree, radius)
        if neighbours - n > 6_000_000:
            raise ModelError(
                tr(
                    "The distance band gives more than six million directed links. Use a smaller distance or k nearest neighbours."
                )
            )
        pairs = distance.tree.query_pairs(radius, output_type="ndarray")
        rows, cols = pairs.ravel(), pairs[:, ::-1].ravel()
    weights = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return normalize_weights(weights.maximum(weights.T) if symmetric else weights)


def normalize_weights(weights):
    sums = np.asarray(weights.sum(axis=1)).ravel()
    return (sparse.diags(np.divide(1.0, sums, out=np.zeros_like(sums), where=sums > 0)) @ weights).tocsr()


def moran(values, weights, permutations, seed, feedback=None):
    """Residual Moran I with analytical (two-sided) and permutation (folded pseudo p) inference."""
    from .autocorrelation import global_test

    v = np.asarray(values, float)
    if weights.sum() <= 0 or np.var(v) <= np.finfo(float).tiny or len(v) < 4:
        return {}

    def callback(i):
        if i % 32 == 0:
            check(feedback)

    r = global_test(v, weights, "moran", int(permutations or 0), seed, callback)
    output = {
        tr("Residual Moran I"): r["statistic"],
        tr("Moran I expected value"): r["expected"],
        tr("Residual Moran z-score (randomisation)"): r["z_rand"],
        tr("Residual Moran p (analytical, two-sided)"): r["p_rand"],
    }
    if permutations:
        output[tr("Residual Moran pseudo p (permutation, folded)")] = r["p_sim"]
    return output


def adjusted_p(probability):
    """Benjamini–Hochberg adjusted p-values for one coefficient."""
    result = np.full(len(probability), np.nan)
    indices = np.flatnonzero(np.isfinite(probability))
    order = indices[np.argsort(probability[indices])]
    if len(order):
        raw = probability[order] * len(order) / np.arange(1, len(order) + 1)
        result[order] = np.minimum(1, np.minimum.accumulate(raw[::-1])[::-1])
    return result


def kernel_weights(distances, bandwidth, adaptive, kernel):
    h = bandwidth
    if adaptive:
        rank = int(bandwidth) - 1
        h = np.partition(distances, rank)[rank] * 1.0000001
    if h <= 0:
        raise ModelError(tr("The local bandwidth is zero. There are many identical coordinates or too few neighbours."))
    ratio = distances / h
    if kernel == "bisquare":
        return np.maximum(0.0, 1 - ratio**2) ** 2, h
    if kernel == "gaussian":
        return np.exp(-0.5 * ratio**2), h
    return np.exp(-ratio), h


@dataclass
class Bandwidth:
    adaptive: bool = True
    kernel: str = "bisquare"
    search: str = "golden"
    criterion: str = "aicc"
    value: float = 0.0
    minimum: float = 0.0
    maximum: float = 0.0
    grid: int = 12

    def bounds(self, distance, p):
        n = len(distance.points)
        minimum_count = min(n, max(p + 4, 12))
        if self.adaptive:
            lo = self.minimum or minimum_count
            hi = self.maximum or n
            if lo != int(lo) or hi != int(hi) or not 2 <= lo <= hi <= n:
                raise ModelError(tr("The adaptive search range must be integers between 2 and {0}.").format(n))
        else:
            lower, upper = distance.limits(minimum_count)
            lo = self.minimum or max(lower * 1.000001, upper / 1000)
            hi = self.maximum or upper * 1.5
            if not 0 < lo <= hi:
                raise ModelError(tr("Invalid fixed distance range. Give positive limits in metres."))
        return lo, hi

    def validate_fixed(self, value, n, context=""):
        if not np.isfinite(value) or value <= 0:
            raise ModelError(tr("{0} The manual bandwidth must be positive.").format(context))
        if self.adaptive and (value != int(value) or not 2 <= value <= n):
            raise ModelError(tr("{0} The adaptive bandwidth must be an integer between 2 and {1}.").format(context, n))
        return int(value) if self.adaptive else float(value)


def select_bandwidth(spec, distance, p, evaluate, feedback):
    if spec.search == "manual":
        value = spec.validate_fixed(spec.value, len(distance.points))
        return value, {}
    lo, hi = spec.bounds(distance, p)
    scores = {}
    failures = []

    def score(value):
        check(feedback)
        key = int(round(value)) if spec.adaptive else float(value)
        if key not in scores:
            try:
                scores[key] = float(evaluate(key))
            except ModelError as ex:
                failures.append(str(ex))
                scores[key] = np.inf
        return scores[key]

    if spec.search == "grid" or lo == hi:
        for value in np.linspace(lo, hi, spec.grid):
            score(value)
    else:
        # Include endpoints and a coarse scan. Local CV objectives can have holes
        # where nearby bandwidths yield singular fits.
        seed = np.linspace(lo, hi, 7)
        probe = [score(value) for value in seed]
        best = int(np.argmin(probe))
        left, right = seed[max(0, best - 1)], seed[min(len(seed) - 1, best + 1)]
        if spec.adaptive and right - left <= 12:
            for value in range(int(np.floor(left)), int(np.ceil(right)) + 1):
                if lo <= value <= hi:
                    score(value)
        elif right > left:
            # Finite sentinel avoids inf-inf warnings inside the optimizer.
            optimize = minimize_scalar(
                lambda v: min(score(v), 1e100),
                bounds=(left, right),
                method="bounded",
                options={"xatol": 0.75 if spec.adaptive else max(1e-6, (hi - lo) * 1e-5)},
            )
            optimum = optimize.x
            if spec.adaptive:
                # The adaptive AICc surface is jagged, so check the integers around the optimum.
                for value in range(round(optimum) - 5, round(optimum) + 6):
                    if lo <= value <= hi:
                        score(value)
            else:
                score(optimum)
    winner = min(scores, key=scores.get)
    if not np.isfinite(scores[winner]):
        reason = tr(" First fitting error: {0}").format(failures[0]) if failures else ""
        raise ModelError(
            tr("There is no valid bandwidth in the search range. Widen the range or check the explanatory variables.")
            + reason
        )
    return winner, scores


def local_columns(columns, beta, se, names, df, effective, level, adjustment):
    distribution = stats.norm if df is None else stats.t(df)
    for j, _ in enumerate(names):
        index = f"{j:02d}"
        statistic = np.divide(beta[:, j], se[:, j], out=np.full(len(beta), np.nan), where=se[:, j] > 0)
        p = 2 * distribution.sf(np.abs(statistic))
        columns[f"srl_b{index}"] = beta[:, j]
        columns[f"srl_se{index}"] = se[:, j]
        columns[f"srl_t{index}"] = statistic
        columns[f"srl_p{index}"] = p
        if adjustment == "bh":
            report_p = adjusted_p(p)
        elif adjustment == "enp":
            report_p = np.minimum(1.0, p * max(1.0, effective[j]))
        else:
            report_p = p
        columns[f"srl_q{index}"] = report_p
        columns[f"srl_sig{index}"] = np.where(
            np.isfinite(report_p), np.where(report_p <= level, np.sign(beta[:, j]), 0.0), np.nan
        )


def condition_number(x, weight):
    local = x * np.sqrt(weight[:, None])
    norms = np.linalg.norm(local, axis=0)
    if np.any(norms == 0):
        return np.inf
    return np.linalg.cond(local / norms)


def gwr(
    distance,
    x,
    y,
    offset,
    design,
    names,
    family,
    spec,
    adjustment="enp",
    level=0.05,
    max_iter=100,
    tolerance=1e-8,
    threshold=0.5,
    feedback=None,
    full_df=False,
):
    validate_y(y, family)
    n, p = x.shape

    def fit_location(weights):
        use = weights > 1e-14
        if np.count_nonzero(use) <= p:
            raise ModelError(tr("Too few observations with positive weight for the local fit."))
        local_x, local_y, local_o, local_w = x[use], y[use], offset[use], weights[use]
        fitted = fit_weighted(local_x, local_y, local_o, local_w, family, max_iter, tolerance)
        return use, fitted

    def run(bandwidth, detailed=False, cross_validate=False):
        eta = np.empty(n)
        hats = np.empty(n)
        beta = np.empty_like(x) if detailed else None
        variance = np.empty_like(x) if detailed else None
        diagnostics = np.empty((n, 5)) if detailed else None
        losses = np.empty(n) if cross_validate else None
        for i in range(n):
            if i % 16 == 0:
                if detailed:
                    progress(feedback, 52 + 33 * i / n)
                else:
                    check(feedback)
            try:
                weights, h = kernel_weights(distance.row(i), bandwidth, spec.adaptive, spec.kernel)
                use, (b, inv, info, _) = fit_location(weights)
                eta[i] = x[i] @ b + offset[i]
                fitted_info = 1.0 if family == "gaussian" else moments(np.asarray([eta[i]]), family, 1.0)[1][0]
                hats[i] = (x[i] @ inv @ x[i]) * fitted_info
                if cross_validate:
                    if family == "gaussian":
                        if 1 - hats[i] <= 1e-8:
                            return np.inf
                        losses[i] = ((y[i] - eta[i]) / (1 - hats[i])) ** 2
                    else:
                        holdout = weights.copy()
                        holdout[i] = 0.0
                        _, (cv_b, *_) = fit_location(holdout)
                        losses[i] = deviance(y[i], x[i] @ cv_b + offset[i], family)
                if detailed:
                    beta[i] = design.conversion @ b
                    weighted_x = x[use]
                    band_weights = weights[use]
                    a = (design.conversion @ inv @ weighted_x.T) * band_weights
                    variance[i] = (a**2) @ info
                    local_eta = weighted_x @ b + offset[use]
                    local_y = y[use]
                    if family == "gaussian":
                        null_eta = np.full(len(local_y), np.average(local_y, weights=band_weights))
                    else:
                        try:
                            null_x = np.ones((len(local_y), 1))
                            null_b, *_ = fit_weighted(
                                null_x, local_y, offset[use], band_weights, family, max_iter, tolerance
                            )
                            null_eta = null_b[0] + offset[use]
                        except ModelError:
                            null_eta = None
                    local_r2 = np.nan
                    if null_eta is not None:
                        null_dev = band_weights @ deviance(local_y, null_eta, family)
                        if null_dev > 0:
                            local_r2 = 1 - (band_weights @ deviance(local_y, local_eta, family)) / null_dev
                    row_norm = np.nan
                    if family == "gaussian":
                        smoother_row = (x[i] @ inv @ weighted_x.T) * band_weights
                        row_norm = smoother_row @ smoother_row
                    diagnostics[i] = (
                        h,
                        np.count_nonzero(use),
                        condition_number(weighted_x, band_weights),
                        local_r2,
                        row_norm,
                    )
            except ModelError as ex:
                raise ModelError(tr("The local model failed at valid observation {0}. {1}").format(i + 1, ex)) from ex
        if cross_validate:
            return losses.mean()
        enp = float(hats.sum())
        twice = gaussian_minus_twice_ll(y, eta) if family == "gaussian" else -2 * loglik(y, eta, family).sum()
        criteria = information_criteria(twice, enp + int(family == "gaussian"), n, bic=False)
        if detailed:
            return eta, hats, beta, variance, diagnostics, criteria
        return criteria["AICc"]

    progress(feedback, 16, tr("Selecting the GWR bandwidth."))
    bandwidth, searched = select_bandwidth(
        spec, distance, p, lambda h: run(h, cross_validate=(spec.criterion == "cv")), feedback
    )
    progress(feedback, 52, tr("Selected bandwidth: {0:.6g}.").format(bandwidth))
    eta, hats, beta, variance, details, criteria = run(bandwidth, detailed=True)
    fitted = mean_response(eta, family)
    residual = y - fitted
    enp = hats.sum()
    dof = n - enp
    if family == "gaussian" and full_df:
        dof = n - 2 * enp + np.sum(details[:, 4])
    if dof <= 1:
        raise ModelError(tr("Too few residual degrees of freedom. Increase the bandwidth."))
    columns = {
        "srl_fit": fitted,
        "srl_resid": residual,
        "srl_hat": hats,
        "srl_bw_m": details[:, 0],
        "srl_nbr": details[:, 1],
        "srl_cond": details[:, 2],
        "srl_locfit": details[:, 3],
    }
    if family == "gaussian":
        sigma2 = residual @ residual / dof
        variance *= sigma2
        factor = np.sqrt(np.maximum(0.0, sigma2 * (1 - 2 * hats + details[:, 4])))
        columns["srl_stdres"] = np.divide(residual, factor, out=np.full(n, np.nan), where=factor > 0)
    else:
        columns["srl_devres"] = np.sign(residual) * np.sqrt(deviance(y, eta, family))
        if family == "logistic":
            columns["srl_class"] = (fitted >= threshold).astype(float)
    local_columns(
        columns,
        beta,
        np.sqrt(np.maximum(0, variance)),
        names,
        dof if family == "gaussian" else None,
        np.full(p, enp / p),
        level,
        adjustment,
    )
    metrics = {
        tr("Valid observations"): n,
        tr("Effective number of parameters (tr S)"): enp,
        tr("Residual degrees of freedom"): dof,
        tr("Bandwidth (neighbours or m)"): bandwidth,
        **criteria,
        **prediction_metrics(y, fitted, family, threshold),
    }
    if family == "gaussian":
        metrics["R²"] = 1 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2)
    else:
        metrics[tr("Deviance")] = deviance(y, eta, family).sum()

    def predict(new_x, new_offset, new_coords):
        prediction = np.full(len(new_x), np.nan)
        prediction_beta = np.full((len(new_x), p), np.nan)
        for i, coords in enumerate(new_coords):
            if i % 16 == 0:
                check(feedback)
            try:
                weights, _ = kernel_weights(distance.new_row(coords), bandwidth, spec.adaptive, spec.kernel)
                _, (b, *_) = fit_location(weights)
            except ModelError:
                continue
            prediction[i] = mean_response(new_x[i] @ b + new_offset[i], family)
            prediction_beta[i] = design.conversion @ b
        return prediction, prediction_beta

    tables = {}
    if searched:
        tables[tr("Bandwidth search")] = (
            [tr("Bandwidth"), "AICc" if spec.criterion == "aicc" else "CV-hiba"],
            sorted(searched.items()),
        )
    return Result(
        columns,
        metrics,
        tables,
        [
            tr(
                "With an adaptive bandwidth the observation at the regression point counts as a neighbour. Observations at equal distance get equal weight."
            ),
            tr(
                "Local p-values are approximate. In the Gaussian model the local standard errors are conditional on the selected bandwidth."
            ),
            tr(
                "srl_locfit is the local R² in the Gaussian model and the share of deviance explained relative to the local null model in the other models."
            ),
        ],
        predict,
    )


def mgwr(
    distance,
    x,
    y,
    design,
    names,
    spec,
    manual,
    adjustment="enp",
    level=0.05,
    iterations=100,
    tolerance=1e-6,
    feedback=None,
    full_df=False,
):
    validate_y(y, "gaussian")
    n, p = x.shape
    memory = (2 * p + 10) * n**2 * 8
    if memory > 400 * 1024**2:
        raise ModelError(
            tr(
                "Local inference for this MGWR run needs too large a matrix. Reduce the number of observations or explanatory variables."
            )
        )
    distances = distance.metres(cdist(distance.points, distance.points))

    def smoother(column, bandwidth):
        if spec.adaptive:
            halfwidth = np.partition(distances, int(bandwidth) - 1, axis=1)[:, int(bandwidth) - 1]
            halfwidth = halfwidth * 1.0000001
            if np.any(halfwidth <= 0):
                raise ModelError(tr("Zero local bandwidth at records with identical coordinates."))
        else:
            halfwidth = np.full(n, bandwidth)
        ratio = distances / halfwidth[:, None]
        if spec.kernel == "bisquare":
            weights = np.maximum(0.0, 1 - ratio**2) ** 2
        elif spec.kernel == "gaussian":
            weights = np.exp(-0.5 * ratio**2)
        else:
            weights = np.exp(-ratio)
        denominator = weights @ (column**2)
        if np.any(denominator <= 1e-14 * max(1.0, np.max(column**2))):
            raise ModelError(tr("One of the local MGWR partial models is singular."))
        weights *= column[None, :]
        weights /= denominator[:, None]
        return weights, halfwidth

    initial = np.linalg.pinv(x)
    beta0 = initial @ y
    beta = np.broadcast_to(beta0, x.shape).copy()
    fit = x @ beta0
    bandwidths = list(manual)
    search_history = []
    if spec.search != "manual":
        bandwidths = [None] * p
        for iteration in range(iterations):
            progress(feedback, 16 + min(29, iteration * 3))
            previous_terms = x * beta
            previous_bandwidths = bandwidths.copy()
            for j in range(p):
                column = x[:, j]
                partial = y - fit + column * beta[:, j]

                def evaluate(bandwidth):
                    weights, _ = smoother(column, bandwidth)
                    fitted = column * (weights @ partial)
                    leverage = column * np.diag(weights)
                    if spec.criterion == "cv":
                        if np.any(1 - leverage <= 1e-8):
                            return np.inf
                        return np.mean(((partial - fitted) / (1 - leverage)) ** 2)
                    twice = gaussian_minus_twice_ll(partial, fitted)
                    return information_criteria(twice, leverage.sum() + 1, n, bic=False)["AICc"]

                bandwidth, _ = select_bandwidth(spec, distance, p, evaluate, feedback)
                weights, _ = smoother(column, bandwidth)
                current = weights @ partial
                fit += column * (current - beta[:, j])
                beta[:, j] = current
                bandwidths[j] = bandwidth
            search_history.append([iteration + 1, *bandwidths])
            change = np.linalg.norm(x * beta - previous_terms) / max(np.linalg.norm(y), 1e-12)
            stable = all(
                old is not None and abs(new - old) <= (0 if spec.adaptive else 1e-4 * new)
                for old, new in zip(previous_bandwidths, bandwidths)
            )
            if stable and change <= tolerance:
                break
        else:
            raise ModelError(
                tr(
                    "The MGWR bandwidth search did not settle. Allow more iterations or use a grid search or manual bandwidths."
                )
            )

    progress(feedback, 48, tr("MGWR backfitting and local uncertainty."))
    # Propagate the response operators along the same backfitting updates as beta.
    # B[j] maps y to the coefficient surface for term j, S maps y to fitted y.
    operators = np.stack([np.broadcast_to(initial[j], (n, n)).copy() for j in range(p)])
    total = x @ initial
    diagonal = np.diag_indices(n)
    radii = []
    smoothers = []
    for j, bandwidth in enumerate(bandwidths):
        u, h = smoother(x[:, j], bandwidth)
        radii.append(h)
        smoothers.append(sparse.csr_matrix(u) if np.count_nonzero(u) < u.size * 0.3 else u)
    distances = None  # free the n×n matrix, the smoothers are built
    del u
    for iteration in range(iterations):
        check(feedback)
        largest_change = 0.0
        for j, u in enumerate(smoothers):
            check(feedback)
            column = x[:, j, None]
            remainder = total - column * operators[j]
            partial = -remainder
            partial[diagonal] += 1
            updated = u @ partial
            delta = updated - operators[j]
            relative = np.linalg.norm(delta) / max(np.linalg.norm(updated), 1e-12)
            largest_change = max(largest_change, relative)
            total = remainder + column * updated
            operators[j] = updated
        progress(feedback, 48 + 34 * (iteration + 1) / iterations)
        if largest_change <= tolerance:
            break
    else:
        raise ModelError(
            tr(
                "MGWR backfitting did not converge. Allow more iterations, loosen the tolerance or check for local collinearity."
            )
        )

    beta_scaled = np.column_stack([operator @ y for operator in operators])
    fitted = total @ y
    residual = y - fitted
    term_enp = np.asarray([x[:, j] @ np.diag(operators[j]) for j in range(p)])
    enp = np.trace(total)
    df = n - enp
    row_norms = np.einsum("ij,ij->i", total, total)
    if full_df:
        df = n - 2 * enp + row_norms.sum()
    if df <= 1:
        raise ModelError(tr("The residual degrees of freedom of MGWR are too small. Increase the bandwidth."))
    sigma2 = residual @ residual / df
    beta = beta_scaled @ design.conversion.T
    se = np.empty_like(beta)
    # Slopes transform by simple scaling. The intercept also mixes the slopes.
    for j, row in enumerate(design.conversion):
        use = np.flatnonzero(row)
        transformed = sum(row[k] * operators[k] for k in use)
        se[:, j] = np.sqrt(np.einsum("ij,ij->i", transformed, transformed) * sigma2)
    hats = np.diag(total)
    standardizer = np.sqrt(np.maximum(0.0, sigma2 * (1 - 2 * hats + row_norms)))
    columns = {
        "srl_fit": fitted,
        "srl_resid": residual,
        "srl_hat": hats,
        "srl_stdres": np.divide(residual, standardizer, out=np.full(n, np.nan), where=standardizer > 0),
    }
    for j, h in enumerate(radii):
        columns[f"srl_h{j:02d}"] = h
    local_columns(columns, beta, se, names, df, term_enp, level, adjustment)
    metrics = {
        tr("Valid observations"): n,
        tr("Effective number of parameters (tr S)"): enp,
        tr("Residual degrees of freedom"): df,
        tr("Backfitting iterations"): iteration + 1,
        "R²": 1 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2),
        **information_criteria(gaussian_minus_twice_ll(y, fitted), enp + 1, n, bic=False),
        **prediction_metrics(y, fitted, "gaussian"),
    }
    tables = {
        tr("Scale of each variable"): (
            [
                tr("Variable"),
                tr("Bandwidth (neighbours or m)"),
                "ENP",
                tr("Local radius minimum (m)"),
                tr("Local radius median (m)"),
                tr("Local radius maximum (m)"),
            ],
            [
                (name, bandwidth, e, h.min(), np.median(h), h.max())
                for name, bandwidth, e, h in zip(names, bandwidths, term_enp, radii)
            ],
        )
    }
    if search_history:
        tables[tr("Bandwidths by iteration")] = ([tr("Iteration"), *names], search_history)

    def predict(new_x, _offset, new_coords):
        estimates = np.full((len(new_x), p), np.nan)
        partial = residual[:, None] + x * beta_scaled
        for i, coords in enumerate(new_coords):
            if i % 16 == 0:
                check(feedback)
            d = distance.new_row(coords)
            for j, bandwidth in enumerate(bandwidths):
                try:
                    w, _ = kernel_weights(d, bandwidth, spec.adaptive, spec.kernel)
                except ModelError:
                    continue
                v = x[:, j]
                weighted = w * v
                denominator = weighted @ v
                if denominator > 1e-14:
                    estimates[i, j] = weighted @ partial[:, j] / denominator
        return np.einsum("ij,ij->i", new_x, estimates), estimates @ design.conversion.T

    return Result(
        columns,
        metrics,
        tables,
        [
            tr(
                "Gaussian MGWR fits the partial models one after the other. The effective number of parameters (ENP) refers to the variables used in the fit, i.e. their centred and scaled version when scaling is on."
            ),
            tr(
                "Automatic search selects with the AICc or cross-validation error of the partial residuals. Standard errors are computed with these bandwidths fixed."
            ),
        ],
        predict,
    )


def lm_diagnostics(w, x, y):
    fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    e = y - fitted
    sigma2 = e @ e / len(y)
    if sigma2 <= np.finfo(float).tiny:
        return {}, {}
    wy_hat = w @ fitted
    m_wy_hat = wy_hat - x @ np.linalg.lstsq(x, wy_hat, rcond=None)[0]
    trace = w.multiply(w.T).sum() + w.multiply(w).sum()
    j = m_wy_hat @ m_wy_hat / sigma2 + trace
    if trace <= 0 or j - trace <= 1e-12:
        return {}, {}
    error_score = e @ (w @ e) / sigma2
    lag_score = e @ (w @ y) / sigma2
    lm = {
        "LM error": error_score**2 / trace,
        "LM lag": lag_score**2 / j,
        tr("Robust LM error"): (error_score - trace * lag_score / j) ** 2 / (trace * (1 - trace / j)),
        tr("Robust LM lag"): (lag_score - error_score) ** 2 / (j - trace),
    }
    p = {name + " p": stats.chi2.sf(value, 1) for name, value in lm.items()}
    return {**lm, **p}, p


def spatial_fit(w, x, y, design, names, model, level, feedback=None):
    validate_y(y, "gaussian")
    n, p = x.shape
    if w.nnz == 0:
        raise ModelError(tr("The spatial weights matrix contains no links."))
    diagnostics, p_values = lm_diagnostics(w, x, y)
    if model == "auto":
        error = p_values.get("LM error p", 1.0) if p_values else 1.0
        lag = p_values.get("LM lag p", 1.0) if p_values else 1.0
        if error < level and lag < level:
            error = p_values.get(tr("Robust LM error p"), error)
            lag = p_values.get(tr("Robust LM lag p"), lag)
        selected = (
            "sac" if error < level and lag < level else "sar" if lag < level else "sem" if error < level else "ols"
        )
    else:
        selected = model
    ident = sparse.eye(n, format="csc")
    w = w.tocsc()
    wx, wy = w @ x, w @ y
    wy2 = w @ wy
    slog_cache = {}

    def logdet(parameter):
        if parameter == 0:
            return 0.0
        if parameter not in slog_cache:
            factor = splu(ident - parameter * w)
            slog_cache[parameter] = np.log(np.abs(factor.U.diagonal())).sum()
        return slog_cache[parameter]

    def estimate(rho, lam):
        yt = y - rho * wy - lam * (wy - rho * wy2)
        xt = x - lam * wx
        beta, _, rank, _ = np.linalg.lstsq(xt, yt, rcond=None)
        if rank < p:
            raise ModelError(tr("The spatially transformed design matrix is singular."))
        u = yt - xt @ beta
        return xt, beta, u

    def objective(rho, lam):
        check(feedback)
        _, _, u = estimate(rho, lam)
        return n / 2 * np.log(max(u @ u / n, np.finfo(float).tiny)) - logdet(rho) - logdet(lam)

    progress(feedback, 30, tr("Fitting spatial regression: {0}.").format(selected.upper()))
    # This interval is invertible for row-standardized nonnegative W.
    interval = (-0.99, 0.99)
    rho = lam = 0.0
    if selected in ("sar", "sem"):
        args = (lambda v: objective(v, 0.0)) if selected == "sar" else (lambda v: objective(0.0, v))
        seeds = np.linspace(*interval, 15)
        winner = int(np.argmin([args(v) for v in seeds]))
        optimum = minimize_scalar(
            args, method="bounded", bounds=(seeds[max(0, winner - 1)], seeds[min(len(seeds) - 1, winner + 1)])
        )
        if not optimum.success:
            raise ModelError(tr("The spatial likelihood optimisation failed."))
        if selected == "sar":
            rho = optimum.x
        else:
            lam = optimum.x
    elif selected == "sac":
        starts = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (-0.5, 0.5), (0.5, -0.5)]
        candidates = [
            minimize(lambda v: objective(*v), start, bounds=[interval, interval], method="L-BFGS-B") for start in starts
        ]
        converged = [candidate for candidate in candidates if candidate.success and np.isfinite(candidate.fun)]
        if not converged:
            raise ModelError(tr("None of the SAC optimisations converged."))
        rho, lam = min(converged, key=lambda candidate: candidate.fun).x

    xt, beta, innovations = estimate(rho, lam)
    signal = x @ beta
    lag_operator = splu(ident - rho * w) if selected in ("sar", "sac") else None
    fitted = lag_operator.solve(signal) if lag_operator is not None else signal
    original = design.conversion @ beta
    parameter_count = p + int(selected in ("sar", "sac")) + int(selected in ("sem", "sac"))
    df = n - parameter_count
    if df <= 0:
        raise ModelError(tr("Too few observations for this model."))
    cov = solve_information(xt, np.ones(n)) * (innovations @ innovations / df)
    cov = design.conversion @ cov @ design.conversion.T
    ell = n / 2 * (np.log(2 * np.pi) + 1) + objective(rho, lam)
    columns = {
        "srl_fit": fitted,
        "srl_resid": y - fitted,
        "srl_innov": innovations,
        "srl_wy": wy,
        "srl_condfit": signal + rho * wy,
    }
    metrics = {
        tr("Valid observations"): n,
        tr("Fitted specification"): selected.upper(),
        tr("ρ (spatial lag)"): rho if selected in ("sar", "sac") else None,
        tr("λ (spatial error)"): lam if selected in ("sem", "sac") else None,
        **information_criteria(2 * ell, parameter_count + 1, n),
        **diagnostics,
        **prediction_metrics(y, fitted, "gaussian"),
    }
    tables = {tr("Global coefficients (conditional)"): coefficient_table(names, original, cov, df, level)}
    notes = [
        tr(
            "The Gaussian model is fitted by maximum likelihood with a row-standardised spatial weights matrix. Standard errors and p-values are computed with ρ and λ fixed at their estimates."
        ),
        tr(
            "srl_fit is the prediction from the reduced form of the model. srl_condfit also uses the observed dependent variable of the neighbouring areas."
        ),
        tr("Automatic selection uses LM tests. When both LM tests are significant, the robust LM tests decide."),
    ]
    if max(abs(rho), abs(lam)) > 0.985:
        notes.append(tr("The spatial parameter is close to the edge of the search interval."))
    if lag_operator is not None:
        multiplier_total = lag_operator.solve(np.ones(n)).mean()
        if n <= 600:
            trace = 0.0
            for first in range(0, n, 32):
                check(feedback)
                indices = np.arange(first, min(first + 32, n))
                rhs = np.zeros((n, len(indices)))
                rhs[indices, np.arange(len(indices))] = 1
                trace += lag_operator.solve(rhs)[indices, np.arange(len(indices))].sum()
            multiplier_direct = trace / n
        else:
            rng = np.random.default_rng(42)
            estimates = []
            for _ in range(128):
                check(feedback)
                sample = rng.choice([-1.0, 1.0], n)
                estimates.append(sample @ lag_operator.solve(sample) / n)
            multiplier_direct = np.mean(estimates)
            metrics[tr("Direct multiplier MC SE")] = np.std(estimates, ddof=1) / np.sqrt(len(estimates))
            notes.append(
                tr(
                    "The matrix trace needed for the average direct impact is estimated with 128 random probes. The fixed seed keeps the result reproducible."
                )
            )
        tables[tr("Average spatial impacts")] = (
            [tr("Variable"), tr("Direct"), tr("Indirect"), tr("Total")],
            [
                (name, b * multiplier_direct, b * (multiplier_total - multiplier_direct), b * multiplier_total)
                for name, b in zip(names[1:], original[1:])
            ],
        )
    return Result(columns, metrics, tables, notes)


def exploratory(
    values,
    y,
    names,
    max_size,
    min_size,
    r2_limit,
    vif_limit,
    p_limit,
    jb_limit,
    moran_limit,
    weights,
    permutations,
    seed,
    feedback,
):
    validate_y(y, "gaussian")
    n = len(y)
    search = [
        candidate for size in range(min_size, max_size + 1) for candidate in combinations(range(values.shape[1]), size)
    ]
    rows = []
    best, best_score = None, np.inf
    for i, candidate in enumerate(search):
        progress(feedback, 13 + 70 * i / len(search))
        subset = values[:, candidate]
        subset_names = [names[j] for j in candidate]
        try:
            design = Design(subset)
            model = global_fit(
                design.x, y, np.zeros(n), subset, [tr("Intercept"), *subset_names], design, "gaussian", robust=True
            )
        except ModelError:
            rows.append([" + ".join(subset_names), tr("Singular"), *([None] * 6)])
            continue
        aicc = model.metrics["AICc"]
        v = max(row[-1] for row in model.tables[tr("Global coefficients")][1][1:])
        p = max((row[4] if np.isfinite(row[4]) else np.inf) for row in model.tables[tr("Global coefficients")][1][1:])
        r2 = model.metrics[tr("Adjusted R²")]
        jb = model.metrics["Jarque–Bera p"]
        plausible = r2 >= r2_limit and v <= vif_limit and p <= p_limit and jb >= jb_limit
        moran_p = None
        if plausible and weights is not None:
            diagnostic = moran(model.columns["srl_resid"], weights, permutations, seed, feedback)
            moran_p = diagnostic.get(tr("Residual Moran p (analytical, two-sided)"))
            plausible = moran_limit == 0 or (moran_p is not None and moran_p >= moran_limit)
        rows.append(
            [" + ".join(subset_names), tr("Passed") if plausible else tr("Failed"), aicc, r2, v, p, jb, moran_p]
        )
        if plausible and aicc < best_score:
            best, best_score = model, aicc
    count = sum(row[1] == tr("Passed") for row in rows)
    if best is None:
        best = Result(
            {},
            {},
            notes=[
                tr("The output layer has no estimates because no candidate had a finite AICc and passed every filter.")
            ],
        )
    best.metrics.update({tr("Variable combinations tested"): len(search), tr("Passed the filters"): count})
    best.tables[tr("Candidate models")] = (
        [
            tr("Explanatory variables"),
            tr("Filters"),
            "AICc",
            tr("Adjusted R²"),
            "Maximum VIF",
            "Maximum HC3 p",
            "Jarque–Bera p",
            tr("Residual Moran p (analytical, two-sided)"),
        ],
        sorted(rows, key=lambda row: (row[1] != tr("Passed"), row[2] if row[2] is not None else np.inf)),
    )
    best.notes.append(
        tr(
            "All models are compared on the same complete-case sample. After variable selection the p-values are exploratory."
        )
    )
    return best


def fold_indices(n, mode, folds, seed, coords=None, provided=None):
    if mode == "field":
        _, assignment = np.unique(provided, return_inverse=True)
        folds = len(np.unique(assignment))
        if not 2 <= folds <= min(50, n):
            raise ModelError(tr("The fold field must contain between 2 and 50 distinct groups."))
        return assignment
    if not 2 <= folds <= n:
        raise ModelError(tr("The number of folds must be between 2 and the number of observations."))
    if mode == "spatial":
        solution = coords - coords.mean(axis=0)
        _, _, directions = np.linalg.svd(solution, full_matrices=False)
        scores = solution @ directions[0]
        if np.ptp(scores) <= 0:
            raise ModelError(tr("Spatial folds need distinct coordinates."))
        order = np.argsort(scores, kind="stable")
        # Keep coincident projected scores in the same fold.
        unique, counts = np.unique(scores[order], return_counts=True)
        if len(unique) < folds:
            raise ModelError(tr("Too few distinct locations for spatial cross-validation."))
        cumulative = counts.cumsum()
        edges = [0]
        for i in range(1, folds):
            candidate = np.searchsorted(cumulative, n * i / folds) + 1
            edges.append(max(edges[-1] + 1, min(candidate, len(counts) - (folds - i))))
        edges.append(len(counts))
        labels = np.empty(n, dtype=int)
        for k in range(folds):
            start = cumulative[edges[k] - 1] if edges[k] else 0
            stop = cumulative[edges[k + 1] - 1]
            labels[order[start:stop]] = k
        return labels
    order = np.random.default_rng(seed).permutation(n)
    labels = np.empty(n, dtype=int)
    labels[order] = np.arange(n) % folds
    return labels


def cross_validate(values, y, offset, assignments, estimator, family, threshold, feedback, metric=None):
    predictions = np.full(len(y), np.nan)
    rows = []
    score = metric or (lambda obs, pred: prediction_metrics(obs, pred, family, threshold))
    for label in np.unique(assignments):
        check(feedback)
        holdout = assignments == label
        try:
            fit = estimator(values[~holdout], y[~holdout], offset[~holdout])
            predicted = fit(values[holdout], offset[holdout])
        except ModelError as ex:
            raise ModelError(tr("Fold {0} cannot be fitted. {1}").format(label + 1, ex)) from ex
        if not np.isfinite(predicted).all():
            raise ModelError(tr("Fold {0} produced non-finite predictions.").format(label + 1))
        predictions[holdout] = predicted
        rows.append((label + 1, len(predicted), score(y[holdout], predicted)))
    metrics = score(y, predictions)
    return (
        predictions,
        metrics,
        (
            [tr("Fold"), tr("Test n"), *metrics.keys()],
            [[label, count, *[row.get(key) for key in metrics]] for label, count, row in rows],
        ),
    )


def ensemble(
    values,
    y,
    names,
    method,
    classification,
    trees,
    depth,
    min_leaf,
    max_features,
    learning_rate,
    jobs,
    seed,
    feedback,
    assignments=None,
):
    try:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    except ImportError as ex:
        raise ModelError(tr("scikit-learn cannot be loaded in the QGIS Python environment. {0}").format(ex)) from ex
    if method == "xgb":
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError as ex:
            raise ModelError(tr("xgboost cannot be loaded in the QGIS Python environment. {0}").format(ex)) from ex
    validate_y(y, "gaussian")
    labels = np.unique(y)
    response = np.searchsorted(labels, y).astype(float) if classification else y

    def train(x, observed, _offset):
        check(feedback)
        if classification and len(np.unique(observed)) != len(labels):
            raise ModelError(tr("Not every class is present in the training sample."))
        if method == "forest":
            cls = RandomForestClassifier if classification else RandomForestRegressor
            engine = cls(
                n_estimators=trees,
                max_depth=depth or None,
                min_samples_leaf=min_leaf,
                max_features=max_features,
                random_state=seed,
                n_jobs=jobs,
            )
        else:
            cls = XGBClassifier if classification else XGBRegressor
            engine = cls(
                n_estimators=trees,
                max_depth=depth or 6,
                learning_rate=learning_rate,
                colsample_bytree=max_features,
                random_state=seed,
                n_jobs=jobs,
            )
        engine.fit(x, observed.astype(int) if classification else observed)
        return engine

    def class_metrics(obs, pred):
        return {
            tr("Accuracy"): np.mean(obs == pred),
            tr("Balanced accuracy"): np.mean([np.mean(pred[obs == label] == label) for label in np.unique(obs)]),
        }

    evaluate = class_metrics if classification else lambda a, b: prediction_metrics(a, b, "gaussian")
    engine = train(values, response, None)
    fit = engine.predict(values)
    columns = {"srl_fit": labels[fit.astype(int)] if classification else fit}
    if not classification:
        columns["srl_resid"] = y - fit
    else:
        columns["srl_correct"] = (response == fit).astype(float)
        for i, probability in enumerate(engine.predict_proba(values).T):
            columns[f"srl_prob{i:02d}"] = probability
    metrics = {tr("Valid observations"): len(y), **evaluate(response, fit)}
    tables = {
        tr("Variable importance (from the model)"): (
            [tr("Variable"), tr("Importance")],
            sorted(zip(names, engine.feature_importances_), key=lambda row: -row[1]),
        )
    }

    def fit_predict(a, b, c):
        estimator = train(a, b, c)
        return lambda new_x, _: estimator.predict(new_x)

    if assignments is not None:
        fitted_cv, stats_cv, tbl = cross_validate(
            values, response, np.zeros(len(y)), assignments, fit_predict, "gaussian", 0.5, feedback, evaluate
        )
        columns["srl_cvfit"] = labels[fitted_cv.astype(int)] if classification else fitted_cv
        columns["srl_fold"] = assignments + 1
        metrics.update({"CV " + key: val for key, val in stats_cv.items()})
        tables[tr("Cross-validation")] = tbl
    if classification:
        counts = np.zeros((len(labels), len(labels)), dtype=int)
        np.add.at(counts, (response.astype(int), fit.astype(int)), 1)
        tables[tr("Confusion matrix (training sample)")] = (
            [tr("Observed / predicted"), *labels],
            [[label, *row] for label, row in zip(labels, counts)],
        )
        tables[tr("Probability fields")] = (
            [tr("Field"), tr("Class")],
            [(f"srl_prob{i:02d}", label) for i, label in enumerate(labels)],
        )

    def predict(new_x, _offset, _coords):
        fit_new = engine.predict(new_x)
        return (
            labels[fit_new.astype(int)] if classification else fit_new,
            engine.predict_proba(new_x) if classification else None,
        )

    return Result(
        columns,
        metrics,
        tables,
        [tr("Variable importance depends on the model. Correlated variables may share importance.")],
        predict,
    )
