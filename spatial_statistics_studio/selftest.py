"""Built-in self-test: runs every tool on the bundled sample data and compares the results
with reference values stored in selftest_expected.json.

The reference values were produced by this version and checked against statsmodels, mgwr,
PySAL (spreg, esda, pointpats), scikit-learn, hdbscan, PyKrige and GSTools. Only deterministic outputs are
compared to tight tolerances. Results that depend on random permutations or on optional
libraries are only checked for completing without error, because their random streams may
change between NumPy or scikit-learn versions.

Usage inside QGIS: Processing Toolbox ▸ Spatial Statistics Studio ▸ Diagnostics ▸ Self-test,
or from the Python console:  from spatial_statistics_studio.selftest import run; run()
Maintainers regenerate the reference file with run(record=True) after a deliberate change.
"""

import json
import math
import platform
import tempfile
import time
from html import escape
from pathlib import Path

import numpy as np
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsProcessingContext,
    QgsProcessingFeedback,
    QgsProject,
    QgsRasterLayer,
    QgsVectorLayer,
)

try:
    from .i18n import tr
except ImportError:

    def tr(text):
        return text


HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "selftest_expected.json"
POINTS = str(HERE / "examples" / "kozlekedesi_balesetek.gpkg")
GRID = str(HERE / "examples" / "varosi_mikroklima.gpkg")
STATIONS = str(HERE / "examples" / "leghomerseklet_allomasok.gpkg")
RASTER_TOOLS = ("advanced_kde", "kriging")
WINDOW = "731400,739600,96900,105100 [EPSG:23700]"
X = ["lombkorona_arany", "burkolt_arany"]
# Outputs that depend on random permutations or on optional libraries.
RANDOM = {"csr_lo", "csr_hi", "p_raw", "p_fdr", "lisa_cl", "lisa_class", "p_sim", "srl_cvpred", "srl_cvfold", "cl_prob"}

# (case id, algorithm, parameters, check values?)
CASES = [
    ("glr_gaussian", "glr", dict(INPUT=GRID, Y="felszini_hom", X=X), True),
    ("glr_poisson", "glr", dict(INPUT=GRID, Y="forro_napok", X=X, FAMILY=2, EXPOSURE="megfigyelt_napok"), True),
    ("glr_logistic", "glr", dict(INPUT=GRID, Y="meleg_ej", X=X, FAMILY=1), True),
    ("gwr_golden", "gwr", dict(INPUT=GRID, Y="felszini_hom", X=X), True),
    (
        "gwpr_manual",
        "gwr",
        dict(INPUT=GRID, Y="forro_napok", X=X, FAMILY=2, EXPOSURE="megfigyelt_napok", SEARCH=2, BANDWIDTH=100),
        True,
    ),
    ("mgwr_manual", "mgwr", dict(INPUT=GRID, Y="felszini_hom", X=X, SEARCH=2, MANUAL_TERMS="150 65 170"), True),
    ("sar", "spatial", dict(INPUT=GRID, Y="felszini_hom", X=X), True),
    ("sem", "spatial", dict(INPUT=GRID, Y="felszini_hom", X=X, SPATIAL_MODEL=1), True),
    ("explore", "explore", dict(INPUT=GRID, Y="felszini_hom", X=X), True),
    ("random_forest", "ensemble", dict(INPUT=GRID, Y="felszini_hom", X=X, TREES=50), False),
    # With the default minimum samples many mutual reachability distances are equal. Their order, and so the
    # labels near a split, follows the NumPy sort of the processor (scikit-learn and hdbscan behave the same
    # way). Minimum samples 2 leaves no relevant ties, so its labels are identical everywhere.
    ("hdbscan", "hdbscan", dict(INPUT=POINTS, MIN_SAMPLES=2), True),
    ("hdbscan_default", "hdbscan", dict(INPUT=POINTS), False),
    ("optics", "optics", dict(INPUT=POINTS), True),
    ("scmc", "scmc", dict(INPUT=GRID, FIELDS=X + ["felszini_hom"], CLUSTERS=6, MIN_SIZE=11), True),
    ("scmc_auto", "scmc", dict(INPUT=GRID, FIELDS=X + ["felszini_hom"], PERMUTATIONS=19), True),
    ("sensitivity", "cluster_sensitivity", dict(INPUT=POINTS, SIZES="10 20", SAMPLES="5 10"), False),
    ("nearest_neighbour", "nearest_neighbor", dict(INPUT=POINTS, WINDOW=WINDOW, SIM=19), True),
    ("ellipse", "standard_deviational_ellipse", dict(INPUT=POINTS), True),
    ("ellipse_plain", "standard_deviational_ellipse", dict(INPUT=POINTS, SCALING=1), True),
    ("ripley", "ripley_k", dict(INPUT=POINTS, WINDOW=WINDOW, SIM=19), True),
    ("kde", "advanced_kde", dict(INPUT=POINTS, WINDOW=WINDOW), True),
    ("global_moran", "global_moran", dict(INPUT=GRID, FIELD="felszini_hom", WEIGHTS=0, SIM=99), True),
    ("global_geary", "global_geary", dict(INPUT=GRID, FIELD="felszini_hom", WEIGHTS=0, SIM=99), True),
    ("local_moran", "local_moran", dict(INPUT=GRID, FIELD="felszini_hom", WEIGHTS=0, SIM=99), True),
    ("gi_star", "getis_ord_gi_star", dict(INPUT=GRID, FIELD="felszini_hom", WEIGHTS=0), True),
    ("variogram", "variogram", dict(INPUT=STATIONS, FIELD="leghom_c"), True),
    ("variogram_trend", "variogram", dict(INPUT=STATIONS, FIELD="leghom_c", MODEL=1, DETREND=2, ESTIMATOR=1), True),
    ("kriging", "kriging", dict(INPUT=STATIONS, FIELD="leghom_c", MODEL=1, CELL=200), True),
    ("kriging_universal", "kriging", dict(INPUT=STATIONS, FIELD="leghom_c", METHOD=3, CELL=200), True),
    (
        "kriging_global",
        "kriging",
        dict(INPUT=STATIONS, FIELD="leghom_c", MODEL=2, NEIGHBOURS=0, ANISO_ANGLE=125, ANISO_RATIO=0.5, CELL=250),
        True,
    ),
    ("weights", "spatial_weights", dict(INPUT=POINTS, WEIGHTS=2), True),
    ("multiscale", "multiscale_grid", dict(INPUT=POINTS, SIZES="500, 1000", SHIFT=False, SIM=19), False),
]
REL, ABS = 1e-6, 1e-9


def environment():
    def version(name):
        try:
            module = __import__(name)
            return getattr(module, "__version__", "?")
        except Exception:
            return tr("not installed")

    meta = {}
    for line in (HERE / "metadata.txt").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith(" "):
            key, value = line.split("=", 1)
            meta.setdefault(key.strip(), value.strip())
    return [
        (tr("Plugin version"), meta.get("version", "?")),
        ("QGIS", Qgis.version()),
        ("Python", platform.python_version()),
        (tr("Operating system"), platform.platform()),
        ("NumPy", version("numpy")),
        ("SciPy", version("scipy")),
        ("scikit-learn " + tr("(optional)"), version("sklearn")),
        ("XGBoost " + tr("(optional)"), version("xgboost")),
    ]


def fingerprint(path):
    """Summary numbers of an output that change whenever the calculation changes."""
    if not path or not isinstance(path, str):
        return {}
    if path.lower().endswith((".tif", ".tiff")):
        layer = QgsRasterLayer(path, "r")
        if not layer.isValid():
            return {}
        block = layer.dataProvider().block(1, layer.extent(), layer.width(), layer.height())
        values = np.array([block.value(r, c) for r in range(block.height()) for c in range(block.width())])
        return {"raster_sum": float(np.nansum(values)), "raster_max": float(np.nanmax(values))}
    layer = QgsVectorLayer(path, "v", "ogr")
    if not layer.isValid():
        return {}
    out = {"features": layer.featureCount()}
    names = [f.name() for f in layer.fields() if f.isNumeric() and f.name() not in RANDOM and f.name() != "fid"]
    columns = {name: [] for name in names}
    for feature in layer.getFeatures():
        for name in names:
            value = feature[name]
            try:
                columns[name].append(float(value))
            except (TypeError, ValueError):  # NULL comes back as an invalid QVariant
                columns[name].append(math.nan)
    for name, values in columns.items():
        v = np.asarray(values, float)
        if np.isfinite(v).any():
            out[name + ".mean"] = float(np.nanmean(v))
            out[name + ".absmax"] = float(np.nanmax(np.abs(v)))
    return out


def close(a, b):
    return abs(a - b) <= ABS + REL * max(abs(a), abs(b))


def run_cases(feedback=None, record=False, only=None):
    import processing

    expected = {} if record or not EXPECTED.exists() else json.loads(EXPECTED.read_text(encoding="utf-8"))
    folder = Path(tempfile.mkdtemp(prefix="sss_selftest_"))
    rows, recorded = [], {}
    cases = [case for case in CASES if not only or case[0] in only]
    for number, (name, alg, params, compare) in enumerate(cases):
        if feedback is not None:
            if feedback.isCanceled():
                break
            feedback.setProgress(100 * number / len(cases))
            feedback.pushInfo(tr("Testing {0}…").format(name))
        params = dict(params)
        params.setdefault("OUTPUT", str(folder / (name + (".tif" if alg in RASTER_TOOLS else ".gpkg"))))
        params["REPORT"] = str(folder / (name + ".html"))
        if alg == "multiscale_grid":
            params["POLYGON"] = processing.run("native:extenttolayer", {"INPUT": WINDOW, "OUTPUT": "TEMPORARY_OUTPUT"})[
                "OUTPUT"
            ]
            params["SUMMARY"] = str(folder / (name + "_s.csv"))
            params["OVERLAP"] = str(folder / (name + "_o.csv"))
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        started = time.time()
        try:
            if alg == "ensemble":
                try:
                    import sklearn  # noqa: F401
                except ImportError:
                    rows.append((name, "skip", tr("scikit-learn is not installed"), 0.0))
                    continue
            result = processing.run("sslab:" + alg, params, context=context, feedback=QgsProcessingFeedback())
        except Exception as ex:
            rows.append((name, "fail", str(ex)[:300], time.time() - started))
            continue
        seconds = time.time() - started
        if not compare:
            rows.append((name, "ok", tr("Runs without error (output not compared)"), seconds))
            continue
        values = fingerprint(result.get("OUTPUT"))
        recorded[name] = values
        reference = expected.get(name)
        if record or reference is None:
            rows.append(
                (
                    name,
                    "ok" if record else "skip",
                    tr("Reference values recorded") if record else tr("No reference values"),
                    seconds,
                )
            )
            continue
        bad = [key for key, value in reference.items() if key not in values or not close(values[key], value)]
        if bad:
            detail = "; ".join(f"{key}: {values.get(key, '—')} ≠ {reference[key]}" for key in bad[:4])
            rows.append((name, "fail", tr("Differs from the reference") + ": " + detail, seconds))
        else:
            rows.append((name, "ok", tr("{0} values match the reference").format(len(reference)), seconds))
    if record:
        EXPECTED.write_text(json.dumps(recorded, indent=1, sort_keys=True), encoding="utf-8")
    return rows


def title(case):
    for name, alg, _, _ in CASES:
        if name == case:
            algorithm = QgsApplication.processingRegistry().algorithmById("sslab:" + alg)
            return f"{algorithm.displayName()} · {case}" if algorithm else case
    return case


def tracker_link():
    for line in (HERE / "metadata.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("tracker="):
            url = line.split("=", 1)[1].strip()
            return f'<p>{escape(tr("Bug reports"))}: <a href="{escape(url)}">{escape(url)}</a></p>'
    return ""


def report(rows, path):
    labels = {"ok": tr("Passed"), "fail": tr("Test failed"), "skip": tr("Skipped")}
    colours = {"ok": "#087b5c", "fail": "#b2182b", "skip": "#8a8a8a"}
    env = "".join(f"<tr><td>{escape(k)}</td><td>{escape(str(v))}</td></tr>" for k, v in environment())
    body = "".join(
        f"<tr><td>{escape(title(n))}</td><td style='color:{colours[s]};font-weight:600'>{labels[s]}</td>"
        f"<td>{escape(d)}</td><td>{t:.1f}</td></tr>"
        for n, s, d, t in rows
    )
    failed = sum(r[1] == "fail" for r in rows)
    verdict = (
        tr("Every test passed.")
        if not failed
        else tr("{0} test(s) failed. Send this report to the maintainer.").format(failed)
    )
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{escape(tr('Self-test'))}</title>
<style>body{{font-family:system-ui,sans-serif;margin:32px;color:#16323a}}table{{border-collapse:collapse;width:100%;margin:12px 0 28px}}
td,th{{border:1px solid #cfe3dc;padding:6px 10px;text-align:left;font-size:14px}}th{{background:#16323a;color:#fff}}</style></head><body>
<h1>Spatial Statistics Studio · {escape(tr('Self-test'))}</h1><p><b>{escape(verdict)}</b></p>{tracker_link()}
<h2>{escape(tr('Environment'))}</h2><table>{env}</table>
<h2>{escape(tr('Results'))}</h2><table><tr><th>{escape(tr('Test'))}</th><th>{escape(tr('Result'))}</th><th>{escape(tr('Details'))}</th><th>s</th></tr>{body}</table>
<p>{escape(tr('Deterministic outputs are compared with stored reference values to a relative tolerance of 1e-6. Outputs that depend on random permutations or optional libraries are only run.'))}</p>
</body></html>"""
    Path(path).write_text(html, encoding="utf-8")
    return failed


def run(record=False, only=None, path=None):
    """Console entry point. Returns the number of failed tests."""
    rows = run_cases(record=record, only=only)
    path = path or str(Path(tempfile.mkdtemp()) / "selftest.html")
    failed = report(rows, path)
    for name, status, detail, seconds in rows:
        print(f"{status.upper():5} {name:20} {seconds:6.1f}s  {detail}")
    print(path)
    return failed
