"""QGIS Processing tools for geostatistics: empirical variogram with model fitting, and kriging."""

from datetime import datetime
import json
from pathlib import Path

import numpy as np
from qgis.PyQt.QtCore import QMetaType
from qgis.PyQt.QtGui import QColor
from qgis.core import (
    Qgis,
    QgsColorRampShader,
    QgsCoordinateTransform,
    QgsGeometry,
    QgsProcessing,
    QgsProcessingLayerPostProcessorInterface,
    QgsProcessingParameterExtent,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterRasterDestination,
    QgsRasterShader,
    QgsSingleBandPseudoColorRenderer,
    QgsVariantUtils,
    QgsWkbTypes,
)

from . import charts
from . import geostat as gs
from .core import ModelError, check, progress
from .geo import CoordinateReader, MapOutput, read_sample, write_json
from .i18n import tr
from .point_tools import PatternTool, feature_to, fields_of
from .processing_provider import guide_url, help_html

MODEL_KEYS = ["auto", "spherical", "exponential", "gaussian", "matern"]
METHOD_KEYS = ["ordinary", "simple", "universal1", "universal2"]
TREND_FOR_METHOD = {"ordinary": -1, "simple": -1, "universal1": 1, "universal2": 2}
FILE_FORMAT = "spatial-statistics-studio-variogram"
PREDICTION_COLOURS = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]
ERROR_COLOURS = ["#fffdf7", "#bdf5dc", "#58e1b2", "#168d70", "#153d45"]
CURVE = "#087b5c"
DIRECTION_COLOURS = {0.0: "#4e79a7", 45.0: "#f28e2b", 90.0: "#e15759", 135.0: "#59a14f"}
SUBSAMPLE_SEED = 42


def weighting_names():
    return [
        tr("N/h² · number of pairs over squared distance (gstat default)"),
        tr("N/γ² · Cressie weights"),
        tr("N · number of pairs"),
        tr("Equal weights"),
    ]


def trend_names():
    return [tr("None"), tr("Linear trend (first order)"), tr("Quadratic trend (second order)")]


def method_names():
    return [
        tr("Ordinary kriging"),
        tr("Simple kriging (known mean: the mean of the data)"),
        tr("Universal kriging · linear trend"),
        tr("Universal kriging · quadratic trend"),
    ]


def trend_label(order):
    return {
        -1: tr("None"),
        0: tr("None"),
        1: tr("Linear trend (first order)"),
        2: tr("Quadratic trend (second order)"),
    }[int(order)]


def rounded(value, digits=6):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return value
    return float(f"{value:.{digits}g}") if np.isfinite(value) else None


def dependence_class(share):
    """Spatial dependence from the nugget share of the sill (Cambardella et al. 1994)."""
    if not np.isfinite(share):
        return "—"
    if share < 0.25:
        return tr("strong (nugget below 25% of the sill)")
    if share <= 0.75:
        return tr("moderate (nugget 25–75% of the sill)")
    return tr("weak (nugget above 75% of the sill)")


class RasterStyle(QgsProcessingLayerPostProcessorInterface):
    """Pseudocolour ramp between the smallest and the largest value of the raster."""

    def __init__(self, name, low, high, colours):
        super().__init__()
        self.name = name
        self.low = float(low)
        self.high = float(high) if high > low else float(low) + 1e-9
        self.colours = colours

    def postProcessLayer(self, layer, context, feedback):
        layer.setName(self.name)
        if not layer.isValid() or not hasattr(layer, "dataProvider"):
            return
        shader = QgsRasterShader(self.low, self.high)
        ramp = QgsColorRampShader(self.low, self.high)
        steps = np.linspace(self.low, self.high, len(self.colours))
        ramp.setColorRampItemList(
            [QgsColorRampShader.ColorRampItem(float(v), QColor(c), f"{v:.4g}") for v, c in zip(steps, self.colours)]
        )
        shader.setRasterShaderFunction(ramp)
        renderer = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
        renderer.setClassificationMin(self.low)
        renderer.setClassificationMax(self.high)
        layer.setRenderer(renderer)
        layer.triggerRepaint()


class GeostatTool(PatternTool):
    def __init__(self):
        super().__init__()
        self.raster_styles = []

    def group(self):
        return tr("Geostatistics")

    def groupId(self):
        return "geostatistics"

    def helpUrl(self):
        return guide_url("geostatistics")

    # ------------------------------------------------------------------ parameters

    def inputs(self):
        self.add(
            QgsProcessingParameterFeatureSource(
                "INPUT",
                tr("Measurement points (polygons use their centroids)"),
                [QgsProcessing.SourceType.TypeVectorPoint, QgsProcessing.SourceType.TypeVectorPolygon],
            )
        )
        self.field(
            "FIELD",
            tr("Value field"),
            "INPUT",
            hint=tr("The measured quantity, for example temperature, soil moisture or a concentration."),
        )

    def lag_parameters(self, advanced=False):
        self.num(
            "LAGS",
            tr("Number of lag classes"),
            15,
            3,
            100,
            integer=True,
            advanced=advanced,
            hint=tr("The distances up to the maximum are split into this many equal classes. 10–20 is usual."),
        )
        self.num(
            "MAX_DIST",
            tr("Maximum distance (m; 0 = half of the diagonal of the points)"),
            0,
            0,
            advanced=advanced,
            hint=tr(
                "Pairs farther apart are left out. Pairs at large distances are few and describe only the edges of "
                "the area, so about half of the largest distance is the usual limit."
            ),
        )

    def anisotropy_parameters(self):
        self.num(
            "ANISO_ANGLE",
            tr("Anisotropy: direction of the longest range (azimuth, degrees)"),
            0,
            0,
            180,
            advanced=True,
            hint=tr(
                "Degrees clockwise from grid north. Only used when the ratio below is less than 1. The variogram "
                "report suggests a value."
            ),
        )
        self.num(
            "ANISO_RATIO",
            tr("Anisotropy: ratio of the shortest to the longest range (1 = none)"),
            1,
            0.05,
            1,
            advanced=True,
            hint=tr("For example 0.5 when the values stay similar twice as far along the main direction."),
        )

    def weighting_parameter(self):
        self.options(
            "WEIGHTING",
            tr("Weights of the lag classes in the model fit"),
            weighting_names(),
            advanced=True,
            hint=tr(
                "Weighted least squares. N/h² trusts short distances with many pairs most, which matters most for "
                "kriging. Cressie weights also favour classes with a small semivariance."
            ),
        )

    def crs_parameter(self):
        from qgis.core import QgsProcessingParameterCrs

        self.add(
            QgsProcessingParameterCrs("CRS", tr("Projected analysis CRS (empty: input or project CRS)"), optional=True),
            advanced=True,
        )

    # ------------------------------------------------------------------ input

    def read_values(self, p, c, f):
        field = self.parameterAsString(p, "FIELD", c)
        if not field:
            raise ModelError(tr("Choose the value field."))
        if field.casefold() in ("fid", "ogc_fid", "objectid"):
            raise ModelError(
                tr('The value field is the identifier field "{0}". Choose the measured field.').format(field)
            )
        src = self.parameterAsSource(p, "INPUT", c)
        if not src:
            raise ModelError(tr("Choose a point layer."))
        if QgsWkbTypes.geometryType(src.wkbType()) == QgsWkbTypes.GeometryType.PolygonGeometry:
            reader = CoordinateReader(src, c, self.parameterAsCrs(p, "CRS", c), False, False)
            s = read_sample(src, [field], f, reader=reader)
            if s.skipped:
                f.pushWarning(tr("Excluded features: {0}").format(s.skipped))
        else:
            src, reader, s = self.read(p, c, f, weight=field)
        z = s.values[:, 0].astype(float)
        if len(z) < 5:
            raise ModelError(tr("At least five points with a value are required."))
        if np.ptp(z) == 0:
            raise ModelError(tr("The field has the same value everywhere, its variogram is zero."))
        return src, reader, s, field, z

    def anisotropy(self, p, c):
        angle = self.parameterAsDouble(p, "ANISO_ANGLE", c) % 180.0
        ratio = self.parameterAsDouble(p, "ANISO_RATIO", c)
        return (angle, ratio) if ratio < 1 else (0.0, 1.0)

    def variogram_sample(self, coords, z, f):
        """At most MAX_POINTS points for the pairwise variogram, drawn at random with a fixed seed."""
        if len(z) <= gs.MAX_POINTS:
            return coords, z, ""
        index = np.sort(np.random.default_rng(SUBSAMPLE_SEED).choice(len(z), gs.MAX_POINTS, replace=False))
        note = tr(
            "The variogram was computed from a random sample of {0} of the {1} points (seed {2}), because it "
            "compares every pair of points."
        ).format(gs.MAX_POINTS, len(z), SUBSAMPLE_SEED)
        f.pushInfo(note)
        return coords[index], z[index], note

    @staticmethod
    def empirical(coords, z, max_dist, lags, angle, ratio, estimator, directions, tolerance, f, report=None):
        """Omnidirectional variogram (corrected for anisotropy) plus directional variograms and the map."""
        if ratio < 1:
            u = gs.rotate(coords - coords.mean(axis=0), angle, ratio)
            result = gs.empirical(u, z, max_dist, lags, estimator, feedback=f)
            if directions:
                extra = gs.empirical(coords, z, max_dist, lags, estimator, directions, tolerance, 21, f, report)
                result.directions, result.map_gamma = extra.directions, extra.map_gamma
                result.map_pairs, result.map_half = extra.map_pairs, extra.map_half
            return result
        return gs.empirical(
            coords, z, max_dist, lags, estimator, directions, tolerance, 21 if directions else 0, f, report
        )

    @staticmethod
    def limit_notes(fitted, max_dist):
        notes = []
        if "range" in fitted.limits:
            notes.append(
                tr(
                    "{0} model: the range reached the upper limit of the search ({1} m, four times the maximum "
                    "distance), the variogram keeps rising without levelling off. A large-scale trend is likely. "
                    "Remove a trend (Advanced parameters) and use universal kriging, or reduce the maximum distance."
                ).format(gs.model_names()[fitted.variogram.model], rounded(4 * max_dist))
            )
        if "nu" in fitted.limits:
            notes.append(
                tr(
                    "The Matérn smoothness reached its upper limit (5): the surface is very smooth and the model "
                    "behaves like the Gaussian model."
                )
            )
        return notes

    # ------------------------------------------------------------------ output helpers

    def postProcessAlgorithm(self, c, f):
        for dest, style in self.raster_styles:
            if c.willLoadLayerOnCompletion(dest):
                details = c.layerToLoadOnCompletionDetails(dest)
                details.name = style.name
                details.setPostProcessor(style)
                if not hasattr(c, "_sslab_raster_processors"):
                    c._sslab_raster_processors = {}
                c._sslab_raster_processors[dest] = style
        self.raster_styles.clear()
        return super().postProcessAlgorithm(c, f)

    def wants(self, p, key, c):
        value = p.get(key)
        if value is None:
            return False
        try:
            return bool(self.parameterAsOutputLayer(p, key, c))
        except Exception:  # noqa: BLE001 - an unreadable destination counts as not requested
            return False

    def variogram_chart(self, emp, variogram, max_dist, title, directional=False):
        h = np.linspace(0, max_dist, 200)
        series = [(title, "#153d45", emp.omni.lag, emp.omni.gamma, emp.omni.pairs)]
        curves = [(gs.model_names()[variogram.model], CURVE, h, variogram.gamma(h), False)]
        if directional:
            series = [
                (f"{angle:g}°", DIRECTION_COLOURS.get(angle, "#888"), s.lag, s.gamma, s.pairs)
                for angle, s in emp.directions.items()
            ]
            curves = [(tr("Omnidirectional model"), CURVE, h, variogram.gamma(h), True)]
        return charts.variogram(
            series,
            curves,
            max_dist,
            tr("Distance (m)"),
            tr("Semivariance γ(h)"),
            variogram.sill,
            variogram.range if not directional else None,
            tr(
                "Dots: empirical semivariance of the lag classes, their size grows with the number of point pairs. "
                "Line: fitted model. Hover over a dot for the numbers."
            ),
        )


class VariogramTool(GeostatTool):
    def name(self):
        return "variogram"

    def displayName(self):
        return tr("Variogram · empirical variogram and model fitting")

    def shortHelpString(self):
        return help_html(
            tr(
                "Shows how the difference between measured values grows with distance, and fits a spherical, "
                "exponential, Gaussian or Matérn model. The nugget, the sill and the range describe the spatial "
                "structure, and the model can be saved for kriging."
            ),
            [
                tr("Choose the measurement points and the value field, in a projected CRS."),
                tr("Keep the automatic model choice or pick a model. The lowest AIC is chosen automatically."),
                tr(
                    "Look at the directional variograms and the variogram map in the report. If the range depends on "
                    "the direction, enter the suggested anisotropy under Advanced parameters."
                ),
                tr("Save the model to a JSON file to use exactly these parameters in the Kriging tool."),
            ],
            tr("Table of the lag classes, optional model file (JSON) and HTML report with the variogram charts."),
        )

    def initAlgorithm(self, config=None):
        self.inputs()
        self.options(
            "MODEL",
            tr("Variogram model"),
            [
                tr("Automatic (lowest AIC)"),
                tr("Spherical"),
                tr("Exponential"),
                tr("Gaussian"),
                tr("Matérn (smoothness fitted)"),
            ],
        )
        self.lag_parameters()
        self.boolean(
            "DIRECTIONS",
            tr("Directional variograms and variogram map"),
            True,
            hint=tr("Variograms in four directions (0°, 45°, 90°, 135°) and a map of semivariance by lag vector."),
        )
        self.options(
            "DETREND",
            tr("Trend removed before the variogram"),
            trend_names(),
            advanced=True,
            hint=tr(
                "A large-scale trend (for example values rising towards one side of the area) makes the variogram "
                "grow without a sill. For universal kriging remove the same trend here."
            ),
        )
        self.options(
            "ESTIMATOR",
            tr("Semivariance estimator"),
            [tr("Matheron (classical)"), tr("Cressie–Hawkins (robust to outliers)")],
            advanced=True,
        )
        self.weighting_parameter()
        self.num("TOLERANCE", tr("Angular tolerance of the directions (± degrees)"), 22.5, 1, 90, advanced=True)
        self.anisotropy_parameters()
        self.crs_parameter()
        self.add(
            QgsProcessingParameterFeatureSink(
                "OUTPUT", tr("Variogram table (lag classes)"), QgsProcessing.SourceType.TypeVector
            )
        )
        self.add(
            QgsProcessingParameterFileDestination(
                "MODEL_FILE",
                tr("Variogram model file for kriging (JSON)"),
                fileFilter="JSON (*.json)",
                optional=True,
                createByDefault=False,
            )
        )
        self.report_param()

    def execute_tool(self, p, c, f):
        src, r, s, field, z = self.read_values(p, c, f)
        coords = s.coords
        model_index = self.parameterAsEnum(p, "MODEL", c)
        order = self.parameterAsEnum(p, "DETREND", c)
        estimator = gs.ESTIMATORS[self.parameterAsEnum(p, "ESTIMATOR", c)]
        weighting = gs.WEIGHTINGS[self.parameterAsEnum(p, "WEIGHTING", c)]
        lags = self.parameterAsInt(p, "LAGS", c)
        directions = (0.0, 45.0, 90.0, 135.0) if self.parameterAsBool(p, "DIRECTIONS", c) else ()
        tolerance = self.parameterAsDouble(p, "TOLERANCE", c)
        angle, ratio = self.anisotropy(p, c)
        vcoords, vz, sample_note = self.variogram_sample(coords, z, f)
        residual, trend_r2, _ = gs.detrend(vcoords, vz, order if order else -1)
        max_dist = self.parameterAsDouble(p, "MAX_DIST", c) or gs.default_max_distance(vcoords)
        progress(f, 5, tr("Computing the empirical variogram."))
        emp = self.empirical(
            vcoords,
            residual,
            max_dist,
            lags,
            angle,
            ratio,
            estimator,
            directions,
            tolerance,
            f,
            lambda share: f.setProgress(5 + 70 * share),
        )
        progress(f, 78, tr("Fitting the variogram models."))
        fits = gs.fit_all(emp.omni, weighting, max_dist)
        if model_index == 0:
            chosen = min(fits, key=lambda key: fits[key].aic)
        else:
            chosen = MODEL_KEYS[model_index]
            if chosen not in fits:
                fits[chosen] = gs.fit(emp.omni, chosen, weighting, max_dist)
        best = fits[chosen]
        v = best.variogram
        v.angle, v.ratio, v.detrend = angle, ratio, order if order else -1
        hint_ranges, hint_angle, hint_ratio = {}, np.nan, np.nan
        if directions:
            hint_ranges, hint_angle, hint_ratio = gs.anisotropy_hint(emp, v, weighting, max_dist)
        # ------------------------------------------------------------ table output
        specs = fields_of(
            [
                ("direction", QMetaType.Type.QString),
                ("lag", QMetaType.Type.Int),
                ("lag_from_m", QMetaType.Type.Double),
                ("lag_to_m", QMetaType.Type.Double),
                ("lag_mean_m", QMetaType.Type.Double),
                ("pairs", QMetaType.Type.LongLong),
                ("gamma", QMetaType.Type.Double),
                ("model", QMetaType.Type.Double),
            ]
        )
        sink, dest = self.parameterAsSink(p, "OUTPUT", c, specs, QgsWkbTypes.Type.NoGeometry, r.crs)
        if sink is None:
            raise ModelError(tr("The output cannot be created ({0}).").format("OUTPUT"))
        rows = []
        for label, series in [("omni", emp.omni)] + [(f"{a:g}", d) for a, d in emp.directions.items()]:
            for k in range(lags):
                lag = series.lag[k]
                model_gamma = float(v.gamma(lag)) if np.isfinite(lag) else None
                values = [
                    label,
                    k + 1,
                    float(emp.edges[k]),
                    float(emp.edges[k + 1]),
                    float(lag) if np.isfinite(lag) else None,
                    int(series.pairs[k]),
                    float(series.gamma[k]) if np.isfinite(series.gamma[k]) else None,
                    model_gamma if label == "omni" else None,
                ]
                feature_to(sink, specs, QgsGeometry(), values)
                if label == "omni":
                    rows.append(values[1:])
        del sink
        layer_name = f"{tr('Variogram')} · {field} · {self.stamp}"
        self.result_maps.append((dest, MapOutput(layer_name, "", {}, np.array([]), False, False)))
        result = {"OUTPUT": dest}
        model_path = self.parameterAsFileOutput(p, "MODEL_FILE", c)
        if model_path:
            write_json(
                model_path,
                {
                    "format": FILE_FORMAT,
                    "version": 1,
                    "created": datetime.now().isoformat(timespec="seconds"),
                    "field": field,
                    "crs": r.crs.authid() or r.crs.toWkt(),
                    **v.as_dict(),
                    "estimator": estimator,
                    "weighting": weighting,
                    "lags": lags,
                    "max_distance_m": float(max_dist),
                },
            )
            result["MODEL_FILE"] = model_path
        # ------------------------------------------------------------ report
        names = gs.model_names()
        variance = float(np.var(residual, ddof=1))
        share = v.nugget / v.sill if v.sill > 0 else np.nan
        metrics = {
            tr("Chosen model"): names[v.model],
            tr("Nugget"): rounded(v.nugget),
            tr("Partial sill"): rounded(v.psill),
            tr("Sill (nugget + partial sill)"): rounded(v.sill),
            tr("Range (m)"): rounded(v.range),
            tr("Matérn smoothness ν"): rounded(v.nu, 4) if v.model == "matern" else None,
            tr("Nugget share of the sill (%)"): rounded(100 * share, 4),
            tr("Spatial dependence"): dependence_class(share),
            tr("Sample variance of the values"): rounded(variance),
            tr("Trend R²"): rounded(trend_r2, 4) if order else None,
            tr("Point pairs within the maximum distance"): emp.total_pairs,
            tr("Suggested anisotropy: direction of the longest range (°)"): (
                rounded(hint_angle, 4) if np.isfinite(hint_angle) else None
            ),
            tr("Suggested anisotropy: ratio of the ranges"): (
                rounded(hint_ratio, 3) if np.isfinite(hint_ratio) else None
            ),
        }
        aic_min = min(fit.aic for fit in fits.values())
        comparison = [
            [
                names[key] + (" ★" if key == chosen else ""),
                rounded(fit.variogram.nugget),
                rounded(fit.variogram.psill),
                rounded(fit.variogram.sill),
                rounded(fit.variogram.range),
                rounded(fit.variogram.nu, 4) if key == "matern" else None,
                rounded(fit.wsse),
                rounded(fit.aic, 6),
                rounded(fit.aic - aic_min, 4),
            ]
            for key, fit in fits.items()
        ]
        tables = {
            tr("Variogram models"): (
                [
                    tr("Model"),
                    tr("Nugget"),
                    tr("Partial sill"),
                    tr("Sill"),
                    tr("Range (m)"),
                    "ν",
                    tr("Weighted SSE"),
                    "AIC",
                    "ΔAIC",
                ],
                comparison,
            ),
            tr("Lag classes (omnidirectional)"): (
                [
                    tr("Class"),
                    tr("From (m)"),
                    tr("To (m)"),
                    tr("Mean distance (m)"),
                    tr("Pairs"),
                    tr("Semivariance"),
                    tr("Model"),
                ],
                [[rounded(x) if isinstance(x, float) else x for x in row] for row in rows],
            ),
        }
        if hint_ranges:
            tables[tr("Range by direction (nugget and sill of the omnidirectional model)")] = (
                [tr("Direction (azimuth, °)"), tr("Range (m)")],
                [[f"{a:g}", rounded(value)] for a, value in hint_ranges.items()],
            )
        sections = [(tr("Variogram"), self.variogram_chart(emp, v, max_dist, tr("Empirical")))]
        if directions:
            sections.append(
                (tr("Directional variograms"), self.variogram_chart(emp, v, max_dist, "", directional=True))
            )
            sections.append(
                (
                    tr("Variogram map"),
                    charts.variogram_map(
                        emp.map_gamma,
                        emp.map_pairs,
                        emp.map_half,
                        "m",
                        tr(
                            "Every cell is a lag vector (east–west and north–south distance from the centre). Light "
                            "cells: similar values at that offset, dark cells: different values. An elongated light "
                            "band shows the direction in which the values stay similar the farthest (anisotropy)."
                        ),
                    ),
                )
            )
        notes = [
            tr(
                "Semivariance γ(h) is half the mean squared difference of the values of point pairs about h apart. "
                "It is small where nearby values are similar and levels off at the sill where the values no longer "
                "depend on each other."
            ),
            tr(
                "Nugget: semivariance at a very short distance (measurement error and variation below the smallest "
                "point spacing). Range: the distance beyond which values are practically independent. For the "
                "exponential, Gaussian and Matérn models it is the practical range, where 95% of the partial sill is "
                "reached, as in ArcGIS Pro."
            ),
            tr(
                "The models are fitted by weighted least squares. AIC compares the fits with the same weights, a "
                "difference below 2 is not meaningful. Look at the chart too: the fit at short distances matters "
                "most for kriging."
            ),
            tr(
                "Lag classes with fewer than 30 pairs are unreliable (Journel and Huijbregts 1978). Lag classes in "
                "this run with fewer than 30 pairs: {0}."
            ).format(int(((emp.omni.pairs > 0) & (emp.omni.pairs < 30)).sum())),
            tr(
                "Spatial dependence by the nugget share of the sill: below 25% strong, 25–75% moderate, above 75% "
                "weak (Cambardella et al. 1994)."
            ),
        ]
        if ratio < 1:
            notes.append(
                tr(
                    "The omnidirectional variogram was computed with the anisotropy entered (azimuth {0}°, ratio "
                    "{1}): distances across the main direction count 1/ratio times longer. The range is the range "
                    "along the main direction."
                ).format(rounded(angle, 4), rounded(ratio, 4))
            )
        if directions:
            notes.append(
                tr(
                    "The suggested anisotropy compares the ranges of the chosen model in the four directions (± {0}°). "
                    "A ratio near 1 means no notable anisotropy. Ratios below about 0.7 are worth entering in the "
                    "Kriging tool, after checking the directional chart."
                ).format(rounded(tolerance, 4))
            )
        notes += self.limit_notes(best, max_dist)
        if order:
            notes.append(
                tr(
                    "Trend removed by least squares before the variogram: {0}. The variogram therefore describes "
                    "the residuals. Use universal kriging with the same trend."
                ).format(trend_label(order).lower())
            )
        if sample_note:
            notes.append(sample_note)
        if model_path:
            notes.append(
                tr("The model was saved to {0}. Choose this file in the Kriging tool to use it.").format(model_path)
            )
        result["REPORT"] = self.report(
            p,
            c,
            self.displayName(),
            r,
            s,
            metrics,
            tables,
            notes,
            sections,
            {},
            {},
            {
                tr("Value field"): field,
                tr("Maximum distance (m)"): rounded(max_dist),
                tr("Lag width (m)"): rounded(max_dist / lags),
                tr("Number of lag classes"): lags,
                tr("Semivariance estimator"): (
                    tr("Matheron (classical)")
                    if estimator == "matheron"
                    else tr("Cressie–Hawkins (robust to outliers)")
                ),
                tr("Weights of the lag classes in the model fit"): weighting_names()[gs.WEIGHTINGS.index(weighting)],
                tr("Trend removed before the variogram"): trend_names()[order],
                tr("Anisotropy (azimuth °, ratio)"): f"{rounded(angle, 4)}, {rounded(ratio, 4)}" if ratio < 1 else None,
            },
        )
        progress(f, 100)
        return result


class KrigingTool(GeostatTool):
    def name(self):
        return "kriging"

    def displayName(self):
        return tr("Kriging · ordinary, simple and universal")

    def shortHelpString(self):
        return help_html(
            tr(
                "Interpolates measured values onto a raster with the best linear unbiased predictor. The variogram "
                "model sets the weights of the neighbouring points, and a second raster gives the standard error of "
                "every prediction."
            ),
            [
                tr("Choose the measurement points and the value field, in a projected CRS."),
                tr(
                    "Ordinary kriging suits most data. With a clear large-scale trend choose universal kriging with "
                    "a linear or quadratic trend."
                ),
                tr(
                    "Keep the automatic variogram (the model with the lowest cross-validation error), pick a model, "
                    "or load a model file saved by the Variogram tool."
                ),
                tr("Set the pixel size and optionally an extent or a study area polygon that masks the raster."),
            ],
            tr(
                "Prediction raster, standard error raster, cross-validation layer and HTML report with the variogram "
                "and cross-validation statistics."
            ),
        )

    def initAlgorithm(self, config=None):
        self.inputs()
        self.options("METHOD", tr("Kriging method"), method_names())
        self.options(
            "MODEL",
            tr("Variogram model"),
            [
                tr("Automatic (lowest cross-validation error)"),
                tr("Spherical"),
                tr("Exponential"),
                tr("Gaussian"),
                tr("Matérn (smoothness fitted)"),
            ],
        )
        self.add(
            QgsProcessingParameterFile(
                "MODEL_FILE",
                tr("Variogram model file (optional, from the Variogram tool)"),
                extension="json",
                optional=True,
            ),
            hint=tr("When given, its model and anisotropy are used as they are and the model choice above is ignored."),
        )
        self.num("CELL", tr("Pixel size (m; 0 = automatic)"), 0, 0)
        self.num(
            "NEIGHBOURS",
            tr("Number of neighbouring points (0 = all points)"),
            16,
            0,
            500,
            integer=True,
            hint=tr(
                "Every pixel is predicted from this many nearest points. 12–24 is usual. 0 uses every point in one "
                "system, possible up to {0} points."
            ).format(gs.MAX_GLOBAL),
        )
        self.add(
            QgsProcessingParameterExtent("EXTENT", tr("Raster extent (empty: the points or the mask)"), optional=True)
        )
        self.add(
            QgsProcessingParameterFeatureSource(
                "MASK",
                tr("Study area polygon (optional; pixels outside stay empty)"),
                [QgsProcessing.SourceType.TypeVectorPolygon],
                optional=True,
            )
        )
        self.num(
            "RADIUS",
            tr("Search radius (m; 0 = unlimited)"),
            0,
            0,
            advanced=True,
            hint=tr("Only points within this distance are used. Pixels with too few points stay empty."),
        )
        self.num(
            "MIN_POINTS",
            tr("Minimum number of points within the search radius"),
            3,
            1,
            500,
            integer=True,
            advanced=True,
        )
        self.lag_parameters(advanced=True)
        self.weighting_parameter()
        self.anisotropy_parameters()
        self.num(
            "RANGE",
            tr("Manual variogram: range (m; 0 = fitted)"),
            0,
            0,
            advanced=True,
            hint=tr("With a positive range the nugget, partial sill and range below are used with the chosen model."),
        )
        self.num("NUGGET", tr("Manual variogram: nugget"), 0, 0, advanced=True)
        self.num("PSILL", tr("Manual variogram: partial sill"), 1, 0, advanced=True)
        self.num("NU", tr("Manual variogram: Matérn smoothness ν"), 1.5, 0.2, 5, advanced=True)
        self.crs_parameter()
        self.add(QgsProcessingParameterRasterDestination("OUTPUT", tr("Prediction raster (GeoTIFF)")))
        self.add(
            QgsProcessingParameterRasterDestination(
                "ERROR", tr("Standard error raster (GeoTIFF)"), optional=True, createByDefault=True
            )
        )
        self.add(
            QgsProcessingParameterFeatureSink(
                "CV",
                tr("Cross-validation points"),
                QgsProcessing.SourceType.TypeVector,
                optional=True,
                createByDefault=True,
            )
        )
        self.report_param()

    # ------------------------------------------------------------------ helpers

    def load_model(self, path, reader, method, f):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as ex:
            raise ModelError(tr("The variogram model file cannot be read ({0}).").format(ex)) from ex
        if not isinstance(data, dict):
            raise ModelError(tr("The variogram model file is incomplete or invalid ({0}).").format("JSON"))
        v = gs.Variogram.from_dict(data)
        notes = [tr("Variogram model from the file {0}.").format(Path(path).name)]
        crs = data.get("crs")
        if crs and crs not in (reader.crs.authid(), reader.crs.toWkt()):
            notes.append(
                tr(
                    "The model was fitted in {0}, the analysis runs in {1}. Ranges are in metres in both, but the "
                    "anisotropy direction may differ."
                ).format(crs, reader.crs.authid() or reader.crs.description())
            )
        if v.detrend != TREND_FOR_METHOD[method]:
            notes.append(
                tr(
                    "The model was fitted after removing: {0}. The chosen kriging method expects: {1}. Use the "
                    "matching trend in the Variogram tool."
                ).format(trend_label(v.detrend), trend_label(TREND_FOR_METHOD[method]))
            )
        for note in notes[1:]:
            f.pushWarning(note)
        return v, notes

    def grid(self, p, c, reader, coords, mask):
        if not (QgsVariantUtils.isNull(p.get("EXTENT")) or p.get("EXTENT") in ("", None)):
            e = self.parameterAsExtent(p, "EXTENT", c, reader.crs)
            box = np.array([e.xMinimum(), e.yMinimum(), e.xMaximum(), e.yMaximum()]) * reader.factor
        elif mask is not None:
            e = mask.boundingBox()
            box = np.array([e.xMinimum(), e.yMinimum(), e.xMaximum(), e.yMaximum()]) * reader.factor
        else:
            box = np.r_[coords.min(axis=0), coords.max(axis=0)]
        if not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
            raise ModelError(tr("Choose a nonempty rectangular extent."))
        cell = self.parameterAsDouble(p, "CELL", c) or gs.nice_cell(float(np.max(box[2:] - box[:2])))
        cols = int(np.ceil((box[2] - box[0]) / cell - 1e-9))
        rows = int(np.ceil((box[3] - box[1]) / cell - 1e-9))
        if cols * rows > gs.MAX_CELLS:
            raise ModelError(
                tr(
                    "The raster would have {0} pixels, at most {1} are allowed. Increase the pixel size or reduce "
                    "the extent."
                ).format(cols * rows, gs.MAX_CELLS)
            )
        x0, y1 = box[0], box[3]
        xs = x0 + (np.arange(cols) + 0.5) * cell
        ys = y1 - (np.arange(rows) + 0.5) * cell
        gx, gy = np.meshgrid(xs, ys)
        return np.column_stack([gx.ravel(), gy.ravel()]), rows, cols, cell, x0, y1

    def read_mask(self, p, c, reader, f):
        source = self.parameterAsSource(p, "MASK", c)
        if source is None:
            return None
        transform = QgsCoordinateTransform(source.sourceCrs(), reader.crs, c.transformContext())
        geoms = []
        for feat in source.getFeatures():
            check(f)
            g = QgsGeometry(feat.geometry())
            if g.isEmpty():
                continue
            if not g.isGeosValid():
                g = g.makeValid()
            if g.transform(transform) != Qgis.GeometryOperationResult.Success:
                raise ModelError(tr("Invalid study polygon; repair geometries first."))
            geoms.append(g)
        geom = QgsGeometry.unaryUnion(geoms) if geoms else QgsGeometry()
        if geom.isEmpty() or geom.area() <= 0:
            raise ModelError(tr("Study polygon has no valid area."))
        return geom

    @staticmethod
    def rasterize(geom, rows, cols, x0, y1, cell, factor):
        """True for pixels whose centre lies inside the polygon."""
        from osgeo import gdal, ogr

        driver = ogr.GetDriverByName("MEM") or ogr.GetDriverByName("Memory")
        source = driver.CreateDataSource("mask")
        layer = source.CreateLayer("mask", geom_type=ogr.wkbMultiPolygon)
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetGeometry(ogr.CreateGeometryFromWkt(geom.asWkt()))
        layer.CreateFeature(feature)
        target = gdal.GetDriverByName("MEM").Create("", cols, rows, 1, gdal.GDT_Byte)
        target.SetGeoTransform((x0 / factor, cell / factor, 0, y1 / factor, 0, -cell / factor))
        gdal.RasterizeLayer(target, [1], layer, burn_values=[1])
        return target.GetRasterBand(1).ReadAsArray().astype(bool).ravel()

    @staticmethod
    def write_raster(path, grid, x0, y1, cell, reader, unit=""):
        from osgeo import gdal

        if not path.lower().endswith((".tif", ".tiff")):
            raise ModelError(tr("Choose a .tif or .tiff raster output."))
        rows, cols = grid.shape
        ds = gdal.GetDriverByName("GTiff").Create(
            path, cols, rows, 1, gdal.GDT_Float32, options=["COMPRESS=DEFLATE", "TILED=YES"]
        )
        if ds is None:
            raise ModelError(tr("Cannot create GeoTIFF."))
        f = reader.factor
        ds.SetGeoTransform((x0 / f, cell / f, 0, y1 / f, 0, -cell / f))
        ds.SetProjection(reader.crs.toWkt())
        band = ds.GetRasterBand(1)
        band.SetNoDataValue(float("nan"))
        if band.WriteArray(grid.astype(np.float32)) not in (None, 0):
            raise ModelError(tr("Could not write raster values."))
        if unit:
            band.SetUnitType(unit)
        band.FlushCache()
        band = None
        ds = None

    # ------------------------------------------------------------------ run

    def execute_tool(self, p, c, f):
        src, r, s, field, z_raw = self.read_values(p, c, f)
        method = METHOD_KEYS[self.parameterAsEnum(p, "METHOD", c)]
        model_index = self.parameterAsEnum(p, "MODEL", c)
        weighting = gs.WEIGHTINGS[self.parameterAsEnum(p, "WEIGHTING", c)]
        k = self.parameterAsInt(p, "NEIGHBOURS", c)
        radius = self.parameterAsDouble(p, "RADIUS", c)
        min_points = self.parameterAsInt(p, "MIN_POINTS", c)
        lags = self.parameterAsInt(p, "LAGS", c)
        angle, ratio = self.anisotropy(p, c)
        coords, z, inverse, counts = gs.merge_duplicates(s.coords, z_raw)
        notes = []
        if len(z) < len(z_raw):
            notes.append(
                tr(
                    "{0} points share their location with another point. Values at the same location were averaged, "
                    "{1} locations remain."
                ).format(int((counts > 1).sum() + (len(z_raw) - len(z))), len(z))
            )
            f.pushWarning(notes[-1])
        if k and k >= len(z):
            k = 0
        if k == 0 and radius > 0:
            notes.append(tr("With all points in one system the search radius is not used."))
            radius = 0.0
        if k == 0 and len(z) > gs.MAX_GLOBAL:
            raise ModelError(
                tr(
                    "Kriging with all points in one system supports at most {0} points. Choose a number of neighbours "
                    "(for example 16)."
                ).format(gs.MAX_GLOBAL)
            )
        trend = TREND_FOR_METHOD[method]
        vcoords, vz, sample_note = self.variogram_sample(coords, z, f)
        residual, trend_r2, _ = gs.detrend(vcoords, vz, trend)
        max_dist = self.parameterAsDouble(p, "MAX_DIST", c) or gs.default_max_distance(vcoords)
        progress(f, 3, tr("Computing the empirical variogram."))
        emp = self.empirical(vcoords, residual, max_dist, lags, angle, ratio, "matheron", (), 22.5, f)
        model_path = self.parameterAsFile(p, "MODEL_FILE", c)
        manual_range = self.parameterAsDouble(p, "RANGE", c)
        names = gs.model_names()
        candidates = {}
        source_label = ""

        def kriging_for(v):
            return gs.Kriging(coords, z, v, method, k, radius, min_points)

        if model_path:
            v, file_notes = self.load_model(model_path, r, method, f)
            notes += file_notes
            source_label = tr("Model file")
        elif manual_range > 0:
            if model_index == 0:
                raise ModelError(tr("For a manual variogram choose a model (not Automatic)."))
            v = gs.Variogram(
                MODEL_KEYS[model_index],
                self.parameterAsDouble(p, "NUGGET", c),
                self.parameterAsDouble(p, "PSILL", c),
                manual_range,
                self.parameterAsDouble(p, "NU", c),
                angle,
                ratio,
                trend,
            ).check()
            source_label = tr("Manual parameters")
        else:
            progress(f, 8, tr("Fitting the variogram models."))
            if model_index == 0:
                fits = gs.fit_all(emp.omni, weighting, max_dist)
            else:
                key = MODEL_KEYS[model_index]
                fits = {key: gs.fit(emp.omni, key, weighting, max_dist)}
            for number, (key, fitted) in enumerate(fits.items()):
                fitted.variogram.angle, fitted.variogram.ratio, fitted.variogram.detrend = angle, ratio, trend
                cv = kriging_for(fitted.variogram).cross_validate(f)
                candidates[key] = (fitted, cv, gs.cv_metrics(z, cv.value, cv.variance))
                progress(f, 10 + 20 * (number + 1) / len(fits))
            chosen = min(
                candidates,
                key=lambda key: candidates[key][2]["rmse"] if np.isfinite(candidates[key][2]["rmse"]) else np.inf,
            )
            v = candidates[chosen][0].variogram
            source_label = (
                tr("Fitted, lowest cross-validation RMSE")
                if model_index == 0
                else tr("Fitted to the empirical variogram")
            )
        kriging = kriging_for(v)
        if candidates and v.model in candidates:
            cv = candidates[v.model][1]
        else:
            progress(f, 20, tr("Cross-validation."))
            cv = kriging.cross_validate(f)
        stats = gs.cv_metrics(z, cv.value, cv.variance)
        # ------------------------------------------------------------ raster
        mask_geom = self.read_mask(p, c, r, f)
        targets, rows, cols, cell, x0, y1 = self.grid(p, c, r, coords, mask_geom)
        inside = np.ones(len(targets), bool)
        if mask_geom is not None:
            inside = self.rasterize(mask_geom, rows, cols, x0, y1, cell, r.factor)
            if not inside.any():
                raise ModelError(tr("No pixel centre lies inside the study polygon. Use a smaller pixel size."))
        from scipy.spatial import cKDTree

        nearest = cKDTree(coords).query(targets[inside])[0]
        if nearest.min() > v.range:
            notes.append(
                tr(
                    "Every pixel lies farther than the range ({0} m) from the points, so the prediction is close to "
                    "the mean everywhere. Check the extent, the study area polygon and their CRS."
                ).format(rounded(v.range))
            )
            f.pushWarning(notes[-1])
        elif (nearest > v.range).mean() > 0.25:
            notes.append(
                tr(
                    "{0}% of the pixels lie farther than the range ({1} m) from every point. There the prediction "
                    "is close to the mean (or the trend) and the standard error is close to its maximum."
                ).format(rounded(100 * (nearest > v.range).mean(), 3), rounded(v.range))
            )
        progress(f, 30, tr("Predicting {0} pixels.").format(int(inside.sum())))
        pred = kriging.predict(targets[inside], f, lambda share: f.setProgress(30 + 62 * share))
        value = np.full(len(targets), np.nan)
        se = np.full(len(targets), np.nan)
        value[inside] = pred.value
        se[inside] = np.sqrt(pred.variance)
        empty = int(np.isnan(value[inside]).sum())
        if empty:
            notes.append(
                tr("{0} pixels have fewer than {1} points within the search radius and stay empty.").format(
                    empty, kriging.min_points
                )
            )
            f.pushWarning(notes[-1])
        result = {}
        stamp = self.stamp
        finite = value[np.isfinite(value)]
        if not finite.size:
            raise ModelError(tr("No pixel could be predicted. Increase the search radius or the number of neighbours."))
        output = self.parameterAsOutputLayer(p, "OUTPUT", c)
        self.write_raster(output, value.reshape(rows, cols), x0, y1, cell, r)
        result["OUTPUT"] = output
        self.raster_styles.append(
            (
                output,
                RasterStyle(f"{tr('Kriging')} · {field} · {stamp}", finite.min(), finite.max(), PREDICTION_COLOURS),
            )
        )
        error_path = self.parameterAsOutputLayer(p, "ERROR", c)
        if error_path:
            self.write_raster(error_path, se.reshape(rows, cols), x0, y1, cell, r)
            result["ERROR"] = error_path
            finite_se = se[np.isfinite(se)]
            self.raster_styles.append(
                (
                    error_path,
                    RasterStyle(
                        f"{tr('Kriging standard error')} · {field} · {stamp}",
                        finite_se.min(),
                        finite_se.max(),
                        ERROR_COLOURS,
                    ),
                )
            )
        # ------------------------------------------------------------ cross-validation layer
        cv_value = cv.value[inverse]
        cv_se = np.sqrt(cv.variance)[inverse]
        cv_resid = z_raw - cv_value
        with np.errstate(invalid="ignore", divide="ignore"):
            cv_std = np.where(cv_se > 0, cv_resid / cv_se, np.nan)
        if self.wants(p, "CV", c):
            aliases = {
                "kr_cvpred": tr("Cross-validated prediction (leave-one-out)"),
                "kr_cvse": tr("Standard error of the cross-validated prediction"),
                "kr_resid": tr("Residual (observed − predicted)"),
                "kr_stdres": tr("Standardised residual"),
            }
            columns = {"kr_cvpred": cv_value, "kr_cvse": cv_se, "kr_resid": cv_resid, "kr_stdres": cv_std}
            layer_name = f"{tr('Kriging cross-validation')} · {field} · {stamp}"
            dest, mapping = self.make_sink(p, "CV", c, src, s, columns, f, aliases, "none", layer_name)
            finite_std = cv_std[np.isfinite(cv_std)]
            self.result_maps[-1] = (
                dest,
                MapOutput(
                    layer_name,
                    mapping["kr_stdres"],
                    {mapping[key]: aliases[key] for key in mapping},
                    finite_std,
                    True,
                    False,
                ),
            )
            result["CV"] = dest
        # ------------------------------------------------------------ report
        progress(f, 95, tr("Writing the report."))
        share = v.nugget / v.sill if v.sill > 0 else np.nan
        metrics = {
            tr("Kriging method"): method_names()[METHOD_KEYS.index(method)],
            tr("Variogram model"): names[v.model],
            tr("Nugget"): rounded(v.nugget),
            tr("Partial sill"): rounded(v.psill),
            tr("Range (m)"): rounded(v.range),
            tr("Matérn smoothness ν"): rounded(v.nu, 4) if v.model == "matern" else None,
            tr("Nugget share of the sill (%)"): rounded(100 * share, 4),
            tr("Cross-validation RMSE"): rounded(stats["rmse"]),
            tr("Cross-validation mean residual (observed − predicted)"): rounded(stats["me"]),
            tr("Cross-validation MAE"): rounded(stats["mae"]),
            tr("Cross-validation R²"): rounded(stats["r2"], 4),
            tr("Mean standard error"): rounded(stats["mean_se"]),
            tr("Mean standardised residual"): rounded(stats["mse_std"], 4),
            tr("RMS of the standardised residuals (ideal 1)"): rounded(stats["rmsse"], 4),
            tr("Predicted minimum"): rounded(finite.min()),
            tr("Predicted maximum"): rounded(finite.max()),
            tr("Pixels predicted"): int(finite.size),
        }
        tables = {}
        if len(candidates) > 1:
            tables[tr("Variogram models compared by leave-one-out cross-validation")] = (
                [
                    tr("Model"),
                    tr("Nugget"),
                    tr("Partial sill"),
                    tr("Range (m)"),
                    "ν",
                    "RMSE",
                    tr("Mean residual"),
                    tr("RMS of the standardised residuals"),
                    "AIC",
                ],
                [
                    [
                        names[key] + (" ★" if key == v.model else ""),
                        rounded(fit.variogram.nugget),
                        rounded(fit.variogram.psill),
                        rounded(fit.variogram.range),
                        rounded(fit.variogram.nu, 4) if key == "matern" else None,
                        rounded(m["rmse"]),
                        rounded(m["me"]),
                        rounded(m["rmsse"], 4),
                        rounded(fit.aic, 6),
                    ]
                    for key, (fit, _, m) in candidates.items()
                ],
            )
        sections = [
            (
                tr("Variogram") + (" · " + tr("residuals of the trend") if trend > 0 else ""),
                self.variogram_chart(emp, v, max_dist, tr("Empirical")),
            ),
            (
                tr("Cross-validation · observed and predicted values"),
                charts.scatter(
                    z_raw,
                    cv_value,
                    tr("Observed"),
                    tr("Predicted (leave-one-out)"),
                    [s.features[row].id() for row in s.rows],
                    tr(
                        "Every point was predicted from its neighbours without its own value. Points near the dashed "
                        "1:1 line were predicted well. Kriging smooths: high values tend to be underestimated and low "
                        "values overestimated, so the cloud is usually flatter than the line. Hover for the feature id."
                    ),
                ),
            ),
        ]
        notes = [
            tr(
                "Kriging predicts every pixel as a weighted mean of the neighbouring measurements. The weights follow "
                "from the variogram model: close points and points in sparsely sampled directions get more weight, "
                "clustered points share their weight. The predictor is unbiased and has the smallest error variance "
                "under the model."
            ),
            {
                "ordinary": tr(
                    "Ordinary kriging assumes a constant but unknown mean within each neighbourhood. It is the usual "
                    "choice."
                ),
                "simple": tr(
                    "Simple kriging assumes a known mean over the whole area, here the mean of the data ({0}). Far "
                    "from the points the prediction returns to this mean."
                ).format(rounded(float(np.mean(z)))),
                "universal1": tr(
                    "Universal kriging with a linear trend: the mean changes linearly with the coordinates. The "
                    "variogram was fitted to the residuals of the trend. Beyond the points the trend is extrapolated, "
                    "so be careful near the edges."
                ),
                "universal2": tr(
                    "Universal kriging with a quadratic trend: the mean is a second-order surface of the coordinates "
                    "(for example a dome). The variogram was fitted to the residuals of the trend. Beyond the points "
                    "the trend is extrapolated, so be careful near the edges."
                ),
            }[method],
            tr(
                "Standard error: the square root of the kriging variance. It depends on the variogram and the "
                "distance to the points, not on the local values. Under a normal distribution the true value lies "
                "within ±1.96 standard errors of the prediction with about 95% probability."
            ),
            tr(
                "Cross-validation (leave-one-out): every point is predicted from the others with the same settings. "
                "A good model has a mean residual near 0, a small RMSE, a mean standard error close to the RMSE and "
                "standardised residuals with an RMS near 1. Above 1 the standard errors are too small, below 1 too "
                "large."
            ),
            tr(
                "The prediction at a measured location equals the measured value (exact interpolator). The nugget "
                "counts as small-scale variation, so the standard error jumps to at least √nugget next to a point."
            ),
            tr(
                "Validated against PyKrige (ordinary and universal kriging, anisotropy, moving neighbourhood) and "
                "GSTools (empirical variogram, Matérn model, model fit)."
            ),
        ] + notes
        if trend > 0:
            notes.append(
                tr("Trend R² of the values (share of the variance explained by the trend surface): {0}.").format(
                    rounded(trend_r2, 4)
                )
            )
        if sample_note:
            notes.append(sample_note)
        if v.model in candidates:
            notes += self.limit_notes(candidates[v.model][0], max_dist)
        if not model_path and manual_range <= 0 and stats["rmsse"] and np.isfinite(stats["rmsse"]):
            if stats["rmsse"] > 1.5 or stats["rmsse"] < 0.67:
                notes.append(
                    tr(
                        "The standardised residuals differ markedly from 1 ({0}). Check the variogram fit, the "
                        "anisotropy and the trend."
                    ).format(rounded(stats["rmsse"], 3))
                )
        settings = {
            tr("Value field"): field,
            tr("Variogram source"): source_label,
            tr("Neighbourhood"): (
                tr("all {0} points").format(len(z)) if kriging.global_ else tr("{0} nearest points").format(kriging.k)
            ),
            tr("Search radius (m)"): rounded(radius) if radius > 0 else None,
            tr("Minimum number of points within the search radius"): kriging.min_points if radius > 0 else None,
            tr("Pixel size (m)"): rounded(cell),
            tr("Raster size (columns × rows)"): f"{cols} × {rows}",
            tr("Study area polygon"): tr("yes") if mask_geom is not None else None,
            tr("Anisotropy (azimuth °, ratio)"): (
                f"{rounded(v.angle, 4)}, {rounded(v.ratio, 4)}" if v.ratio < 1 else None
            ),
            tr("Maximum distance (m)"): rounded(max_dist),
            tr("Number of lag classes"): lags,
            tr("Weights of the lag classes in the model fit"): (
                weighting_names()[gs.WEIGHTINGS.index(weighting)] if candidates else None
            ),
            tr("Duplicated locations merged"): int(len(z_raw) - len(z)) or None,
        }
        result["REPORT"] = self.report(
            p, c, self.displayName(), r, s, metrics, tables, notes, sections, {}, {}, settings
        )
        progress(f, 100)
        return result
