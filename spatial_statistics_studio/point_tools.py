"""QGIS Processing tools for point pattern analysis."""

from html import escape
from types import SimpleNamespace
import numpy as np
from qgis.PyQt.QtCore import QMetaType
from qgis.PyQt.QtGui import QColor
from qgis.core import (
    QgsProcessingFeatureSource,
    QgsProcessing,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterCrs,
    QgsProcessingParameterExtent,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterRasterDestination,
    QgsFeature,
    QgsFields,
    QgsField,
    QgsGeometry,
    QgsPointXY,
    QgsWkbTypes,
    QgsFeatureSink,
    QgsCoordinateTransform,
    Qgis,
    QgsProcessingLayerPostProcessorInterface,
    QgsVariantUtils,
    QgsRasterShader,
    QgsColorRampShader,
    QgsSingleBandPseudoColorRenderer,
    QgsFillSymbol,
    QgsCategorizedSymbolRenderer,
    QgsRendererCategory,
)
from .i18n import tr
from .processing_provider import Tool, guide_url, help_html, run_stamp
from .geo import CoordinateReader, read_sample, make_report, write_text, MapOutput
from .core import ModelError, check, progress
from . import point_pattern as pp

# ArcGIS Pro and CrimeStat multiply the standard deviations along the ellipse axes by √2.
SQRT2 = float(np.sqrt(2.0))


def chart(x, series, xlabel, ylabel, xlabels=None):
    """Offline SVG with native hover tooltips and keyboard-accessible data table in report."""
    xx = np.asarray(x)
    ys = np.concatenate([np.asarray(y) for _, y, _ in series])
    ys = ys[np.isfinite(ys)]
    lo, hi = min(0.0, ys.min()), max(0.0, ys.max())
    hi = hi if hi > lo else lo + 1
    a, b = float(xx.min()), float(xx.max())
    b = b if b > a else a + 1
    X = lambda v: 73 + 650 * (v - a) / (b - a)
    Y = lambda v: 245 - 210 * (v - lo) / (hi - lo)
    height = 310 if xlabels is None else 360
    items = ['<svg viewBox="0 0 760 ' + str(height) + '" role="img" aria-label="' + escape(ylabel) + '">']
    for z in np.linspace(lo, hi, 5):
        items.append(
            f'<path d="M73 {Y(z)} H723" stroke="#dce6df"/><text x="65" y="{Y(z)+4}" text-anchor="end" font-size="11">{z:.3g}</text>'
        )
    if xlabels is None:
        for z in np.linspace(a, b, 5):
            items.append(f'<text x="{X(z)}" y="264" text-anchor="middle" font-size="11">{z:.4g}</text>')
    else:
        # Categorical axis: one rotated label per position instead of fractional tick values.
        for v, label in zip(xx, xlabels):
            items.append(
                f'<text x="{X(v):.1f}" y="258" text-anchor="end" font-size="10" '
                f'transform="rotate(-35 {X(v):.1f} 258)">{escape(str(label))}</text>'
            )
    if len(series) >= 3 and series[1][2] == series[2][2]:
        lower, upper = np.asarray(series[1][1]), np.asarray(series[2][1])
        polygon = " ".join(f"{X(v):.2f},{Y(w):.2f}" for v, w in list(zip(xx, lower)) + list(zip(xx[::-1], upper[::-1])))
        items.append(f'<polygon points="{polygon}" fill="#d8c6a4" opacity=".30"/>')
    for label, y, color in series:
        valid = np.isfinite(y)
        coords = " ".join(f"{X(v):.2f},{Y(w):.2f}" for v, w in zip(xx[valid], np.asarray(y)[valid]))
        items.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        for v, w in zip(xx[valid], np.asarray(y)[valid]):
            items.append(
                f'<circle cx="{X(v):.2f}" cy="{Y(w):.2f}" r="3" fill="{color}"><title>{escape(label)}: {v:.5g} / {w:.5g}</title></circle>'
            )
    items.append(f'<text x="398" y="{height-20}" text-anchor="middle" font-size="13">{escape(xlabel)}</text></svg>')
    legend = " · ".join(f'<span style="color:{c}">● {escape(label)}</span>' for label, _, c in series)
    return '<div class="chart"><p>' + escape(ylabel) + "</p>" + "".join(items) + legend + "</div>"


def fields_of(spec):
    f = QgsFields()
    for name, kind in spec:
        f.append(QgsField(name, kind))
    return f


def feature_to(sink, fields, geometry, attrs):
    f = QgsFeature(fields)
    f.setGeometry(geometry)
    f.setAttributes(attrs)
    if not sink.addFeature(f, QgsFeatureSink.Flag.FastInsert):
        raise ModelError(tr("Could not write an output feature."))


class PolygonWindow:
    def __init__(self, geom, factor, feedback):
        self.geom = geom
        self.factor = factor
        self.feedback = feedback
        self.area = geom.area() * factor**2
        box = geom.boundingBox()
        self.bounds = np.array([box.xMinimum(), box.yMinimum(), box.xMaximum(), box.yMaximum()]) * factor
        self.engine = QgsGeometry.createGeometryEngine(geom.constGet())
        self.engine.prepareGeometry()
        self.boundary = QgsGeometry(geom.constGet().boundary())

    def point(self, xy):
        return QgsGeometry.fromPointXY(QgsPointXY(*[float(v) for v in xy / self.factor]))

    def inside(self, xy):
        point = self.point(xy)
        return self.engine.intersects(point.constGet())

    def edge_distances(self, pts):
        return np.asarray([self.boundary.distance(self.point(x)) * self.factor for x in pts])

    def sample(self, rng, n):
        accepted = []
        total = 0
        trials = 0
        ratio = self.area / np.prod(self.bounds[2:] - self.bounds[:2])
        while total < n:
            check(self.feedback)
            m = min(8192, max(64, int(np.ceil((n - total) / max(ratio, 1e-9) * 1.1))))
            if trials + m > max(2_000_000, n * 1000):
                raise ModelError(tr("Polygon sampling is too inefficient for this geometry."))
            candidates = rng.uniform(self.bounds[:2], self.bounds[2:], size=(m, 2))
            trials += m
            good = [x for x in candidates if self.inside(x)]
            accepted.extend(good)
            total += len(good)
        return np.asarray(accepted[:n])


class PatternTool(Tool):
    def group(self):
        return tr("Point pattern analysis")

    def groupId(self):
        return "point_pattern"

    def createInstance(self):
        return type(self)()

    def helpUrl(self):
        return guide_url("point-pattern")

    def common(self, window=False, required=True):
        self.add(
            QgsProcessingParameterFeatureSource(
                "INPUT", tr("Input point layer"), [QgsProcessing.SourceType.TypeVectorPoint]
            )
        )
        self.add(
            QgsProcessingParameterCrs("CRS", tr("Projected analysis CRS (empty: input or project CRS)"), optional=True),
            advanced=True,
        )
        if window:
            self.add(
                QgsProcessingParameterExtent("WINDOW", tr("Rectangular study window"), optional=True),
                hint=tr("Choose the actual observation window. For NNA/Ripley a polygon takes precedence."),
            )
            if required:
                self.add(
                    QgsProcessingParameterFeatureSource(
                        "POLYGON",
                        tr("Study area polygon (optional; overrides rectangle)"),
                        [QgsProcessing.SourceType.TypeVectorPolygon],
                        optional=True,
                    )
                )

    def report_param(self):
        self.add(
            QgsProcessingParameterFileDestination(
                "REPORT", tr("HTML report"), fileFilter="HTML (*.html)", defaultValue=QgsProcessing.TEMPORARY_OUTPUT
            )
        )

    def read(self, p, c, f, weight="", group=""):
        src = self.parameterAsSource(p, "INPUT", c)
        if not src:
            raise ModelError(tr("Choose a point layer."))
        kind = QgsWkbTypes.geometryType(src.wkbType())
        if kind != QgsWkbTypes.GeometryType.PointGeometry:
            raise ModelError(
                tr(
                    "The input layer must be a point layer. The chosen layer contains {0}. Check the Input point layer field."
                ).format(
                    tr("polygons")
                    if kind == QgsWkbTypes.GeometryType.PolygonGeometry
                    else tr("lines") if kind == QgsWkbTypes.GeometryType.LineGeometry else tr("no geometries")
                )
            )
        if QgsWkbTypes.isMultiType(src.wkbType()):
            # GeoPackage and shapefile layers are often MultiPoint with one point per feature. Those are read as they are,
            # real multipart features are split into separate points first.
            parts = max(
                (feat.geometry().constGet().numGeometries() for feat in src.getFeatures() if feat.hasGeometry()),
                default=1,
            )
            if parts > 1:
                import processing

                result = processing.run(
                    "native:multiparttosingleparts",
                    {"INPUT": p["INPUT"], "OUTPUT": "TEMPORARY_OUTPUT"},
                    context=c,
                    is_child_algorithm=True,
                )
                src = QgsProcessingFeatureSource(c.getMapLayer(result["OUTPUT"]), c, True)
                f.pushInfo(
                    tr("Multipart features were split into single points ({0} points).").format(src.featureCount())
                )
        reader = CoordinateReader(src, c, self.parameterAsCrs(p, "CRS", c), False, False)
        s = read_sample(src, [weight] if weight else [], f, reader=reader, group_field=group)
        if len(s.rows) < 3:
            raise ModelError(tr("At least three valid points are required."))
        if s.skipped:
            f.pushWarning(tr("Excluded features: {0}").format(s.skipped))
        return src, reader, s

    def bounds(self, p, c, reader, pts, optional=False, padding=0):
        if optional and (QgsVariantUtils.isNull(p.get("WINDOW")) or p.get("WINDOW") == ""):
            return np.r_[pts.min(axis=0) - padding, pts.max(axis=0) + padding]
        e = self.parameterAsExtent(p, "WINDOW", c, reader.crs)
        box = np.array([e.xMinimum(), e.yMinimum(), e.xMaximum(), e.yMaximum()]) * reader.factor
        if not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
            raise ModelError(tr("Choose a nonempty rectangular window."))
        if (pts < box[:2] - 1e-7).any() or (pts > box[2:] + 1e-7).any():
            raise ModelError(tr("Some points lie outside the study window."))
        return box

    def observation_window(self, p, c, r, pts, f):
        source = self.parameterAsSource(p, "POLYGON", c)
        if source is None:
            if QgsVariantUtils.isNull(p.get("WINDOW")) or p.get("WINDOW") == "":
                raise ModelError(tr("Specify a rectangle or a study area polygon."))
            return self.bounds(p, c, r, pts), None
        if not source.sourceCrs().isValid():
            raise ModelError(tr("Invalid polygon CRS."))
        transform = QgsCoordinateTransform(source.sourceCrs(), r.crs, c.transformContext())
        geoms = []
        for feat in source.getFeatures():
            check(f)
            g = QgsGeometry(feat.geometry())
            if g.isEmpty() or not g.isGeosValid() or g.transform(transform) != Qgis.GeometryOperationResult.Success:
                raise ModelError(tr("Invalid study polygon; repair geometries first."))
            geoms.append(g)
        geom = QgsGeometry.unaryUnion(geoms) if geoms else QgsGeometry()
        if geom.isEmpty() or not geom.isGeosValid() or geom.area() <= 0:
            raise ModelError(tr("Study polygon has no valid area."))
        w = PolygonWindow(geom, r.factor, f)
        if not all(w.inside(x) for x in pts):
            raise ModelError(tr("Some points lie outside the study polygon. Clip the point layer first."))
        return w.bounds, w

    def report(
        self, p, c, title, reader, s, metrics, tables, notes, sections=(), mapping=None, aliases=None, extra=None
    ):
        settings = {
            tr("Analysis CRS"): reader.crs.authid() or reader.crs.description(),
            tr("Valid points"): len(s.rows),
            tr("Excluded features"): s.skipped,
            tr("Run started (local time)"): self.stamp,
        }
        settings.update(extra or {})
        result = SimpleNamespace(metrics=metrics, tables=tables, notes=notes)
        path = self.parameterAsFileOutput(p, "REPORT", c)
        write_text(
            path, make_report(title, result, self.with_selection(settings), mapping or {}, aliases or {}, [], sections)
        )
        return path

    def processAlgorithm(self, p, c, f):
        self.stamp = run_stamp()
        return self.translate_errors(lambda: self.execute_tool(p, c, f))

    def simulations(self):
        self.num("SIM", tr("Monte Carlo simulations"), 99, 19, 999, integer=True, advanced=True)
        self.num("SEED", tr("Random seed"), 42, 0, 2147483647, integer=True, advanced=True)

    def window_settings(self, b):
        return {tr("Study window (m; xmin, ymin, xmax, ymax)"): ", ".join(f"{x:.3f}" for x in b)}


class NearestTool(PatternTool):
    def name(self):
        return "nearest_neighbor"

    def displayName(self):
        return tr("Average Nearest Neighbor (ANN / NNA)")

    def shortHelpString(self):
        return help_html(
            tr("Tests whether points are closer or farther apart than under complete spatial randomness."),
            [tr("Choose points and a projected CRS."), tr("Set the actual polygon or rectangular observation window.")],
            tr("Point distances, optional neighbour links and HTML report."),
        )

    def initAlgorithm(self, config=None):
        self.common(True)
        self.simulations()
        self.sink("OUTPUT", tr("Point distances"))
        self.add(
            QgsProcessingParameterFeatureSink(
                "LINKS",
                tr("Nearest-neighbour links"),
                QgsProcessing.SourceType.TypeVectorLine,
                optional=True,
                createByDefault=False,
            )
        )
        self.report_param()

    def execute_tool(self, p, c, f):
        src, r, s = self.read(p, c, f)
        b, w = self.observation_window(p, c, r, s.coords, f)
        n = len(s.rows)
        area = w.area if w is not None else np.prod(b[2:] - b[:2])
        d, j, expected, z, pval = pp.nna(s.coords, b, area)
        rng = np.random.default_rng(self.parameterAsInt(p, "SEED", c))
        m = self.parameterAsInt(p, "SIM", c)
        sims = []
        for i in range(m):
            check(f)
            sims.append(
                pp.nearest(rng.uniform(b[:2], b[2:], size=s.coords.shape) if w is None else w.sample(rng, n))[0].mean()
            )
            progress(f, 70 * (i + 1) / m)
        sims = np.array(sims)
        mc = min(1.0, 2 * min((1 + (sims <= d.mean()).sum()) / (m + 1), (1 + (sims >= d.mean()).sum()) / (m + 1)))
        aliases = {"nn_dist_m": tr("Nearest-neighbour distance (m)")}
        output, mapping = self.make_sink(
            p, "OUTPUT", c, src, s, {"nn_dist_m": d}, f, aliases, "none", self.displayName() + " · " + self.stamp
        )
        self.result_maps[-1] = (
            output,
            MapOutput(
                self.displayName() + " · " + self.stamp,
                mapping["nn_dist_m"],
                {mapping["nn_dist_m"]: aliases["nn_dist_m"]},
                d,
                False,
                False,
            ),
        )
        result = {"OUTPUT": output}
        specs = fields_of(
            [
                ("from_fid", QMetaType.Type.LongLong),
                ("to_fid", QMetaType.Type.LongLong),
                ("dist_m", QMetaType.Type.Double),
            ]
        )
        sink, dest = self.parameterAsSink(p, "LINKS", c, specs, QgsWkbTypes.Type.LineString, r.crs)
        if sink is not None:
            for i, k in enumerate(j):
                check(f)
                xy = s.coords[[i, k]] / r.factor
                feature_to(
                    sink,
                    specs,
                    QgsGeometry.fromPolylineXY([QgsPointXY(*v) for v in xy]),
                    [int(s.features[s.rows[i]].id()), int(s.features[s.rows[k]].id()), float(d[i])],
                )
            del sink
            result["LINKS"] = dest
            self.result_maps.append(
                (
                    dest,
                    MapOutput(
                        tr("Nearest-neighbour links") + " · " + self.stamp,
                        "dist_m",
                        {"dist_m": aliases["nn_dist_m"]},
                        d,
                        False,
                        False,
                    ),
                )
            )
        ratio = d.mean() / expected
        metrics = {
            tr("Observed mean (m)"): d.mean(),
            tr("Expected mean (m)"): expected,
            "NNI": ratio,
            "z": z,
            tr("Analytical p (two-sided)"): pval,
            tr("Monte Carlo p (two-sided)"): mc,
            tr("CSR simulated mean (m)"): sims.mean(),
            tr("Window area (km²)"): area / 1e6,
        }
        notes = [
            tr(
                "NNI < 1 suggests clustering, NNI > 1 dispersion. The analytical test ignores edge effects; prefer the conditional Monte Carlo test for the specified study area."
            ),
            tr("Coincident events are retained. Uniform CSR assumes a homogeneous opportunity surface."),
        ]
        x = np.sort(d)
        y = np.arange(1, n + 1) / n
        # Downsample visualization only, preserve all output observations.
        idx = np.linspace(0, n - 1, min(n, 300)).astype(int)
        result["REPORT"] = self.report(
            p,
            c,
            self.displayName(),
            r,
            s,
            metrics,
            {},
            notes,
            [
                (
                    tr("Empirical distance distribution"),
                    chart(
                        x[idx],
                        [(tr("Cumulative share"), y[idx], "#087b5c")],
                        tr("Distance (m)"),
                        tr("Cumulative share"),
                    ),
                )
            ],
            mapping,
            aliases,
            {
                **self.window_settings(b),
                tr("Window type"): tr("Polygon") if w else tr("Rectangle"),
                "MC": m,
                "seed": self.parameterAsInt(p, "SEED", c),
            },
        )
        progress(f, 100)
        return result


class EllipseTool(PatternTool):
    def name(self):
        return "standard_deviational_ellipse"

    def displayName(self):
        return tr("Standard Deviational Ellipse (SDE)")

    def shortHelpString(self):
        return help_html(
            tr("Describes the centre, the spread and the main direction of a point set."),
            [
                tr("Choose points, optional positive weights and a grouping field."),
                tr(
                    "Choose the size: 1, 2 or 3 standard deviations. By default the axes are scaled as in ArcGIS Pro "
                    "(standard deviation × √2), so the results can be compared directly."
                ),
            ],
            tr("Ellipses, optional mean centres, report."),
        )

    def initAlgorithm(self, config=None):
        self.common()
        self.field("WEIGHT", tr("Positive weight field"), "INPUT", optional=True)
        self.field("GROUP", tr("Group / period field"), "INPUT", optional=True, numeric=False)
        self.options(
            "SCALE",
            tr("Ellipse size (standard deviations)"),
            ["1 σ", "2 σ", "3 σ"],
            hint=tr(
                "With normally distributed points and the default ArcGIS scaling, about 63% of the points fall inside "
                "the 1 σ ellipse, 98% inside 2 σ and 99.99% inside 3 σ."
            ),
        )
        self.options(
            "SCALING",
            tr("Axis scaling"),
            [
                tr("ArcGIS Pro: standard deviation × √2 (default)"),
                tr("Plain standard deviation along the axes"),
            ],
            advanced=True,
            hint=tr(
                "ArcGIS Pro (Directional Distribution) and CrimeStat multiply the standard deviations along the two "
                "axes by √2 ≈ 1.414. The plain version is √2 times smaller (half the area): there about 39% of normally "
                "distributed points fall inside 1 σ, 86% inside 2 σ and 99% inside 3 σ."
            ),
        )
        self.add(
            QgsProcessingParameterFeatureSink(
                "OUTPUT", tr("Standard deviational ellipses"), QgsProcessing.SourceType.TypeVectorPolygon
            )
        )
        self.add(
            QgsProcessingParameterFeatureSink(
                "CENTERS",
                tr("Mean centres"),
                QgsProcessing.SourceType.TypeVectorPoint,
                optional=True,
                createByDefault=False,
            )
        )
        self.report_param()

    def execute_tool(self, p, c, f):
        wname = self.parameterAsString(p, "WEIGHT", c)
        group = self.parameterAsString(p, "GROUP", c)
        src, r, s = self.read(p, c, f, wname, group)
        w = s.values[:, 0] if wname else np.ones(len(s.rows))
        if (w <= 0).any():
            raise ModelError(tr("Weights must be strictly positive."))
        groups = s.groups if group else np.repeat(tr("All points"), len(w))
        scale = self.parameterAsEnum(p, "SCALE", c) + 1
        arcgis = self.parameterAsEnum(p, "SCALING", c) == 0
        factor = scale * (SQRT2 if arcgis else 1.0)
        coverage = 1 - np.exp(-(factor**2) / 2)
        spec = [
            ("group_id", QMetaType.Type.QString),
            ("n_points", QMetaType.Type.Int),
            ("weight_sum", QMetaType.Type.Double),
            ("center_x", QMetaType.Type.Double),
            ("center_y", QMetaType.Type.Double),
            ("major_m", QMetaType.Type.Double),
            ("minor_m", QMetaType.Type.Double),
            ("azimuth", QMetaType.Type.Double),
            ("std_dist_m", QMetaType.Type.Double),
            ("area_km2", QMetaType.Type.Double),
            ("sigma", QMetaType.Type.Int),
            ("axis_mult", QMetaType.Type.Double),
        ]
        fields = fields_of(spec)
        sink, out = self.parameterAsSink(p, "OUTPUT", c, fields, QgsWkbTypes.Type.Polygon, r.crs)
        cs, co = self.parameterAsSink(p, "CENTERS", c, fields, QgsWkbTypes.Type.Point, r.crs)
        if sink is None:
            raise ModelError(tr("Cannot create output."))
        rows = []
        skipped = []
        for g in np.unique(groups):
            check(f)
            mask = groups == g
            if mask.sum() < 3:
                skipped.append(str(g))
                continue
            center, axes, az, ring, sd = pp.ellipse(s.coords[mask], w[mask], factor)
            ring[-1] = ring[0]
            if axes[0] <= 0 or axes[1] <= axes[0] * 1e-10:
                skipped.append(str(g))
                continue
            xy = center / r.factor
            attrs = [
                str(g),
                int(mask.sum()),
                float(w[mask].sum()),
                float(xy[0]),
                float(xy[1]),
                float(axes[0]),
                float(axes[1]),
                float(az) if np.isfinite(az) else None,
                sd,
                float(np.pi * np.prod(axes) / 1e6),
                scale,
                float(factor),
            ]
            feature_to(sink, fields, QgsGeometry.fromPolygonXY([[QgsPointXY(*v) for v in ring / r.factor]]), attrs)
            if cs is not None:
                feature_to(cs, fields, QgsGeometry.fromPointXY(QgsPointXY(*xy)), attrs)
            rows.append(attrs)
        has_centers = cs is not None
        del sink, cs
        if not rows:
            raise ModelError(tr("No non-degenerate ellipse can be calculated."))
        name = self.displayName() + " · " + self.stamp
        self.result_maps.append((out, EllipseStyle(name, [row[0] for row in rows])))
        if has_centers:
            self.result_maps.append(
                (co, MapOutput(tr("Mean centres") + " · " + self.stamp, "", {}, np.array([]), False, False))
            )
        labels = [
            tr("Group"),
            tr("Count"),
            tr("Weight sum"),
            "X (CRS)",
            "Y (CRS)",
            tr("Major semi-axis (m)"),
            tr("Minor semi-axis (m)"),
            tr("Azimuth (° from north)"),
            tr("Standard distance (m)"),
            tr("Area (km²)"),
            "σ",
            tr("Axis multiplier"),
        ]
        scaling_note = (
            tr(
                "Scaling as in ArcGIS Pro: each semi-axis is the standard deviation of the points along that axis, "
                "multiplied by √2 ≈ 1.414 and by the chosen number of standard deviations. The results can be "
                "compared directly with the Directional Distribution tool of ArcGIS Pro."
            )
            if arcgis
            else tr(
                "Plain scaling: each semi-axis is the standard deviation of the points along that axis, multiplied by "
                "the chosen number of standard deviations. This ellipse is √2 times smaller than the one of ArcGIS Pro "
                "and has half its area."
            )
        )
        notes = [
            scaling_note,
            tr(
                "If the points followed a two-dimensional normal distribution, about {0}% of them would lie inside "
                "this ellipse. In one dimension ±1 standard deviation holds 68% of the values, in two dimensions the "
                "share is smaller. With real data the share can differ, so the ellipse describes the spread and the "
                "direction, it is not a confidence region."
            ).format(f"{100 * coverage:.1f}" if coverage < 0.9995 else f"{100 * coverage:.2f}"),
            tr(
                "The azimuth is the direction of the long axis, measured clockwise from grid north (0–180°). A circular "
                "ellipse has no direction. The standard distance is not scaled, it equals the Standard Distance of "
                "ArcGIS Pro at 1 standard deviation."
            ),
        ]
        if skipped:
            notes.append(tr("Skipped groups (fewer than three or collinear points): ") + ", ".join(skipped))
            f.pushWarning(notes[-1])
        result = {
            "OUTPUT": out,
            "REPORT": self.report(
                p,
                c,
                self.displayName(),
                r,
                s,
                {tr("Ellipses"): len(rows)},
                {tr("Group results"): (labels, rows)},
                notes,
                mapping={a: a for a, _ in spec},
                aliases=dict(zip([a for a, _ in spec], labels)),
                extra={
                    tr("Weight field"): wname,
                    tr("Group field"): group,
                    tr("Axis scaling"): (
                        tr("ArcGIS Pro: standard deviation × √2 (default)")
                        if arcgis
                        else tr("Plain standard deviation along the axes")
                    ),
                },
            ),
        }
        if has_centers:
            result["CENTERS"] = co
        progress(f, 100)
        return result


class EllipseStyle(MapOutput):
    def __init__(self, name, groups):
        super().__init__(name, "", {}, np.array([]), False, False)
        self.groups = groups

    def apply(self, layer):
        if layer is None:
            return False
        layer.setName(self.name)
        colors = ["#087b5c", "#153d45", "#b18a46", "#69959f", "#a04c67", "#605eae"]
        cats = []
        for i, g in enumerate(self.groups):
            col = colors[i % len(colors)]
            sym = QgsFillSymbol.createSimple(
                {"color": col, "outline_color": col, "outline_width": "0.55", "style": "no", "outline_style": "solid"}
            )
            cats.append(QgsRendererCategory(g, sym, g))
        layer.setRenderer(QgsCategorizedSymbolRenderer("group_id", cats))
        layer.triggerRepaint()
        return True


class RipleyTool(PatternTool):
    def name(self):
        return "ripley_k"

    def displayName(self):
        return tr("Ripley's K / L function")

    def shortHelpString(self):
        return help_html(
            tr("Tests point clustering at multiple distances against CSR."),
            [
                tr("Choose points and the true polygon or rectangular observation window."),
                tr("Set distance steps and simulation count."),
            ],
            tr("Distance table and interactive L(r) − r plot with pointwise simulation envelopes."),
        )

    def initAlgorithm(self, config=None):
        self.common(True)
        self.num("MAX_DIST", tr("Maximum distance (m; 0 = automatic)"), 0, 0)
        self.num("STEPS", tr("Number of distance steps"), 20, 5, 100, integer=True, advanced=True)
        self.simulations()
        self.boolean("EDGE", tr("Edge correction (rectangle: translation; polygon: border)"), True, advanced=True)
        self.add(
            QgsProcessingParameterFeatureSink(
                "OUTPUT", tr("Distance results table"), QgsProcessing.SourceType.TypeVector
            )
        )
        self.report_param()

    def execute_tool(self, p, c, f):
        src, r, s = self.read(p, c, f)
        b, w = self.observation_window(p, c, r, s.coords, f)
        n = len(s.rows)
        maxd = self.parameterAsDouble(p, "MAX_DIST", c)
        limit = min(b[2:] - b[:2]) / 2
        if n > 2500:
            raise ModelError(tr("Ripley simulation supports up to 2,500 points per run to limit memory."))
        maxd = maxd or limit / 2
        if maxd > limit:
            raise ModelError(tr("Maximum distance must be at most half the shorter window side."))
        rad = np.linspace(maxd / self.parameterAsInt(p, "STEPS", c), maxd, self.parameterAsInt(p, "STEPS", c))
        m = self.parameterAsInt(p, "SIM", c)
        seed = self.parameterAsInt(p, "SEED", c)
        edge = self.parameterAsBool(p, "EDGE", c)

        def cb(i):
            check(f)
            progress(f, 90 * i / m)

        try:
            obs, lo, hi, med, pval = pp.csr(s.coords, b, rad, m, seed, edge, cb, window=w)
        except ValueError as ex:
            raise ModelError(
                tr("No interior centres at a radius in the observed or simulated pattern. Reduce maximum distance.")
            ) from ex
        kval = np.pi * (obs + rad) ** 2
        spec = [
            ("radius_m", QMetaType.Type.Double),
            ("k_obs_m2", QMetaType.Type.Double),
            ("l_obs_m", QMetaType.Type.Double),
            ("l_minus_r", QMetaType.Type.Double),
            ("csr_lo", QMetaType.Type.Double),
            ("csr_hi", QMetaType.Type.Double),
            ("csr_median", QMetaType.Type.Double),
        ]
        fields = fields_of(spec)
        rows = np.column_stack([rad, kval, obs + rad, obs, lo, hi, med]).tolist()
        sink, out = self.parameterAsSink(p, "OUTPUT", c, fields, QgsWkbTypes.Type.NoGeometry, r.crs)
        if sink is None:
            raise ModelError(tr("Cannot create output."))
        for row in rows:
            feat = QgsFeature(fields)
            feat.setAttributes(row)
            if not sink.addFeature(feat, QgsFeatureSink.Flag.FastInsert):
                raise ModelError(tr("Cannot write table."))
        del sink
        self.result_maps.append(
            (out, MapOutput(self.displayName() + " · " + self.stamp, "", {}, np.array([]), False, False))
        )
        sections = [
            (
                "L(r) − r",
                chart(
                    rad,
                    [
                        (tr("Observed"), obs, "#087b5c"),
                        (tr("Lower 2.5%"), lo, "#9b7843"),
                        (tr("Upper 97.5%"), hi, "#9b7843"),
                        (tr("CSR median"), med, "#69959f"),
                        ("CSR L−r=0", np.zeros_like(rad), "#153d45"),
                    ],
                    tr("Radius (m)"),
                    "L(r) − r (m)",
                ),
            )
        ]
        notes = [
            tr(
                "The envelope is pointwise (not a simultaneous significance band). The global Monte Carlo test uses maximum absolute L(r)−r deviation across the chosen radii."
            ),
            tr(
                "CSR is conditional on the observed count, with uniform independent points in the specified observation window. Inhomogeneous opportunity patterns can mimic clustering."
            ),
        ]
        if w and edge:
            notes.append(
                tr(
                    "Border correction counts neighbours only around centres at least r from every boundary, including holes. Large radii may have few eligible centres."
                )
            )
        headers = [a for a, _ in spec]
        result = {
            "OUTPUT": out,
            "REPORT": self.report(
                p,
                c,
                self.displayName(),
                r,
                s,
                {tr("Global Monte Carlo p"): pval, tr("Simulations"): m},
                {tr("Distance results"): (headers, rows)},
                notes,
                sections,
                extra={
                    **self.window_settings(b),
                    "seed": seed,
                    tr("Window area (km²)"): (w.area if w else np.prod(b[2:] - b[:2])) / 1e6,
                    tr("Edge correction"): (
                        (tr("Reduced sample (border)") if w else tr("Translation")) if edge else tr("None")
                    ),
                },
            ),
        }
        progress(f, 100)
        return result


class DensityStyle(QgsProcessingLayerPostProcessorInterface):
    def __init__(self, name, maximum):
        super().__init__()
        self.name = name
        self.maximum = maximum

    def postProcessLayer(self, layer, context, feedback):
        layer.setName(self.name)
        if not layer.isValid() or not hasattr(layer, "dataProvider"):
            return
        top = max(float(self.maximum), 1e-12)
        shader = QgsRasterShader(0, top)
        ramp = QgsColorRampShader(0, top)
        ramp.setColorRampItemList(
            [
                QgsColorRampShader.ColorRampItem(top * v, QColor(col), f"{top*v:.4g}")
                for v, col in zip([0, 0.15, 0.4, 0.7, 1], ["#fffdf7", "#bdf5dc", "#58e1b2", "#168d70", "#153d45"])
            ]
        )
        shader.setRasterShaderFunction(ramp)
        render = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
        render.setClassificationMin(0)
        render.setClassificationMax(top)
        layer.setRenderer(render)
        layer.triggerRepaint()


class KdeTool(PatternTool):
    def name(self):
        return "advanced_kde"

    def displayName(self):
        return tr("Kernel density estimation (KDE)")

    def shortHelpString(self):
        return help_html(
            tr("Estimates continuous event intensity with a fixed or adaptive Gaussian kernel."),
            [
                tr("Choose points, a projected CRS and pixel size."),
                tr("Leave bandwidth at zero for automatic selection, or specify metres."),
                tr("Optionally request two fixed-bandwidth comparison rasters."),
            ],
            tr("Intensity in events per km², optional comparison rasters and HTML report."),
        )

    def initAlgorithm(self, config=None):
        self.common(True, False)
        self.options("METHOD", tr("Bandwidth type"), [tr("Fixed Gaussian"), tr("Adaptive Gaussian (pilot density)")])
        self.num("BANDWIDTH", tr("Bandwidth (m; 0 = automatic)"), 0, 0)
        self.num("CELL", tr("Pixel size (m)"), 100, 0.01)
        self.add(QgsProcessingParameterRasterDestination("OUTPUT", tr("Density raster (GeoTIFF)")))
        for key, label in [
            ("NARROW", tr("Comparison raster: fixed h / 2")),
            ("WIDE", tr("Comparison raster: fixed 2h")),
        ]:
            self.add(
                QgsProcessingParameterRasterDestination(key, label, optional=True, createByDefault=False), advanced=True
            )
        self.report_param()

    def postProcessAlgorithm(self, c, f):
        for dest, style in self.result_maps:
            if c.willLoadLayerOnCompletion(dest):
                details = c.layerToLoadOnCompletionDetails(dest)
                details.name = style.name
                details.setPostProcessor(style)
                if not hasattr(c, "_sslab_raster_processors"):
                    c._sslab_raster_processors = {}
                c._sslab_raster_processors[dest] = style
        self.result_maps.clear()
        return {}

    def execute_tool(self, p, c, f):
        from osgeo import gdal

        src, r, s = self.read(p, c, f)
        manual = self.parameterAsDouble(p, "BANDWIDTH", c)
        cell = self.parameterAsDouble(p, "CELL", c)
        adaptive = self.parameterAsEnum(p, "METHOD", c) == 1
        try:
            h, hs, scores = pp.bandwidths(s.coords, not bool(manual), manual, lambda: check(f))
        except ValueError as ex:
            raise ModelError(tr("Bandwidth cannot be estimated from identical locations.")) from ex
        notes = []
        if not manual and len(s.rows) > 4000:
            notes.append(
                tr(
                    "Above 4,000 points, automatic bandwidth uses the Scott-type isotropic rule without likelihood cross-validation."
                )
            )
        if adaptive and len(s.rows) > 20000:
            raise ModelError(tr("Adaptive KDE supports at most 20,000 points per run."))
        bandwidth = pp.adaptive_bandwidth(s.coords, h, lambda: check(f)) if adaptive else np.full(len(s.rows), h)
        if cell > bandwidth.min() / 2:
            notes.append(tr("Pixel size is large relative to the smallest bandwidth; a finer grid is recommended."))
            f.pushWarning(notes[-1])
        paths = {k: self.parameterAsOutputLayer(p, k, c) for k in ("OUTPUT", "NARROW", "WIDE")}
        paths = {k: v for k, v in paths.items() if v}
        b = self.bounds(p, c, r, s.coords, True, 4 * max(float(bandwidth.max()), 2 * h if "WIDE" in paths else h))
        result = {}
        maxima = {}
        grids = []
        for i, (key, path) in enumerate(paths.items()):
            if not path.lower().endswith((".tif", ".tiff")):
                raise ModelError(tr("Choose a .tif or .tiff raster output."))
            bw = {"OUTPUT": bandwidth, "NARROW": h / 2, "WIDE": 2 * h}[key]
            try:
                grid, top = pp.density_grid(
                    s.coords,
                    bw,
                    b,
                    cell,
                    lambda j: (check(f), progress(f, 10 + 80 * (i + j / len(s.rows)) / len(paths))),
                )
            except ValueError as ex:
                raise ModelError(
                    tr(
                        "The raster exceeds one million pixels or the kernel work limit. Increase pixel size or reduce the window/bandwidth."
                    )
                ) from ex
            ds = gdal.GetDriverByName("GTiff").Create(
                path, grid.shape[1], grid.shape[0], 1, gdal.GDT_Float32, options=["COMPRESS=DEFLATE", "TILED=YES"]
            )
            if ds is None:
                raise ModelError(tr("Cannot create GeoTIFF."))
            ds.SetGeoTransform((b[0] / r.factor, cell / r.factor, 0, top / r.factor, 0, -cell / r.factor))
            ds.SetProjection(r.crs.toWkt())
            band = ds.GetRasterBand(1)
            err = band.WriteArray(grid.astype(np.float32))
            if err not in (None, 0):
                raise ModelError(tr("Could not write raster values."))
            band.SetUnitType("events/km2")
            band.FlushCache()
            band = None
            ds = None
            maxima[key] = float(grid.max())
            result[key] = path
            grids.append((key, float(np.sum(grid) * cell * cell / 1e6), maxima[key]))
        common_max = max(maxima.values())
        stamp = self.stamp
        for key, path in result.items():
            self.result_maps.append(
                (
                    path,
                    DensityStyle(
                        self.displayName()
                        + " · "
                        + {"OUTPUT": tr("Main"), "NARROW": "h/2", "WIDE": "2h"}[key]
                        + " · "
                        + stamp,
                        common_max,
                    ),
                )
            )
        notes.extend(
            [
                tr(
                    "The output is event intensity (events per km²), not probability density or population-adjusted risk. Gaussian kernels are truncated at four bandwidths."
                ),
                tr(
                    "No boundary mass correction is applied; a restricted output extent may lose kernel mass. Raster edges are aligned to whole cells."
                ),
                tr(
                    "Adaptive mode uses Abramson-type pilot-density factors clipped to 0.25–4. The comparison rasters always use fixed bandwidths."
                ),
            ]
        )
        sections = []
        if np.isfinite(scores).any():
            sections.append(
                (
                    tr("Bandwidth sensitivity"),
                    chart(
                        hs,
                        [(tr("Mean LOO log likelihood"), scores, "#087b5c")],
                        tr("Bandwidth (m)"),
                        tr("Higher is better"),
                    ),
                )
            )
        tables = {
            tr("Bandwidth candidates"): ([tr("Bandwidth (m)"), tr("Mean LOO log likelihood")], list(zip(hs, scores))),
            tr("Raster comparison"): (
                [tr("Output"), tr("Integrated intensity (events)"), tr("Maximum (events/km²)")],
                grids,
            ),
        }
        metrics = {
            tr("Base bandwidth (m)"): h,
            tr("Minimum local bandwidth (m)"): bandwidth.min(),
            tr("Median local bandwidth (m)"): np.median(bandwidth),
            tr("Maximum local bandwidth (m)"): bandwidth.max(),
            tr("Pixel size (m)"): cell,
            tr("Main raster maximum (events/km²)"): maxima["OUTPUT"],
        }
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
            extra={
                **self.window_settings(b),
                tr("Bandwidth type"): tr("Adaptive") if adaptive else tr("Fixed"),
                tr("Selection"): tr("Manual") if manual else tr("Automatic"),
            },
        )
        progress(f, 100)
        return result
