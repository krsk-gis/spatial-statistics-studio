"""Processing tools for density-based spatial clustering."""

import re
import warnings
from types import SimpleNamespace

import numpy as np
from qgis.PyQt.QtCore import QMetaType
from qgis.PyQt.QtGui import QColor
from qgis.core import (
    QgsCategorizedSymbolRenderer,
    QgsFeature,
    QgsFeatureSink,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsGraduatedSymbolRenderer,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingLayerPostProcessorInterface,
    QgsProcessingParameterCrs,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterString,
    QgsProperty,
    QgsRendererCategory,
    QgsRendererRange,
    QgsSymbol,
    QgsVectorLayer,
    QgsWkbTypes,
)

from . import charts
from .cluster import (
    adjusted_rand,
    auto_min_size,
    cluster_summary,
    co_membership,
    core_distances,
    hdbscan,
    hdbscan_from_mst,
    membership,
    mutual_reachability_mst,
    optics,
    optics_order,
    relabel_by_size,
    tree_plot_data,
    xi_clusters,
    xi_labels,
)
from .core import Cancelled, Distances, ModelError, progress
from .geo import CoordinateReader, make_report, named_fields, numeric, read_sample, write_features, write_text
from .i18n import tr
from .workload import advise
from .processing_provider import Tool, guide_url, help_html, run_stamp, yes_no

NOISE_LABEL = tr("Noise")


def to_numbers(labels):
    """Output cluster numbers: 1 for the largest cluster, -1 for noise."""
    ordered, mapping = relabel_by_size(np.asarray(labels))
    numbers = np.where(ordered >= 0, ordered + 1, -1)
    return numbers, {int(old): new + 1 for old, new in mapping.items()}


def rounded(value, digits):
    """Round for the report tables. Integers stay integers when no decimals are kept."""
    if value is None or not np.isfinite(value):
        return None
    return int(round(value)) if digits == 0 else round(float(value), digits)


def significant(value, digits=4):
    if value is None or not np.isfinite(value):
        return None
    return float(f"{value:.{digits}g}")


def metres(value):
    return f"{value:,.0f}".replace(",", " ") if np.isfinite(value) else "–"


def optics_reasons(result, numbers):
    """Depth in the Xi cluster hierarchy and a plain-language reason for the class of every point."""
    n = len(numbers)
    position = np.empty(n, int)
    position[result.ordering] = np.arange(n)
    intervals = result.settings.get("intervals", [])
    depth = np.zeros(n, int)
    for start, end in intervals:
        depth += (position >= start) & (position <= end)
    reach, core, eps = result.reachability, result.core, result.settings.get("eps", 0)
    reasons = []
    for i in range(n):
        number, r = int(numbers[i]), reach[i]
        if result.settings["extraction"] == "dbscan":
            if number > 0 and np.isfinite(r) and r <= eps:
                text = tr("Member of cluster {0}: reached within the cut distance ({1} m ≤ {2} m).").format(
                    number, metres(r), metres(eps)
                )
            elif number > 0:
                text = tr(
                    "Member of cluster {0}: a core point (core distance {1} m ≤ {2} m) that starts the cluster."
                ).format(number, metres(core[i]), metres(eps))
            else:
                text = tr(
                    "Noise: both its reachability distance ({0} m) and its core distance ({1} m) exceed the cut distance ({2} m)."
                ).format(metres(r), metres(core[i]), metres(eps))
        elif number > 0:
            text = tr("Member of cluster {0}.").format(number)
            if depth[i] > 1:
                text += " " + tr("The cluster lies inside {0} larger, enclosing cluster(s).").format(depth[i] - 1)
        elif depth[i] > 0:
            text = tr(
                "Lies inside a larger, enclosing cluster but in none of its sub-clusters. As in scikit-learn, such points "
                "count as noise. Look at the brackets under the reachability plot. A larger Xi or minimum cluster size usually keeps only the enclosing cluster, then they become members."
            )
        elif not np.isfinite(r):
            text = tr("Not in any cluster. It starts a new region in the OPTICS order, no earlier point reached it.")
        else:
            text = tr(
                "Not in any cluster. Its reachability distance ({0} m) lies on a rise or a plateau between the valleys "
                "of the reachability plot, not inside a valley that is steep enough at both ends."
            ).format(metres(r))
        reasons.append(text)
    return depth, np.array(reasons, dtype=object)


def parse_numbers(text, integer=True):
    tokens = [t for t in re.split(r"[;,\s]+", text.strip()) if t]
    try:
        values = [int(t) if integer else float(t) for t in tokens]
    except ValueError as ex:
        raise ModelError(tr("Give the values separated by spaces, for example 5 10 20. {0}").format(ex)) from ex
    return sorted(set(values))


class ClusterMap(QgsProcessingLayerPostProcessorInterface):
    """Names, aliases and styles a clustering output layer."""

    def __init__(self, name, mode, fields, aliases, numbers=(), values=None):
        super().__init__()
        self.name = name
        self.mode = mode
        self.fields = fields  # role -> field name in the layer
        self.aliases = aliases  # field name -> alias
        self.numbers = sorted(set(int(v) for v in numbers))
        self.values = values

    def postProcessLayer(self, layer, context, feedback):
        layer.setName(self.name)

    def symbol(self, layer, color, noise=False):
        symbol = QgsSymbol.defaultSymbol(layer.geometryType())
        symbol.setColor(QColor(color))
        geometry = layer.geometryType()
        if geometry == QgsWkbTypes.GeometryType.PointGeometry:
            symbol.setSize(1.4 if noise else 2.4)
            symbol.symbolLayer(0).setStrokeColor(QColor("#ffffff" if not noise else color))
            symbol.symbolLayer(0).setStrokeWidth(0.15)
        elif geometry == QgsWkbTypes.GeometryType.PolygonGeometry and self.mode == "hulls":
            fill = QColor(color)
            fill.setAlpha(45)
            symbol.setColor(fill)
            symbol.symbolLayer(0).setStrokeColor(QColor(color))
            symbol.symbolLayer(0).setStrokeWidth(0.6)
        if noise:
            symbol.setOpacity(0.55)
        return symbol

    def categories(self, layer, field):
        categories = []
        if -1 in self.numbers and self.mode != "hulls":
            categories.append(QgsRendererCategory(-1, self.symbol(layer, charts.NOISE, True), NOISE_LABEL))
        for number in self.numbers:
            if number > 0:
                categories.append(
                    QgsRendererCategory(
                        number, self.symbol(layer, charts.cluster_color(number)), tr("Cluster {0}").format(number)
                    )
                )
        renderer = QgsCategorizedSymbolRenderer(field, categories)
        if self.mode != "hulls" and layer.geometryType() == QgsWkbTypes.GeometryType.PointGeometry:
            # Draw noise first so that it never hides cluster members.
            renderer.setUsingSymbolLevels(True)
            for k, category in enumerate(renderer.categories()):
                for symbol_layer in category.symbol().symbolLayers():
                    symbol_layer.setRenderingPass(0 if category.value() == -1 else 1)
        return renderer

    def graduated(self, layer, field, breaks, colors, noise_range=False):
        ranges = []
        if noise_range:
            ranges.append(QgsRendererRange(-1e-12, 1e-12, self.symbol(layer, charts.NOISE, True), tr("Noise (0)")))
        for left, right, color in zip(breaks[:-1], breaks[1:], colors):
            ranges.append(
                QgsRendererRange(float(left), float(right), self.symbol(layer, color), f"{left:.3g} – {right:.3g}")
            )
        return QgsGraduatedSymbolRenderer(field, ranges)

    def apply(self, layer):
        if not isinstance(layer, QgsVectorLayer):
            return False
        layer.setName(self.name)
        for name, alias in self.aliases.items():
            index = layer.fields().indexFromName(name)
            if index >= 0:
                layer.setFieldAlias(index, alias)
        if not layer.isSpatial():
            return False
        sequential = ["#fff4d7", "#bdf5dc", "#58e1b2", "#168d70", "#153d45"]
        reds = ["#fff1e6", "#fdc9a8", "#f78f6a", "#d9483b", "#8c1d2c"]
        if self.mode in ("clusters", "hulls", "strength"):
            renderer = self.categories(layer, self.fields["cluster"])
            if self.mode == "strength":
                expression = f'20 + 80 * coalesce("{self.fields["member"]}", 0)'
                for category in renderer.categories():
                    if category.value() != -1:
                        category.symbol().setDataDefinedProperty(
                            QgsSymbol.Property.Opacity, QgsProperty.fromExpression(expression)
                        )
            layer.setRenderer(renderer)
        elif self.mode == "member":
            breaks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            renderer = self.graduated(layer, self.fields["member"], breaks, sequential, True)
            layer.setRenderer(renderer)
        else:
            values = np.asarray(self.values if self.values is not None else [], float)
            values = values[np.isfinite(values)]
            if not len(values):
                return False
            low, high = float(values.min()), float(values.max())
            if high <= low:
                high = low + 1e-9
            if self.mode == "reach":
                breaks = np.quantile(values, [0, 0.2, 0.4, 0.6, 0.8, 1])
                breaks = np.maximum.accumulate(breaks + np.arange(6) * 1e-9)
                colors = sequential[::-1]
            else:
                breaks = np.linspace(low, high, 6)
                colors = reds if self.mode == "outlier" else sequential
            layer.setRenderer(self.graduated(layer, self.fields[self.mode], breaks, colors))
        layer.triggerRepaint()
        return True


class ClusterTool(Tool):
    kind = ""

    def group(self):
        return tr("Clustering")

    def groupId(self):
        return "clustering"

    def helpUrl(self):
        return guide_url("clustering")

    def createInstance(self):
        return type(self)()

    def coordinate_parameters(self):
        self.add(
            QgsProcessingParameterCrs("CRS", tr("Analysis CRS (empty: input or project CRS)"), optional=True),
            True,
            tr(
                "Clustering uses the coordinates in this CRS, in metres and without standardisation. "
                "Choose a projected CRS that keeps distances, for example EOV (EPSG:23700) in Hungary."
            ),
        )
        self.options("DISTANCE", tr("Distance type"), [tr("Planar (m)"), tr("Great circle (m)")], advanced=True)
        self.options(
            "REPRESENTATIVE",
            tr("Point representing a polygon"),
            [tr("Centroid"), tr("Point on surface")],
            advanced=True,
        )

    def stats_parameter(self):
        self.field(
            "STATS_FIELDS",
            tr("Fields for per-cluster statistics"),
            "INPUT",
            multiple=True,
            optional=True,
            hint=tr(
                "Numeric fields summarised for every cluster in the report and the hull layer. "
                "They do not influence the clustering."
            ),
        )

    def output_parameters(self, hulls=True):
        self.add(QgsProcessingParameterFeatureSink("OUTPUT", tr("Output layer"), QgsProcessing.SourceType.TypeVector))
        if hulls:
            self.add(
                QgsProcessingParameterFeatureSink(
                    "HULLS",
                    tr("Cluster hulls (convex polygons with statistics)"),
                    QgsProcessing.SourceType.TypeVectorPolygon,
                    optional=True,
                    createByDefault=False,
                )
            )
        self.add(
            QgsProcessingParameterFileDestination(
                "REPORT", tr("HTML report"), fileFilter="HTML (*.html)", defaultValue=QgsProcessing.TEMPORARY_OUTPUT
            ),
            hint=tr("The report holds the cluster statistics, the interactive diagrams and the meaning of each field."),
        )

    # ----------------------------------------------------------------- reading
    def read_points(self, params, context, feedback):
        source = self.parameterAsSource(params, "INPUT", context)
        if source is None:
            raise ModelError(tr("Choose a valid input layer."))
        spherical = self.parameterAsEnum(params, "DISTANCE", context) == 1
        surface = self.parameterAsEnum(params, "REPRESENTATIVE", context) == 1
        reader = CoordinateReader(source, context, self.parameterAsCrs(params, "CRS", context), spherical, surface)
        sample = read_sample(source, [], feedback, reader=reader)
        if len(sample.rows) < 3:
            raise ModelError(tr("Clustering needs at least 3 points."))
        if len(sample.rows) > 50000:
            feedback.pushWarning(tr("{0} points: the clustering can take several minutes.").format(len(sample.rows)))
        if sample.skipped:
            feedback.pushInfo(
                tr("Features without usable geometry: {0}. They are kept in the output without a cluster.").format(
                    sample.skipped
                )
            )
        names = self.parameterAsStrings(params, "STATS_FIELDS", context) if "STATS_FIELDS" in params else []
        values = None
        if names:
            values = np.array(
                [[numeric(sample.features[row][name]) for name in names] for row in sample.rows], float
            ).reshape(len(sample.rows), len(names))
        return source, sample, reader, spherical, names, values

    @staticmethod
    def base_settings(source, sample, reader, spherical, surface_name):
        return {
            tr("Input layer"): source.sourceName(),
            tr("Points used"): len(sample.rows),
            tr("Features without usable geometry"): sample.skipped,
            tr("Analysis CRS"): reader.crs.authid() or reader.crs.description(),
            tr("Distance"): tr("Great circle (m)") if spherical else tr("Planar (m)"),
            tr("Polygon point"): surface_name,
            tr("Coordinate standardisation"): tr("none (both axes in metres)"),
        }

    # ----------------------------------------------------------------- writing
    def write_points(
        self,
        params,
        context,
        source,
        sample,
        columns,
        roles,
        aliases,
        feedback,
        name,
        mode,
        numbers=(),
        values=None,
        integers=(),
        texts=(),
    ):
        fields, mapping = named_fields(source, columns, roles, None, integers, texts)
        sink, destination = self.parameterAsSink(
            params, "OUTPUT", context, fields, source.wkbType(), source.sourceCrs()
        )
        if sink is None:
            raise QgsProcessingException(tr("The output cannot be created ({0}).").format("OUTPUT"))
        write_features(sink, fields, sample, columns, feedback, integers, texts)
        del sink
        role_fields = {role: mapping[key] for key, role in self.roles.items() if key in mapping}
        self.result_maps.append(
            (
                destination,
                ClusterMap(name, mode, role_fields, {mapping[k]: aliases[k] for k in mapping}, numbers, values),
            )
        )
        return destination, mapping

    def write_hulls(self, params, context, source, sample, numbers, summary, names, feedback, name, hdb):
        if not params.get("HULLS"):
            return None, []
        fields = QgsFields()
        specs = [
            ("cluster", QMetaType.Type.Int, tr("Cluster")),
            ("points", QMetaType.Type.Int, tr("Points")),
            ("share_pct", QMetaType.Type.Double, tr("Share of points (%)")),
            ("area_km2", QMetaType.Type.Double, tr("Convex hull area (km²)")),
            ("density_km2", QMetaType.Type.Double, tr("Points per km²")),
            ("std_dist_m", QMetaType.Type.Double, tr("Standard distance (m)")),
            ("max_dist_m", QMetaType.Type.Double, tr("Largest distance from the centre (m)")),
        ]
        if hdb:
            specs += [
                ("mean_member", QMetaType.Type.Double, tr("Mean membership strength")),
                ("mean_outlier", QMetaType.Type.Double, tr("Mean outlier score (GLOSH)")),
            ]
        used = {s[0] for s in specs}
        for field_name in names:
            for stat in ("mean", "median"):
                base = re.sub(r"[^A-Za-z0-9_]+", "_", f"{stat}_{field_name}")[:60]
                candidate, k = base, 2
                while candidate in used:
                    candidate, k = f"{base}_{k}", k + 1
                used.add(candidate)
                specs.append(
                    (
                        candidate,
                        QMetaType.Type.Double,
                        (tr("Mean · {0}") if stat == "mean" else tr("Median · {0}")).format(field_name),
                    )
                )
        for field_name, kind, _ in specs:
            fields.append(QgsField(field_name, kind))
        sink, destination = self.parameterAsSink(
            params, "HULLS", context, fields, QgsWkbTypes.Type.MultiPolygon, source.sourceCrs()
        )
        if sink is None:
            return None, []
        skipped = 0
        for row in summary:
            number = row["cluster"]
            if number < 1:
                continue
            members = [sample.features[sample.rows[i]].geometry() for i in np.flatnonzero(numbers == number)]
            hull = QgsGeometry.collectGeometry(members).convexHull()
            if hull.isEmpty() or QgsWkbTypes.geometryType(hull.wkbType()) != QgsWkbTypes.GeometryType.PolygonGeometry:
                skipped += 1
                continue
            hull.convertToMultiType()
            attributes = [
                number,
                row["count"],
                row["share"],
                row["hull_km2"],
                row["density"],
                row["std_distance"],
                row["max_distance"],
            ]
            if hdb:
                attributes += [row["membership"], row["outlier"]]
            for field_name in names:
                attributes += [row[field_name]["mean"], row[field_name]["median"]]
            feature = QgsFeature(fields)
            feature.setGeometry(hull)
            feature.setAttributes(
                [
                    (
                        None
                        if isinstance(v, float) and not np.isfinite(v)
                        else (float(v) if isinstance(v, (float, np.floating)) else int(v))
                    )
                    for v in attributes
                ]
            )
            sink.addFeature(feature, QgsFeatureSink.Flag.FastInsert)
        del sink
        if skipped:
            feedback.pushWarning(
                tr("{0} clusters have collinear or identical points and no hull polygon.").format(skipped)
            )
        aliases = {spec[0]: spec[2] for spec in specs}
        self.result_maps.append(
            (
                destination,
                ClusterMap(
                    name, "hulls", {"cluster": "cluster"}, aliases, [r["cluster"] for r in summary if r["cluster"] > 0]
                ),
            )
        )
        return destination, specs

    # ----------------------------------------------------------------- report
    @staticmethod
    def summary_tables(summary, names, hdb):
        headers = [
            tr("Cluster"),
            tr("Points"),
            tr("Share (%)"),
            tr("Centre X"),
            tr("Centre Y"),
            tr("Standard distance (m)"),
            tr("Largest distance from the centre (m)"),
            tr("Convex hull area (km²)"),
            tr("Points per km²"),
        ]
        if hdb:
            headers += [tr("Mean membership strength"), tr("Mean outlier score (GLOSH)")]
        rows = []
        for r in summary:
            label = NOISE_LABEL if r["cluster"] < 1 else r["cluster"]
            row = [
                label,
                r["count"],
                rounded(r["share"], 1),
                rounded(r["centre_x"], 1),
                rounded(r["centre_y"], 1),
                rounded(r["std_distance"], 0),
                rounded(r["max_distance"], 0),
                rounded(r["hull_km2"], 3),
                rounded(r["density"], 1),
            ]
            if hdb:
                row += [rounded(r["membership"], 3), rounded(r["outlier"], 3)]
            rows.append(row)
        tables = {tr("Clusters"): (headers, rows)}
        for name in names:
            stat_rows = []
            for r in summary:
                s = r[name]
                stat_rows.append(
                    [
                        NOISE_LABEL if r["cluster"] < 1 else r["cluster"],
                        s["valid"],
                        *(significant(s[key]) for key in ("mean", "median", "std", "min", "max")),
                    ]
                )
            tables[tr("Field statistics · {0}").format(name)] = (
                [
                    tr("Cluster"),
                    tr("Valid values"),
                    tr("Mean"),
                    tr("Median"),
                    tr("Standard deviation"),
                    tr("Minimum"),
                    tr("Maximum"),
                ],
                stat_rows,
            )
        return tables

    def finish_report(
        self,
        params,
        context,
        title,
        metrics,
        tables,
        notes,
        settings,
        mapping,
        aliases,
        sections=(),
        script="",
        hull_specs=(),
    ):
        result = SimpleNamespace(metrics=metrics, tables=tables, notes=notes)
        field_tables = (
            [(tr("Fields of the hull layer"), [(name, alias) for name, _, alias in hull_specs])] if hull_specs else []
        )
        html = make_report(
            title, result, self.with_selection(settings), mapping, aliases, [], sections, script, field_tables
        )
        # Read the destination once: a temporary output gets a new random path on every call.
        report = self.parameterAsFileOutput(params, "REPORT", context)
        write_text(report, html)
        return report


# --------------------------------------------------------------------------- HDBSCAN
class HdbscanTool(ClusterTool):
    roles = {"cl_cluster": "cluster", "cl_member": "member", "cl_outlier": "outlier"}

    def name(self):
        return "hdbscan"

    def displayName(self):
        return tr("HDBSCAN · hierarchical density-based clustering")

    def shortHelpString(self):
        return help_html(
            tr(
                "Finds clusters of different density and shape from the point coordinates and leaves isolated points "
                "as noise. The number of clusters is not set in advance. Coordinates are used in metres, without "
                "standardisation."
            ),
            [
                tr("Choose a point layer. For polygons a representative point is used."),
                tr(
                    "Leave Minimum cluster size at 0 for an automatic value (1% of the points, at least 5), or give the "
                    "smallest group you would still call a cluster."
                ),
                tr(
                    "Minimum samples controls how conservative the result is. Larger values leave more points as noise. "
                    "0 uses the minimum cluster size."
                ),
                tr("Optionally choose fields to summarise for every cluster."),
                tr(
                    "Check the condensed tree in the report, and run the parameter sensitivity tool before you "
                    "interpret the clusters."
                ),
            ],
            tr(
                "The cluster field numbers the clusters from the largest (1), noise is -1. cl_member is the membership "
                "strength (0–1), cl_outlier the GLOSH outlier score (0–1)."
            ),
        )

    def initAlgorithm(self, config=None):
        self.source("INPUT", tr("Input layer (points or polygons)"))
        self.num(
            "MIN_CLUSTER_SIZE",
            tr("Minimum cluster size (0 = automatic)"),
            0,
            0,
            integer=True,
            hint=tr(
                "The smallest number of points that counts as a cluster. Automatic: 1% of the points, " "at least 5."
            ),
        )
        self.num(
            "MIN_SAMPLES",
            tr("Minimum samples (0 = same as the minimum cluster size)"),
            0,
            0,
            integer=True,
            hint=tr(
                "Neighbours needed for a point to lie in a dense region, the point itself included. "
                "Larger values give smoother, more conservative clusters and more noise."
            ),
        )
        self.stats_parameter()
        self.options(
            "STYLE",
            tr("Style of the output layer"),
            [
                tr("Clusters, noise in grey"),
                tr("Clusters, opacity by membership strength"),
                tr("Membership strength"),
                tr("Outlier score (GLOSH)"),
            ],
            default=0,
        )
        self.boolean(
            "ALLOW_SINGLE",
            tr("Allow a single cluster"),
            False,
            True,
            tr(
                "Lets HDBSCAN return all points as one cluster when no split is stable. Off by default, as in "
                "the reference implementations."
            ),
        )
        self.coordinate_parameters()
        self.output_parameters()

    def processAlgorithm(self, params, context, feedback):
        try:
            return self.cluster(params, context, feedback)
        except Cancelled:
            raise QgsProcessingException(tr("The run was cancelled."))
        except ModelError as ex:
            raise QgsProcessingException(str(ex)) from ex

    def cluster(self, params, context, feedback):
        stamp = run_stamp()
        source, sample, reader, spherical, names, values = self.read_points(params, context, feedback)
        n = len(sample.rows)
        mcs_given = self.parameterAsInt(params, "MIN_CLUSTER_SIZE", context)
        ms_given = self.parameterAsInt(params, "MIN_SAMPLES", context)
        mcs = mcs_given or auto_min_size(n)
        ms = ms_given or mcs
        allow = self.parameterAsBool(params, "ALLOW_SINGLE", context)
        progress(feedback, 5, tr("HDBSCAN with minimum cluster size {0} and minimum samples {1}.").format(mcs, ms))
        advise(feedback, "hdbscan", n)
        distance = Distances(sample.coords, spherical)
        result = hdbscan(distance, mcs, ms, allow, feedback, lambda f: feedback.setProgress(5 + 75 * f))
        numbers, output_of = to_numbers(result.labels)
        k = int(numbers.max()) if (numbers > 0).any() else 0
        noise = int((numbers < 0).sum())
        if k == 0:
            feedback.pushWarning(tr("No cluster was found. Try a smaller minimum cluster size or minimum samples."))
        progress(feedback, 82, tr("Writing output layers and report."))
        summary = cluster_summary(
            np.asarray(sample.coords), numbers, spherical, result.probabilities, result.outlier, values, names
        )
        columns = {
            "cl_cluster": numbers.astype(float),
            "cl_member": result.probabilities,
            "cl_outlier": result.outlier,
            "cl_core_m": result.core,
        }
        roles = {
            "cl_cluster": "cluster",
            "cl_member": "cl_member",
            "cl_outlier": "cl_outlier",
            "cl_core_m": "cl_core_m",
        }
        aliases = {
            "cl_cluster": tr("Cluster (-1 = noise)"),
            "cl_member": tr("Membership strength (0–1)"),
            "cl_outlier": tr("Outlier score, GLOSH (0–1)"),
            "cl_core_m": tr("Core distance (m)"),
        }
        style = ["clusters", "strength", "member", "outlier"][self.parameterAsEnum(params, "STYLE", context)]
        layer_name = f"HDBSCAN · {k} {tr('clusters')} · {stamp}"
        destination, mapping = self.write_points(
            params,
            context,
            source,
            sample,
            columns,
            roles,
            aliases,
            feedback,
            layer_name,
            style,
            numbers=np.unique(numbers),
            values=result.outlier if style == "outlier" else None,
            integers={"cl_cluster"},
        )
        hulls, hull_specs = self.write_hulls(
            params,
            context,
            source,
            sample,
            numbers,
            summary,
            names,
            feedback,
            f"HDBSCAN · {tr('hulls')} · {stamp}",
            True,
        )
        clustered = numbers > 0
        metrics = {
            tr("Points used"): n,
            tr("Clusters"): k,
            tr("Noise points"): noise,
            tr("Noise share (%)"): rounded(100 * noise / n, 1),
            tr("Mean membership strength of clustered points"): (
                rounded(result.probabilities[clustered].mean(), 3) if clustered.any() else None
            ),
            tr("Points with outlier score above 0.8"): int((result.outlier > 0.8).sum()),
        }
        settings = {
            **self.base_settings(
                source,
                sample,
                reader,
                spherical,
                tr("Point on surface") if self.parameterAsEnum(params, "REPRESENTATIVE", context) else tr("Centroid"),
            ),
            tr("Minimum cluster size"): f"{mcs}" + ("" if mcs_given else " " + tr("(automatic)")),
            tr("Minimum samples"): f"{ms}" + ("" if ms_given else " " + tr("(same as the minimum cluster size)")),
            tr("Allow a single cluster"): yes_no(allow),
            tr("Cluster selection"): tr("excess of mass (EOM)"),
            tr("Run started (local time)"): stamp,
            tr("Output layer name"): layer_name,
        }
        tables = self.summary_tables(summary, names, True)
        candidate_rows = []
        for node in sorted(result.stability):
            if node == result.tree.root:
                continue
            selected = node in result.selected
            number = output_of.get(result.selected.index(node), "") if selected else ""
            birth = result.birth.get(node, 0.0)
            candidate_rows.append(
                [
                    number if selected else "–",
                    int(result.tree.size[result.tree.child == node][0]),
                    rounded(1 / birth, 0) if birth > 0 else None,
                    significant(result.stability[node]),
                    tr("yes") if selected else tr("no"),
                ]
            )
        candidate_rows.sort(key=lambda r: -r[3])
        tables[tr("Candidate clusters of the condensed tree")] = (
            [tr("Cluster"), tr("Points at birth"), tr("Appears below distance (m)"), tr("Stability"), tr("Selected")],
            candidate_rows[:60],
        )
        output_numbers = {label: output_of[label] for label in output_of}
        tree_html, tree_script = charts.condensed_tree(tree_plot_data(result), output_numbers)
        notes = [
            tr(
                "Clustering uses the coordinates in the analysis CRS in metres. They are not standardised, because both "
                "axes share the same unit and standardising would distort distances."
            ),
            tr(
                "Minimum samples counts the point itself, as in scikit-learn. The results match the HDBSCAN of "
                "scikit-learn and the hdbscan package (with min_samples one smaller there)."
            ),
            tr("Clusters are numbered by size, 1 is the largest. Noise points get -1."),
            tr(
                "Membership strength shows how long a point stays in its cluster as the distance threshold shrinks, "
                "relative to the most persistent point of the cluster. It is not a probability of belonging."
            ),
            tr(
                "The GLOSH outlier score compares the density at the point with the highest density of its cluster. "
                "Values near 1 mark points that are unusual even if they belong to a cluster."
            ),
            tr(
                "Density-based clusters depend on the parameters. Run the parameter sensitivity tool and interpret "
                "only clusters that persist across reasonable settings."
            ),
        ]
        report = self.finish_report(
            params,
            context,
            tr("HDBSCAN · hierarchical density-based clustering"),
            metrics,
            tables,
            notes,
            settings,
            mapping,
            aliases,
            [(tr("Condensed tree"), tree_html)],
            tree_script,
            hull_specs,
        )
        feedback.pushInfo(tr("{0} clusters, {1} noise points.").format(k, noise))
        outputs = {"OUTPUT": destination, "REPORT": report}
        if hulls:
            outputs["HULLS"] = hulls
        return outputs


# --------------------------------------------------------------------------- OPTICS
class OpticsTool(ClusterTool):
    roles = {"cl_cluster": "cluster", "cl_reach_m": "reach"}

    def name(self):
        return "optics"

    def displayName(self):
        return tr("OPTICS · ordering and reachability clustering")

    def shortHelpString(self):
        return help_html(
            tr(
                "Orders the points so that spatially close, dense points follow each other, and extracts clusters "
                "from the reachability plot. Coordinates are used in metres, without standardisation."
            ),
            [
                tr("Choose a point layer. For polygons a representative point is used."),
                tr(
                    "Minimum samples sets how many neighbours make a dense region. 0 gives an automatic value "
                    "(1% of the points, at least 5)."
                ),
                tr(
                    "Xi extraction finds clusters of varying density from steep slopes of the reachability plot. "
                    "A larger Xi gives fewer, more distinct clusters."
                ),
                tr(
                    "The distance cut gives DBSCAN-like clusters at one distance. 0 uses the 90th percentile of the "
                    "reachability distances."
                ),
                tr("In the report, drag the line on the reachability plot to see the clusters at other distances."),
            ],
            tr(
                "The cluster field numbers the clusters from the largest (1), noise is -1. cl_order is the OPTICS "
                "order, cl_reach_m the reachability distance in metres."
            ),
        )

    def initAlgorithm(self, config=None):
        self.source("INPUT", tr("Input layer (points or polygons)"))
        self.num(
            "MIN_SAMPLES",
            tr("Minimum samples (0 = automatic)"),
            0,
            0,
            integer=True,
            hint=tr("Neighbours needed for a dense region, the point itself included."),
        )
        self.options(
            "EXTRACTION",
            tr("Cluster extraction"),
            [tr("Xi (steep areas, varying density)"), tr("Cut at a distance (DBSCAN-like)")],
        )
        self.num(
            "XI",
            tr("Xi (Xi extraction only)"),
            0.05,
            0.001,
            0.999,
            decimals=3,
            hint=tr("Minimum relative steepness of a cluster edge on the reachability plot."),
        )
        self.num("EPS", tr("Cut distance in metres (distance cut only, 0 = automatic)"), 0.0, 0.0, decimals=1)
        self.num(
            "MIN_CLUSTER_SIZE",
            tr("Minimum cluster size for Xi (0 = minimum samples)"),
            0,
            0,
            integer=True,
            advanced=True,
        )
        self.stats_parameter()
        self.options(
            "STYLE", tr("Style of the output layer"), [tr("Clusters, noise in grey"), tr("Reachability distance")]
        )
        self.coordinate_parameters()
        self.output_parameters()

    def processAlgorithm(self, params, context, feedback):
        try:
            return self.cluster(params, context, feedback)
        except Cancelled:
            raise QgsProcessingException(tr("The run was cancelled."))
        except ModelError as ex:
            raise QgsProcessingException(str(ex)) from ex

    def cluster(self, params, context, feedback):
        stamp = run_stamp()
        source, sample, reader, spherical, names, values = self.read_points(params, context, feedback)
        n = len(sample.rows)
        ms_given = self.parameterAsInt(params, "MIN_SAMPLES", context)
        ms = ms_given or auto_min_size(n)
        extraction = ["xi", "dbscan"][self.parameterAsEnum(params, "EXTRACTION", context)]
        xi = self.parameterAsDouble(params, "XI", context)
        eps_given = self.parameterAsDouble(params, "EPS", context)
        mcs = self.parameterAsInt(params, "MIN_CLUSTER_SIZE", context) or ms
        progress(feedback, 5, tr("OPTICS ordering with minimum samples {0}.").format(ms))
        advise(feedback, "optics", len(sample.rows))
        distance = Distances(sample.coords, spherical)
        result = optics(
            distance, ms, extraction, xi, eps_given, mcs, feedback, lambda f: feedback.setProgress(5 + 75 * f)
        )
        numbers, output_of = to_numbers(result.labels)
        k = int(numbers.max()) if (numbers > 0).any() else 0
        noise = int((numbers < 0).sum())
        if k == 0:
            feedback.pushWarning(
                tr("No cluster was found. Try a smaller Xi, a larger cut distance or fewer minimum samples.")
            )
        progress(feedback, 82, tr("Writing output layers and report."))
        position = np.empty(n)
        position[result.ordering] = np.arange(1, n + 1)
        reach = np.where(np.isfinite(result.reachability), result.reachability, np.nan)
        summary = cluster_summary(np.asarray(sample.coords), numbers, spherical, None, None, values, names)
        depth, reasons = optics_reasons(result, numbers)
        columns = {
            "cl_cluster": numbers.astype(float),
            "cl_order": position,
            "cl_reach_m": reach,
            "cl_core_m": result.core,
            "cl_depth": depth.astype(float),
            "cl_reason": reasons,
        }
        roles = {
            "cl_cluster": "cluster",
            "cl_order": "cl_order",
            "cl_reach_m": "cl_reach_m",
            "cl_core_m": "cl_core_m",
            "cl_depth": "cl_depth",
            "cl_reason": "cl_reason",
        }
        aliases = {
            "cl_cluster": tr("Cluster (-1 = noise)"),
            "cl_order": tr("Position in the OPTICS order"),
            "cl_reach_m": tr("Reachability distance (m, empty at the start of a region)"),
            "cl_core_m": tr("Core distance (m)"),
            "cl_depth": tr("Number of nested Xi clusters that contain the point"),
            "cl_reason": tr("Why the point got this class"),
        }
        style = ["clusters", "reach"][self.parameterAsEnum(params, "STYLE", context)]
        layer_name = f"OPTICS · {k} {tr('clusters')} · {stamp}"
        destination, mapping = self.write_points(
            params,
            context,
            source,
            sample,
            columns,
            roles,
            aliases,
            feedback,
            layer_name,
            style,
            numbers=np.unique(numbers),
            values=reach,
            integers={"cl_cluster", "cl_order", "cl_depth"},
            texts={"cl_reason"},
        )
        hulls, hull_specs = self.write_hulls(
            params,
            context,
            source,
            sample,
            numbers,
            summary,
            names,
            feedback,
            f"OPTICS · {tr('hulls')} · {stamp}",
            False,
        )
        metrics = {
            tr("Points used"): n,
            tr("Clusters"): k,
            tr("Noise points"): noise,
            tr("Noise share (%)"): rounded(100 * noise / n, 1),
        }
        if extraction == "dbscan":
            metrics[tr("Cut distance (m)")] = rounded(result.settings["eps"], 1)
        settings = {
            **self.base_settings(
                source,
                sample,
                reader,
                spherical,
                tr("Point on surface") if self.parameterAsEnum(params, "REPRESENTATIVE", context) else tr("Centroid"),
            ),
            tr("Minimum samples"): f"{ms}" + ("" if ms_given else " " + tr("(automatic)")),
            tr("Cluster extraction"): (
                tr("Xi (steep areas, varying density)") if extraction == "xi" else tr("Cut at a distance (DBSCAN-like)")
            ),
            "Xi": xi if extraction == "xi" else None,
            tr("Minimum cluster size"): mcs if extraction == "xi" else None,
            tr("Cut distance (m)"): (
                (f"{result.settings['eps']:.6g}" + ("" if eps_given else " " + tr("(automatic)")))
                if extraction == "dbscan"
                else None
            ),
            tr("Run started (local time)"): stamp,
            tr("Output layer name"): layer_name,
        }
        tables = self.summary_tables(summary, names, False)
        feature_ids = [sample.features[row].id() for row in sample.rows]
        reach_html, reach_script = charts.reachability(
            result.ordering,
            result.reachability,
            result.core,
            result.labels,
            output_of,
            feature_ids,
            result.settings["eps"] if extraction == "dbscan" else None,
            intervals=result.settings.get("intervals", []),
        )
        notes = [
            tr(
                "Clustering uses the coordinates in the analysis CRS in metres. They are not standardised, because both "
                "axes share the same unit and standardising would distort distances."
            ),
            tr(
                "The OPTICS order and reachability distances match scikit-learn with an unlimited search radius. "
                "Minimum samples counts the point itself."
            ),
            tr("Clusters are numbered by size, 1 is the largest. Noise points get -1."),
            tr("The first point of every region has no reachability distance, its cl_reach_m field is empty."),
            tr(
                "Xi extraction can return nested clusters, shown as brackets under the reachability plot. As in "
                "scikit-learn, only the innermost clusters get a number. A point that lies inside an enclosing cluster "
                "but in none of its sub-clusters counts as noise. The cl_reason field explains the class of every point."
            ),
        ]
        report = self.finish_report(
            params,
            context,
            tr("OPTICS · ordering and reachability clustering"),
            metrics,
            tables,
            notes,
            settings,
            mapping,
            aliases,
            [(tr("Reachability plot"), reach_html)],
            reach_script,
            hull_specs,
        )
        feedback.pushInfo(tr("{0} clusters, {1} noise points.").format(k, noise))
        outputs = {"OUTPUT": destination, "REPORT": report}
        if hulls:
            outputs["HULLS"] = hulls
        return outputs


# --------------------------------------------------------------------------- sensitivity
class SensitivityTool(ClusterTool):
    roles = {"cl_ref": "cluster", "cl_stable": "stable"}

    def name(self):
        return "cluster_sensitivity"

    def displayName(self):
        return tr("Clustering parameter sensitivity")

    def shortHelpString(self):
        return help_html(
            tr(
                "Runs HDBSCAN or OPTICS over a grid of parameter values and shows how the number of clusters, the "
                "noise share and the agreement with a reference setting change. Clusters that persist across "
                "settings are the ones worth interpreting."
            ),
            [
                tr("Choose the point layer and the method."),
                tr(
                    "Leave the value lists empty for an automatic grid around the automatic setting, or give your own "
                    "values separated by spaces."
                ),
                tr("The reference setting is the automatic one. It is marked with a star in the report."),
                tr("On the map, cl_stable shows for every point how consistently its cluster mates stay together."),
            ],
            tr(
                "cl_ref is the reference clustering, cl_clustered the share of runs in which the point is not noise, "
                "cl_stable the mean overlap (Jaccard) of its reference cluster across the runs."
            ),
        )

    def initAlgorithm(self, config=None):
        self.source("INPUT", tr("Input layer (points or polygons)"))
        self.options("METHOD", tr("Method"), ["HDBSCAN", "OPTICS (Xi)"])
        self.add(
            QgsProcessingParameterString(
                "SIZES", tr("HDBSCAN minimum cluster sizes (empty = automatic grid)"), optional=True
            ),
            hint=tr(
                "For example 5 10 15 20 30. The automatic grid is 0.5, 0.75, 1, 1.5, 2 and 3 times the "
                "automatic value."
            ),
        )
        self.add(
            QgsProcessingParameterString("SAMPLES", tr("Minimum samples (empty = automatic grid)"), optional=True),
            hint=tr(
                "For HDBSCAN the automatic grid equals the cluster sizes. For OPTICS it is 0.5 to 3 times "
                "the automatic value."
            ),
        )
        self.add(QgsProcessingParameterString("XIS", tr("OPTICS Xi values"), "0.01 0.03 0.05 0.1 0.2", optional=True))
        self.coordinate_parameters()
        self.add(QgsProcessingParameterFeatureSink("OUTPUT", tr("Output layer"), QgsProcessing.SourceType.TypeVector))
        self.add(
            QgsProcessingParameterFileDestination(
                "REPORT", tr("HTML report"), fileFilter="HTML (*.html)", defaultValue=QgsProcessing.TEMPORARY_OUTPUT
            )
        )

    def processAlgorithm(self, params, context, feedback):
        try:
            return self.cluster(params, context, feedback)
        except Cancelled:
            raise QgsProcessingException(tr("The run was cancelled."))
        except ModelError as ex:
            raise QgsProcessingException(str(ex)) from ex

    @staticmethod
    def grid(base, n):
        return sorted({int(min(max(2, round(base * f)), n)) for f in (0.5, 0.75, 1, 1.5, 2, 3)})

    def cluster(self, params, context, feedback):
        stamp = run_stamp()
        source, sample, reader, spherical, _, _ = self.read_points(params, context, feedback)
        n = len(sample.rows)
        method = ["hdbscan", "optics"][self.parameterAsEnum(params, "METHOD", context)]
        base = auto_min_size(n)
        distance = Distances(sample.coords, spherical)
        sizes_text = self.parameterAsString(params, "SIZES", context)
        samples_text = self.parameterAsString(params, "SAMPLES", context)
        if method == "hdbscan":
            columns_values = parse_numbers(sizes_text) if sizes_text.strip() else self.grid(base, n)
            rows_values = parse_numbers(samples_text) if samples_text.strip() else list(columns_values)
            columns_values = sorted(set(columns_values) | {base})
            rows_values = sorted(set(rows_values) | {base})
            column_title, row_title = tr("Minimum cluster size"), tr("Minimum samples")
        else:
            rows_values = parse_numbers(samples_text) if samples_text.strip() else self.grid(base, n)
            rows_values = sorted(set(rows_values) | {base})
            xi_text = self.parameterAsString(params, "XIS", context) or "0.05"
            columns_values = sorted(set(parse_numbers(xi_text, integer=False)) | {0.05})
            column_title, row_title = "Xi", tr("Minimum samples")
        if any(v < 1 for v in rows_values) or (method == "hdbscan" and any(v < 2 for v in columns_values)):
            raise ModelError(tr("Cluster sizes must be at least 2 and minimum samples at least 1."))
        if method == "optics" and any(not 0 < v < 1 for v in columns_values):
            raise ModelError(tr("Xi values must lie between 0 and 1."))
        runs = len(rows_values) * len(columns_values)
        advise(feedback, method, n, len(rows_values))
        if runs > 400:
            raise ModelError(tr("The grid has {0} settings. Use at most 400.").format(runs))
        shape = (len(rows_values), len(columns_values))
        count, noise_share, ari, stable_mean, strength = (np.full(shape, np.nan) for _ in range(5))
        all_labels = {}
        done = 0
        for i, ms in enumerate(rows_values):
            ms = int(min(ms, n))
            if method == "hdbscan":
                core = core_distances(distance, ms)
                edges = mutual_reachability_mst(distance, core, feedback)
            else:
                ordering, reach, predecessor, core = optics_order(distance, ms, feedback)
            for j, value in enumerate(columns_values):
                if method == "hdbscan":
                    tree, _, _, selected, labels = hdbscan_from_mst(edges, n, int(min(value, n)))
                    probabilities = membership(tree, labels, selected)
                    strength[i, j] = probabilities[labels >= 0].mean() if (labels >= 0).any() else np.nan
                else:
                    labels = xi_labels(ordering, xi_clusters(reach, predecessor, ordering, value, ms, ms))
                all_labels[(i, j)] = labels
                count[i, j] = labels.max() + 1 if (labels >= 0).any() else 0
                noise_share[i, j] = 100 * (labels < 0).mean()
                done += 1
                progress(feedback, 5 + 80 * done / runs)
        reference_index = (rows_values.index(base), columns_values.index(base if method == "hdbscan" else 0.05))
        reference = all_labels[reference_index]
        jaccards = []
        for key, labels in all_labels.items():
            ari[key] = adjusted_rand(reference, labels)
            overlap = co_membership(reference, labels)
            jaccards.append(overlap)
            stable_mean[key] = np.nanmean(overlap) if np.isfinite(overlap).any() else np.nan
        clustered_share = np.mean([labels >= 0 for labels in all_labels.values()], axis=0)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stable = np.nanmean(np.vstack(jaccards), axis=0) if (reference >= 0).any() else np.full(n, np.nan)
        numbers, _ = to_numbers(reference)
        progress(feedback, 88, tr("Writing output layers and report."))
        columns = {"cl_ref": numbers.astype(float), "cl_clustered": clustered_share, "cl_stable": stable}
        roles = {"cl_ref": "cl_ref", "cl_clustered": "cl_clustered", "cl_stable": "cl_stable"}
        aliases = {
            "cl_ref": tr("Cluster in the reference setting (-1 = noise)"),
            "cl_clustered": tr("Share of runs in which the point is clustered"),
            "cl_stable": tr("Stability of the reference cluster (mean Jaccard overlap)"),
        }
        method_label = "HDBSCAN" if method == "hdbscan" else "OPTICS"
        layer_name = f"{method_label} · {tr('sensitivity')} · {stamp}"
        destination, mapping = self.write_points(
            params,
            context,
            source,
            sample,
            columns,
            roles,
            aliases,
            feedback,
            layer_name,
            "stable",
            values=stable,
            integers={"cl_ref"},
        )
        fmt_value = lambda v: f"{v:g}"
        tables_spec = [
            (tr("Number of clusters"), count, False, "{:.0f}"),
            (tr("Noise share (%)"), noise_share, True, "{:.1f}"),
            (tr("Agreement with the reference (ARI)"), ari, False, "{:.2f}"),
            (tr("Mean stability of reference clusters"), stable_mean, False, "{:.2f}"),
        ]
        if method == "hdbscan":
            tables_spec.append((tr("Mean membership strength"), strength, False, "{:.2f}"))
        heat_html, heat_script = charts.heatmaps(
            tables_spec, row_title, column_title, rows_values, [fmt_value(v) for v in columns_values], reference_index
        )
        ref_k = int(reference.max() + 1) if (reference >= 0).any() else 0
        metrics = {
            tr("Points used"): n,
            tr("Settings tested"): runs,
            tr("Clusters in the reference setting"): ref_k,
            tr("Range of the number of clusters"): f"{int(np.nanmin(count))} – {int(np.nanmax(count))}",
            tr("Median agreement with the reference (ARI)"): rounded(np.nanmedian(ari), 3),
            tr("Points clustered in every run"): int((clustered_share == 1).sum()),
            tr("Points that are noise in every run"): int((clustered_share == 0).sum()),
        }
        per_cluster = []
        for number in range(1, int(numbers.max()) + 1 if (numbers > 0).any() else 1):
            mask = numbers == number
            per_cluster.append(
                [
                    number,
                    int(mask.sum()),
                    rounded(np.nanmean(stable[mask]), 3),
                    rounded(np.mean(clustered_share[mask]), 3),
                ]
            )
        tables = {
            tr("Reference clusters"): (
                [tr("Cluster"), tr("Points"), tr("Mean stability (Jaccard)"), tr("Mean share of runs clustered")],
                per_cluster,
            )
        }
        settings = {
            **self.base_settings(
                source,
                sample,
                reader,
                spherical,
                tr("Point on surface") if self.parameterAsEnum(params, "REPRESENTATIVE", context) else tr("Centroid"),
            ),
            tr("Method"): method_label,
            row_title: ", ".join(map(str, rows_values)),
            column_title: ", ".join(fmt_value(v) for v in columns_values),
            tr("Reference setting"): f"{row_title} {rows_values[reference_index[0]]}, "
            f"{column_title} {fmt_value(columns_values[reference_index[1]])}",
            tr("Run started (local time)"): stamp,
            tr("Output layer name"): layer_name,
        }
        notes = [
            tr(
                "The reference setting is the automatic one: minimum cluster size and minimum samples of 1% of the "
                "points, at least 5 (OPTICS: Xi 0.05)."
            ),
            tr(
                "The adjusted Rand index (ARI) compares every run with the reference. Noise counts as one group. 1 "
                "means identical partitions, values near 0 mean agreement no better than chance."
            ),
            tr(
                "Stability of a reference cluster is the Jaccard overlap between its members and the cluster that holds "
                "each member in another run, averaged over the runs. Becoming noise counts as 0."
            ),
            tr(
                "A robust cluster keeps a high stability over a broad range of settings. Clusters that appear only in "
                "a narrow band of settings should not be interpreted on their own."
            ),
        ]
        report = self.finish_report(
            params,
            context,
            tr("Clustering parameter sensitivity"),
            metrics,
            tables,
            notes,
            settings,
            mapping,
            aliases,
            [(tr("Results by setting"), heat_html)],
            heat_script,
        )
        return {"OUTPUT": destination, "REPORT": report}
