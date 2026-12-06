"""Processing tool for spatially constrained multivariate clustering (SKATER)."""

import numpy as np
from qgis.core import (
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterCrs,
    QgsProcessingParameterFeatureSource,
    QgsWkbTypes,
)

from . import charts
from . import regionalization as rg
from .autocorrelation import distance_weights
from .cluster_tools import ClusterTool, rounded, significant
from .core import ModelError, progress
from .geo import CoordinateReader, contiguity, read_sample
from .i18n import tr
from .point_tools import chart
from .processing_provider import guide_url, help_html, run_stamp


def neighbourhood_names():
    return [
        tr("Automatic: Queen for polygons, K nearest neighbours for points"),
        tr("Queen (shared edges or corners, polygons)"),
        tr("Rook (shared edges, polygons)"),
        tr("K nearest neighbours"),
        tr("Fixed distance band"),
    ]


class ScmcTool(ClusterTool):
    """Clusters features by their attributes so that every cluster is a connected group of neighbours."""

    roles = {"cl_cluster": "cluster", "cl_prob": "member"}

    def name(self):
        return "scmc"

    def displayName(self):
        return tr("SCMC · spatially constrained multivariate clustering")

    def helpUrl(self):
        return guide_url("scmc")

    def shortHelpString(self):
        return help_html(
            tr(
                "Groups features with similar attribute values into clusters that are connected in space "
                "(regionalisation with the SKATER method, as in ArcGIS Pro)."
            ),
            [
                tr("Choose a polygon or point layer and the numeric fields that describe the features."),
                tr(
                    "Choose who counts as a neighbour. Polygons usually use Queen contiguity, points K nearest "
                    "neighbours."
                ),
                tr(
                    "Leave the number of clusters at 0 to let the pseudo-F statistic choose it, or enter the number "
                    "you need. A minimum cluster size prevents very small clusters."
                ),
                tr("Optionally set permutations to measure how stable the membership of each feature is."),
            ],
            tr("Layer with the cluster of every feature, automatic colours, HTML report with box plots."),
        )

    def initAlgorithm(self, config=None):
        self.add(
            QgsProcessingParameterFeatureSource(
                "INPUT",
                tr("Input layer (polygons or points)"),
                [QgsProcessing.SourceType.TypeVectorPolygon, QgsProcessing.SourceType.TypeVectorPoint],
            )
        )
        self.field(
            "FIELDS",
            tr("Analysis fields"),
            "INPUT",
            multiple=True,
            hint=tr(
                "Numeric fields that describe the features. They are standardised (z-scores), so every field counts "
                "equally whatever its unit."
            ),
        )
        self.num(
            "CLUSTERS",
            tr("Number of clusters (0 = automatic)"),
            0,
            0,
            1000,
            integer=True,
            hint=tr(
                "With 0 the tool tries 2 to 30 clusters and keeps the number with the largest pseudo-F statistic, "
                "the best ratio of separation between clusters to similarity within them."
            ),
        )
        self.options(
            "NEIGHBOURS",
            tr("Spatial constraint (who is a neighbour)"),
            neighbourhood_names(),
            hint=tr(
                "Only neighbours can end up in the same cluster, so each cluster is a connected area. Queen: "
                "polygons sharing an edge or a corner. Rook: only a shared edge. K nearest neighbours and the "
                "distance band use the centroids."
            ),
        )
        self.num("K", tr("Number of neighbours (KNN)"), 8, 1, 1000, integer=True)
        self.num("BAND", tr("Distance band (m; 0 = automatic)"), 0, 0)
        self.num(
            "MIN_SIZE",
            tr("Minimum cluster size (features)"),
            1,
            1,
            1000000,
            integer=True,
            hint=tr("No cluster may have fewer features. 1 means no limit, as in ArcGIS Pro."),
        )
        self.num(
            "MAX_AUTO",
            tr("Largest number of clusters tried automatically"),
            30,
            2,
            200,
            integer=True,
            advanced=True,
        )
        self.num(
            "PERMUTATIONS",
            tr("Permutations for membership probability (0 = off)"),
            0,
            0,
            999,
            integer=True,
            advanced=True,
            hint=tr(
                "Repeats the clustering on random spanning trees of the same neighbourhood. The membership "
                "probability is the share of runs in which a feature stays with the core of its cluster. "
                "99 runs are usually enough. Larger values take longer."
            ),
        )
        self.num("SEED", tr("Random seed"), 42, 0, 2147483647, integer=True, advanced=True)
        self.add(
            QgsProcessingParameterCrs(
                "CRS", tr("Analysis CRS for distances (empty: layer or project CRS)"), optional=True
            ),
            True,
            tr("Used for K nearest neighbours and the distance band. Empty: the CRS of the layer or the project."),
        )
        self.options(
            "STYLE",
            tr("Map styling"),
            [tr("Clusters"), tr("Clusters, faded where membership is uncertain (needs permutations)")],
            advanced=True,
        )
        self.output_parameters(hulls=False)

    def processAlgorithm(self, params, context, feedback):
        try:
            return self.regions(params, context, feedback)
        except ModelError as ex:
            raise QgsProcessingException(str(ex)) from ex

    def weights(self, params, context, feedback, source, polygons):
        mode = self.parameterAsEnum(params, "NEIGHBOURS", context)
        if mode == 0:
            mode = 1 if polygons else 3
        if mode in (1, 2) and not polygons:
            raise ModelError(
                tr("Queen and Rook contiguity need a polygon layer. For points choose K nearest neighbours.")
            )
        reader = None
        if mode >= 3:
            reader = CoordinateReader(source, context, self.parameterAsCrs(params, "CRS", context), False, False)
        return mode, reader

    def regions(self, params, context, feedback):
        stamp = run_stamp()
        source = self.parameterAsSource(params, "INPUT", context)
        if source is None:
            raise ModelError(tr("Choose a valid input layer."))
        names = self.parameterAsStrings(params, "FIELDS", context)
        names = [n for n in names if n.casefold() not in ("fid", "ogc_fid", "objectid")]
        if not names:
            raise ModelError(tr("Choose at least one numeric analysis field other than the identifier."))
        polygons = QgsWkbTypes.geometryType(source.wkbType()) == QgsWkbTypes.GeometryType.PolygonGeometry
        mode, reader = self.weights(params, context, feedback, source, polygons)
        sample = read_sample(source, names, feedback, reader=reader)
        n = len(sample.rows)
        if n < 3:
            raise ModelError(tr("Clustering needs at least 3 features."))
        if sample.skipped:
            feedback.pushInfo(
                tr(
                    "Features with a missing value or geometry: {0}. They are kept in the output without a cluster."
                ).format(sample.skipped)
            )
        k_given = self.parameterAsInt(params, "CLUSTERS", context)
        k_value = self.parameterAsInt(params, "K", context)
        band = self.parameterAsDouble(params, "BAND", context)
        min_size = self.parameterAsInt(params, "MIN_SIZE", context)
        max_auto = self.parameterAsInt(params, "MAX_AUTO", context)
        permutations = self.parameterAsInt(params, "PERMUTATIONS", context)
        seed = self.parameterAsInt(params, "SEED", context)
        if k_given and min_size * k_given > n:
            raise ModelError(
                tr("{0} clusters of at least {1} features need more features than the {2} available.").format(
                    k_given, min_size, n
                )
            )
        progress(feedback, 5, tr("Building the neighbourhood graph."))
        try:
            if mode in (1, 2):
                weights = contiguity(source, sample, mode == 2, feedback)
            else:
                if mode == 4 and band == 0:
                    from scipy.spatial import cKDTree

                    band = float(np.nextafter(cKDTree(sample.coords).query(sample.coords, k=2)[0][:, 1].max(), np.inf))
                weights = distance_weights(sample.coords, ["", "", "", "knn", "band"][mode], k_value, band, True)
        except ValueError as ex:
            raise ModelError(tr("Invalid weights configuration: ") + str(ex)) from ex
        if permutations and n * permutations > 2_000_000:
            feedback.pushWarning(
                tr("{0} features and {1} permutations: this can take several minutes.").format(n, permutations)
            )
        progress(feedback, 10, tr("Clustering."))
        result = rg.skater(
            sample.values,
            weights,
            k_given,
            min_size,
            max_auto,
            permutations,
            seed,
            feedback,
            lambda f: feedback.setProgress(10 + 75 * f),
        )
        for note in result.notes:
            feedback.pushWarning(note)
        numbers = result.labels + 1  # 1 is the largest cluster
        k = result.k
        progress(feedback, 88, tr("Writing the output layer and the report."))
        columns = {"cl_cluster": numbers.astype(float)}
        aliases = {"cl_cluster": tr("Cluster (1 = largest)")}
        if result.probability is not None:
            columns["cl_prob"] = result.probability
            aliases["cl_prob"] = tr("Membership probability (0–1)")
        style = "clusters"
        if self.parameterAsEnum(params, "STYLE", context) == 1:
            if result.probability is None:
                feedback.pushWarning(
                    tr("The faded style needs permutations. The clusters are shown with plain colours.")
                )
            else:
                style = "strength"
        layer_name = f"SCMC · {k} {tr('clusters')} · {stamp}"
        destination, mapping = self.write_points(
            params,
            context,
            source,
            sample,
            columns,
            {"cl_cluster": "cluster", "cl_prob": "cl_prob"},
            aliases,
            feedback,
            layer_name,
            style,
            numbers=np.unique(numbers),
            integers={"cl_cluster"},
        )
        # ----------------------------------------------------------- report
        values = sample.values
        total_r2 = 1 - result.ssd[k] / result.total_ss if result.total_ss > 0 else np.nan
        metrics = {
            tr("Features used"): n,
            tr("Clusters"): k,
            tr("Pseudo-F statistic"): rounded(result.pseudo_f.get(k, np.nan), 2),
            tr("Share of variation explained (R²)"): rounded(total_r2, 3),
            tr("Separate parts of the neighbourhood graph"): result.start,
            tr("Neighbour links"): result.edges,
        }
        if result.probability is not None:
            metrics[tr("Mean membership probability")] = rounded(result.probability.mean(), 3)
            metrics[tr("Features with membership probability below 0.5")] = int((result.probability < 0.5).sum())
        settings = {
            tr("Input layer"): source.sourceName(),
            tr("Analysis fields"): ", ".join(names),
            tr("Field standardisation"): tr("z-scores (mean 0, standard deviation 1)"),
            tr("Spatial constraint"): neighbourhood_names()[mode],
            tr("Number of clusters"): (
                str(k_given) if k_given else tr("automatic, largest pseudo-F between 2 and {0}").format(max_auto)
            ),
            tr("Minimum cluster size"): min_size,
            tr("Permutations"): permutations,
            tr("Features with a missing value or geometry"): sample.skipped,
            tr("Run started (local time)"): stamp,
            tr("Output layer name"): layer_name,
        }
        if mode == 3:
            settings[tr("Number of neighbours (KNN)")] = k_value
        if mode == 4:
            settings[tr("Distance band (m)")] = rounded(band, 1)
        if reader is not None:
            settings[tr("Analysis CRS")] = reader.crs.authid() or reader.crs.description()
        if permutations:
            settings[tr("Random seed")] = seed
        cluster_headers = [tr("Cluster"), tr("Features"), tr("Share (%)")]
        if result.probability is not None:
            cluster_headers.append(tr("Mean membership probability"))
        cluster_headers += [tr("Mean · {0}").format(name) for name in names]
        cluster_rows = []
        for number in range(1, k + 1):
            members = numbers == number
            row = [number, int(members.sum()), rounded(100 * members.mean(), 1)]
            if result.probability is not None:
                row.append(rounded(result.probability[members].mean(), 3))
            row += [significant(values[members, v].mean()) for v in range(len(names))]
            cluster_rows.append(row)
        variable_rows = [
            [
                name,
                rounded(result.variable_r2[v], 3),
                significant(values[:, v].mean()),
                significant(values[:, v].std()),
                significant(values[:, v].min()),
                significant(values[:, v].max()),
            ]
            for v, name in enumerate(names)
        ]
        variable_rows.sort(key=lambda r: -(r[1] if r[1] is not None else -1))
        tables = {
            tr("Clusters"): (cluster_headers, cluster_rows),
            tr("Analysis fields, ordered by how well the clusters separate them"): (
                [tr("Field"), "R²", tr("Mean"), tr("Standard deviation"), tr("Minimum"), tr("Maximum")],
                variable_rows,
            ),
        }
        sections = [
            (tr("Values of the analysis fields by cluster"), charts.box_plots(names, values, numbers, range(1, k + 1)))
        ]
        evaluated = sorted(key for key, value in result.pseudo_f.items() if np.isfinite(value))
        if len(evaluated) >= 2:
            sections.append(
                (
                    tr("Pseudo-F statistic by number of clusters"),
                    chart(
                        np.array(evaluated, float),
                        [(tr("Pseudo-F"), np.array([result.pseudo_f[key] for key in evaluated]), "#087b5c")],
                        tr("Number of clusters"),
                        tr("Pseudo-F"),
                        xlabels=[str(key) for key in evaluated],
                    ),
                )
            )
        notes = [
            tr(
                "Method: SKATER (Assunção et al. 2006), the method of the Spatially Constrained Multivariate "
                "Clustering tool of ArcGIS Pro. The fields are standardised, a minimum spanning tree joins the "
                "neighbours with the most similar values, and the tree is cut step by step where the cut reduces the "
                "differences within the clusters the most. Every cluster is therefore a connected group of neighbours."
            ),
            tr(
                "The pseudo-F statistic (Calinski–Harabasz) compares the differences between clusters with those "
                "within them. Higher is better. With an automatic number of clusters the tool keeps the largest value."
            ),
            tr(
                "R² shows how much of the variation of a field the clusters explain (0: none, 1: all). Fields with a "
                "high R² separate the clusters best, fields with a low R² hardly matter for the result."
            ),
            tr("Clusters are numbered by size, 1 is the largest."),
            tr(
                "The result matches the Skater class of PySAL spopt with the same standardised fields, neighbourhood "
                "and minimum size. ArcGIS Pro can differ slightly when it builds its default neighbourhood "
                "differently (trimmed Delaunay triangulation)."
            ),
        ]
        if result.probability is not None:
            notes.append(
                tr(
                    "Membership probability: the clustering was repeated {0} times on random spanning trees of the "
                    "same neighbourhood. The value is the share of runs in which the feature stayed with the core of "
                    "its cluster. Values below 0.5 mark features on the border between clusters."
                ).format(permutations)
            )
        notes += result.notes
        report = self.finish_report(
            params,
            context,
            tr("SCMC · spatially constrained multivariate clustering"),
            metrics,
            tables,
            notes,
            settings,
            mapping,
            aliases,
            sections,
        )
        feedback.pushInfo(tr("{0} clusters.").format(k))
        progress(feedback, 100)
        return {"OUTPUT": destination, "REPORT": report}
