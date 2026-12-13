"""QGIS interface for spatial autocorrelation and spatial weights."""

from types import SimpleNamespace
import csv
import numpy as np
from scipy import sparse
from qgis.PyQt.QtGui import QColor
from qgis.core import (
    QgsProcessing,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterCrs,
    QgsProcessingParameterFileDestination,
    QgsSymbol,
    QgsCategorizedSymbolRenderer,
    QgsRendererCategory,
)
from .processing_provider import Tool, guide_url, help_html, run_stamp, yes_no
from .i18n import tr
from .point_tools import chart
from .geo import CoordinateReader, read_sample, contiguity, MapOutput, make_report, write_text
from .core import ModelError, adjusted_p, check, progress
from . import autocorrelation as ac


def mode_names():
    return [
        tr("Queen (edges and corners)"),
        tr("Rook (shared edges)"),
        tr("K nearest neighbours"),
        tr("Fixed distance band"),
        tr("Inverse distance within band"),
    ]


class LocalStyle(MapOutput):
    def __init__(self, name, field, aliases, categories):
        super().__init__(name, field, aliases, np.array([]), False, False)
        self.categories = categories

    def apply(self, layer):
        super().apply(layer)
        if layer is None or not layer.isSpatial():
            return False
        base = QgsSymbol.defaultSymbol(layer.geometryType())
        cats = []
        for value, label, color in self.categories:
            sym = base.clone()
            sym.setColor(QColor(color))
            cats.append(QgsRendererCategory(value, sym, label))
        sym = base.clone()
        sym.setColor(QColor("#d4d4d4"))
        cats.append(QgsRendererCategory(None, sym, tr("No result")))
        layer.setRenderer(QgsCategorizedSymbolRenderer(self.field, cats))
        layer.triggerRepaint()
        return True


def scatter(z, lag):
    n = len(z)
    a = max(1.0, np.max(np.abs(z)))
    b = max(1.0, np.max(np.abs(lag)))
    X = lambda v: 380 + 320 * v / a
    Y = lambda v: 160 - 125 * v / b
    out = [
        '<svg viewBox="0 0 760 330" role="img" aria-label="Moran scatterplot"><path d="M60 160H700 M380 35V285" stroke="#8a9898" stroke-dasharray="4 3"/>'
    ]
    for i in np.linspace(0, n - 1, min(n, 2500)).astype(int):
        out.append(
            f'<circle cx="{X(z[i]):.2f}" cy="{Y(lag[i]):.2f}" r="2.6" fill="#087b5c" opacity=".65"><title>z={z[i]:.4g}; Wz={lag[i]:.4g}</title></circle>'
        )
    slope = float(z @ lag / (z @ z))
    edge = min(a, b / max(abs(slope), 1e-12))
    out.append(f'<path d="M{X(-edge)} {Y(-edge*slope)} L{X(edge)} {Y(edge*slope)}" stroke="#b18a46" stroke-width="2"/>')
    out.append(
        '<text x="380" y="315" text-anchor="middle">z</text><text x="20" y="160">Wz</text><text x="670" y="25">HH</text><text x="70" y="25">LH</text><text x="70" y="300">LL</text><text x="670" y="300">HL</text></svg>'
    )
    return "".join(out)


class AutocorrTool(Tool):
    kind = "moran"

    def name(self):
        return {
            "moran": "global_moran",
            "geary": "global_geary",
            "local": "local_moran",
            "gi": "getis_ord_gi_star",
            "weights": "spatial_weights",
        }[self.kind]

    def displayName(self):
        return {
            "moran": tr("Global Moran's I"),
            "geary": tr("Global Geary's C"),
            "local": tr("Anselin Local Moran's I (LISA)"),
            "gi": tr("Getis–Ord Gi* (Hot spot analysis)"),
            "weights": tr("Spatial weights / neighbour diagnostics"),
        }[self.kind]

    def group(self):
        return tr("Spatial autocorrelation")

    def groupId(self):
        return "autocorrelation"

    def createInstance(self):
        return type(self)()

    def helpUrl(self):
        return guide_url("autocorrelation")

    def shortHelpString(self):
        desc = {
            "moran": tr("Global similarity of neighbouring attribute values."),
            "geary": tr("Global squared differences between neighbours; C < 1 suggests positive autocorrelation."),
            "local": tr("Identifies HH/LL clusters and HL/LH outliers using conditional permutations."),
            "gi": tr("Identifies concentrations of high and low values using analytical z-scores with self included."),
            "weights": tr("Inspects neighbour counts and exports directed links and weights."),
        }[self.kind]
        return help_html(
            desc,
            [
                tr("Select a point or polygon layer and a numeric field (except weights diagnostics)."),
                tr("Choose a meaningful neighbourhood and standardisation. Queen/Rook require polygons."),
                tr("For local inference consider FDR and the number of tests."),
            ],
            tr("Styled output layer and HTML report."),
        )

    def initAlgorithm(self, config=None):
        self.add(
            QgsProcessingParameterFeatureSource(
                "INPUT",
                tr("Input layer"),
                [QgsProcessing.SourceType.TypeVectorPoint, QgsProcessing.SourceType.TypeVectorPolygon],
            )
        )
        if self.kind != "weights":
            self.field("FIELD", tr("Numeric analysis field"), "INPUT")
        self.options("WEIGHTS", tr("Spatial relationships"), mode_names(), default=2)
        self.num("K", tr("Number of neighbours (KNN)"), 8, 1, 1000, integer=True)
        self.num("BAND", tr("Distance band (m; 0 = automatic)"), 0, 0)
        self.add(
            QgsProcessingParameterCrs("CRS", tr("Projected analysis CRS (distance weights)"), optional=True),
            advanced=True,
        )
        self.boolean("SYMMETRIC", tr("Symmetrise KNN (union)"), True, advanced=True)
        self.boolean("ROW", tr("Row standardisation"), True, advanced=True)
        if self.kind in ("moran", "geary", "local"):
            self.num("SIM", tr("Permutations"), 999, 19, 9999, integer=True, advanced=True)
            self.num("SEED", tr("Random seed"), 42, 0, 2147483647, integer=True, advanced=True)
        if self.kind in ("local", "gi"):
            # GeoDa maps local Moran without FDR by default, Gi* keeps FDR on.
            self.boolean("FDR", tr("Benjamini–Hochberg FDR correction"), self.kind != "local")
            if self.kind == "local":
                self.options("ALPHA", tr("Significance level"), ["0.05", "0.01", "0.10", "0.001"])
        if self.kind == "gi":
            self.num(
                "SELF",
                tr("Self-weight (0 = automatic)"),
                0,
                0,
                100000,
                advanced=True,
                hint=tr("For inverse distance use a weight with compatible units (1/m)."),
            )
        self.sink("OUTPUT", tr("Output layer"))
        self.add(
            QgsProcessingParameterFileDestination(
                "MATRIX",
                tr("Spatial weights CSV (optional)"),
                fileFilter="CSV (*.csv)",
                optional=True,
                createByDefault=False,
            )
        )
        self.add(
            QgsProcessingParameterFileDestination(
                "REPORT", tr("HTML report"), fileFilter="HTML (*.html)", defaultValue=QgsProcessing.TEMPORARY_OUTPUT
            )
        )

    def processAlgorithm(self, p, c, f):
        return self.translate_errors(lambda: self.execute_tool(p, c, f))

    def execute_tool(self, p, c, f):
        src = self.parameterAsSource(p, "INPUT", c)
        mode = self.parameterAsEnum(p, "WEIGHTS", c)
        kind = self.kind
        if not src:
            raise ModelError(tr("Choose a layer."))
        field = self.parameterAsString(p, "FIELD", c) if kind != "weights" else ""
        if kind != "weights" and (not field or field.casefold() in ("fid", "ogc_fid", "objectid")):
            raise ModelError(tr("Choose a numeric attribute other than the identifier."))
        reader = CoordinateReader(src, c, self.parameterAsCrs(p, "CRS", c), False, False) if mode >= 2 else None
        s = read_sample(src, [field] if field else [], f, reader=reader)
        n = len(s.rows)
        if n < 3:
            raise ModelError(tr("At least 3 valid observations are required."))
        band = self.parameterAsDouble(p, "BAND", c)
        k = self.parameterAsInt(p, "K", c)
        try:
            if mode < 2:
                raw = contiguity(src, s, mode == 1, f)
                raw.data[:] = 1.0
            else:
                if mode >= 3 and band == 0:
                    from scipy.spatial import cKDTree

                    band = float(np.nextafter(cKDTree(s.coords).query(s.coords, k=2)[0][:, 1].max(), np.inf))
                raw = ac.distance_weights(
                    s.coords,
                    ["queen", "rook", "knn", "band", "inverse"][mode],
                    k,
                    band,
                    self.parameterAsBool(p, "SYMMETRIC", c),
                )
        except ValueError as ex:
            raise ModelError(tr("Invalid weights configuration: ") + str(ex)) from ex
        degree = np.diff(raw.indptr)
        islands = int(np.sum(degree == 0))
        row = self.parameterAsBool(p, "ROW", c)
        if islands and kind not in ("weights", "local"):
            raise ModelError(
                tr(
                    "There are {0} isolated features. Choose another neighbourhood or inspect spatial weights first."
                ).format(islands)
            )
        if kind == "gi":
            raw = raw.copy()
            self_weight = self.parameterAsDouble(p, "SELF", c)
            # Inverse-distance default: use median positive inverse-distance weight rather than 1/m arbitrarily.
            if self_weight == 0:
                self_weight = float(np.median(raw.data)) if mode == 4 else 1.0
            raw = (
                raw
                - sparse.diags(raw.diagonal())
                + sparse.diags(np.broadcast_to(self_weight, raw.shape[0]).astype(float))
            ).tocsr()
            raw.eliminate_zeros()
        w = ac.standardize(raw) if row else raw
        w.sort_indices()
        from scipy.sparse.csgraph import connected_components

        components = connected_components(w, directed=False, return_labels=False)
        metrics = {
            tr("Valid observations"): n,
            tr("Excluded observations"): s.skipped,
            tr("Isolated features"): islands,
            tr("Weakly connected components"): components,
            tr("Mean neighbours (excl. self)"): degree.mean(),
            tr("Min neighbours"): int(degree.min()),
            tr("Max neighbours"): int(degree.max()),
            "S0": float(w.sum()),
        }
        settings = {
            tr("Analysis field"): field,
            tr("Neighbourhood"): mode_names()[mode],
            tr("Row standardisation"): tr("Yes") if row else tr("No"),
            tr("Run started (local time)"): run_stamp(),
        }
        if reader:
            settings[tr("Analysis CRS")] = reader.crs.authid() or reader.crs.description()
        if mode == 2:
            settings.update({"K": k, tr("Symmetric KNN"): yes_no(self.parameterAsBool(p, "SYMMETRIC", c))})
        if mode >= 3:
            settings[tr("Distance band (m)")] = band
        notes = [
            tr(
                "Neighbourhood choice affects results. Missing values are excluded before weights are constructed; their output attributes are NULL."
            ),
            tr(
                "Distance weights use planar distances between point locations or polygon centroids. Results describe spatial association, not causation."
            ),
        ]
        columns = {"nbr_count": degree}
        aliases = {"nbr_count": tr("Neighbour count (excluding self)")}
        sections = []
        tables = {}
        categories = None
        stylefield = "nbr_count"
        diverging = False
        if kind != "weights":
            x = s.values[:, 0]
            z = (x - x.mean()) / x.std() if x.std() > 0 else None
            if z is None:
                raise ModelError(tr("The analysis field is constant."))
            if kind in ("moran", "geary", "local"):
                m = self.parameterAsInt(p, "SIM", c)
                seed = self.parameterAsInt(p, "SEED", c)
                settings.update({tr("Permutations"): m, tr("Random seed"): seed})
            try:
                if kind in ("moran", "geary"):

                    def cb(i):
                        check(f)
                        progress(f, 80 * i / m)

                    r = ac.global_test(x, w, kind, m, seed, cb)
                    sims = r["sims"]
                    metrics.update(
                        {
                            ("Moran I" if kind == "moran" else "Geary C"): r["statistic"],
                            tr("Expected value"): r["expected"],
                            tr("Variance under randomisation"): r["variance"],
                            tr("z-score (randomisation)"): r["z_rand"],
                            tr("p-value (analytical, two-sided)"): r["p_rand"],
                            tr("Permutation mean"): sims.mean(),
                            tr("z-score (permutation)"): r["z_sim"],
                            tr("Pseudo p-value (permutation, folded, one-sided)"): r["p_sim"],
                        }
                    )
                    lag = w @ z
                    columns.update({"std_value": z, "spatial_lag": lag})
                    aliases.update(
                        {"std_value": tr("Standardised value"), "spatial_lag": tr("Spatial lag of standardised value")}
                    )
                    stylefield = "spatial_lag"
                    diverging = True
                    if kind == "moran":
                        sections.append((tr("Moran scatterplot"), scatter(z, lag)))
                    counts, edges = np.histogram(sims, bins=25)
                    sections.append(
                        (
                            tr("Permutation distribution"),
                            chart(
                                (edges[:-1] + edges[1:]) / 2,
                                [(tr("Frequency"), counts, "#087b5c")],
                                tr("Statistic"),
                                tr("Frequency"),
                            ),
                        )
                    )
                    notes.append(
                        tr(
                            "Two kinds of inference are reported, as in GeoDa and PySAL esda. The analytical z-score uses the moments under the randomisation assumption and gives a two-sided normal p-value. The permutation pseudo p-value is folded and one-sided, exactly like the pseudo p-value of the local Moran I, so it is at most about 0.5. When the two disagree, prefer the permutation result for skewed data and small samples."
                        )
                    )
                elif kind == "local":

                    def cb(i):
                        check(f)
                        progress(f, 85 * i / n)

                    obs, e, pval, z, lag, q = ac.local_moran(x, w, m, seed, cb)
                    adj = adjusted_p(pval)
                    use = self.parameterAsBool(p, "FDR", c)
                    alpha = [0.05, 0.01, 0.10, 0.001][self.parameterAsEnum(p, "ALPHA", c)]
                    prob = adj if use else pval
                    cls = np.where(degree == 0, 5, np.where(prob <= alpha, q, 0))
                    columns.update(
                        {
                            "local_i": obs,
                            "expected_i": e,
                            "p_raw": pval,
                            "p_fdr": adj,
                            "std_value": z,
                            "spatial_lag": lag,
                            "lisa_class": cls,
                        }
                    )
                    stylefield = "lisa_class"
                    categories = [
                        (0, tr("Not significant"), "#eeeeee"),
                        (1, tr("High-High"), "#ff0000"),
                        (2, tr("Low-Low"), "#0000ff"),
                        (3, tr("Low-High"), "#a7adf9"),
                        (4, tr("High-Low"), "#f4ada8"),
                        (5, tr("Neighbourless"), "#6b6b6b"),
                    ]
                    sections.append((tr("Moran scatterplot"), scatter(z, lag)))
                    settings.update({tr("Benjamini–Hochberg FDR correction"): yes_no(use), "α": alpha})
                    notes.append(
                        tr(
                            "Calculated as in GeoDa and PySAL esda. Values are standardised with the sample variance, conditional permutations keep each focal value fixed and draw the other values without replacement, and the pseudo p-value is folded and one-sided, (M+1)/(R+1). Cluster codes and colours follow GeoDa. Results differ from GeoDa only by random permutation error."
                        )
                    )
                else:
                    zscore, pval = ac.gi_star(x, w)
                    adj = adjusted_p(pval)
                    use = self.parameterAsBool(p, "FDR", c)
                    prob = adj if use else pval
                    level = np.select([prob <= 0.01, prob <= 0.05, prob <= 0.10], [3, 2, 1], 0)
                    cls = np.where(np.isfinite(zscore), np.sign(np.nan_to_num(zscore)) * level, np.nan)
                    columns.update({"gi_z": zscore, "p_raw": pval, "p_fdr": adj, "gi_bin": cls})
                    stylefield = "gi_bin"
                    categories = [
                        (-3, tr("Cold spot 99%"), "#2166ac"),
                        (-2, tr("Cold spot 95%"), "#67a9cf"),
                        (-1, tr("Cold spot 90%"), "#d1e5f0"),
                        (0, tr("Not significant"), "#dedede"),
                        (1, tr("Hot spot 90%"), "#fddbc7"),
                        (2, tr("Hot spot 95%"), "#ef8a62"),
                        (3, tr("Hot spot 99%"), "#b2182b"),
                    ]
                    settings.update(
                        {tr("Benjamini–Hochberg FDR correction"): yes_no(use), tr("Self-weight"): self_weight}
                    )
                    metrics[tr("Undefined z-scores")] = int(np.sum(~np.isfinite(zscore)))
                    notes.append(
                        tr(
                            "Analytical normal approximation; Gi* includes the focal feature. For inverse distance, default self-weight equals median link weight."
                        )
                    )
            except ValueError as ex:
                raise ModelError(tr("Cannot calculate statistic: ") + str(ex)) from ex
            if categories:
                tables[tr("Class counts")] = (
                    [tr("Class"), tr("Count")],
                    [(label, int(np.sum(cls == value))) for value, label, _ in categories],
                )
                notes.append(
                    tr(
                        "FDR uses Benjamini–Hochberg adjusted p-values across all finite local tests. It is not an exact reproduction of Esri’s FDR procedure. Low permutation counts limit p-value resolution and may prevent BH significance."
                    )
                )
        aliases.update(
            {
                key: label
                for key, label in {
                    "local_i": tr("Local Moran I"),
                    "expected_i": tr("Conditional expectation"),
                    "p_raw": tr("Pseudo p-value (folded, one-sided)") if kind == "local" else tr("Raw two-sided p"),
                    "p_fdr": tr("BH-adjusted p"),
                    "std_value": tr("Standardised value"),
                    "spatial_lag": tr("Spatial lag of z"),
                    "lisa_class": tr(
                        "LISA cluster: 0 not significant, 1 High-High, 2 Low-Low, 3 Low-High, 4 High-Low, 5 neighbourless"
                    ),
                    "gi_z": tr("Gi* analytical z-score"),
                    "gi_bin": tr("Gi* class: −3 to +3"),
                }.items()
                if key in columns
            }
        )
        name = self.displayName() + " · " + (field + " · " if field else "") + run_stamp()
        output, mapping = self.make_sink(p, "OUTPUT", c, src, s, columns, f, aliases, "none", name)
        vals = np.asarray(columns[stylefield])
        mapped_aliases = {mapping[a]: b for a, b in aliases.items()}
        style = (
            LocalStyle(name, mapping[stylefield], mapped_aliases, categories)
            if categories
            else MapOutput(name, mapping[stylefield], mapped_aliases, vals[np.isfinite(vals)], diverging, False)
        )
        self.result_maps[-1] = (output, style)
        result = {"OUTPUT": output}
        path = self.parameterAsFileOutput(p, "MATRIX", c)
        if path:
            ids = [s.features[i].id() for i in s.rows]
            with open(path, "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["from_fid", "to_fid", "weight"])
                for i in range(n):
                    if i % 64 == 0:
                        check(f)
                    a, b = w.indptr[i : i + 2]
                    writer.writerows((ids[i], ids[j], v) for j, v in zip(w.indices[a:b], w.data[a:b]))
            result["MATRIX"] = path
        report = self.parameterAsFileOutput(p, "REPORT", c)
        write_text(
            report,
            make_report(
                self.displayName(),
                SimpleNamespace(metrics=metrics, tables=tables, notes=notes),
                self.with_selection(settings),
                mapping,
                aliases,
                [],
                sections,
            ),
        )
        result["REPORT"] = report
        progress(f, 100)
        return result


class GlobalMoranTool(AutocorrTool):
    kind = "moran"


class GlobalGearyTool(AutocorrTool):
    kind = "geary"


class LocalMoranTool(AutocorrTool):
    kind = "local"


class GiStarTool(AutocorrTool):
    kind = "gi"


class WeightsTool(AutocorrTool):
    kind = "weights"
