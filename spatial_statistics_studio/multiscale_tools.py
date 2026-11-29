"""Processing interface for multiscale and grid-origin sensitivity."""

from itertools import combinations
from html import escape
import csv
import numpy as np
from qgis.PyQt.QtCore import QMetaType
from qgis.core import (
    QgsProcessing,
    QgsProcessingParameterString,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterCrs,
    QgsProcessingParameterFeatureSink,
    QgsGeometry,
    QgsWkbTypes,
    QgsRuleBasedRenderer,
    QgsFillSymbol,
    QgsPointXY,
)
from .processing_provider import guide_url, help_html, yes_no
from .i18n import tr
from .point_tools import PatternTool, fields_of, feature_to, chart
from .geo import MapOutput
from .core import ModelError, check, progress
from . import multiscale as ms


def display_headers(headers):
    """Readable, translated column titles for the report. The CSV files keep the machine names."""
    names = {
        "run_id": tr("Scenario"),
        "size_m": tr("Cell size (m)"),
        "shift_x": tr("East offset (share of cell size)"),
        "shift_y": tr("North offset (share of cell size)"),
        "cells": tr("Cells"),
        "points": tr("Points"),
        "tested": tr("Tested cells"),
        "islands": tr("Cells without neighbours"),
        "mean_neighbors": tr("Mean neighbours"),
        "moran_i": "Moran I",
        "moran_p": tr("Moran pseudo p"),
        "geary_c": "Geary C",
        "geary_p": tr("Geary pseudo p"),
        "gi_valid": tr("Valid Gi* cells"),
        "hot_cells_95": tr("Hot cells (95%)"),
        "cold_cells_95": tr("Cold cells (95%)"),
        "hot_km2_95": tr("Hot area km² (95%)"),
        "cold_km2_95": tr("Cold area km² (95%)"),
        "status": tr("Status"),
        "run_a": tr("Scenario A"),
        "run_b": tr("Scenario B"),
        "common_valid_km2": tr("Common valid area (km²)"),
        "hot_jaccard": tr("Hot spot Jaccard"),
        "cold_jaccard": tr("Cold spot Jaccard"),
        "same_sign_sig_jaccard": tr("Same-sign significant Jaccard"),
        "opposite_sign_km2": tr("Opposite-sign area (km²)"),
        "cell_shape": tr("Cell shape"),
        "scenario": tr("Scenario name"),
    }
    return [names.get(h, h) for h in headers]


COLORS = {-3: "#2166ac", -2: "#67a9cf", -1: "#d1e5f0", 0: "#dedede", 1: "#fddbc7", 2: "#ef8a62", 3: "#b2182b"}
LISA_COLORS = {0: "#eeeeee", 1: "#ff0000", 2: "#0000ff", 3: "#a7adf9", 4: "#f4ada8"}


def categories(lisa):
    if lisa:
        return [
            (0, tr("Not significant")),
            (1, tr("High-High")),
            (2, tr("Low-Low")),
            (3, tr("Low-High")),
            (4, tr("High-Low")),
        ]
    names = {-1: tr("Cold spot"), 0: tr("Not significant"), 1: tr("Hot spot")}
    return [(i, names[int(np.sign(i))] + (f" {({1:90,2:95,3:99})[abs(i)]}%" if i else "")) for i in range(-3, 4)]


class GridStyle(MapOutput):
    def __init__(self, name, aliases, runs, lisa):
        super().__init__(name, "lisa_cls" if lisa else "gi_bin", aliases, np.array([]), False, False)
        self.runs = runs
        self.lisa = lisa

    def apply(self, layer):
        super().apply(layer)
        if layer is None or not layer.isSpatial():
            return False
        Rule = QgsRuleBasedRenderer.Rule
        root = Rule(None)
        for i, label in enumerate(self.runs, 1):
            parent = Rule(None)
            parent.setLabel(label)
            parent.setFilterExpression(f'"run_id" = {i}')
            for value, text in categories(self.lisa) + [(None, tr("Undefined"))]:
                color = (LISA_COLORS if self.lisa else COLORS).get(value, "#999999")
                symbol = QgsFillSymbol.createSimple(
                    {"color": color, "outline_style": "solid", "outline_color": "#ffffff", "outline_width": "0.12"}
                )
                child = Rule(symbol)
                child.setLabel(text)
                child.setFilterExpression(
                    f'"{self.field}" = {value}' if value is not None else f'"{self.field}" IS NULL'
                )
                parent.appendChild(child)
            parent.setActive(i == 1)
            root.appendChild(parent)
        layer.setRenderer(QgsRuleBasedRenderer(root))
        layer.triggerRepaint()
        return True


def grid_cells(bounds, window, lattice, f):
    try:
        candidates = lattice.candidates(bounds)
    except ValueError as e:
        raise ModelError(str(e)) from e
    factor = window.factor
    keys = []
    geoms = []
    areas = []
    for n, key in enumerate(candidates):
        if n % 128 == 0:
            check(f)
        ring = [QgsPointXY(float(x / factor), float(y / factor)) for x, y in lattice.corners(key)]
        cell = QgsGeometry.fromPolygonXY([ring + [ring[0]]])
        if not window.engine.intersects(cell.constGet()):
            continue
        g = window.geom.intersection(cell)
        if g.lastError():
            raise ModelError(tr("Polygon intersection failed: ") + g.lastError())
        if g.isEmpty() or g.area() <= 0:
            continue
        g.convertGeometryCollectionToSubclass(QgsWkbTypes.GeometryType.PolygonGeometry)
        if g.type() != QgsWkbTypes.GeometryType.PolygonGeometry or g.isEmpty():
            continue
        g.convertToMultiType()
        keys.append(key)
        geoms.append(g)
        areas.append(g.area() * factor**2)
    return np.asarray(keys, dtype=np.int64).reshape(-1, 2), geoms, np.asarray(areas)


def shift_name(sx, sy):
    return {
        (0, 0): tr("base grid"),
        (0.5, 0): tr("½ cell east"),
        (0, 0.5): tr("½ cell north"),
        (0.5, 0.5): tr("½ cell north-east"),
    }.get((sx, sy), f"{sx:g}, {sy:g}")


def shape_name(shape):
    return {"square": tr("squares"), "hexagon": tr("hexagons")}.get(shape, shape)


def scenario_label(size, shape, sx, sy, show_shape):
    return f"{size:g} m" + (f" {shape_name(shape)}" if show_shape else "") + " · " + shift_name(sx, sy)


def union_mask(geoms, mask):
    selected = [g for g, v in zip(geoms, mask) if v]
    if not selected:
        return QgsGeometry()
    result = QgsGeometry.unaryUnion(selected)
    if result.isEmpty() or result.lastError():
        raise ModelError(tr("Could not merge significant cells."))
    return result


def overlap(a, b):
    if a.isEmpty() or b.isEmpty():
        return 0.0
    result = a.intersection(b)
    if result.lastError():
        raise ModelError(tr("Overlap intersection failed."))
    return result.area()


def mini_map(geoms, classes, bounds, factor, lisa=False):
    if len(geoms) > 3500:
        return "<p>" + tr("Map omitted (over 3,500 cells); see output layer.") + "</p>"
    xmin, ymin, xmax, ymax = np.asarray(bounds) / factor
    k = min(540 / (xmax - xmin), 330 / (ymax - ymin))
    colors = LISA_COLORS if lisa else COLORS
    X = lambda x: 10 + (x - xmin) * k
    Y = lambda y: 10 + (ymax - y) * k
    out = [
        f'<svg viewBox="0 0 {20+(xmax-xmin)*k:.2f} {20+(ymax-ymin)*k:.2f}" role="img" style="width:100%;max-width:540px">'
    ]
    for g, v in zip(geoms, classes):
        paths = []
        for poly in g.asMultiPolygon():
            for ring in poly:
                if ring:
                    paths.append("M" + " L".join(f"{X(p.x()):.2f},{Y(p.y()):.2f}" for p in ring) + "Z")
        color = colors.get(v, "#999999")
        out.append(
            f'<path d="{" ".join(paths)}" fill="{color}" fill-rule="evenodd" stroke="#fff" stroke-width=".25"><title>{v:g}</title></path>'
        )
    return "".join(out) + "</svg>"


def heatmap(pairs, col, runs, title):
    n = len(runs)
    cell = min(32, 560 / n)
    pad = 38
    side = pad + (n + 1) * cell
    data = {(int(a[0]) - 1, int(a[1]) - 1): a[col] for a in pairs}
    out = [
        f'<svg viewBox="0 0 {side:.1f} {side:.1f}" role="img" aria-label="{escape(title)}" style="max-width:640px;width:100%">'
    ]
    for i in range(n):
        x = pad + i * cell + cell / 2
        out.append(
            f'<text x="{x:.1f}" y="29" font-size="10" text-anchor="middle">{i+1}</text><text x="29" y="{x+3:.1f}" font-size="10" text-anchor="end">{i+1}</text>'
        )
        for j in range(n):
            v = data.get((min(i, j), max(i, j)), np.nan)
            color = (
                "#eeeeee"
                if not np.isfinite(v)
                else "#%02x%02x%02x" % tuple(int(a + (b - a) * v) for a, b in zip((232, 245, 238), (8, 105, 77)))
            )
            text = "—" if not np.isfinite(v) else f"{v:.2f}"
            out.append(
                f'<rect x="{pad+j*cell:.1f}" y="{pad+i*cell:.1f}" width="{cell:.1f}" height="{cell:.1f}" fill="{color}" stroke="white"><title>{escape(runs[i])} × {escape(runs[j])}: {text}</title></rect>'
            )
            if n <= 12:
                out.append(
                    f'<text x="{pad+(j+.5)*cell:.1f}" y="{pad+(i+.5)*cell+3:.1f}" font-size="9" text-anchor="middle" fill="{"white" if np.isfinite(v) and v>.65 else "#153d45"}">{text}</text>'
                )
    key = " · ".join(f"{i+1} = {escape(label)}" for i, label in enumerate(runs))
    return (
        "".join(out)
        + "</svg><p>"
        + tr("Scenario numbers on both axes. Pale grey means undefined or the diagonal, dark green means high overlap.")
        + '</p><p class="chart-note">'
        + key
        + "</p>"
    )


class MultiscaleTool(PatternTool):
    def name(self):
        return "multiscale_grid"

    def displayName(self):
        return tr("Multiscale grid analysis (MAUP)")

    def group(self):
        return tr("Multiscale analysis")

    def groupId(self):
        return "multiscale"

    def helpUrl(self):
        return guide_url("multiscale")

    def shortHelpString(self):
        return help_html(
            tr("Compares grid size and origin effects on point counts/density and spatial autocorrelation."),
            [
                tr("Choose a single-point layer, a study polygon and projected CRS."),
                tr("Enter sizes in metres separated by commas; optionally test four origins."),
                tr("Choose count or density, neighbourhood and FDR."),
            ],
            tr("Switchable map scenarios, summary and overlap CSV files, HTML report."),
        )

    def initAlgorithm(self, config=None):
        self.add(
            QgsProcessingParameterFeatureSource(
                "INPUT", tr("Input point layer"), [QgsProcessing.SourceType.TypeVectorPoint]
            )
        )
        self.add(
            QgsProcessingParameterFeatureSource(
                "POLYGON", tr("Study area polygon (required)"), [QgsProcessing.SourceType.TypeVectorPolygon]
            )
        )
        self.add(QgsProcessingParameterCrs("CRS", tr("Projected analysis CRS"), optional=True), advanced=True)
        self.add(
            QgsProcessingParameterString(
                "SIZES", tr("Grid sizes (metres, comma separated)"), defaultValue="250, 500, 1000"
            )
        )
        self.options(
            "SHAPE",
            tr("Cell shape"),
            [tr("Squares"), tr("Hexagons (same area as the square)"), tr("Both (compare the shapes)")],
            hint=tr(
                "A hexagon has the same area as the square of the same size, so counts and densities are comparable."
            ),
        )
        self.boolean("SHIFT", tr("Test four grid origins (half-cell shifts)"), True)
        self.options("VALUE", tr("Analysis variable"), [tr("Point count"), tr("Points per km² of clipped cell")])
        self.options(
            "WEIGHTS",
            tr("Spatial relationships"),
            [
                tr("Queen (grid adjacency)"),
                tr("Rook (grid adjacency)"),
                tr("K nearest grid centres"),
                tr("Fixed distance between grid centres"),
            ],
        )
        self.num("K", tr("Number of neighbours (KNN)"), 8, 1, 1000, integer=True)
        self.num("BAND", tr("Fixed distance band (m)"), 1500, 1)
        self.boolean("ROW", tr("Row standardisation"), True, advanced=True)
        self.boolean("FDR", tr("BH-FDR within each scenario"), True, advanced=True)
        self.num("SIM", tr("Permutations"), 999, 19, 9999, integer=True, advanced=True)
        self.num("SEED", tr("Random seed"), 42, 0, 2147483647, integer=True, advanced=True)
        self.boolean("LISA", tr("Also calculate Local Moran I (slower)"), False)
        self.options("MAP", tr("Map styling"), ["Getis–Ord Gi*", "Local Moran I (LISA)"])
        self.add(
            QgsProcessingParameterFeatureSink(
                "OUTPUT", tr("All grid scenarios (GeoPackage recommended)"), QgsProcessing.SourceType.TypeVectorPolygon
            )
        )
        for key, label in [("SUMMARY", tr("Scenario summary CSV")), ("OVERLAP", tr("Pairwise spatial overlap CSV"))]:
            self.add(
                QgsProcessingParameterFileDestination(
                    key, label, fileFilter="CSV (*.csv)", defaultValue=QgsProcessing.TEMPORARY_OUTPUT
                )
            )
        self.report_param()

    def execute_tool(self, p, c, f):
        src, r, s = self.read(p, c, f)
        bounds, window = self.observation_window(p, c, r, s.coords, f)
        if window is None:
            raise ModelError(tr("A study polygon is required."))
        try:
            sizes = ms.scales_from_text(self.parameterAsString(p, "SIZES", c))
        except ValueError as e:
            raise ModelError(tr("Enter 2–8 distinct positive grid sizes.")) from e
        shifts = [(0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)] if self.parameterAsBool(p, "SHIFT", c) else [(0, 0)]
        shapes = [["square"], ["hexagon"], ["square", "hexagon"]][self.parameterAsEnum(p, "SHAPE", c)]
        mode = ["queen", "rook", "knn", "band"][self.parameterAsEnum(p, "WEIGHTS", c)]
        k = self.parameterAsInt(p, "K", c)
        band = self.parameterAsDouble(p, "BAND", c)
        density = self.parameterAsEnum(p, "VALUE", c) == 1
        fdr = self.parameterAsBool(p, "FDR", c)
        row = self.parameterAsBool(p, "ROW", c)
        lisa = self.parameterAsBool(p, "LISA", c)
        map_lisa = self.parameterAsEnum(p, "MAP", c) == 1
        if map_lisa and not lisa:
            raise ModelError(tr("Enable Local Moran I to style the LISA map."))
        sims = self.parameterAsInt(p, "SIM", c)
        seed = self.parameterAsInt(p, "SEED", c)
        nrun = len(sizes) * len(shifts) * len(shapes)
        # Fixed metric origin common across sizes; base at lower-left polygon bbox.
        anchor = np.array(bounds[:2])
        runs = []
        maps = []
        summaries = []
        masks = []
        total_cells = 0
        fieldspec = [
            ("run_id", "int"),
            ("size_m", "double"),
            ("shift_x", "double"),
            ("shift_y", "double"),
            ("grid_x", "long"),
            ("grid_y", "long"),
            ("area_km2", "double"),
            ("area_frac", "double"),
            ("n_points", "int"),
            ("value", "double"),
            ("neighbors", "int"),
            ("gi_z", "double"),
            ("gi_p", "double"),
            ("gi_fdr", "double"),
            ("gi_bin", "int"),
            ("local_i", "double"),
            ("lisa_p", "double"),
            ("lisa_fdr", "double"),
            ("lisa_cls", "int"),
            ("cell_shape", "text"),
            ("scenario", "text"),
        ]
        kinds = {
            "int": QMetaType.Type.Int,
            "long": QMetaType.Type.LongLong,
            "double": QMetaType.Type.Double,
            "text": QMetaType.Type.QString,
        }
        fields = fields_of([(a, kinds[b]) for a, b in fieldspec])
        sink, dest = self.parameterAsSink(p, "OUTPUT", c, fields, QgsWkbTypes.Type.MultiPolygon, r.crs)
        if sink is None:
            raise ModelError(tr("Cannot create grid layer."))
        keys_out = [a for a, _ in fieldspec][11:19]
        summary_headers = [
            "run_id",
            "size_m",
            "shift_x",
            "shift_y",
            "cells",
            "points",
            "tested",
            "islands",
            "mean_neighbors",
            "moran_i",
            "moran_p",
            "geary_c",
            "geary_p",
            "gi_valid",
            "hot_cells_95",
            "cold_cells_95",
            "hot_km2_95",
            "cold_km2_95",
            "status",
            "cell_shape",
            "scenario",
        ]
        for size in sizes:
            for shape in shapes:
                for sx, sy in shifts:
                    check(f)
                    rid = len(runs) + 1
                    label = scenario_label(size, shape, sx, sy, len(shapes) > 1)
                    progress(f, 85 * (rid - 1) / nrun, label)
                    origin = anchor + size * np.array([sx, sy])
                    lattice = ms.Lattice(shape, size, origin)
                    keys, geoms, areas = grid_cells(bounds, window, lattice, f)
                    total_cells += len(keys)
                    if total_cells > 100000:
                        raise ModelError(tr("Total grid workload exceeds 100,000 cells."))
                    if not len(keys) or abs(areas.sum() - window.area) > max(window.area * 1e-7, 1e-5):
                        raise ModelError(tr("Grid area does not match study area."))
                    try:
                        counts = ms.assign_counts(s.coords, keys, size, origin, lattice)
                        values = counts / (areas / 1e6) if density else counts.astype(float)
                        raw = ms.grid_weights(keys, mode, size, k, band, lattice)
                        met, out, degree = ms.analyse(values, raw, sims, seed, fdr, row, lisa, lambda _: check(f))
                    except ValueError as e:
                        raise ModelError(label + ": " + str(e)) from e
                    cl = out["gi_bin"]
                    hot = cl >= 2
                    cold = cl <= -2
                    valid = np.isfinite(cl)
                    masks.append((union_mask(geoms, hot), union_mask(geoms, cold), union_mask(geoms, valid)))
                    summaries.append(
                        [
                            rid,
                            size,
                            sx,
                            sy,
                            len(keys),
                            int(counts.sum()),
                            met["n_test"],
                            met["islands"],
                            float(degree.mean()),
                            met["moran"],
                            met["moran_p"],
                            met["geary"],
                            met["geary_p"],
                            int(valid.sum()),
                            int(hot.sum()),
                            int(cold.sum()),
                            float(areas[hot].sum() / 1e6),
                            float(areas[cold].sum() / 1e6),
                            met["status"],
                            shape_name(shape),
                            label,
                        ]
                    )
                    runs.append(label)
                    if sx == sy == 0:
                        maps.append(
                            (label, mini_map(geoms, out["lisa_cls"] if map_lisa else cl, bounds, r.factor, map_lisa))
                        )
                    for i, (a, b) in enumerate(keys):
                        if i % 128 == 0:
                            check(f)
                        attrs = [
                            rid,
                            size,
                            sx,
                            sy,
                            int(a),
                            int(b),
                            float(areas[i] / 1e6),
                            float(areas[i] / size**2),
                            int(counts[i]),
                            float(values[i]),
                            int(degree[i]),
                        ]
                        for field in keys_out:
                            v = out[field][i]
                            attrs.append(
                                (int(v) if field in ("gi_bin", "lisa_cls") else float(v)) if np.isfinite(v) else None
                            )
                        attrs += [shape, label]
                        feature_to(sink, fields, geoms[i], attrs)
        del sink
        # Compare actual polygon areas, never cell IDs/counts. Restrict comparisons to common valid Gi* domain.
        overlap_headers = [
            "run_a",
            "run_b",
            "common_valid_km2",
            "hot_jaccard",
            "cold_jaccard",
            "same_sign_sig_jaccard",
            "opposite_sign_km2",
        ]
        pairs = []
        for pair_index, (i, j) in enumerate(combinations(range(nrun), 2)):
            if pair_index % 4 == 0:
                progress(f, 85 + 12 * pair_index / max(1, nrun * (nrun - 1) / 2))
            check(f)
            ah, al, av = masks[i]
            bh, bl, bv = masks[j]
            common = overlap(av, bv)
            factor = r.factor**2 / 1e6
            if common <= 0:
                pairs.append([i + 1, j + 1, 0.0, np.nan, np.nan, np.nan, np.nan])
                continue
            aa, ab = overlap(ah, bv), overlap(al, bv)
            ba, bb = overlap(bh, av), overlap(bl, av)
            hh, ll = overlap(ah, bh), overlap(al, bl)
            opposite = overlap(ah, bl) + overlap(al, bh)
            pairs.append(
                [
                    i + 1,
                    j + 1,
                    common * factor,
                    ms.jaccard(aa, ba, hh),
                    ms.jaccard(ab, bb, ll),
                    ms.jaccard(aa + ab, ba + bb, hh + ll),
                    opposite * factor,
                ]
            )
        paths = {}
        for key, headers, rows in [("SUMMARY", summary_headers, summaries), ("OVERLAP", overlap_headers, pairs)]:
            path = self.parameterAsFileOutput(p, key, c)
            with open(path, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                writer.writerow(headers)
                writer.writerows(
                    [
                        [None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v for v in rr]
                        for rr in rows
                    ]
                )
            paths[key] = path
        aliases = {
            a: b
            for a, b in zip(
                [x[0] for x in fieldspec],
                [
                    tr("Scenario ID"),
                    tr("Cell size (m)"),
                    tr("East offset (share of cell size)"),
                    tr("North offset (share of cell size)"),
                    tr("Grid column (hexagon: axial q)"),
                    tr("Grid row (hexagon: axial r)"),
                    tr("Clipped area (km²)"),
                    tr("Fraction of full cell"),
                    tr("Point count"),
                    tr("Analysis value"),
                    tr("Neighbour count"),
                    "Gi* z",
                    "Gi* p",
                    "Gi* BH-FDR",
                    "Gi* bin",
                    "Local Moran I",
                    "LISA p",
                    "LISA BH-FDR",
                    tr("LISA class"),
                    tr("Cell shape"),
                    tr("Scenario"),
                ],
            )
        }
        self.result_maps.append((dest, GridStyle(self.displayName() + " · " + self.stamp, aliases, runs, map_lisa)))
        sections = []
        x = np.arange(1, nrun + 1)
        data = np.asarray([[rr[9], rr[11], rr[16], rr[17]] for rr in summaries])
        if np.isfinite(data[:, :2]).any():
            sections.append(
                (
                    tr("Global statistics by scenario"),
                    chart(
                        x,
                        [("Moran I", data[:, 0], "#087b5c"), ("Geary C", data[:, 1], "#b18a46")],
                        tr("Grid size and origin offset"),
                        tr("Statistic"),
                        runs,
                    ),
                )
            )
        sections.append(
            (
                tr("Significant area at 95%"),
                chart(
                    x,
                    [(tr("Hot"), data[:, 2], "#b2182b"), (tr("Cold"), data[:, 3], "#2166ac")],
                    tr("Grid size and origin offset"),
                    "km²",
                    runs,
                ),
            )
        )
        for col, title in [(3, tr("Hot spot overlap (Jaccard)")), (4, tr("Cold spot overlap (Jaccard)"))]:
            sections.append((title, heatmap(pairs, col, runs, title)))
        sections.append(
            (
                tr("Baseline maps (no shift)"),
                "<div>" + "".join("<h3>" + escape(label) + "</h3>" + html for label, html in maps) + "</div>",
            )
        )
        notes = [
            tr(
                "This is an exploratory MAUP sensitivity analysis, not a formal test of differences across scales. BH-FDR is applied independently within each scenario, not jointly across scenarios."
            ),
            tr(
                "Zero-count cells are included. Counts in partial cells depend on area; density can be unstable in very small edge cells. Queen/Rook refer to the original square lattice, not clipped polygon topology."
            ),
            tr(
                "Offsets move the grid origin by half a cell to the east, to the north or to the north-east, so the same scale is tested with different cell boundaries. Hexagons have the same area as the square of the same nominal size (centre spacing 1.075 × size). With hexagons Queen and Rook are identical, every cell has six neighbours across an edge."
            ),
            tr(
                "Isolated cells are excluded from inference. Jaccard compares significant Gi* regions at 95% within the common valid area; an empty union is undefined. Same-sign score uses the union of the two signed classes (opposite signs count separately)."
            ),
            tr(
                "Only the first scenario is initially visible in the QGIS layer legend. Disable it and enable another scenario to avoid overlapping maps."
            ),
        ]
        report = self.report(
            p,
            c,
            self.displayName(),
            r,
            s,
            {tr("Scenarios"): nrun, tr("Total output cells"): total_cells, tr("Study area (km²)"): window.area / 1e6},
            {
                tr("Scenario results"): (display_headers(summary_headers), summaries),
                tr("Pairwise overlap"): (display_headers(overlap_headers), pairs),
            },
            notes,
            sections,
            {k: k for k in aliases},
            aliases,
            {
                tr("Spatial relationships"): {
                    "queen": tr("Queen (grid adjacency)"),
                    "rook": tr("Rook (grid adjacency)"),
                    "knn": tr("K nearest grid centres"),
                    "band": tr("Fixed distance between grid centres"),
                }.get(mode, mode),
                "K": k if mode == "knn" else None,
                tr("Distance band (m)"): band if mode == "band" else None,
                tr("BH-FDR within each scenario"): yes_no(fdr),
                tr("Row standardisation"): yes_no(row),
                tr("Permutations"): sims,
                tr("Random seed"): seed,
                tr("Analysis variable"): tr("Density") if density else tr("Count"),
                tr("Grid origin (m)"): ", ".join(f"{v:.1f}" for v in anchor),
            },
        )
        progress(f, 100)
        return {"OUTPUT": dest, "REPORT": report, **paths}
