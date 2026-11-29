"""QGIS input, output and reporting."""

from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import re
import tempfile
import unicodedata

import numpy as np
from scipy import sparse
from qgis.PyQt.QtCore import QMetaType
from qgis.PyQt.QtGui import QColor
from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsFeature,
    QgsFeatureRequest,
    QgsCategorizedSymbolRenderer,
    QgsFeatureSink,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsGraduatedSymbolRenderer,
    QgsMapLayer,
    QgsProcessingFeatureSource,
    QgsProcessingLayerPostProcessorInterface,
    QgsProcessingUtils,
    QgsRendererCategory,
    QgsRendererRange,
    QgsSingleSymbolRenderer,
    QgsSpatialIndex,
    QgsSymbol,
    QgsUnitTypes,
    QgsVariantUtils,
    QgsVectorLayer,
    QgsWkbTypes,
)

from .core import ModelError, check, normalize_weights
from .i18n import locale_code, tr


@dataclass
class Sample:
    features: list
    rows: np.ndarray
    values: np.ndarray
    y: np.ndarray
    offset: np.ndarray
    coords: object
    groups: object
    skipped: int


def numeric(value):
    if QgsVariantUtils.isNull(value):
        return np.nan
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return np.nan
    return number if np.isfinite(number) else np.nan


class CoordinateReader:
    def __init__(self, source, context, target_crs, spherical, surface, fallback_crs=None):
        original = source.sourceCrs()
        if not original.isValid() or source.wkbType() == QgsWkbTypes.Type.NoGeometry:
            raise ModelError(tr("Spatial calculations need a vector layer with a valid CRS."))
        target = target_crs
        if spherical:
            target = QgsCoordinateReferenceSystem("EPSG:4326")
        elif not target.isValid():
            target = fallback_crs if original.isGeographic() and fallback_crs is not None else original
            if target.isGeographic() and context.project() is not None:
                project_crs = context.project().crs()
                if project_crs.isValid() and not project_crs.isGeographic():
                    target = project_crs
        if not target.isValid() or (not spherical and target.isGeographic()):
            raise ModelError(
                tr("Planar distance needs a projected CRS. For geographic coordinates choose great-circle distance.")
            )
        self.crs = target
        self.transform = QgsCoordinateTransform(original, target, context.transformContext())
        self.surface = surface
        self.spherical = spherical
        self.factor = (
            1.0
            if spherical
            else QgsUnitTypes.fromUnitToUnitFactor(target.mapUnits(), QgsUnitTypes.DistanceUnit.DistanceMeters)
        )

    def point(self, feature):
        geometry = QgsGeometry(feature.geometry())
        if geometry.isEmpty():
            return None
        try:
            if geometry.transform(self.transform) != Qgis.GeometryOperationResult.Success:
                return None
            if geometry.type() == QgsWkbTypes.GeometryType.PolygonGeometry and self.surface:
                point = geometry.pointOnSurface()
            elif geometry.type() == QgsWkbTypes.GeometryType.PointGeometry and not geometry.isMultipart():
                point = geometry
            else:
                point = geometry.centroid()
            if point.isEmpty():
                return None
            xy = point.asPoint()
            coords = (xy.x() * self.factor, xy.y() * self.factor)
            if np.isfinite(coords).all() and (not self.spherical or -90 <= coords[1] <= 90):
                return coords
        except (RuntimeError, ValueError):
            return None
        return None


def read_sample(source, predictors, feedback, y_name="", exposure="", reader=None, group_field=""):
    fields = source.fields()
    for name in [*predictors, y_name, exposure, group_field]:
        if name and fields.indexFromName(name) < 0:
            raise ModelError(tr("Missing field: {0}").format(name))
    features, rows, values, y, offset, coords, groups = [], [], [], [], [], [], []
    for i, feature in enumerate(
        source.getFeatures(QgsFeatureRequest(), QgsProcessingFeatureSource.Flag.FlagSkipGeometryValidityChecks)
    ):
        if i % 256 == 0:
            check(feedback)
        features.append(feature)
        value = [numeric(feature[name]) for name in predictors]
        dependent = numeric(feature[y_name]) if y_name else 0.0
        exposure_value = numeric(feature[exposure]) if exposure else 1.0
        location = reader.point(feature) if reader else (0.0, 0.0)
        group = feature[group_field] if group_field else ""
        if exposure and np.isfinite(exposure_value) and exposure_value <= 0:
            raise ModelError(
                tr("Exposure must be positive. FID of the first affected feature: {0}.").format(feature.id())
            )
        if (
            not np.isfinite([*value, dependent, exposure_value]).all()
            or location is None
            or (group_field and QgsVariantUtils.isNull(group))
        ):
            continue
        rows.append(i)
        values.append(value)
        y.append(dependent)
        offset.append(np.log(exposure_value))
        coords.append(location)
        groups.append(str(group))
    if not rows:
        raise ModelError(tr("No complete records are left after filtering."))
    return Sample(
        features,
        np.asarray(rows),
        np.asarray(values),
        np.asarray(y),
        np.asarray(offset),
        np.asarray(coords) if reader else None,
        np.asarray(groups) if group_field else None,
        len(features) - len(rows),
    )


def contiguity(source, sample, rook, feedback):
    if QgsWkbTypes.geometryType(source.wkbType()) != QgsWkbTypes.GeometryType.PolygonGeometry:
        raise ModelError(tr("Rook and queen contiguity need a polygon layer."))
    index = QgsSpatialIndex()
    boundaries = []
    for i, row in enumerate(sample.rows):
        if i % 32 == 0:
            check(feedback)
        geometry = sample.features[row].geometry()
        if geometry.isEmpty() or not geometry.isGeosValid():
            raise ModelError(tr("The polygon is empty or invalid (FID {0}).").format(sample.features[row].id()))
        synthetic = QgsFeature(i)
        synthetic.setGeometry(geometry)
        index.addFeature(synthetic)
        boundaries.append(geometry.constGet().boundary())
    geometries = [QgsGeometry(boundary) for boundary in boundaries]
    rows, cols = [], []
    for i, geometry in enumerate(geometries):
        if i % 32 == 0:
            check(feedback)
        for j in index.intersects(geometry.boundingBox()):
            if j <= i:
                continue
            if rook:
                shared = geometry.intersection(geometries[j])
                adjacent = not shared.isEmpty() and shared.length() > 0
            else:
                adjacent = geometry.intersects(geometries[j])
            if adjacent:
                rows.extend((i, j))
                cols.extend((j, i))
    n = len(boundaries)
    return normalize_weights(sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)))


def named_fields(source, names, preferred_names, limit=None, integers=(), texts=()):
    fields = QgsFields(source.fields())
    used = {field.name()[:limit].casefold() for field in fields}
    mapping = {}
    for name in names:
        preferred = preferred_names.get(name, name)
        candidate = preferred[:limit]
        number = 2
        while candidate.casefold() in used:
            suffix = f"_{number}"
            stem = preferred if limit is None else preferred[: limit - len(suffix)]
            candidate = stem + suffix
            number += 1
        fields.append(
            QgsField(
                candidate,
                (
                    QMetaType.Type.QString
                    if name in texts
                    else QMetaType.Type.Int if name in integers else QMetaType.Type.Double
                ),
            )
        )
        used.add(candidate.casefold())
        mapping[name] = candidate
    return fields, mapping


def write_features(sink, fields, sample, columns, feedback, integers=(), texts=()):
    valid = {original: compact for compact, original in enumerate(sample.rows)}
    for i, original in enumerate(sample.features):
        if i % 256 == 0:
            check(feedback)
        row = valid.get(i)
        values = []
        for name, column in columns.items():
            if name in texts:
                values.append(str(column[row]) if row is not None and column[row] else None)
                continue
            val = column[row] if row is not None else np.nan
            if not np.isfinite(val):
                values.append(None)
            else:
                values.append(int(val) if name in integers else float(val))
        feature = QgsFeature(fields)
        feature.setGeometry(original.geometry())
        feature.setAttributes(original.attributes() + values)
        if not sink.addFeature(feature, QgsFeatureSink.Flag.FastInsert):
            raise ModelError(tr("An output row could not be written. Choose a writable GeoPackage output."))


FIELD_LABELS = {
    "srl_fit": tr("Fitted or predicted value"),
    "srl_resid": tr("Residual (observed − fitted)"),
    "srl_hat": tr("Weight of the observation in its own fit (leverage)"),
    "srl_stdres": tr("Standardised residual"),
    "srl_cook": tr("Cook's distance"),
    "srl_class": tr("Predicted class"),
    "srl_devres": tr("Deviance residual"),
    "srl_pear": tr("Pearson residual"),
    "srl_bw_m": tr("Local bandwidth (m)"),
    "srl_nbr": tr("Number of observations in the local fit"),
    "srl_cond": tr("Local condition number"),
    "srl_locfit": tr("Local R² or share of deviance explained"),
    "srl_cvfit": tr("Cross-validated prediction"),
    "srl_fold": tr("Cross-validation fold"),
    "srl_innov": tr("Spatially filtered innovation"),
    "srl_wy": tr("Spatial lag of the dependent variable"),
    "srl_condfit": tr("Conditional prediction (observed Wy)"),
    "srl_correct": tr("Correctly classified (0/1)"),
}

LOCAL_FIELDS = {
    "b": ("coef", tr("Local coefficient")),
    "se": ("se", tr("Standard error")),
    "t": ("t", tr("t or z statistic")),
    "p": ("p", tr("Raw p-value")),
    "q": ("p_adj", tr("p-value with the selected correction")),
    "sig": ("sig", tr("Sign of the significant coefficient")),
    "h": ("bw_m", tr("Local bandwidth (m)")),
}


def local_field_names(terms):
    preferred = {}
    used = set()
    for j, term in enumerate(terms):
        normalized = unicodedata.normalize("NFKD", term).encode("ascii", "ignore").decode()
        stem = re.sub(r"[^a-zA-Z0-9_]+", "_", normalized).strip("_") or "variable"
        if term == tr("Intercept"):
            # Field names stay the same in every interface language.
            stem = "intercept"
        token = stem
        number = 2
        while token.casefold() in used:
            token = f"{stem}_{number}"
            number += 1
        used.add(token.casefold())
        for key, (prefix, _) in LOCAL_FIELDS.items():
            preferred[f"srl_{key}{j:02d}"] = f"{prefix}_{token.lower()}"
    return preferred


def labels_for(names, columns):
    labels = {**FIELD_LABELS}
    for j, name in enumerate(names):
        for key, (_, label) in LOCAL_FIELDS.items():
            labels[f"srl_{key}{j:02d}"] = f"{label} · {name}"
    return {key: labels.get(key, key) for key in columns}


class MapOutput(QgsProcessingLayerPostProcessorInterface):
    def __init__(self, name, field, aliases, values, diverging, classes):
        super().__init__()
        self.name = name
        self.field = field
        self.aliases = aliases
        self.values = values
        self.diverging = diverging
        self.classes = classes

    def postProcessLayer(self, layer, context, feedback):
        layer.setName(self.name)

    def apply(self, layer):
        if not isinstance(layer, QgsVectorLayer):
            return False
        layer.setName(self.name)
        for name, alias in self.aliases.items():
            index = layer.fields().indexFromName(name)
            if index >= 0:
                layer.setFieldAlias(index, alias)
        if not layer.isSpatial() or not len(self.values) or layer.fields().indexFromName(self.field) < 0:
            return False
        base_symbol = QgsSymbol.defaultSymbol(layer.geometryType())
        if base_symbol is None:
            return False

        def symbol(color):
            marker = base_symbol.clone()
            marker.setColor(QColor(color))
            return marker

        low, high = float(self.values.min()), float(self.values.max())
        if self.classes:
            colors = ["#153d45", "#58e1b2", "#af9164", "#69959f", "#087b5c", "#dbc293"]
            categories = [
                QgsRendererCategory(float(value), symbol(colors[i % len(colors)]), f"{value:g}")
                for i, value in enumerate(np.unique(self.values))
            ]
            layer.setRenderer(QgsCategorizedSymbolRenderer(self.field, categories))
        elif low == high:
            color = "#153d45" if low < 0 and self.diverging else "#087b5c"
            if low == 0 and self.diverging:
                color = "#fff4d7"
            layer.setRenderer(QgsSingleSymbolRenderer(symbol(color)))
        elif self.diverging:
            limit = max(abs(low), abs(high))
            scale = float(np.quantile(np.abs(self.values), 0.9)) or limit
            breaks = [-limit, -0.6 * scale, -0.2 * scale, 0.2 * scale, 0.6 * scale, limit]
            colors = ["#153d45", "#69959f", "#fff4d7", "#58e1b2", "#087b5c"]
            layer.setRenderer(self.graduated(breaks, colors, symbol))
        else:
            breaks = np.linspace(low, high, 6)
            colors = ["#fff4d7", "#bdf5dc", "#58e1b2", "#168d70", "#153d45"]
            layer.setRenderer(self.graduated(breaks, colors, symbol))
        layer.triggerRepaint()
        return True

    def graduated(self, breaks, colors, symbol):
        ranges = [
            QgsRendererRange(float(left), float(right), symbol(color), f"{left:.4g} – {right:.4g}")
            for left, right, color in zip(breaks[:-1], breaks[1:], colors)
        ]
        return QgsGraduatedSymbolRenderer(self.field, ranges)


def output_map(name, mapping, columns, aliases, style, coefficient):
    candidates = {
        "residual": ("srl_stdres", "srl_devres", "srl_resid", "srl_fit"),
        "fitted": ("srl_fit",),
        "coefficient": (coefficient, "srl_b01", "srl_b00", "srl_fit"),
        "none": (),
    }[style]
    for field in candidates:
        if field in columns:
            values = np.asarray(columns[field])
            finite = values[np.isfinite(values)]
            if len(finite):
                diverging = field != "srl_fit"
                classes = field == "srl_fit" and "srl_prob00" in columns
                return MapOutput(
                    name, mapping[field], {mapping[k]: aliases[k] for k in mapping}, finite, diverging, classes
                )
    return MapOutput(name, "", {mapping[k]: aliases[k] for k in mapping}, np.array([]), False, False)


def apply_output_map(context, destination, presentation, feedback):
    load_on_completion = context.willLoadLayerOnCompletion(destination)
    gpkg = destination.split("|", 1)[0].lower().endswith(".gpkg")
    # Use the final Processing context on its owner thread. A Python layer
    # postprocessor created on the worker context loses its override when
    # the worker context is destroyed.
    layer = QgsProcessingUtils.mapLayerFromString(
        destination, context, load_on_completion or gpkg, QgsProcessingUtils.LayerHint.Vector
    )
    styled = presentation.apply(layer)
    presentation.values = None
    if gpkg and styled:
        categories = QgsMapLayer.StyleCategory.Symbology | QgsMapLayer.StyleCategory.Fields
        if hasattr(layer, "saveStyleToDatabaseV2"):
            _, error = layer.saveStyleToDatabaseV2(
                "Spatial Statistics Studio", tr("Automatic style"), True, "", categories
            )
        else:
            error = layer.saveStyleToDatabase("Spatial Statistics Studio", tr("Automatic style"), True, "", categories)
        if error:
            feedback.pushWarning(tr("The GeoPackage style could not be saved. {0}").format(error))
    if load_on_completion:
        details = context.layerToLoadOnCompletionDetails(destination)
        details.name = presentation.name
        details.setPostProcessor(presentation)
        # The C++ context owns the pointer, but the Python override must also
        # survive until the GUI loads the result and sets its final title.
        if not hasattr(context, "_srl_processors"):
            context._srl_processors = {}
        context._srl_processors[destination] = presentation


def display_value(value):
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.7g}" if np.isfinite(value) else "—"
    return str(value)


def make_report(title, result, settings, mapping, aliases, prediction_fields, sections=(), script="", field_tables=()):
    def cells(tag, values):
        return "".join(f"<{tag}>{escape(display_value(value))}</{tag}>" for value in values)

    def table(title, headers, rows):
        header = (
            f'<h2>{escape(title)}</h2><div class="table-wrap"><table>'
            f"<thead><tr>{cells('th', headers)}</tr></thead><tbody>"
        )
        body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
        return header + body + "</tbody></table></div>"

    def present(items):
        # Settings that do not apply to this run are left out instead of shown as empty rows.
        return [(key, value) for key, value in items if value is not None and value != ""]

    notes = "".join(f"<li>{escape(note)}</li>" for note in result.notes)
    # Results first, then field meanings, then the settings used for the run.
    blocks = [table(tr("Summary"), [tr("Measure"), tr("Value")], present(result.metrics.items()))]
    for heading, html in sections:
        blocks.append(f"<h2>{escape(heading)}</h2>{html}")
    for heading, (headers, rows) in result.tables.items():
        blocks.append(table(heading, headers, rows))
    if mapping:
        blocks.append(
            table(
                tr("Fields of the output layer"),
                [tr("Field"), tr("Meaning")],
                [(mapped, aliases[key]) for key, mapped in mapping.items()],
            )
        )
    for heading, rows in field_tables:
        blocks.append(table(heading, [tr("Field"), tr("Meaning")], rows))
    if prediction_fields:
        blocks.append(table(tr("Fields of the prediction layer"), [tr("Field"), tr("Meaning")], prediction_fields))
    blocks.append(table(tr("Settings"), [tr("Setting"), tr("Value")], present(settings.items())))
    subtitle = " · ".join(
        str(settings[key]) for key in (tr("Dependent variable"), tr("Run started (local time)")) if settings.get(key)
    )
    theme = Path(__file__).with_name("theme.css").read_text(encoding="utf-8")
    notes_html = f"<h2>{escape(tr('Methodological notes'))}</h2><ul>{notes}</ul>" if notes else ""
    script_html = f"<script>{script}</script>" if script else ""
    return f"""<!doctype html>
<html lang="{locale_code()}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{theme}</style></head>
<body><main><header><div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div></header>{''.join(blocks)}
{notes_html}</main>{script_html}</body></html>"""


def write_text(path, contents):
    target = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(target.parent), delete=False) as temporary:
        temp_path = Path(temporary.name)
        temporary.write(contents)
    try:
        temp_path.replace(target)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_json(path, values):
    write_text(path, json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
