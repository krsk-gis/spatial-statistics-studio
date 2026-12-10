"""Small line icons for the groups and tools, drawn as SVG so that any colour can be used."""

import re

from qgis.PyQt.QtCore import QByteArray, QSize, Qt
from qgis.PyQt.QtGui import QIcon, QPixmap, QPainter

try:
    from qgis.PyQt.QtSvg import QSvgRenderer
except ImportError:  # pragma: no cover
    QSvgRenderer = None

# Colour of each group in the colourful icon style. Mid tones that read on light and dark themes.
GROUP_COLOURS = {
    "point_pattern": "#e07b39",
    "clustering": "#9b6ad8",
    "autocorrelation": "#d9534f",
    "geostatistics": "#c39a1f",
    "multiscale": "#2b9bb8",
    "regression": "#2f9e62",
    "diagnostics": "#8a98a3",
}
TOOL_GROUP = {
    "standard_deviational_ellipse": "point_pattern",
    "advanced_kde": "point_pattern",
    "nearest_neighbor": "point_pattern",
    "ripley_k": "point_pattern",
    "hdbscan": "clustering",
    "optics": "clustering",
    "scmc": "clustering",
    "cluster_sensitivity": "clustering",
    "spatial_weights": "autocorrelation",
    "global_moran": "autocorrelation",
    "global_geary": "autocorrelation",
    "local_moran": "autocorrelation",
    "getis_ord_gi_star": "autocorrelation",
    "variogram": "geostatistics",
    "kriging": "geostatistics",
    "multiscale_grid": "multiscale",
    "explore": "regression",
    "glr": "regression",
    "spatial": "regression",
    "gwr": "regression",
    "mgwr": "regression",
    "ensemble": "regression",
    "apply_glr": "regression",
    "self_test": "diagnostics",
}

# Bodies use {c} for the main colour. Filled shapes use fill-opacity so one colour is enough.
L = 'stroke="{c}" stroke-linecap="round" stroke-linejoin="round" fill="none"'
D = 'fill="{c}"'
SHAPES = {
    # groups
    "point_pattern": f'<circle cx="6" cy="7" r="2" {D}/><circle cx="15" cy="5" r="2" {D}/><circle cx="11" cy="13" r="2" {D}/>'
    f'<circle cx="19" cy="14" r="2" {D}/><circle cx="6" cy="19" r="2" {D}/><circle cx="15" cy="20" r="2" {D}/>',
    "clustering": f'<circle cx="7" cy="8" r="5" {L}/><circle cx="17" cy="16" r="5" {L}/>'
    f'<circle cx="6" cy="7" r="1.4" {D}/><circle cx="8.5" cy="9.5" r="1.4" {D}/>'
    f'<circle cx="16" cy="15" r="1.4" {D}/><circle cx="18.5" cy="17.5" r="1.4" {D}/><circle cx="20" cy="5" r="1.4" {D} fill-opacity=".45"/>',
    "autocorrelation": f'<rect x="3" y="3" width="18" height="18" rx="2" {L}/><path d="M9 3v18M15 3v18M3 9h18M3 15h18" {L}/>'
    f'<rect x="3" y="3" width="6" height="6" {D} fill-opacity=".9"/><rect x="9" y="9" width="6" height="6" {D} fill-opacity=".6"/>'
    f'<rect x="3" y="9" width="6" height="6" {D} fill-opacity=".6"/>',
    "geostatistics": f'<path d="M3.5 16c3-6 6-1.5 9-5.5s5.5-4 8-2" {L}/>'
    f'<path d="M3.5 21c3.5-4.5 7-1 10.5-4.5s4.5-3 7-2" {L} stroke-width="1.2"/>'
    f'<circle cx="6" cy="6" r="1.8" {D}/><circle cx="17" cy="5" r="1.8" {D}/><circle cx="11" cy="15.5" r="1.8" {D}/>',
    "multiscale": f'<rect x="3" y="3" width="18" height="18" rx="1.5" {L}/><path d="M12 3v18M3 12h18" {L}/>'
    f'<path d="M7.5 12v9M3 16.5h9" {L} stroke-width="1.1"/>',
    "regression": f'<path d="M3 21h18M3 21V3" {L}/><path d="M5 18L20 6" {L}/>'
    f'<circle cx="8" cy="13" r="1.5" {D}/><circle cx="12" cy="14" r="1.5" {D}/><circle cx="15" cy="8" r="1.5" {D}/><circle cx="18" cy="11" r="1.5" {D}/>',
    "diagnostics": f'<path d="M12 2.5l8 3v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10v-6z" {L}/><path d="M8.3 12.2l2.6 2.6 4.9-5.3" {L}/>',
    # point pattern
    "standard_deviational_ellipse": f'<ellipse cx="12" cy="12" rx="9.5" ry="5" transform="rotate(-30 12 12)" {L}/>'
    f'<circle cx="12" cy="12" r="2" {D}/><path d="M5 16.5L19 7.5" {L} stroke-width="1" stroke-dasharray="2 2"/>',
    "advanced_kde": f'<path d="M12 3.5c5 0 8.5 3.6 8.5 8s-3.5 8.5-8.5 8.5S3.5 16.4 3.5 12 7 3.5 12 3.5z" {L}/>'
    f'<path d="M12 7.5c2.8 0 4.5 2 4.5 4.5S14.8 16.5 12 16.5 7.5 14.5 7.5 12 9.2 7.5 12 7.5z" {L}/><circle cx="12" cy="12" r="1.8" {D}/>',
    "nearest_neighbor": f'<path d="M6 7l6 4M12 11l7-2M12 11l-2 8" {L}/><circle cx="6" cy="7" r="2.2" {D}/>'
    f'<circle cx="12" cy="11" r="2.2" {D}/><circle cx="19" cy="9" r="2.2" {D}/><circle cx="10" cy="19" r="2.2" {D}/>',
    "ripley_k": f'<circle cx="9" cy="12" r="6.5" {L}/><circle cx="9" cy="12" r="1.8" {D}/><path d="M9 12h6.5" {L}/>'
    f'<path d="M14 21c3-1 5-4 7-12" {L} stroke-dasharray="2 2"/>',
    # clustering
    "hdbscan": f'<path d="M12 3v4M5 7h14M5 7v5M19 7v5M3 12h4M17 12h4M3 12v8M7 12v8M17 12v8M21 12v8" {L}/>',
    "optics": f'<path d="M3 21h18" {L}/><path d="M4 6v15M7 15v6M10 17v4M13 7v14M16 16v5M19 18v3" {L}/>',
    "scmc": f'<path d="M3 3h10v6h8v12H3z" {L}/><path d="M3 12h10V3M13 12v9" {L} stroke-width="1.2"/>'
    f'<rect x="3" y="3" width="10" height="9" {D} fill-opacity=".55"/><rect x="13" y="9" width="8" height="12" {D} fill-opacity=".25"/>',
    "cluster_sensitivity": f'<rect x="3" y="3" width="5" height="5" {D}/><rect x="9.5" y="3" width="5" height="5" {D} fill-opacity=".6"/>'
    f'<rect x="16" y="3" width="5" height="5" {D} fill-opacity=".3"/><rect x="3" y="9.5" width="5" height="5" {D} fill-opacity=".6"/>'
    f'<rect x="9.5" y="9.5" width="5" height="5" {D}/><rect x="16" y="9.5" width="5" height="5" {D} fill-opacity=".6"/>'
    f'<rect x="3" y="16" width="5" height="5" {D} fill-opacity=".3"/><rect x="9.5" y="16" width="5" height="5" {D} fill-opacity=".6"/>'
    f'<rect x="16" y="16" width="5" height="5" {D}/>',
    # autocorrelation
    "spatial_weights": f'<path d="M5 6l7 6 7-7M12 12l-6 7M12 12l7 6" {L}/><circle cx="5" cy="6" r="2" {D}/><circle cx="19" cy="5" r="2" {D}/>'
    f'<circle cx="12" cy="12" r="2.4" {D}/><circle cx="6" cy="19" r="2" {D}/><circle cx="19" cy="18" r="2" {D}/>',
    "global_moran": f'<path d="M12 3v18M3 12h18" {L} stroke-width="1" stroke-dasharray="2 2"/><path d="M4 19L20 5" {L}/>'
    f'<circle cx="7" cy="15" r="1.5" {D}/><circle cx="9" cy="17" r="1.5" {D}/><circle cx="16" cy="7" r="1.5" {D}/><circle cx="17" cy="10" r="1.5" {D}/>',
    "global_geary": f'<rect x="3" y="7" width="7" height="10" rx="1.5" {D} fill-opacity=".85"/><rect x="14" y="7" width="7" height="10" rx="1.5" {L}/>'
    f'<path d="M10.5 10h3M12.5 8.5l1.5 1.5-1.5 1.5M13.5 14h-3M11.5 12.5L10 14l1.5 1.5" {L} stroke-width="1.3"/>',
    "local_moran": f'<rect x="3" y="3" width="18" height="18" rx="2" {L}/><rect x="4" y="4" width="7" height="7" fill="#d7301f"/>'
    f'<rect x="13" y="13" width="7" height="7" fill="#2b6cd9"/><rect x="13" y="4" width="7" height="7" {D} fill-opacity=".18"/>'
    f'<rect x="4" y="13" width="7" height="7" {D} fill-opacity=".18"/>',
    "getis_ord_gi_star": f'<circle cx="12" cy="12" r="9" {L}/><circle cx="12" cy="12" r="5.5" {D} fill-opacity=".35"/>'
    f'<circle cx="12" cy="12" r="2.6" {D}/>',
    # geostatistics
    "variogram": f'<path d="M3 21h18M3 21V3" {L}/><path d="M4 19.5C8 10 11 7 15 6.2S19 6 21 6" {L}/>'
    f'<path d="M4 6h17" {L} stroke-width="1" stroke-dasharray="2 2"/><circle cx="6.5" cy="15" r="1.5" {D}/>'
    f'<circle cx="10" cy="10" r="1.5" {D}/><circle cx="14" cy="8" r="1.5" {D}/>'
    f'<circle cx="18.5" cy="6.8" r="1.5" {D}/>',
    "kriging": f'<rect x="3" y="3" width="18" height="18" rx="1.5" {L}/>'
    f'<path d="M3 9c4 0 6-3 9-3s5 3 9 2M3 15c5 0 6-4 10-4s5 3 8 3" {L} stroke-width="1.2"/>'
    f'<path d="M8 21c1-2.5 3-3 6-3s4 1.5 7 0" {L} stroke-width="1.2"/>'
    f'<circle cx="7" cy="12" r="1.8" {D}/><circle cx="16" cy="6" r="1.8" {D}/><circle cx="15" cy="16" r="1.8" {D}/>',
    # multiscale
    "multiscale_grid": f'<rect x="3" y="3" width="18" height="18" rx="1.5" {L}/><path d="M12 3v18M3 12h18" {L}/>'
    f'<path d="M7.5 12v9M3 16.5h9" {L} stroke-width="1.1"/><rect x="12" y="3" width="9" height="9" {D} fill-opacity=".35"/>',
    # regression
    "explore": f'<path d="M4 20V13M8 20V9M12 20v-5" {L}/><circle cx="16.5" cy="9.5" r="4" {L}/><path d="M19.5 12.5L22 15" {L}/>',
    "glr": f'<path d="M3 21h18M3 21V3" {L}/><path d="M5 18L20 6" {L}/>'
    f'<circle cx="8" cy="13" r="1.5" {D}/><circle cx="12" cy="14" r="1.5" {D}/><circle cx="15" cy="8" r="1.5" {D}/><circle cx="18" cy="11" r="1.5" {D}/>',
    "spatial": f'<path d="M3 21h18M3 21V3" {L}/><path d="M5 18L20 6" {L}/><circle cx="16" cy="14" r="3" {L} stroke-width="1.2"/>'
    f'<circle cx="16" cy="14" r="6" {L} stroke-width="1" stroke-dasharray="2 2"/><circle cx="16" cy="14" r="1.2" {D}/>',
    "gwr": f'<path d="M3 6l6-2.5 6 2.5 6-2.5v14.5l-6 2.5-6-2.5-6 2.5z" {L}/><path d="M9 3.5v14.5M15 6v14.5" {L} stroke-width="1"/>'
    f'<path d="M4.5 13l3-3.5M10.5 10.5l3 1.5M16.5 15l3-5" {L} stroke-width="2.2"/>',
    "mgwr": f'<path d="M3 8l9-4 9 4-9 4z" {L}/><path d="M3 12.5l9 4 9-4" {L}/><path d="M3 17l9 4 9-4" {L}/>'
    f'<path d="M8 8.2l5-1.6" {L} stroke-width="2.2"/>',
    "ensemble": f'<path d="M12 3l-6 8h3l-4 6h14l-4-6h3z" {L}/><path d="M12 17v4" {L}/>',
    "apply_glr": f'<path d="M6 3h9l4 4v14H6z" {L}/><path d="M14 3v5h5" {L}/><path d="M8.5 17l7-6" {L}/>',
    "self_test": f'<path d="M12 2.5l8 3v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10v-6z" {L}/><path d="M8.3 12.2l2.6 2.6 4.9-5.3" {L}/>',
}


def _default_width(tag):
    # Qt's SVG parser rejects duplicate attributes, so the default width is added only where none is given.
    tag = tag.group(0)
    return (
        tag.replace('stroke="{c}"', 'stroke="{c}" stroke-width="1.8"')
        if 'stroke="{c}"' in tag and "stroke-width" not in tag
        else tag
    )


SHAPES = {name: re.sub(r"<[^>]+>", _default_width, body) for name, body in SHAPES.items()}
_cache = {}


def svg(name, colour):
    body = SHAPES.get(name, SHAPES.get(TOOL_GROUP.get(name, ""), SHAPES["regression"]))
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body.replace("{c}", colour)}</svg>'


def colour_for(name, style, accent, text):
    if style == "colour":
        return GROUP_COLOURS.get(name, GROUP_COLOURS.get(TOOL_GROUP.get(name, ""), accent))
    if style == "accent":
        return accent
    return text  # monochrome, follows the text colour of the QGIS theme


def icon(name, style="colour", accent="#087b5c", text="#333333", size=32):
    """QIcon for a group id or algorithm name. style: colour, accent, mono or none."""
    if style == "none" or QSvgRenderer is None:
        return QIcon()
    colour = colour_for(name, style, accent, text)
    key = (name, colour, size)
    if key not in _cache:
        renderer = QSvgRenderer(QByteArray(svg(name, colour).encode("utf-8")))
        pixmap = QPixmap(QSize(size, size))
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        renderer.render(painter)
        painter.end()
        _cache[key] = QIcon(pixmap)
    return _cache[key]
