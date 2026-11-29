"""Run-time advice for large inputs.

The estimates come from timings on a typical laptop (QGIS 3.44, one core) and are
deliberately rounded up. They only warn: every long loop checks the Cancel button,
and the hard memory limits stay in the numerical modules.
"""

try:
    from .i18n import tr
except ImportError:

    def tr(text):
        return text


# tool: (reference size, seconds at the reference size, exponent, readable scaling)
MODELS = {
    "gwr": (4000, 26.0, 1.7, "n²"),
    "mgwr": (1000, 16.0, 2.0, "n²"),
    "hdbscan": (10000, 0.9, 2.0, "n²"),
    "optics": (10000, 1.0, 2.0, "n²"),
    "spatial": (8000, 2.0, 1.3, "n"),
    "local_moran": (20000, 2.5, 1.0, "n"),
}
WARN_SECONDS = 60.0
SAFETY = 2.5  # slower machines, other running software


def estimate(tool, n, factor=1.0):
    size, seconds, exponent, _ = MODELS[tool]
    return seconds * (max(n, 1) / size) ** exponent * max(factor, 1.0)


def readable(seconds):
    if seconds < 90:
        return tr("about a minute")
    if seconds < 3600:
        return tr("about {0} minutes").format(int(round(seconds / 60.0)))
    return tr("about {0} hours").format(round(seconds / 3600.0, 1))


def advise(feedback, tool, n, factor=1.0):
    """Push a warning when the run is likely to take more than a minute. Returns the text or ''."""
    if tool not in MODELS:
        return ""
    worst = estimate(tool, n, factor) * SAFETY
    if worst < WARN_SECONDS:
        return ""
    text = tr(
        "Large input: {0} observations. The computing time of this method grows roughly with {1}, "
        "so the run may take up to {2}. The progress bar shows how far it has got and Cancel stops it at any time. "
        "For a quick first look use a sample or a coarser aggregation."
    ).format(f"{n:,}".replace(",", " "), MODELS[tool][3], readable(worst))
    if feedback is not None:
        feedback.pushWarning(text)
    return text
