"""Translation helpers.

English is the source language. Translations live in translations/*.qm and are
installed by install_translator() when the plugin is loaded, before any tool
is created, so every tr() call already returns the translated text.
"""

from pathlib import Path

CONTEXT = "SpatialStatisticsStudio"
_translator = None

try:
    from qgis.PyQt.QtCore import QCoreApplication, QLocale, QSettings, QTranslator

    def tr(text):
        return QCoreApplication.translate(CONTEXT, text)

except ImportError:  # pragma: no cover - used when the numerical modules run without Qt
    QCoreApplication = None

    def tr(text):
        return text


def locale_code():
    """Two-letter code of the QGIS user interface language."""
    if QCoreApplication is None:
        return "en"
    try:
        from qgis.core import QgsApplication

        code = QgsApplication.locale()
    except (ImportError, AttributeError):
        code = ""
    if not code:
        code = QSettings().value("locale/userLocale", "") or QLocale.system().name()
    return (code or "en")[:2].lower()


def install_translator():
    global _translator
    if QCoreApplication is None or _translator is not None:
        return
    path = Path(__file__).with_name("translations") / f"spatial_statistics_studio_{locale_code()}.qm"
    if path.exists():
        translator = QTranslator()
        if translator.load(str(path)):
            QCoreApplication.installTranslator(translator)
            _translator = translator


def guide_path():
    """The user guide in the interface language, English otherwise."""
    folder = Path(__file__).parent
    localised = folder / f"guide_{locale_code()}.html"
    return localised if localised.exists() else folder / "guide_en.html"
