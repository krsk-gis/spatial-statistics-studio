"""Register Processing tools and their shortcuts in QGIS."""

from pathlib import Path

from qgis.PyQt.QtCore import QCoreApplication, QTimer, QUrl, Qt
from qgis.PyQt.QtGui import QDesktopServices, QIcon
from qgis.PyQt.QtWidgets import QAction, QCheckBox, QMenu, QMessageBox, QToolButton
from qgis.core import Qgis, QgsApplication, QgsMessageLog, QgsProcessingFeatureSourceDefinition

from .i18n import guide_path, tr
from . import icons

TITLE = "Spatial Statistics Studio"
# From descriptive and exploratory methods towards inferential and explanatory models.
GROUPS = [
    ("point_pattern", ["standard_deviational_ellipse", "advanced_kde", "nearest_neighbor", "ripley_k"]),
    ("clustering", ["hdbscan", "optics", "scmc", "cluster_sensitivity"]),
    ("autocorrelation", ["spatial_weights", "global_moran", "global_geary", "local_moran", "getis_ord_gi_star"]),
    ("geostatistics", ["variogram", "kriging"]),
    ("multiscale", ["multiscale_grid"]),
    ("regression", ["explore", "glr", "spatial", "gwr", "mgwr", "ensemble"]),
    ("diagnostics", ["self_test"]),
]
SAMPLES = [
    (
        "varosi_mikroklima.gpkg",
        tr("Open sample layer (urban microclimate)"),
        tr("Urban microclimate · synthetic 500 m grid"),
    ),
    (
        "kozlekedesi_balesetek.gpkg",
        tr("Open sample layer (traffic accidents)"),
        tr("Traffic accidents · synthetic points"),
    ),
    (
        "leghomerseklet_allomasok.gpkg",
        tr("Open sample layer (air temperature stations)"),
        tr("Air temperature stations · synthetic points"),
    ),
]


class Plugin:
    menu = "&" + TITLE

    def __init__(self, iface):
        self.iface = iface
        self.provider = None
        self.actions = []
        self.toolbar = None
        self.toolbar_action = None
        self.studio = None
        self.studio_action = None
        self.icon = QIcon(str(Path(__file__).with_name("icon.png")))

    def initGui(self):
        try:
            from .processing_provider import Provider
        except ImportError as ex:
            message = tr(
                "Spatial Statistics Studio needs NumPy and SciPy in the QGIS Python environment. " "Loading error: {0}"
            ).format(ex)
            self.iface.messageBar().pushWarning(TITLE, message)
            self.add_action(
                tr("Loading information"), lambda: QMessageBox.information(self.iface.mainWindow(), TITLE, message)
            )
            self.add_toolbar_menu()
            return
        self.provider = Provider()
        if QgsApplication.processingRegistry().addProvider(self.provider):
            self.studio_action = self.add_action(tr("Open the Studio panel"), self.open_studio)
            self.add_separator()
            algorithms = {algorithm.name(): algorithm for algorithm in self.provider.algorithms()}
            for group, names in GROUPS:
                present = [algorithms[name] for name in names if name in algorithms]
                if not present:
                    continue
                submenu = QMenu(present[0].group(), self.iface.mainWindow())
                submenu.setIcon(icons.icon(group))
                for algorithm in present:
                    action = QAction(icons.icon(algorithm.name()), algorithm.displayName(), submenu)
                    action.triggered.connect(
                        lambda *_, identifier=algorithm.id(): self.open_algorithm(identifier, True)
                    )
                    submenu.addAction(action)
                self.add_menu_action(submenu.menuAction())
        else:
            self.provider = None
        self.add_separator()
        for file_name, label, layer_name in SAMPLES:
            self.add_action(label, lambda *_, f=file_name, n=layer_name: self.open_sample(f, n))
        self.add_action(tr("User guide"), self.open_guide)
        self.add_toolbar_menu()

    def add_toolbar_menu(self):
        # Own toolbar: visible independently of the shared Plugins toolbar.
        self.toolbar = self.iface.addToolBar(TITLE)
        self.toolbar.setObjectName("SpatialStatisticsStudioToolbar")
        button = QToolButton(self.toolbar)
        button.setAutoRaise(True)
        button.setIcon(self.icon)
        button.setIconSize(self.toolbar.iconSize())
        self.toolbar.iconSizeChanged.connect(button.setIconSize)
        button.setToolTip(tr("Spatial Statistics Studio · tools, sample layers and guide"))
        button.setAccessibleName(TITLE)
        if self.studio_action is not None:
            button.setDefaultAction(self.studio_action)
            button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        else:
            button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(button)
        menu.addActions(self.actions)
        button.setMenu(menu)
        self.toolbar_action = self.toolbar.addWidget(button)
        self.toolbar.show()

    def open_sample(self, file_name, layer_name):
        path = Path(__file__).with_name("examples") / file_name
        layer = self.iface.addVectorLayer(str(path), layer_name, "ogr")
        if layer is None or not layer.isValid():
            self.iface.messageBar().pushWarning(TITLE, tr("The sample layer cannot be opened."))
            return
        self.iface.messageBar().pushInfo(
            TITLE, tr("Sample layer loaded. The Try it section of the user guide lists settings to try.")
        )

    def open_guide(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(guide_path())))

    def add_menu_action(self, action):
        self.iface.addPluginToMenu(self.menu, action)
        self.actions.append(action)

    def add_action(self, label, callback):
        action = QAction(self.icon, label, self.iface.mainWindow())
        action.triggered.connect(callback)
        self.add_menu_action(action)
        return action

    def add_separator(self):
        action = QAction(self.iface.mainWindow())
        action.setSeparator(True)
        self.add_menu_action(action)

    def ensure_studio(self):
        if self.studio is None:
            from .studio import Studio

            self.studio = Studio(self)
            self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.studio)
            self.studio.hide()
        return self.studio

    def open_studio(self):
        studio = self.ensure_studio()
        studio.show()
        studio.raise_()

    def open_algorithm(self, identifier, prefill=False):
        from processing import execAlgorithmDialog

        if QgsApplication.processingRegistry().algorithmById(identifier) is None:
            self.iface.messageBar().pushWarning(TITLE, identifier + " unavailable")
            return
        studio = self.ensure_studio()
        try:
            studio.remember_tool(identifier)
        except Exception as ex:  # the Recent list is a convenience, it must never block opening a tool
            QgsMessageLog.logMessage(f"Recent list not updated: {ex}", TITLE, Qgis.MessageLevel.Warning)
        params = studio.input_parameters(identifier) if prefill else {}
        selection = params.get("INPUT")
        if isinstance(selection, QgsProcessingFeatureSourceDefinition) and selection.selectedFeaturesOnly:
            results = self.exec_with_selection(identifier, params)
        else:
            results = execAlgorithmDialog(identifier, params)
        if results:
            self.offer_report(results)
            try:
                studio.record(identifier, results)
                studio.show()
                studio.raise_()
            except Exception as ex:
                # The analysis itself has completed; a history failure must not hide its results.
                self.iface.messageBar().pushWarning(TITLE, str(ex))

    def exec_with_selection(self, identifier, params):
        """Open the dialog with "Selected features only" ticked for the main input, as execAlgorithmDialog does."""
        from processing import createAlgorithmDialog

        dialog = createAlgorithmDialog(identifier, params)
        if dialog is None:
            return {}
        tick_selection(dialog)
        layer = self.iface.activeLayer()
        if layer is not None:
            self.iface.messageBar().pushInfo(
                TITLE,
                tr(
                    "The layer {0} has {1} selected features, so the tool uses only these. Untick Selected features "
                    "only in the dialog to use the whole layer."
                ).format(layer.name(), layer.selectedFeatureCount()),
            )
        canvas = self.iface.mapCanvas()
        previous_tool = canvas.mapTool()
        dialog.show()
        # QGIS 4 updates the layer widget only once the dialog is shown, so tick the checkbox again then.
        for delay in (0, 300):
            QTimer.singleShot(delay, lambda d=dialog: tick_selection(d))
        dialog.exec()
        if canvas.mapTool() != previous_tool:
            # A tool that picks points on the map can leave its map tool active, restore the previous one.
            canvas.setMapTool(previous_tool)
        results = dialog.results()
        # Destroy the dialog instead of only hiding it after Esc.
        dialog.close()
        return results

    def offer_report(self, results):
        """A message bar button for the HTML report, which QGIS otherwise only lists in the Results Viewer."""
        path = results.get("REPORT") if isinstance(results, dict) else None
        if not path or not Path(str(path)).is_file():
            return
        try:
            from qgis.PyQt.QtWidgets import QPushButton

            bar = self.iface.messageBar()
            item = bar.createMessage(
                TITLE, tr("The run has finished. The HTML report contains the charts and the explanations.")
            )
            button = QPushButton(tr("Open report"), item)
            button.clicked.connect(lambda _=False, p=str(path): QDesktopServices.openUrl(QUrl.fromLocalFile(p)))
            item.layout().addWidget(button)
            bar.pushWidget(item, Qgis.MessageLevel.Success, 15)
        except Exception as ex:  # the report stays available in the Studio history and the Results Viewer
            QgsMessageLog.logMessage(f"Report button not shown: {ex}", TITLE, Qgis.MessageLevel.Warning)

    def unload(self):
        if self.studio is not None:
            self.studio.disconnect_project()
            self.iface.removeDockWidget(self.studio)
            self.studio.hide()
            self.studio.deleteLater()
            self.studio = None
        if self.toolbar is not None:
            # The toolbar owns its button, widget action and popup menu.
            self.iface.mainWindow().removeToolBar(self.toolbar)
            self.toolbar.hide()
            self.toolbar.deleteLater()
            self.toolbar = None
            self.toolbar_action = None
        for action in self.actions:
            self.iface.removePluginMenu(self.menu, action)
            action.deleteLater()
        self.actions.clear()
        if self.provider is not None:
            QgsApplication.processingRegistry().removeProvider(self.provider)
            self.provider = None


def tick_selection(dialog):
    """Tick "Selected features only" of the first layer input when the dialog did not take it from the prefill.

    The checkbox belongs to QGIS, so it is found by its translated QGIS label. The main input is the first
    parameter of every tool, so its checkbox is the first one with that label.
    """
    label = QCoreApplication.translate("QgsProcessingMapLayerComboBox", "Selected features only").replace("&", "")
    try:
        boxes = dialog.findChildren(QCheckBox)
    except RuntimeError:  # the dialog was closed before a delayed call
        return False
    for box in boxes:
        if box.text().replace("&", "") == label:
            # The layer has a selection (checked by the caller), even if QGIS has not enabled the box yet.
            if not box.isChecked():
                box.setChecked(True)
            return box.isChecked()
    return False
