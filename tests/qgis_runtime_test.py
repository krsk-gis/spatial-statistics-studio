"""Runtime test of Spatial Statistics Studio inside a real QGIS 3 or QGIS 4 Python environment.

It loads the plugin with a minimal QgisInterface backed by real Qt widgets and checks initGui, the menu,
group and tool icons in every style, the toolbar, the Studio panel (themes, view menu, catalogue,
context menu, recent list), the Processing dialog of every tool, the built-in self-test, extra tool
variants that the self-test does not cover, and unload.

Usage, e.g. with the QGIS images (scipy and scikit-learn installed into them with pip):
    docker run --rm -v "$PWD:/w" -w /tmp -e QT_QPA_PLATFORM=offscreen ghcr.io/qgis/pyqgis4-checker:main-ubuntu \
        bash -c "pip install --break-system-packages -q scipy scikit-learn && python3 /w/tests/qgis_runtime_test.py /w"
    (QGIS 3: qgis/qgis:3.40 or qgis/qgis:3.44 instead of the checker image.)
The argument is the directory that contains the spatial_statistics_studio folder. Exit code 0 = all passed.
"""

import sys
import tempfile
import traceback
from pathlib import Path

PLUGINS = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(PLUGINS))

from qgis.core import Qgis, QgsApplication, QgsProject, QgsVectorLayer  # noqa: E402

app = QgsApplication([], True)
app.initQgis()
sys.path.append(str(Path(QgsApplication.pkgDataPath()) / "python" / "plugins"))
import processing  # noqa: E402
from processing.core.Processing import Processing  # noqa: E402

Processing.initialize()

from qgis.PyQt.QtCore import QT_VERSION_STR, QTimer  # noqa: E402
from qgis.PyQt.QtWidgets import QApplication, QDialog, QMainWindow, QMessageBox  # noqa: E402
from qgis.gui import QgsMessageBar  # noqa: E402

print(f"QGIS {Qgis.version()} | Qt {QT_VERSION_STR} | Python {sys.version.split()[0]}")
failures = []


def require(condition, message=""):
    """Like assert, but also active when PYTHONOPTIMIZE is set, as in the official QGIS 4 checker image."""
    if not condition:
        raise AssertionError(message)
    return True


def check(label, function):
    try:
        value = function()
        print(f"  OK    {label}")
        return value
    except Exception:
        failures.append(label)
        print(f"  FAIL  {label}\n" + traceback.format_exc())
        return None


class Iface:
    """The parts of QgisInterface the plugin uses, backed by real Qt widgets."""

    def __init__(self):
        self.window = QMainWindow()
        self.bar = QgsMessageBar(self.window)
        self.menus = {}
        self.docks = []

    def mainWindow(self):
        return self.window

    def messageBar(self):
        return self.bar

    def addPluginToMenu(self, name, action):
        self.menus.setdefault(name, []).append(action)

    def removePluginMenu(self, name, action):
        self.menus.get(name, []).remove(action)

    def addToolBar(self, name):
        return self.window.addToolBar(name)

    def addDockWidget(self, area, dock):
        self.window.addDockWidget(area, dock)
        self.docks.append(dock)

    def removeDockWidget(self, dock):
        self.window.removeDockWidget(dock)
        self.docks.remove(dock)

    def addVectorLayer(self, path, name, provider):
        layer = QgsVectorLayer(path, name, provider)
        QgsProject.instance().addMapLayer(layer)
        return layer

    def mapCanvas(self):
        from qgis.gui import QgsMapCanvas

        if not hasattr(self, "canvas"):
            self.canvas = QgsMapCanvas(self.window)
        return self.canvas

    def activeLayer(self):
        layers = list(QgsProject.instance().mapLayers().values())
        return layers[-1] if layers else None


def close_modals():
    for widget in QApplication.topLevelWidgets():
        if isinstance(widget, (QDialog, QMessageBox)) and widget.isVisible():
            widget.reject()


def auto_close():
    QTimer.singleShot(300, close_modals)


iface = Iface()
import spatial_statistics_studio as package  # noqa: E402

print("\n[1] Plugin load")
plugin = check("classFactory", lambda: package.classFactory(iface))
check("initGui", plugin.initGui)
menu = iface.menus.get(plugin.menu, [])
check("plugin menu has entries", lambda: require(len(menu) > 10, len(menu)))
submenus = [a.menu() for a in menu if a.menu() is not None]
check(
    "group submenus with icons",
    lambda: (len(submenus) == 7 and all(not a.icon().isNull() for a in menu if a.menu()))
    or require(False, len(submenus)),
)
tool_actions = [a for m in submenus for a in m.actions()]
check(
    "tool actions with icons",
    lambda: (len(tool_actions) == 23 and all(not a.icon().isNull() for a in tool_actions))
    or require(False, len(tool_actions)),
)
check("toolbar present", lambda: require(plugin.toolbar is not None and plugin.toolbar_action is not None))
algorithms = QgsApplication.processingRegistry().providerById("sslab").algorithms()
print(f"  algorithms registered: {len(algorithms)}")

print("\n[2] Icons in every style")
from spatial_statistics_studio import icons  # noqa: E402

for style in ("colour", "accent", "mono", "none"):
    check(f"icons style={style}", lambda s=style: [icons.icon(a.name(), s) for a in algorithms])

print("\n[3] Algorithm dialogs and parameter definitions")
for alg in algorithms:
    check(f"definition {alg.name()}", lambda a=alg: (a.createInstance(), a.parameterDefinitions(), a.shortHelpString()))
print("\n[4] Sample layers, Studio panel, menus, themes")
check(
    "open sample layers",
    lambda: [
        plugin.open_sample(f, n)
        for f, _, n in __import__("spatial_statistics_studio.plugin", fromlist=["SAMPLES"]).SAMPLES
    ],
)
studio = check("open Studio", lambda: (plugin.open_studio(), plugin.studio)[1])
if studio is not None:
    from spatial_statistics_studio import studio as studio_module  # noqa: E402

    for theme in list(studio_module.THEMES) + ["system"]:
        check(f"theme {theme}", lambda t=theme: studio.choose_theme(t))
    check("view menu", lambda: (studio.build_view_menu(), studio.fill_view_menu()))
    check("filter catalog", lambda: (studio.filter_catalog("moran"), studio.filter_catalog("")))
    check("toggle short names", lambda: (studio.toggle("short_names", False), studio.toggle("short_names", False)))
    check("reset view", lambda: (auto_close(), studio.reset_view()))
    check(
        "tool context menu",
        lambda: (
            QTimer.singleShot(
                200, lambda: QApplication.activePopupWidget() and QApplication.activePopupWidget().close()
            ),
            studio.tool_menu(studio.tree.viewport().rect().center()),
        ),
    )
    check("input_parameters", lambda: studio.input_parameters("sslab:local_moran"))

    def studio_selection():
        from qgis.core import QgsProcessingFeatureSourceDefinition

        layer = iface.activeLayer()
        layer.selectByExpression("$id % 2 = 0")
        try:
            value = studio.input_parameters("sslab:variogram").get("INPUT")
            require(isinstance(value, QgsProcessingFeatureSourceDefinition), f"no source definition: {value!r}")
            require(value.selectedFeaturesOnly, "selected features only not ticked")
            from spatial_statistics_studio.plugin import tick_selection

            dialog = general.createAlgorithmDialog("sslab:variogram", {"INPUT": value})
            try:
                ticked = tick_selection(dialog)
                chosen = dialog.mainWidget().createProcessingParameters().get("INPUT")
                if not ticked and Qgis.QGIS_VERSION_INT >= 39900:
                    # Without a real QGIS window the QGIS 4 layer widget does not find project layers, so its
                    # checkbox stays disabled. The flag itself is checked above.
                    print("  note  QGIS 4 test window: the layer widget cannot resolve project layers")
                else:
                    require(getattr(chosen, "selectedFeaturesOnly", False), f"dialog lost the selection: {chosen!r}")
            finally:
                dialog.close()
                dialog.deleteLater()
            auto_close()
            plugin.open_algorithm("sslab:variogram", prefill=True)
        finally:
            layer.removeSelection()
        value = studio.input_parameters("sslab:variogram").get("INPUT")
        require(isinstance(value, str), f"without a selection the layer id is expected: {value!r}")

    import qgis.utils
    import processing.tools.general as general

    qgis.utils.iface = general.iface = iface
    check("Studio ticks selected features only when the active layer has a selection", studio_selection)
    print("\n[4b] Processing dialogs of every tool, prefilled from the Studio (closed automatically)")
    for alg in algorithms:

        def open_dialog(a=alg):
            widget = general.createAlgorithmDialog(a.id(), studio.input_parameters(a.id()))
            require(widget is not None, "no dialog")
            widget.close()
            widget.deleteLater()

        check(f"dialog {alg.name()}", open_dialog)
    check(
        "plugin.open_algorithm (modal dialog, cancelled)",
        lambda: (auto_close(), plugin.open_algorithm("sslab:global_moran", prefill=True)),
    )
    check("remember tool / recent", lambda: (studio.remember_tool("sslab:local_moran"), studio.refresh_recent()))

print("\n[5] Built-in self-test (every tool on the sample data, compared with reference values)")
from spatial_statistics_studio import selftest  # noqa: E402

check("selftest.run() has no failed case", lambda: require(selftest.run() == 0, "failed self-test cases"))

print("\n[6] Extra tool variants not in the self-test")
out = Path(tempfile.mkdtemp())
GRID = str(Path(package.__file__).with_name("examples") / "varosi_mikroklima.gpkg")
POINTS = str(Path(package.__file__).with_name("examples") / "kozlekedesi_balesetek.gpkg")
STATIONS = str(Path(package.__file__).with_name("examples") / "leghomerseklet_allomasok.gpkg")
X = ["lombkorona_arany", "burkolt_arany"]
extra = [
    ("sslab:spatial", dict(INPUT=GRID, Y="felszini_hom", X=X, SPATIAL_MODEL=2)),
    (
        "sslab:glr",
        dict(INPUT=GRID, Y="forro_napok", X=X, FAMILY=3, EXPOSURE="megfigyelt_napok", MODEL=str(out / "m.json")),
    ),
    ("sslab:gwr", dict(INPUT=GRID, Y="meleg_ej", X=X, FAMILY=1)),
    ("sslab:apply_glr", None),
    ("sslab:ensemble", dict(INPUT=GRID, Y="meleg_ej", X=X, TREES=30, CLASSIFY=True)),
    ("sslab:multiscale_grid", dict(INPUT=POINTS, POLYGON="WINDOW", SIZES="500, 1000", SHAPE=2, SIM=19, LISA=True)),
    ("sslab:hdbscan", dict(INPUT=POINTS, HULLS="memory:")),
    ("sslab:variogram", dict(INPUT=STATIONS, FIELD="leghom_c", DETREND=1, MODEL_FILE=str(out / "v.json"))),
    (
        "sslab:kriging",
        dict(INPUT=STATIONS, FIELD="leghom_c", METHOD=2, MODEL_FILE=str(out / "v.json"), MASK="WINDOW", RADIUS=1500),
    ),
    ("sslab:kriging", dict(INPUT=GRID, FIELD="felszini_hom", MODEL=4, NEIGHBOURS=0, CV=str(out / "cv.shp"))),
    ("sslab:kriging", dict(INPUT=STATIONS, FIELD="rel_para", METHOD=1, MODEL=1, RANGE=2500, PSILL=4, NUGGET=1)),
]
model_file = None
for aid, params in extra:
    alg = QgsApplication.processingRegistry().algorithmById(aid)
    if params is None:
        names = [p.name() for p in alg.parameterDefinitions()]
        params = {"INPUT": GRID}
        for name in names:
            if "MODEL" in name.upper():
                params[name] = str(out / "m.json")
    for key in ("POLYGON", "MASK"):
        if params.get(key) == "WINDOW":
            params[key] = processing.run(
                "native:extenttolayer", {"INPUT": selftest.WINDOW, "OUTPUT": "TEMPORARY_OUTPUT"}
            )["OUTPUT"]
    names = {p.name() for p in alg.parameterDefinitions()}
    unknown = set(params) - names
    if unknown:
        print(f"  note  {aid}: parameters {sorted(unknown)} not defined, dropped")
        params = {k: v for k, v in params.items() if k in names}
    for p in alg.destinationParameterDefinitions():
        params.setdefault(p.name(), "TEMPORARY_OUTPUT")
    check(f"run {aid} {sorted(params)}", lambda a=aid, p=params: processing.run(a, p))

print("\n[6b] Every tool with temporary outputs, as the dialog runs it: returned files must exist")


def run_temporary(name, alg_name, params):
    alg = QgsApplication.processingRegistry().algorithmById("sslab:" + alg_name)
    params = dict(params)
    if alg_name == "multiscale_grid":
        params["POLYGON"] = processing.run(
            "native:extenttolayer", {"INPUT": selftest.WINDOW, "OUTPUT": "TEMPORARY_OUTPUT"}
        )["OUTPUT"]
    files = []
    for d in alg.destinationParameterDefinitions():
        params[d.name()] = "TEMPORARY_OUTPUT"
        if d.type() in ("fileDestination", "rasterDestination"):
            files.append(d.name())
    result = processing.run("sslab:" + alg_name, params)
    missing = [f"{key}={result.get(key)}" for key in files if not result.get(key) or not Path(result[key]).is_file()]
    require(not missing, "missing output files: " + ", ".join(missing))


for case, alg_name, case_params, _ in selftest.CASES:
    if alg_name == "ensemble":
        try:
            import sklearn  # noqa: F401
        except ImportError:
            continue
    check(f"temporary outputs {case}", lambda a=alg_name, c=case, q=case_params: run_temporary(c, a, q))

print("\n[6c] Selected features only: every tool group runs on a selection and says so in its report")


def run_selected(alg_name, path, params, layer_check=None):
    from qgis.core import QgsProcessingFeatureSourceDefinition

    layer = QgsVectorLayer(path, Path(path).stem, "ogr")
    QgsProject.instance().addMapLayer(layer)
    try:
        layer.selectByExpression("$id % 3 <> 0")
        selected, total = layer.selectedFeatureCount(), layer.featureCount()
        require(0 < selected < total, "selection")
        alg = QgsApplication.processingRegistry().algorithmById("sslab:" + alg_name)
        params = dict(params, INPUT=QgsProcessingFeatureSourceDefinition(layer.id(), True))
        for key in ("POLYGON", "MASK", "WINDOW"):
            if params.get(key) == "WINDOW":
                params[key] = processing.run(
                    "native:extenttolayer", {"INPUT": selftest.WINDOW, "OUTPUT": "TEMPORARY_OUTPUT"}
                )["OUTPUT"]
        for d in alg.destinationParameterDefinitions():
            params.setdefault(d.name(), "TEMPORARY_OUTPUT")
        result = processing.run("sslab:" + alg_name, params)
        report = Path(result["REPORT"]).read_text(encoding="utf-8")
        expected = f"{selected} of {total} features"
        require(expected in report, f"report does not mention '{expected}'")
        if layer_check:
            output = result[layer_check]
            output = output if isinstance(output, QgsVectorLayer) else QgsVectorLayer(output, "out", "ogr")
            require(output.featureCount() == selected, f"{output.featureCount()} output features, {selected} expected")
    finally:
        QgsProject.instance().removeMapLayer(layer.id())


SELECTED = [
    ("glr", GRID, dict(Y="felszini_hom", X=X), "OUTPUT"),
    ("spatial", GRID, dict(Y="felszini_hom", X=X), "OUTPUT"),
    ("local_moran", GRID, dict(FIELD="felszini_hom", WEIGHTS=0, SIM=99), "OUTPUT"),
    ("global_moran", GRID, dict(FIELD="felszini_hom", WEIGHTS=0, SIM=99), None),
    ("hdbscan", POINTS, dict(MIN_SAMPLES=2), "OUTPUT"),
    ("scmc", GRID, dict(FIELDS=X + ["felszini_hom"], CLUSTERS=4), "OUTPUT"),
    ("nearest_neighbor", POINTS, dict(WINDOW=selftest.WINDOW, SIM=19), None),
    ("standard_deviational_ellipse", POINTS, {}, None),
    ("advanced_kde", POINTS, dict(WINDOW=selftest.WINDOW), None),
    ("multiscale_grid", POINTS, dict(POLYGON="WINDOW", SIZES="500, 1000", SIM=19), None),
    ("variogram", STATIONS, dict(FIELD="leghom_c"), None),
    ("kriging", STATIONS, dict(FIELD="leghom_c", CELL=250), "CV"),
]
for alg_name, path, params, layer_check in SELECTED:
    check(
        f"selected only {alg_name}",
        lambda a=alg_name, s=path, q=params, k=layer_check: run_selected(a, s, q, k),
    )

print("\n[7] Unload")
check("unload", plugin.unload)
check("menu emptied", lambda: require(not iface.menus.get(plugin.menu)))
check("dock removed", lambda: require(not iface.docks))

print("\nSUMMARY:", "ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
QgsProject.instance().clear()
app.exitQgis()
sys.exit(1 if failures else 0)
