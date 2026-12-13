"""Dockable front end for the existing QGIS Processing algorithms."""

import json
from pathlib import Path
import shutil
from html import escape

from qgis.PyQt.QtCore import Qt, QUrl, QSettings, QByteArray, QSize
from qgis.PyQt.QtGui import QDesktopServices, QColor, QPalette, QPixmap, QIcon, QPainter, QPen
from qgis.PyQt.QtWidgets import (
    QDockWidget,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QComboBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QTabWidget,
    QTextBrowser,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QAbstractItemView,
    QFileDialog,
    QMessageBox,
    QDialog,
    QHeaderView,
    QMenu,
    QToolButton,
    QActionGroup,
    QColorDialog,
)
from qgis.core import (
    QgsApplication,
    QgsProcessing,
    QgsProcessingContext,
    QgsProcessingFeatureSourceDefinition,
    QgsProject,
    QgsVectorLayer,
    QgsWkbTypes,
)
from .i18n import tr
from . import icons
from .studio_store import new_record, decode_records, comparison, export_comparison

SCOPE = "SpatialStatisticsLab"
KEY = "/studioRuns"
FAV = "SpatialStatisticsLab/studioFavorites"
VIEW = "SpatialStatisticsStudio/studio/"
FONT_SCALES = (0.9, 1.0, 1.2, 1.4)
# id: (title bar, title text, title line, accent for buttons and selection)
THEMES = {
    "studio": ("#153d45", "#fff4d7", "#58e1b2", "#087b5c"),
    "midnight": ("#13294b", "#eef3ff", "#5aa9ff", "#2563c9"),
    "graphite": ("#2b2f33", "#f2f2f2", "#f2a33a", "#c26a12"),
    "burgundy": ("#4a1426", "#fff1f3", "#ff8fa3", "#a3214a"),
    "forest": ("#1f3d1f", "#f4f9e9", "#9ccc65", "#3f7d20"),
    "violet": ("#2e1f4f", "#f5f0ff", "#b69cff", "#6a43c9"),
    "light": ("#eef2f3", "#16323a", "#087b5c", "#087b5c"),
}


def theme_names():
    return {
        "studio": tr("Studio (petrol)"),
        "midnight": tr("Midnight blue"),
        "graphite": tr("Graphite and amber"),
        "burgundy": tr("Burgundy"),
        "forest": tr("Forest green"),
        "violet": tr("Violet"),
        "light": tr("Light"),
        "system": tr("QGIS theme colours"),
        "custom": tr("Custom colours…"),
    }


def icon_styles():
    return {
        "colour": tr("Colourful (one colour per group)"),
        "accent": tr("Theme colour"),
        "mono": tr("Monochrome"),
        "none": tr("No icons"),
    }


def readable_on(colour):
    c = QColor(colour)
    return "#16323a" if 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue() > 150 else "#ffffff"


def setting(name, default, kind=None):
    value = QSettings().value(VIEW + name, default, type=kind) if kind else QSettings().value(VIEW + name, default)
    return default if value is None else value


def store(name, value):
    QSettings().setValue(VIEW + name, value)


class Studio(QDockWidget):
    def __init__(self, plugin):
        super().__init__("Spatial Statistics Studio", plugin.iface.mainWindow())
        self.plugin = plugin
        self.iface = plugin.iface
        self.project = QgsProject.instance()
        self.records = []
        self.algorithms = {}
        self.favorites = set(QSettings().value(FAV, [], type=list))
        self.setObjectName("SpatialStatisticsStudioDock")
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.setMinimumWidth(310)
        self.resize(435, 700)
        root = QWidget(self)
        self.setWidget(root)
        layout = QVBoxLayout(root)
        self.banner = banner = QWidget()
        banner.setObjectName("studioBanner")
        banner.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row = QHBoxLayout(banner)
        row.setContentsMargins(11, 8, 6, 8)
        self.banner_label = QLabel("Spatial Statistics <b>Studio</b> · 2.5.0")
        row.addWidget(self.banner_label, 1)
        self.logo = QLabel()
        self.logo.setPixmap(QIcon(str(Path(__file__).with_name("icon.png"))).pixmap(26, 26))
        row.addWidget(self.logo)
        layout.addWidget(banner)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.build_catalog()
        self.build_recent()
        self.build_history()
        row = QHBoxLayout()
        guide = self.button(tr("Guide"), plugin.open_guide)
        sample = QComboBox()
        sample.addItem(tr("Sample data…"), None)
        from .plugin import SAMPLES

        for fn, label, name in SAMPLES:
            sample.addItem(label, (fn, name))

        def load_sample(index):
            entry = sample.itemData(index)
            if entry:
                plugin.open_sample(*entry)
                sample.setCurrentIndex(0)

        sample.activated.connect(load_sample)
        row.addWidget(guide)
        row.addWidget(sample, 1)
        layout.addLayout(row)
        self.project.cleared.connect(self.reload)
        self.project.readProject.connect(self.reload)
        self.reload()
        self.base_font = self.tree.font().pointSizeF()
        self.apply_view()
        self.refresh_catalog()

    def disconnect_project(self):
        for signal in (self.project.cleared, self.project.readProject):
            try:
                signal.disconnect(self.reload)
            except (TypeError, RuntimeError):
                pass

    def button(self, label, callback):
        button = QPushButton(label)
        button.clicked.connect(lambda _=False: callback())
        return button

    def build_catalog(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        self.tabs.addTab(page, tr("Tools"))
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("Search methods…"))
        top = QHBoxLayout()
        top.addWidget(self.search, 1)
        self.view_button = QToolButton()
        self.view_button.setText("⚙")
        self.view_button.setToolTip(tr("Customise the panel"))
        self.view_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.view_menu = QMenu(self.view_button)
        self.build_view_menu()
        self.view_menu.aboutToShow.connect(self.fill_view_menu)
        self.view_button.setMenu(self.view_menu)
        top.addWidget(self.view_button)
        lay.addLayout(top)
        self.group = QComboBox()
        lay.addWidget(self.group)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(True)
        self.help = QTextBrowser()
        self.help.setOpenLinks(False)
        self.splitter = splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.tree)
        splitter.addWidget(self.help)
        splitter.setSizes([340, 220])
        lay.addWidget(splitter, 1)
        state = setting("splitter", None)
        if isinstance(state, QByteArray) and not state.isEmpty():
            splitter.restoreState(state)
        splitter.splitterMoved.connect(lambda *_: store("splitter", splitter.saveState()))
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.tool_menu)
        self.tree.itemCollapsed.connect(lambda item: self.remember_collapsed(item, True))
        self.tree.itemExpanded.connect(lambda item: self.remember_collapsed(item, False))
        row = QHBoxLayout()
        self.launch = self.button(tr("Open tool"), self.launch_selected)
        self.star = self.button(tr("Favourite"), self.toggle_favorite)
        row.addWidget(self.launch, 1)
        row.addWidget(self.star)
        lay.addLayout(row)
        self.prefill = QLabel()
        self.prefill.setWordWrap(True)
        lay.addWidget(self.prefill)
        self.search.textChanged.connect(self.filter_catalog)
        self.group.currentIndexChanged.connect(self.filter_catalog)
        self.tree.currentItemChanged.connect(self.catalog_selection)
        self.tree.itemDoubleClicked.connect(lambda *_: self.launch_selected())

    def refresh_catalog(self):
        self.algorithms = {
            a.id(): a
            for a in QgsApplication.processingRegistry().algorithms()
            if a.provider() and a.provider().id() == "sslab"
        }
        groups = {}
        for a in self.algorithms.values():
            groups[a.groupId()] = a.group()
        self.group.blockSignals(True)
        self.group.clear()
        self.group.addItem(tr("All groups"), "")
        self.group.addItem(tr("★ Favourites"), "*")
        from .plugin import GROUPS

        for group, _ in GROUPS:
            if group in groups:
                self.group.addItem(self.icon(group), groups[group], group)
        index = self.group.findData(setting("group", ""))
        self.group.setCurrentIndex(max(index, 0))
        self.group.blockSignals(False)
        self.filter_catalog()
        self.refresh_recent()

    def default_order(self):
        from .plugin import GROUPS

        return [name for _, names in GROUPS for name in names]

    def menu_tools(self):
        """Tools of the plugin menu; hidden compatibility tools stay in the Processing Toolbox only."""
        names = set(self.default_order())
        return [a for a in self.algorithms.values() if a.name() in names]

    def order(self):
        custom = [n for n in setting("order", [], list) if n in self.default_order()]
        return custom + [n for n in self.default_order() if n not in custom]

    def filter_catalog(self, *_):
        selected = self.selected_algorithm()
        self.tree.clear()
        query = self.search.text().strip().casefold()
        group = self.group.currentData()
        store("group", group or "")
        roots = {}
        first = None
        selected_item = None
        rank = {name: i for i, name in enumerate(self.order())}
        hidden_tools = set(setting("hiddenTools", [], list))
        hidden_groups = set(setting("hiddenGroups", [], list))
        collapsed = set(setting("collapsed", [], list))
        short = setting("shortNames", False, bool)
        from .plugin import GROUPS

        group_rank = {g: i for i, (g, _) in enumerate(GROUPS)}
        ordered = sorted(self.menu_tools(), key=lambda a: (group_rank.get(a.groupId(), 99), rank.get(a.name(), 99)))
        for a in ordered:
            if group == "*" and a.id() not in self.favorites:
                continue
            if group not in ("", "*", None) and a.groupId() != group:
                continue
            if not query and (a.name() in hidden_tools or (group == "" and a.groupId() in hidden_groups)):
                continue
            if query and query not in (a.displayName() + " " + a.id() + " " + a.group()).casefold():
                continue
            if a.groupId() not in roots:
                root = roots[a.groupId()] = QTreeWidgetItem(self.tree, [a.group()])
                root.setFlags(root.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                root.setData(0, Qt.ItemDataRole.UserRole + 1, a.groupId())
                f = root.font(0)
                f.setBold(True)
                root.setFont(0, f)
                root.setIcon(0, self.icon(a.groupId()))
            label = a.displayName().split(" · ")[0] if short else a.displayName()
            item = QTreeWidgetItem(roots[a.groupId()], [("★ " if a.id() in self.favorites else "") + label])
            item.setData(0, Qt.ItemDataRole.UserRole, a.id())
            item.setToolTip(0, a.displayName())
            item.setIcon(0, self.icon(a.name()))
            if first is None:
                first = item
            if a.id() == selected:
                selected_item = item
        for gid, root in roots.items():
            root.setExpanded(bool(query) or gid not in collapsed)
        if selected_item or first:
            self.tree.setCurrentItem(selected_item or first)
        else:
            self.catalog_selection()

    def remember_collapsed(self, item, collapsed):
        gid = item.data(0, Qt.ItemDataRole.UserRole + 1)
        if not gid or self.search.text().strip():
            return
        values = set(setting("collapsed", [], list))
        values.add(gid) if collapsed else values.discard(gid)
        store("collapsed", sorted(values))

    def apply_view(self):
        scale = FONT_SCALES[int(setting("fontSize", 1, int)) % len(FONT_SCALES)]
        for widget in (self.tree, self.help, self.runs, self.details, self.outputs, self.recent):
            font = widget.font()
            font.setPointSizeF(self.base_font * scale)
            widget.setFont(font)
        self.help.document().setDefaultFont(self.help.font())
        self.details.document().setDefaultFont(self.details.font())
        self.banner.setVisible(setting("showBanner", True, bool))
        self.help.setVisible(setting("showHelp", True, bool))
        bar, text, line, accent = self.colours()
        self.banner.setStyleSheet(
            f"#studioBanner {{background:{bar};border-bottom:3px solid {line};}} QLabel {{color:{text};font-size:15px;background:transparent;}} "
            f"QToolButton {{border:none;padding:2px;}} QToolButton::menu-indicator {{image:none;}}"
        )

        self.launch.setStyleSheet(
            f"QPushButton {{background:{accent};color:{readable_on(accent)};padding:7px;border-radius:4px;}} QPushButton:disabled {{background:#899c98;}}"
        )
        selected = f"background:{accent};color:{readable_on(accent)};"
        for tree in (self.tree, self.runs, self.outputs, self.recent):
            tree.setStyleSheet(
                f"QTreeView::item:selected {{{selected}}} QTreeView::item:selected:!active {{{selected}}}"
            )
        self.tree.setIconSize(QSize(int(18 * scale), int(18 * scale)))

    def colours(self):
        theme = setting("theme", "studio")
        if theme == "custom":
            bar = setting("customBar", "#153d45")
            accent = setting("customAccent", "#087b5c")
            return bar, readable_on(bar), accent, accent
        if theme == "system":
            palette = self.palette()
            bar = palette.color(QPalette.ColorRole.Highlight).name()
            accent = bar
            return (
                bar,
                palette.color(QPalette.ColorRole.HighlightedText).name(),
                palette.color(QPalette.ColorRole.Mid).name(),
                accent,
            )
        return THEMES.get(theme, THEMES["studio"])

    def icon(self, name):
        text = self.palette().color(QPalette.ColorRole.WindowText).name()
        return icons.icon(name, setting("iconStyle", "colour"), self.colours()[3], text)

    def swatch(self, bar, line, size=16):
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(line), max(2, size // 8)))
        p.setBrush(QColor(bar))
        p.drawEllipse(2, 2, size - 4, size - 4)
        p.end()
        return QIcon(pix)

    def build_theme_menu(self, menu):
        """Fills a theme menu once. Its actions are only updated later, never deleted and recreated."""
        group = QActionGroup(menu)
        actions = {}
        for key, label in theme_names().items():
            if key == "system":
                menu.addSeparator()
            act = menu.addAction(label)
            act.setCheckable(True)
            group.addAction(act)
            actions[key] = act
            if key in THEMES:
                act.setIcon(self.swatch(THEMES[key][0], THEMES[key][2]))
            act.triggered.connect(lambda _=False, k=key: self.choose_theme(k))
        menu.aboutToShow.connect(lambda: self.update_theme_menu(actions))
        return actions

    def update_theme_menu(self, actions):
        current = setting("theme", "studio")
        for key, act in actions.items():
            act.setChecked(key == current)
        if current == "custom":
            actions["custom"].setIcon(self.swatch(*self.colours()[0:3:2]))

    def choose_theme(self, theme):
        if theme == "custom":
            bar = QColorDialog.getColor(
                QColor(setting("customBar", self.colours()[0])), self, tr("Colour of the title bar")
            )
            if not bar.isValid():
                return
            accent = QColorDialog.getColor(
                QColor(setting("customAccent", self.colours()[3])), self, tr("Accent colour (buttons, selection)")
            )
            if not accent.isValid():
                return
            store("customBar", bar.name())
            store("customAccent", accent.name())
        store("theme", theme)
        self.apply_view()
        self.refresh_catalog()

    def toggle(self, name, default):
        store(name, not setting(name, default, bool))
        self.apply_view()
        self.filter_catalog()

    def build_view_menu(self):
        """Builds the ⚙ menu once. Rebuilding menus while they open can leave Windows
        accessibility (UI Automation) pointing at deleted widgets, which crashes Qt 5."""
        from .plugin import GROUPS

        menu = self.view_menu
        self.view_actions = {}
        size = menu.addMenu(tr("Text size"))
        choices = QActionGroup(size)
        self.size_actions = []
        for i, label in enumerate((tr("Small"), tr("Normal"), tr("Large"), tr("Extra large"))):
            act = size.addAction(label)
            act.setCheckable(True)
            choices.addAction(act)
            self.size_actions.append(act)
            act.triggered.connect(lambda _=False, i=i: (store("fontSize", i), self.apply_view()))
        self.toggle_actions = {}
        for name, label, default in (
            ("shortNames", tr("Short tool names"), False),
            ("showHelp", tr("Show the help pane"), True),
            ("showBanner", tr("Show the title bar"), True),
        ):
            act = menu.addAction(label)
            act.setCheckable(True)
            self.toggle_actions[name] = (act, default)
            act.triggered.connect(lambda _=False, n=name, d=default: self.toggle(n, d))
        self.build_theme_menu(menu.addMenu(tr("Colour theme")))
        styles = menu.addMenu(tr("Icons"))
        sg = QActionGroup(styles)
        self.style_actions = {}
        for key, label in icon_styles().items():
            act = styles.addAction(label)
            act.setCheckable(True)
            sg.addAction(act)
            self.style_actions[key] = act
            act.triggered.connect(
                lambda _=False, k=key: (store("iconStyle", k), self.apply_view(), self.refresh_catalog())
            )
        menu.addSeparator()
        self.groups_menu = menu.addMenu(tr("Groups shown"))
        self.group_actions = {}
        for gid, _ in GROUPS:
            act = self.groups_menu.addAction(gid)
            act.setCheckable(True)
            self.group_actions[gid] = act
            act.triggered.connect(lambda checked, g=gid: self.set_hidden("hiddenGroups", g, not checked))
        self.hidden_action = menu.addAction("")
        self.hidden_action.triggered.connect(lambda: (store("hiddenTools", []), self.filter_catalog()))
        menu.addSeparator()
        menu.addAction(tr("Restore the default order")).triggered.connect(
            lambda: (store("order", []), self.filter_catalog())
        )
        menu.addAction(tr("Reset all panel settings")).triggered.connect(self.reset_view)

    def fill_view_menu(self):
        """Updates the states of the ⚙ menu just before it opens."""
        size = int(setting("fontSize", 1, int))
        for i, act in enumerate(self.size_actions):
            act.setChecked(i == size)
        for name, (act, default) in self.toggle_actions.items():
            act.setChecked(setting(name, default, bool))
        style = setting("iconStyle", "colour")
        for key, act in self.style_actions.items():
            act.setChecked(key == style)
        hidden = set(setting("hiddenGroups", [], list))
        names = {a.groupId(): a.group() for a in self.menu_tools()}
        for gid, act in self.group_actions.items():
            act.setVisible(gid in names)
            act.setText(names.get(gid, gid))
            act.setIcon(self.icon(gid))
            act.setChecked(gid not in hidden)
        hidden_tools = setting("hiddenTools", [], list)
        self.hidden_action.setText(tr("Show hidden tools ({0})").format(len(hidden_tools)))
        self.hidden_action.setEnabled(bool(hidden_tools))

    def reset_view(self):
        for name in (
            "fontSize",
            "shortNames",
            "showHelp",
            "showBanner",
            "hiddenGroups",
            "hiddenTools",
            "order",
            "collapsed",
            "splitter",
            "group",
            "theme",
            "iconStyle",
            "customBar",
            "customAccent",
        ):
            QSettings().remove(VIEW + name)
        self.splitter.setSizes([340, 220])
        self.apply_view()
        self.refresh_catalog()
        self.group.setCurrentIndex(0)

    def set_hidden(self, name, value, hide):
        values = set(setting(name, [], list))
        values.add(value) if hide else values.discard(value)
        store(name, sorted(values))
        self.filter_catalog()

    def tool_menu(self, position):
        item = self.tree.itemAt(position)
        if item is None:
            return
        menu = QMenu(self.tree)
        gid = item.data(0, Qt.ItemDataRole.UserRole + 1)
        aid = item.data(0, Qt.ItemDataRole.UserRole)
        if gid:
            menu.addAction(tr("Hide this group"), lambda: self.set_hidden("hiddenGroups", gid, True))
        else:
            a = self.algorithms[aid]
            menu.addAction(tr("Open tool"), self.launch_selected)
            menu.addAction(tr("Remove ★") if aid in self.favorites else tr("Add ★"), self.toggle_favorite)
            menu.addSeparator()
            parent = item.parent()
            row = parent.indexOfChild(item)
            up = menu.addAction(tr("Move up"), lambda: self.move(item, -1))
            up.setEnabled(row > 0)
            down = menu.addAction(tr("Move down"), lambda: self.move(item, 1))
            down.setEnabled(row < parent.childCount() - 1)
            menu.addAction(tr("Hide this tool"), lambda: self.set_hidden("hiddenTools", a.name(), True))
        menu.exec(self.tree.viewport().mapToGlobal(position))
        menu.deleteLater()

    def move(self, item, step):
        parent = item.parent()
        row = parent.indexOfChild(item)
        other = parent.child(row + step)
        if other is None:
            return
        order = self.order()
        a = self.algorithms[item.data(0, Qt.ItemDataRole.UserRole)].name()
        b = self.algorithms[other.data(0, Qt.ItemDataRole.UserRole)].name()
        i, j = order.index(a), order.index(b)
        order[i], order[j] = order[j], order[i]
        store("order", order)
        self.filter_catalog()

    def selected_algorithm(self):
        item = self.tree.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def catalog_selection(self, *_):
        aid = self.selected_algorithm()
        a = self.algorithms.get(aid)
        self.launch.setEnabled(a is not None)
        self.star.setEnabled(a is not None)
        self.star.setText(tr("Remove ★") if aid in self.favorites else tr("Add ★"))
        self.help.setHtml(a.shortHelpString() or "" if a else "<p>" + tr("No matching tools.") + "</p>")
        self.prefill.setText(tr("The active vector layer is preselected when compatible."))

    def toggle_favorite(self):
        aid = self.selected_algorithm()
        if not aid:
            return
        if aid in self.favorites:
            self.favorites.remove(aid)
        else:
            self.favorites.add(aid)
        QSettings().setValue(FAV, sorted(self.favorites))
        self.filter_catalog()

    def launch_selected(self):
        aid = self.selected_algorithm()
        if aid:
            self.plugin.open_algorithm(aid, prefill=True)

    def input_parameters(self, aid):
        a = self.algorithms.get(aid) or QgsApplication.processingRegistry().algorithmById(aid)
        layer = self.iface.activeLayer()
        if not a or not isinstance(layer, QgsVectorLayer):
            return {}
        p = a.parameterDefinition("INPUT")
        if p is None:
            return {}
        # A layer id is a plain string, so checkValueIsAcceptable cannot see the geometry type. Check it here.
        types = set(getattr(p, "dataTypes", lambda: [])() or [])
        wanted = {
            QgsWkbTypes.GeometryType.PointGeometry: QgsProcessing.SourceType.TypeVectorPoint,
            QgsWkbTypes.GeometryType.LineGeometry: QgsProcessing.SourceType.TypeVectorLine,
            QgsWkbTypes.GeometryType.PolygonGeometry: QgsProcessing.SourceType.TypeVectorPolygon,
        }.get(layer.geometryType())
        if (
            types
            and not types & {QgsProcessing.SourceType.TypeVectorAnyGeometry, QgsProcessing.SourceType.TypeVector}
            and wanted not in types
        ):
            return {}
        ctx = QgsProcessingContext()
        ctx.setProject(self.project)
        if not p.checkValueIsAcceptable(layer.id(), ctx):
            return {}
        if layer.selectedFeatureCount() > 0:
            # The layer has a selection: tick "Selected features only" in the dialog, as the user most likely means it.
            return {"INPUT": QgsProcessingFeatureSourceDefinition(layer.id(), True)}
        return {"INPUT": layer.id()}

    def build_recent(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        self.tabs.addTab(page, tr("Recent"))
        hint = QLabel(tr("The tools you opened most recently. Double-click to open again."))
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.recent = QTreeWidget()
        self.recent.setHeaderLabels([tr("Tool"), tr("Last opened"), tr("Times")])
        self.recent.setRootIsDecorated(False)
        self.recent.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            self.recent.header().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.recent.itemDoubleClicked.connect(lambda *_: self.open_recent())
        lay.addWidget(self.recent, 1)
        row = QHBoxLayout()
        open_button = self.button(tr("Open tool"), self.open_recent)
        self.recent_launch = open_button
        row.addWidget(open_button, 1)
        row.addWidget(self.button(tr("Clear list"), self.clear_recent))
        lay.addLayout(row)

    def recent_entries(self):
        try:
            entries = json.loads(setting("recent", "[]"))
        except (TypeError, ValueError):
            entries = []
        return [e for e in entries if isinstance(e, dict) and e.get("id")]

    def remember_tool(self, aid):
        from datetime import datetime

        entries = self.recent_entries()
        old = next((e for e in entries if e["id"] == aid), {})
        entries = [e for e in entries if e["id"] != aid]
        entries.insert(
            0, {"id": aid, "time": datetime.now().strftime("%Y-%m-%d %H:%M"), "count": int(old.get("count", 0)) + 1}
        )
        store("recent", json.dumps(entries[:15]))
        self.refresh_recent()

    def refresh_recent(self):
        self.recent.clear()
        for e in self.recent_entries():
            a = self.algorithms.get(e["id"]) or QgsApplication.processingRegistry().algorithmById(e["id"])
            if a is None:
                continue
            item = QTreeWidgetItem(self.recent, [a.displayName(), e.get("time", ""), str(e.get("count", 1))])
            item.setData(0, Qt.ItemDataRole.UserRole, e["id"])
            item.setIcon(0, self.icon(a.name()))
            item.setToolTip(0, a.displayName())
        if self.recent.topLevelItemCount():
            self.recent.setCurrentItem(self.recent.topLevelItem(0))
        else:
            item = QTreeWidgetItem(self.recent, [tr("No tools opened yet."), "", ""])
            item.setFlags(Qt.ItemFlag.NoItemFlags)
        self.recent_launch.setEnabled(bool(self.recent_entries()))

    def open_recent(self):
        item = self.recent.currentItem()
        aid = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        if aid:
            self.plugin.open_algorithm(aid, prefill=True)

    def clear_recent(self):
        store("recent", "[]")
        self.refresh_recent()

    def build_history(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        self.tabs.addTab(page, tr("Runs & results"))
        hint = QLabel(tr("Project history · select two or more runs to compare."))
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.runs = QTreeWidget()
        self.runs.setHeaderLabels([tr("Time"), tr("Method")])
        self.runs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.runs.setRootIsDecorated(False)
        self.runs.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.details = QTextBrowser()
        self.details.setOpenLinks(False)
        self.outputs = QTreeWidget()
        self.outputs.setHeaderLabels([tr("Output"), tr("Availability")])
        self.outputs.setRootIsDecorated(False)
        self.outputs.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.runs)
        splitter.addWidget(self.details)
        splitter.addWidget(self.outputs)
        splitter.setSizes([220, 300, 140])
        lay.addWidget(splitter, 1)
        self.runs.itemSelectionChanged.connect(self.show_run)
        self.outputs.itemDoubleClicked.connect(lambda *_: self.open_output())
        row = QHBoxLayout()
        row.addWidget(self.button(tr("Open / zoom"), self.open_output))
        row.addWidget(self.button(tr("Open report"), self.open_report))
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(self.button(tr("Compare"), self.compare))
        row.addWidget(self.button(tr("Archive files"), self.archive))
        lay.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(self.button(tr("Run again…"), self.rerun))
        row.addWidget(self.button(tr("Remove record"), self.remove))
        lay.addLayout(row)

    def reload(self, *_):
        raw, _ = self.project.readEntry(SCOPE, KEY, "[]")
        self.records = decode_records(raw)
        self.refresh_history()

    def save(self):
        self.project.writeEntry(SCOPE, KEY, json.dumps(self.records[:200], ensure_ascii=False))
        self.project.setDirty(True)

    def record(self, aid, results):
        if not isinstance(results, dict) or not results:
            return
        a = QgsApplication.processingRegistry().algorithmById(aid)
        outputs = []
        report = None
        labels = {o.name(): o.description() for o in a.outputDefinitions()} if a else {}
        for key, val in results.items():
            if val is None or val == "":
                continue
            value = val.id() if hasattr(val, "id") else str(val)
            layer = self.project.mapLayer(value)
            if not layer:
                matches = [m for m in self.project.mapLayers().values() if m.source() == value]
                layer = matches[0] if len(matches) == 1 else None
            outputs.append(
                {
                    "key": str(key),
                    "value": value,
                    "layer": layer.id() if layer else "",
                    "label": labels.get(key, str(key)),
                }
            )
            if key == "REPORT" and Path(value).is_file():
                report = value
        if not outputs:
            return
        rec = new_record(aid, a.displayName() if a else aid, outputs, report)
        self.records.insert(0, rec)
        self.records = self.records[:200]
        self.save()
        self.refresh_history(rec["id"])
        self.tabs.setCurrentIndex(2)

    def refresh_history(self, selected=None):
        self.runs.clear()
        target = None
        for r in self.records:
            item = QTreeWidgetItem(self.runs, [r["time"].replace("T", " "), r["title"]])
            item.setData(0, Qt.ItemDataRole.UserRole, r["id"])
            item.setToolTip(1, r["title"])
            if r["id"] == selected:
                target = item
        if target or self.runs.topLevelItemCount():
            self.runs.setCurrentItem(target or self.runs.topLevelItem(0))
        self.show_run()

    def selected_records(self):
        ids = {i.data(0, Qt.ItemDataRole.UserRole) for i in self.runs.selectedItems()}
        return [r for r in self.records if r["id"] in ids]

    def current(self):
        item = self.runs.currentItem()
        return next((r for r in self.records if item and r["id"] == item.data(0, Qt.ItemDataRole.UserRole)), None)

    def layer(self, o):
        return self.project.mapLayer(o["layer"]) if o["layer"] else None

    def show_run(self):
        r = self.current()
        self.outputs.clear()
        if not r:
            self.details.setPlainText(tr("No recorded runs. Open a tool from Studio or the plugin menu."))
            return
        html = "<h3>" + escape(r["title"]) + "</h3><p>" + escape(r["time"].replace("T", " ")) + "</p>"
        for key, label in [("metrics", tr("Summary")), ("settings", tr("Settings"))]:
            html += (
                "<h4>"
                + label
                + '</h4><table width="100%">'
                + "".join("<tr><td>" + escape(k) + "</td><td><b>" + escape(v) + "</b></td></tr>" for k, v in r[key])
                + "</table>"
            )
        if not r["metrics"]:
            html += "<p>" + tr("No summary table in the report.") + "</p>"
        self.details.setHtml(html)
        for i, o in enumerate(r["outputs"]):
            layer = self.layer(o)
            exists = Path(o["value"]).is_file()
            status = tr("Map layer") if layer else (tr("File") if exists else tr("Unavailable / value"))
            item = QTreeWidgetItem(self.outputs, [o["label"], status])
            item.setData(0, Qt.ItemDataRole.UserRole, i)
            item.setToolTip(0, o["value"])
        if self.outputs.topLevelItemCount():
            self.outputs.setCurrentItem(self.outputs.topLevelItem(0))

    def notice(self, text):
        QMessageBox.information(self, "Spatial Statistics Studio", text)

    def open_output(self):
        r = self.current()
        item = self.outputs.currentItem()
        if not r or not item:
            return
        o = r["outputs"][item.data(0, Qt.ItemDataRole.UserRole)]
        layer = self.layer(o)
        if layer:
            node = self.project.layerTreeRoot().findLayer(layer.id())
            if node:
                node.setItemVisibilityChecked(True)
            self.iface.setActiveLayer(layer)
            self.iface.zoomToActiveLayer()
            return
        if Path(o["value"]).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(o["value"]).resolve())))
        else:
            self.notice(tr("Output is not available. Temporary outputs can disappear."))

    def open_report(self):
        r = self.current()
        if not r:
            return
        o = next((o for o in r["outputs"] if o["key"] == "REPORT" and Path(o["value"]).is_file()), None)
        if o:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(o["value"]).resolve())))
        else:
            self.notice(tr("No available HTML report."))

    def compare(self):
        records = self.selected_records()
        if len(records) < 2:
            self.notice(tr("Select at least two runs with Ctrl or Shift."))
            return
        if len(records) > 8:
            self.notice(tr("Compare up to eight runs at once."))
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Run comparison"))
        dlg.resize(920, 560)
        lay = QVBoxLayout(dlg)
        note = QLabel(
            tr(
                "Matching report labels only. Different models, data, languages and scales may not be comparable. Blank = not reported."
            )
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        rows = comparison(records)
        table = QTableWidget(len(rows), len(records) + 2)
        table.setHorizontalHeaderLabels(
            [tr("Section"), tr("Measure")]
            + [r["time"].replace("T", " ") + "\n" + r["title"] + " · " + r["id"][:6] for r in records]
        )
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                table.setItem(
                    i,
                    j,
                    QTableWidgetItem(
                        tr("Summary")
                        if j == 0 and v == "metrics"
                        else tr("Settings") if j == 0 and v == "settings" else str(v)
                    ),
                )
        table.resizeColumnsToContents()
        lay.addWidget(table)

        def save_csv():
            path, _ = QFileDialog.getSaveFileName(dlg, tr("Export comparison"), "studio_comparison.csv", "CSV (*.csv)")
            if path:
                try:
                    export_comparison(path, records)
                except OSError as ex:
                    QMessageBox.warning(dlg, "Studio", str(ex))

        row = QHBoxLayout()
        row.addWidget(self.button(tr("Export CSV"), save_csv))
        row.addStretch()
        row.addWidget(self.button(tr("Close"), dlg.accept))
        lay.addLayout(row)
        dlg.exec()

    def archive(self):
        r = self.current()
        if not r:
            return
        folder = QFileDialog.getExistingDirectory(self, tr("Choose archive folder"))
        if not folder:
            return
        dest = Path(folder) / ("ssl_" + r["time"].replace(":", "-") + "_" + r["id"][:8])
        copied = []
        try:
            dest.mkdir(exist_ok=False)
            for i, o in enumerate(r["outputs"]):
                p = Path(o["value"])
                if p.is_file() and p.suffix.lower() in (".html", ".htm", ".csv", ".json"):
                    target = dest / f"{i+1:02d}_{p.name}"
                    shutil.copy2(p, target)
                    copied.append((o, str(target)))
            snapshot = json.loads(json.dumps(r))
            bykey = {o["key"]: path for o, path in copied}
            for o in snapshot["outputs"]:
                if o["key"] in bykey:
                    o["value"] = bykey[o["key"]]
            (dest / "run.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as ex:
            QMessageBox.warning(self, "Studio", str(ex))
            return
        for o, path in copied:
            o["value"] = path
        self.save()
        self.show_run()
        QMessageBox.information(
            self,
            "Studio",
            tr("Report/table/model files and run metadata archived. Map layers must be saved separately.")
            + "\n"
            + str(dest),
        )

    def rerun(self):
        r = self.current()
        if r:
            self.plugin.open_algorithm(r["algorithm"], prefill=True)

    def remove(self):
        r = self.current()
        if not r:
            return
        if (
            QMessageBox.question(self, "Studio", tr("Remove this history entry? Files and layers are not deleted."))
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.records = [x for x in self.records if x["id"] != r["id"]]
        self.save()
        self.refresh_history()
