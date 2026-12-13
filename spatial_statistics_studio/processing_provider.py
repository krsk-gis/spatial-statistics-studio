"""Native QGIS Processing interfaces for the regression routines."""

from datetime import datetime
from html import escape
import json
import math
from pathlib import Path
import re

import numpy as np
from qgis.PyQt.QtCore import QUrl
from qgis.PyQt.QtGui import QIcon
from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingFeatureSourceDefinition,
    QgsProcessingOutputLayerDefinition,
    QgsProcessingProvider,
    QgsProcessingUtils,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterCrs,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterString,
    QgsProperty,
    QgsVectorLayer,
)

from .core import (
    Bandwidth,
    Cancelled,
    Design,
    Distances,
    ModelError,
    cross_validate,
    ensemble,
    exploratory,
    fit_weighted,
    fold_indices,
    global_fit,
    gwr,
    mean_response,
    mgwr,
    moran,
    progress,
    spatial_fit,
    spatial_weights,
    validate_y,
)
from .i18n import guide_path, tr
from .workload import advise
from .geo import (
    CoordinateReader,
    apply_output_map,
    contiguity,
    labels_for,
    local_field_names,
    make_report,
    named_fields,
    output_map,
    read_sample,
    write_features,
    write_json,
    write_text,
)

MODELS = {
    "glr": (
        tr("GLR / OLS · global regression"),
        tr(
            "Gaussian (OLS), binary logistic, Poisson and fixed-dispersion negative binomial regression. Robust standard errors, spatial cross-validation and prediction to a new layer are available. The model can be saved to a JSON file."
        ),
    ),
    "gwr": (
        tr("GWR / GWPR · geographically weighted regression"),
        tr(
            "Local regression with a Gaussian, Poisson or binary logistic model. Fixed distance (m) or adaptive number of neighbours, with manual or automatic bandwidth selection. For GWPR choose the Poisson model."
        ),
    ),
    "mgwr": (
        tr("MGWR · multiscale geographically weighted regression"),
        tr(
            "For a continuous dependent variable. Every explanatory variable and the intercept get their own bandwidth. In the manual list the intercept comes first, followed by the explanatory variables in the order they were selected."
        ),
    ),
    "spatial": (
        tr("Spatial autoregression · OLS, SAR, SEM, SAC"),
        tr(
            "Global Gaussian models fitted by maximum likelihood. Choose the model yourself or let the LM tests decide. SAR accounts for the spatial lag of the dependent variable."
        ),
    ),
    "explore": (
        tr("Exploratory OLS · variable combinations"),
        tr(
            "Tests every allowed combination of explanatory variables on the same sample. The model with the lowest AICc among those passing the filters is mapped."
        ),
    ),
    "ensemble": (
        tr("Random Forest / XGBoost · regression and classification"),
        tr(
            "Prediction from numeric attributes, with variable importance and cross-validation. Needs the scikit-learn package, and xgboost in XGBoost mode."
        ),
    ),
}
# Step-by-step help shown in the right-hand panel of the Processing dialog.
STEPS = {
    "glr": [
        tr("Choose the input layer, the dependent variable and the explanatory variables."),
        tr(
            "Match the model family to the dependent variable. Use Gaussian for continuous values, binary logistic for 0/1 values and Poisson or negative binomial for counts."
        ),
        tr("For counts with varying observation time or population, set the exposure field."),
        tr("To test the spatial pattern of the residuals, turn on the weights matrix in the Advanced Parameters."),
    ],
    "gwr": [
        tr("Choose the input layer, the dependent variable and the explanatory variables."),
        tr("Match the model family to the dependent variable. For GWPR choose the Poisson model."),
        tr("An adaptive neighbourhood is a good start in most cases. The bandwidth is then a number of neighbours."),
        tr("Leave the bandwidth on automatic search, or choose Manual value and enter the number."),
        tr("The coefficient shown on the map can be chosen in the Advanced Parameters."),
    ],
    "mgwr": [
        tr("Choose the input layer, the continuous dependent variable and the explanatory variables."),
        tr("Automatic search finds a bandwidth for every variable. With large samples this can take minutes."),
        tr(
            "In manual mode give one number per model term. The first belongs to the intercept, followed by the explanatory variables in the order they were selected."
        ),
    ],
    "spatial": [
        tr("Choose the input layer, the continuous dependent variable and the explanatory variables."),
        tr("Choose a weights matrix. Queen contiguity is usual for polygons, k nearest neighbours for points."),
        tr("The automatic setting chooses between OLS, SAR, SEM and SAC with the LM tests."),
    ],
    "explore": [
        tr("Choose the input layer, the continuous dependent variable and the candidate explanatory variables."),
        tr("Set the minimum and maximum number of explanatory variables in a model."),
        tr(
            "The filters (adjusted R², VIF, p-value) decide which models pass. The report table lists every combination tested."
        ),
    ],
    "ensemble": [
        tr("Choose the input layer, the dependent variable and the explanatory variables."),
        tr("For classification tick Classification. The dependent variable then holds numeric class codes."),
        tr(
            "Spatial cross-validation, available in the Advanced Parameters, gives a reliable picture of model performance."
        ),
    ],
}
OUTPUT_HELP = {
    "glr": tr("The output layer holds the fitted values and residuals. The coefficient table is in the HTML report."),
    "gwr": tr(
        "The output layer gives every feature its own coefficients, standard errors and significance. Fields starting with coef_ are the local coefficients, fields starting with sig_ show the sign of a significant effect."
    ),
    "mgwr": tr(
        "The output layer holds the local coefficients and the bandwidth of each variable. The HTML report lists the spatial scale of the variables."
    ),
    "spatial": tr(
        "The output layer holds the fitted value, the residual and the spatially filtered error. Coefficients and LM tests are in the HTML report."
    ),
    "explore": tr(
        "The output layer shows the fit of the best model that passed every filter. All candidate models are listed in the HTML report."
    ),
    "ensemble": tr(
        "The output layer holds the prediction and the residual, or the class probabilities in classification. Variable importance is in the HTML report."
    ),
}
SEARCH_NAMES = [tr("Automatic · golden-section search"), tr("Automatic · grid search"), tr("Manual value")]
KERNEL_NAMES = ["Bisquare", tr("Gaussian"), tr("Exponential")]
CRITERION_NAMES = {"aicc": "AICc", "cv": tr("Leave-one-out cross-validation (CV)")}
SPATIAL_NAMES = [tr("Automatic (LM tests)"), "OLS", "SAR / SLM", "SEM", "SAC"]
ADVANCED = tr("Advanced Parameters")


def guide_url(anchor=""):
    url = QUrl.fromLocalFile(str(guide_path()))
    if anchor:
        url.setFragment(anchor)
    return url.toString()


def help_html(summary, steps, output):
    items = "".join(f"<li>{escape(step)}</li>" for step in steps)
    footer = tr(
        "Less frequently needed settings are in the <b>{0}</b> group. The <b>Help</b> button opens the "
        "detailed user guide. Choose a GeoPackage (.gpkg) output to keep the results."
    ).format(ADVANCED)
    return (
        f"<p>{escape(summary)}</p><h3>{escape(tr('How to use'))}</h3><ol>{items}</ol>"
        f"<h3>{escape(tr('Output'))}</h3><p>{escape(output)}</p><p>{footer}</p>"
    )


def yes_no(value):
    return tr("yes") if value else tr("no")


FAMILIES = ["gaussian", "logistic", "poisson", "nb"]
FAMILY_NAMES = [
    tr("Gaussian · continuous (OLS)"),
    tr("Binary logistic (0/1)"),
    tr("Poisson · counts"),
    tr("Negative binomial (NB2, fixed α)"),
]
GLR_TITLES = {"gaussian": "OLS", "logistic": tr("GLR logistic"), "poisson": "GLR-Poisson", "nb": "GLR-NB2"}
GWR_TITLES = {"gaussian": "GWR", "logistic": tr("Logistic GWR"), "poisson": "GWPR"}


def run_stamp():
    return datetime.now().isoformat(sep=" ", timespec="milliseconds")


class Provider(QgsProcessingProvider):
    def id(self):
        return "sslab"

    def name(self):
        return "Spatial Statistics Studio"

    def icon(self):
        return QIcon(str(Path(__file__).with_name("icon.png")))

    def longName(self):
        return "Spatial Statistics Studio"

    def loadAlgorithms(self):
        from .cluster_tools import HdbscanTool, OpticsTool, SensitivityTool

        for mode in MODELS:
            self.addAlgorithm(Regression(mode))
        self.addAlgorithm(ApplyModel())
        for tool in (HdbscanTool, OpticsTool, SensitivityTool):
            self.addAlgorithm(tool())
        from .region_tools import ScmcTool

        self.addAlgorithm(ScmcTool())
        from .point_tools import NearestTool, EllipseTool, RipleyTool, KdeTool

        for tool in (NearestTool, EllipseTool, RipleyTool, KdeTool):
            self.addAlgorithm(tool())
        from .autocorr_tools import GlobalMoranTool, GlobalGearyTool, LocalMoranTool, GiStarTool, WeightsTool

        for tool in (GlobalMoranTool, GlobalGearyTool, LocalMoranTool, GiStarTool, WeightsTool):
            self.addAlgorithm(tool())

        from .geostat_tools import VariogramTool, KrigingTool

        for tool in (VariogramTool, KrigingTool):
            self.addAlgorithm(tool())
        from .multiscale_tools import MultiscaleTool

        self.addAlgorithm(MultiscaleTool())
        from .diagnostics_tool import SelfTestTool

        self.addAlgorithm(SelfTestTool())


class Tool(QgsProcessingAlgorithm):
    def __init__(self):
        super().__init__()
        self.result_maps = []

    def icon(self):
        return QIcon(str(Path(__file__).with_name("icon.png")))

    def group(self):
        return tr("Regression")

    def groupId(self):
        return "regression"

    def add(self, parameter, advanced=False, hint=None):
        if advanced:
            parameter.setFlags(parameter.flags() | QgsProcessingParameterDefinition.Flag.FlagAdvanced)
        if hint:
            parameter.setHelp(hint)
        self.addParameter(parameter)

    def options(self, name, title, options, default=0, advanced=False, hint=None):
        self.add(QgsProcessingParameterEnum(name, title, options, defaultValue=default), advanced, hint)

    def num(self, name, title, default, minimum, maximum=None, integer=False, advanced=False, hint=None, decimals=None):
        kind = QgsProcessingParameterNumber.Type.Integer if integer else QgsProcessingParameterNumber.Type.Double
        kwargs = {"maxValue": maximum} if maximum is not None else {}
        parameter = QgsProcessingParameterNumber(name, title, kind, default, minValue=minimum, **kwargs)
        if decimals is not None:
            parameter.setMetadata({"widget_wrapper": {"decimals": decimals}})
        self.add(parameter, advanced, hint)

    def boolean(self, name, title, default=False, advanced=False, hint=None):
        self.add(QgsProcessingParameterBoolean(name, title, default), advanced, hint)

    def source(self, name, title, optional=False):
        self.add(
            QgsProcessingParameterFeatureSource(name, title, [QgsProcessing.SourceType.TypeVector], optional=optional)
        )

    def field(self, name, title, source, multiple=False, optional=False, numeric=True, advanced=False, hint=None):
        type_ = QgsProcessingParameterField.DataType.Numeric if numeric else QgsProcessingParameterField.DataType.Any
        self.add(
            QgsProcessingParameterField(
                name, title, parentLayerParameterName=source, type=type_, allowMultiple=multiple, optional=optional
            ),
            advanced,
            hint,
        )

    def sink(self, name, title, optional=False):
        self.add(
            QgsProcessingParameterFeatureSink(
                name, title, QgsProcessing.SourceType.TypeVector, optional=optional, createByDefault=not optional
            )
        )

    def make_sink(
        self,
        params,
        key,
        context,
        source,
        sample,
        columns,
        feedback,
        aliases,
        style,
        layer_name,
        preferred_names=None,
        coefficient="",
    ):
        target = params.get(key)
        if isinstance(target, QgsProcessingOutputLayerDefinition):
            target = target.sink
        if isinstance(target, QgsProperty):
            target, _ = target.valueAsString(context.expressionContext(), "")
        shapefile = isinstance(target, str) and target.split("|", 1)[0].lower().endswith(".shp")
        limit = 10 if shapefile else None
        preferred = preferred_names or {}
        if shapefile:
            preferred = {key: value for key, value in preferred.items()}
        fields, mapping = named_fields(source, columns, preferred, limit)
        output, destination = self.parameterAsSink(params, key, context, fields, source.wkbType(), source.sourceCrs())
        if not output:
            raise ModelError(tr("The output cannot be created ({0}).").format(key))
        write_features(output, fields, sample, columns, feedback)
        del output
        self.result_maps.append((destination, output_map(layer_name, mapping, columns, aliases, style, coefficient)))
        return destination, mapping

    def prepareAlgorithm(self, parameters, context, feedback):
        # Runs on the thread that owns the project layers, so their selection can be read safely here.
        self.selection = self.read_selection(parameters, context)
        return True

    def read_selection(self, parameters, context):
        """Settings rows for inputs restricted to the selected features ("Selected features only")."""
        rows = {}
        for definition in self.parameterDefinitions():
            if not isinstance(definition, QgsProcessingParameterFeatureSource):
                continue
            value = parameters.get(definition.name())
            if not isinstance(value, QgsProcessingFeatureSourceDefinition) or not value.selectedFeaturesOnly:
                continue
            layer = value.source.staticValue() if isinstance(value.source, QgsProperty) else value.source
            if not isinstance(layer, QgsVectorLayer):
                layer = QgsProcessingUtils.mapLayerFromString(str(layer), context)
            label = (
                tr("Selected features only")
                if definition.name() == "INPUT"
                else tr("Selected features only · {0}").format(definition.description())
            )
            if isinstance(layer, QgsVectorLayer):
                rows[label] = tr("{0} of {1} features of the layer {2}").format(
                    layer.selectedFeatureCount(), layer.featureCount(), layer.name()
                )
            else:
                rows[label] = tr("yes")
        return rows

    def with_selection(self, settings):
        """The report settings with the selection rows first, so a run on a subset is visible at a glance."""
        rows = dict(getattr(self, "selection", None) or {})
        rows.update(settings)
        return rows

    def postProcessAlgorithm(self, context, feedback):
        for destination, presentation in self.result_maps:
            apply_output_map(context, destination, presentation, feedback)
        self.result_maps.clear()
        return {}

    @staticmethod
    def read_names(mapping, names):
        unknown = set(mapping) - set(names)
        if unknown:
            raise ModelError(
                tr(
                    'The left side of a field match must be a model field. "{0}" is not an explanatory or exposure field. Model fields: {1}.'
                ).format(sorted(unknown)[0], ", ".join(names))
            )
        return [mapping.get(name, name) for name in names]

    def prediction_mapping(self):
        self.add(
            QgsProcessingParameterString(
                "MATCH", tr("Field matching when the prediction layer uses other names"), optional=True
            ),
            True,
            tr(
                'Only needed when the prediction layer uses other field names. Format model_field=target_field, separated by commas, for example paved=paved_2025, canopy=canopy_2025. JSON also works, for example {"paved":"paved_2025"}. The exposure field can be matched the same way.'
            ),
        )

    def match(self, params, context):
        document = self.parameterAsString(params, "MATCH", context).strip()
        if not document:
            return {}
        if document.startswith("{"):
            try:
                mapping = json.loads(document)
            except json.JSONDecodeError as ex:
                raise ModelError(tr("The field matching is not valid JSON. {0}.").format(ex.msg)) from ex
        else:
            mapping = {}
            for pair in filter(None, (item.strip() for item in re.split(r"[,;\n]", document))):
                left, sep, right = pair.partition("=")
                if not sep or not left.strip() or not right.strip():
                    raise ModelError(
                        tr('The field matching item "{0}" is not of the form model_field=target_field.').format(pair)
                    )
                mapping[left.strip()] = right.strip()
        if not isinstance(mapping, dict) or any(not isinstance(value, str) or not value for value in mapping.values()):
            raise ModelError(tr("Field matching must consist of model_field=target_field pairs with text field names."))
        return mapping

    def translate_errors(self, action):
        try:
            return action()
        except Cancelled as ex:
            raise QgsProcessingException(tr("The run was cancelled.")) from ex
        except (ModelError, OSError, np.linalg.LinAlgError) as ex:
            raise QgsProcessingException(str(ex)) from ex


class Regression(Tool):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def name(self):
        return self.mode

    def displayName(self):
        return MODELS[self.mode][0]

    def shortHelpString(self):
        return help_html(MODELS[self.mode][1], STEPS[self.mode], OUTPUT_HELP[self.mode])

    def helpUrl(self):
        return guide_url("tools")

    def createInstance(self):
        return Regression(self.mode)

    def checkParameterValues(self, parameters, context):
        valid, message = super().checkParameterValues(parameters, context)
        if not valid:
            return valid, message
        y_name = self.parameterAsString(parameters, "Y", context)
        x_names = self.parameterAsStrings(parameters, "X", context)
        if y_name.casefold() in ("fid", "ogc_fid", "objectid"):
            return False, (
                tr(
                    'The dependent variable is currently the identifier field "{0}". Choose the field to model in the Dependent variable list.'
                ).format(y_name)
            )
        if not x_names:
            return False, tr("Choose at least one explanatory variable.")
        if y_name in x_names:
            return False, tr(
                'The field "{0}" is both the dependent and an explanatory variable. Remove it from the explanatory variables.'
            ).format(y_name)
        if self.mode in ("gwr", "mgwr") and self.parameterAsEnum(parameters, "SEARCH", context) == 2:
            if self.mode == "gwr" and self.parameterAsDouble(parameters, "BANDWIDTH", context) <= 0:
                return False, (
                    tr(
                        "With a manual bandwidth enter the Manual bandwidth value. In adaptive mode it is a number of neighbours, in fixed mode a distance in metres."
                    )
                )
            if self.mode == "mgwr" and not self.parameterAsString(parameters, "MANUAL_TERMS", context).strip():
                return False, (
                    tr(
                        "In manual mode enter the bandwidths, {0} values in total. The first belongs to the intercept, followed by the explanatory variables."
                    ).format(len(x_names) + 1)
                )
        if self.mode == "spatial" and self.parameterAsEnum(parameters, "WEIGHTS", context) == 0:
            return False, tr(
                "Spatial autoregression needs a weights matrix (for example queen contiguity or k nearest neighbours)."
            )
        return True, ""

    def initAlgorithm(self, config=None):
        mode = self.mode
        self.source("INPUT", tr("Input layer"))
        self.field(
            "Y",
            tr("Dependent variable"),
            "INPUT",
            hint=tr("The numeric field to model. Make sure the identifier field (fid) is not left selected."),
        )
        self.field(
            "X",
            tr("Explanatory variables"),
            "INPUT",
            multiple=True,
            hint=tr("One or more numeric fields. The order matters in the report and for manual MGWR bandwidths."),
        )
        if mode in ("glr", "gwr"):
            self.options(
                "FAMILY",
                tr("Model family (by type of dependent variable)"),
                FAMILY_NAMES[: 4 if mode == "glr" else 3],
                hint=tr("Gaussian for continuous values, binary logistic for 0/1, Poisson for counts."),
            )
            self.field(
                "EXPOSURE",
                tr("Exposure field (Poisson and NB2 only)") if mode == "glr" else tr("Exposure field (Poisson only)"),
                "INPUT",
                optional=True,
                hint=tr(
                    "A positive field, for example days observed or population. Its logarithm is used as an offset, so estimates read as rates."
                ),
            )
            self.num(
                "IRLS_ITER",
                tr("Maximum IRLS iterations (non-Gaussian models)"),
                100,
                10,
                500,
                integer=True,
                advanced=True,
            )
            self.num("IRLS_TOL", "IRLS konvergenciatolerancia", 1e-8, 1e-12, 0.001, advanced=True, decimals=12)
            self.num("THRESHOLD", tr("Classification threshold for the logistic model"), 0.5, 0.0, 1.0, advanced=True)
        if mode == "glr":
            self.boolean("ROBUST", tr("Robust standard errors (HC3 for the Gaussian model)"), True, True)
            self.boolean("INTERCEPT", tr("Estimate an intercept (constant term)"), True, True)
            self.num("NB_ALPHA", tr("Negative binomial dispersion (NB2 α)"), 1.0, 1e-6, 100.0, advanced=True)
        if mode in ("glr", "gwr", "mgwr", "spatial"):
            self.boolean(
                "SCALE",
                tr("Scale explanatory variables internally"),
                True,
                True,
                tr("The report and mapped coefficients refer to the original data scale."),
            )
        if mode in ("gwr", "mgwr"):
            self.options(
                "BAND_MODE",
                tr("Neighbourhood type"),
                [tr("Adaptive (number of neighbours)"), tr("Fixed (metres)")],
                hint=tr(
                    "In adaptive mode every local model uses the same number of neighbours, which suits data of uneven density. In fixed mode the radius in metres is constant."
                ),
            )
            self.options(
                "KERNEL",
                tr("Local kernel"),
                KERNEL_NAMES,
                advanced=True,
                hint=tr("Bisquare gives zero weight beyond the bandwidth, the usual choice."),
            )
            self.options(
                "SEARCH",
                tr("Bandwidth"),
                SEARCH_NAMES,
                hint=tr(
                    "In automatic mode the plugin searches for the best bandwidth. In manual mode enter it in the field below."
                ),
            )
            self.options("CRITERION", tr("Search criterion"), list(CRITERION_NAMES.values()), advanced=True)
            if mode == "gwr":
                self.num(
                    "BANDWIDTH",
                    tr("Manual bandwidth (Manual value only · neighbours or metres)"),
                    0.0,
                    0.0,
                    decimals=0,
                    hint=tr(
                        "In adaptive mode the number of neighbours (for example 100), in fixed mode the radius in metres. Ignored with automatic search."
                    ),
                )
            else:
                self.add(
                    QgsProcessingParameterString(
                        "MANUAL_TERMS",
                        tr("Manual bandwidths (Manual value only · intercept, then the explanatory variables)"),
                        optional=True,
                    ),
                    hint=tr(
                        "One number per model term, separated by spaces or semicolons. The first belongs to the intercept, followed by the explanatory variables in the order they were selected. For example 150 65 170. Use a point as decimal separator."
                    ),
                )
                self.num(
                    "BACK_ITER", tr("MGWR: maximum iterations per stage"), 160, 2, 1000, integer=True, advanced=True
                )
                self.num("BACK_TOL", tr("MGWR: backfitting tolerance"), 1e-6, 1e-10, 0.1, advanced=True, decimals=10)
            self.num("BW_MIN", tr("Search range minimum, neighbours or m (0 = automatic)"), 0.0, 0.0, advanced=True)
            self.num("BW_MAX", tr("Search range maximum, neighbours or m (0 = automatic)"), 0.0, 0.0, advanced=True)
            self.num(
                "GRID", tr("Number of grid search steps (grid search only)"), 12, 2, 200, integer=True, advanced=True
            )
            self.options(
                "SIGMA_MODE",
                tr("Residual degrees of freedom in the Gaussian model"),
                ["n − tr(S)", "n − 2 tr(S) + tr(SᵀS)"],
                advanced=True,
            )
            self.options(
                "ADJUST",
                tr("Local multiple testing"),
                [tr("ENP based"), "Benjamini–Hochberg (FDR)", tr("Raw p")],
                advanced=True,
            )
        if mode == "spatial":
            self.options(
                "SPATIAL_MODEL",
                tr("Global spatial model"),
                SPATIAL_NAMES,
                hint=tr("SAR models spatial dependence in the dependent variable, SEM in the error term, SAC in both."),
            )
        if mode == "explore":
            self.num("MIN_SIZE", tr("Minimum number of explanatory variables"), 1, 1, 20, integer=True)
            self.num("MAX_SIZE", tr("Maximum number of explanatory variables"), 3, 1, 20, integer=True)
            self.num("MIN_R2", tr("Minimum adjusted R²"), 0.0, -10000.0, 1.0)
            self.num("MAX_VIF", tr("Maximum VIF"), 7.5, 1.0)
            self.num("MAX_P", tr("Largest allowed coefficient p-value (HC3)"), 0.05, 0.0, 1.0)
            self.num("MIN_JB", tr("Minimum Jarque–Bera p-value"), 0.0, 0.0, 1.0, advanced=True)
            self.num(
                "MIN_MORAN",
                tr("Minimum analytical p-value of the residual Moran test (0 = off)"),
                0.0,
                0.0,
                1.0,
                advanced=True,
            )
        if mode == "ensemble":
            self.options("ENGINE", tr("Method"), ["Random Forest", "XGBoost"])
            self.boolean("CLASSIFY", tr("Classification (numeric class codes)"))
            self.num("TREES", tr("Number of trees"), 200, 1, 5000, integer=True)
            self.num("DEPTH", tr("Maximum tree depth (0 = default)"), 0, 0, 100, integer=True)
            self.num("MIN_LEAF", tr("Minimum leaf size (Random Forest)"), 2, 1, 10000, integer=True, advanced=True)
            self.num("FEATURE_FRACTION", tr("Share of explanatory variables per split"), 1.0, 0.01, 1.0, advanced=True)
            self.num("LEARNING", tr("Learning rate (XGBoost)"), 0.1, 1e-5, 1.0, advanced=True)
            self.num("JOBS", tr("Parallel threads"), 1, 1, 32, integer=True, advanced=True)
        if mode in ("glr", "ensemble"):
            self.options(
                "CV_MODE",
                tr("Cross-validation"),
                [tr("Off"), tr("Random k-fold"), tr("Spatial k-fold (contiguous bands)"), tr("Own group field")],
                advanced=True,
            )
            self.num("FOLDS", tr("Number of folds"), 5, 2, 50, integer=True, advanced=True)
            self.field("FOLD_FIELD", tr("Own fold field"), "INPUT", optional=True, numeric=False, advanced=True)
        self.add(
            QgsProcessingParameterCrs("CRS", tr("Analysis CRS (empty: input or project CRS)"), optional=True),
            advanced=True,
        )
        self.options("DISTANCE", tr("Distance type"), [tr("Planar (m)"), tr("Great circle (m)")], advanced=True)
        self.options(
            "REPRESENTATIVE",
            tr("Point representing a polygon"),
            [tr("Centroid"), tr("Point on surface")],
            advanced=True,
        )
        if mode != "ensemble":
            self.options(
                "WEIGHTS",
                tr("Weights matrix") if mode == "spatial" else tr("Weights matrix for the residual Moran test"),
                [
                    tr("Off"),
                    tr("K nearest neighbours"),
                    tr("Distance band"),
                    tr("Queen contiguity (shared point)"),
                    tr("Rook contiguity (shared edge)"),
                ],
                default=1 if mode == "spatial" else 0,
                advanced=mode != "spatial",
                hint=tr(
                    "Defines which features count as neighbours. K and the distance can be set in the Advanced Parameters."
                ),
            )
            self.num(
                "K",
                tr("Number of neighbours (k nearest neighbours)"),
                8,
                1,
                10000,
                integer=True,
                advanced=mode != "spatial",
            )
            self.num("RADIUS", tr("Neighbour distance in metres (distance band)"), 0.0, 0.0, advanced=mode != "spatial")
            self.boolean("SYMMETRIC", tr("Symmetrise k nearest neighbour links"), True, True)
            self.num(
                "PERMUTATIONS", tr("Moran permutations (0 = Moran I only)"), 199, 0, 9999, integer=True, advanced=True
            )
            self.num("ALPHA", tr("Significance level (α)"), 0.05, 0.000001, 0.999999, advanced=True)
        self.num("SEED", tr("Random seed"), 42, 0, 2147483647, integer=True, advanced=True)
        if mode in ("glr", "gwr", "mgwr", "ensemble"):
            self.source("PREDICT", tr("Prediction layer (estimates for new locations)"), optional=True)
            self.prediction_mapping()
            if mode in ("gwr", "mgwr"):
                self.boolean(
                    "COEF_ONLY",
                    tr("Prediction layer: local coefficients only"),
                    False,
                    True,
                    tr(
                        "When on, the prediction layer needs no explanatory fields. Use it to map local coefficients on a target grid."
                    ),
                )
        self.options(
            "STYLE",
            tr("Style of the output layer"),
            [tr("Residual (standardised if available)"), tr("Fitted value"), tr("Coefficient"), tr("Default style")],
            advanced=True,
        )
        if mode in ("gwr", "mgwr"):
            self.field(
                "STYLE_COEFFICIENT",
                tr("Coefficient to map (with the Coefficient style)"),
                "INPUT",
                optional=True,
                advanced=True,
                hint=tr("One of the explanatory variables. When empty, the first explanatory variable is shown."),
            )
        self.sink("OUTPUT", tr("Output layer"))
        self.add(
            QgsProcessingParameterFileDestination(
                "REPORT", tr("HTML report"), fileFilter="HTML (*.html)", defaultValue=QgsProcessing.TEMPORARY_OUTPUT
            ),
            hint=tr("The report holds the coefficients, the diagnostics and the meaning of each field."),
        )
        if mode in ("glr", "gwr", "mgwr", "ensemble"):
            self.sink("PREDICTIONS", tr("Prediction output layer (only with a prediction layer)"), optional=True)
        if mode == "glr":
            self.add(
                QgsProcessingParameterFileDestination(
                    "MODEL",
                    tr("Reusable GLR model (JSON)"),
                    fileFilter="JSON (*.json)",
                    optional=True,
                    createByDefault=False,
                ),
                True,
            )

    def processAlgorithm(self, parameters, context, feedback):
        return self.translate_errors(lambda: self.run_model(parameters, context, feedback))

    def run_model(self, parameters, context, feedback):
        mode = self.mode
        stamp = run_stamp()

        def parameter(key, method):
            return getattr(self, "parameterAs" + method)(parameters, key, context)

        enum = lambda key: parameter(key, "Enum")
        string = lambda key: parameter(key, "String")
        boolean = lambda key: parameter(key, "Bool")
        integer = lambda key: parameter(key, "Int")
        decimal = lambda key: parameter(key, "Double")
        source = parameter("INPUT", "Source")
        if not source:
            raise ModelError(tr("Choose a valid input layer."))
        y_name = string("Y")
        x_names = parameter("X", "Strings")
        if not y_name or not x_names or y_name in x_names or len(set(x_names)) != len(x_names):
            raise ModelError(tr("Choose a dependent variable and at least one different explanatory field."))
        family = FAMILIES[enum("FAMILY")] if mode in ("glr", "gwr") else "gaussian"
        exposure = string("EXPOSURE") if mode in ("glr", "gwr") else ""
        if exposure and (family not in ("poisson", "nb") or exposure == y_name):
            raise ModelError(
                tr("The exposure field works with Poisson or NB2 models and must differ from the dependent variable.")
            )
        cv_mode = ["off", "random", "spatial", "field"][enum("CV_MODE")] if mode in ("glr", "ensemble") else "off"
        fold_field = string("FOLD_FIELD") if cv_mode == "field" else ""
        if cv_mode == "field" and not fold_field:
            raise ModelError(tr("Choose a fold field."))
        weights_mode = enum("WEIGHTS") if mode != "ensemble" else 0
        if mode == "spatial" and weights_mode == 0:
            raise ModelError(tr("Spatial autoregression needs a weights matrix."))
        local = mode in ("gwr", "mgwr")
        need_coords = local or weights_mode in (1, 2) or cv_mode == "spatial"
        crs = parameter("CRS", "Crs")
        spherical = enum("DISTANCE") == 1
        surface = enum("REPRESENTATIVE") == 1
        reader = CoordinateReader(source, context, crs, spherical, surface) if need_coords else None
        sample = read_sample(source, x_names, feedback, y_name, exposure, reader, fold_field)
        if sample.skipped:
            feedback.pushWarning(
                tr("Records left out of the model: {0}. They are kept in the output.").format(sample.skipped)
            )
        n = len(sample.y)
        if n <= 3:
            raise ModelError(tr("At least four valid records are needed."))
        if self.mode in ("gwr", "mgwr", "spatial"):
            manual = self.mode == "gwr" and integer("SEARCH") == 2
            advise(feedback, self.mode, n, 0.15 if manual else (len(x_names) + 1) / 3 if self.mode == "mgwr" else 1.0)
        distance = Distances(sample.coords, spherical) if need_coords else None
        weights = None
        if weights_mode in (1, 2):
            ratio = integer("K") / n if weights_mode == 1 else 0.0
            if ratio > 0.1 and n > 2000:
                feedback.pushWarning(tr("A large number of neighbours can need a lot of memory."))
            weights = spatial_weights(
                distance,
                "knn" if weights_mode == 1 else "distance",
                integer("K"),
                decimal("RADIUS"),
                boolean("SYMMETRIC"),
            )
        elif weights_mode in (3, 4):
            weights = contiguity(source, sample, weights_mode == 4, feedback)
        if weights is not None and weights.nnz == 0:
            raise ModelError(tr("The spatial weights matrix has no links. Check the geometry or the distance."))
        level = decimal("ALPHA") if mode != "ensemble" else 0.05
        permutations = integer("PERMUTATIONS") if mode != "ensemble" else 0
        seed = integer("SEED")
        iters = integer("IRLS_ITER") if mode in ("glr", "gwr") else 100
        tol = decimal("IRLS_TOL") if mode in ("glr", "gwr") else 1e-8
        threshold = decimal("THRESHOLD") if mode in ("glr", "gwr") else 0.5
        intercept = boolean("INTERCEPT") if mode == "glr" else True
        scale = boolean("SCALE") if mode in ("glr", "gwr", "mgwr", "spatial") else False
        design = Design(sample.values, intercept, scale) if mode not in ("ensemble", "explore") else None
        terms = [tr("Intercept"), *x_names] if intercept else x_names
        settings = {
            tr("Input layer"): source.sourceName(),
            tr("Dependent variable"): y_name,
            tr("Explanatory variables in order"): ", ".join(x_names),
            tr("Input observations"): len(sample.features),
            tr("Observations excluded from the fit"): sample.skipped,
        }
        if mode in ("glr", "gwr"):
            settings.update(
                {
                    tr("Model family"): FAMILY_NAMES[FAMILIES.index(family)],
                    tr("Log exposure (offset)"): exposure or None,
                    tr("Binary threshold"): threshold if family == "logistic" else None,
                }
            )
        if design is not None:
            settings.update({tr("Intercept"): yes_no(intercept), tr("Internal scaling"): yes_no(scale)})
        if reader:
            settings.update(
                {
                    tr("Analysis CRS"): reader.crs.authid() or reader.crs.description(),
                    tr("Distance"): tr("Great circle (m)") if spherical else tr("Planar (m)"),
                    tr("Polygon point"): tr("Point on surface") if surface else tr("Centroid"),
                }
            )
        if weights is not None:
            settings.update(
                {
                    tr("Weights matrix"): ["", tr("K nearest neighbours"), tr("Distance band"), "Queen", "Rook"][
                        weights_mode
                    ],
                    tr("Number of neighbours (k)"): min(integer("K"), n - 1) if weights_mode == 1 else None,
                    tr("Symmetrise k nearest neighbour links"): (
                        yes_no(boolean("SYMMETRIC")) if weights_mode == 1 else None
                    ),
                    tr("Distance band radius (m)"): decimal("RADIUS") if weights_mode == 2 else None,
                    tr("Moran permutations"): permutations,
                    tr("Random seed"): seed,
                }
            )
        if mode != "ensemble":
            settings[tr("Significance level")] = level
        assignments = None
        if cv_mode != "off":
            cv_coords = reader and (distance.points if spherical else sample.coords)
            assignments = fold_indices(n, cv_mode, integer("FOLDS"), seed, cv_coords, sample.groups)
            settings.update(
                {
                    tr("Cross-validation"): {
                        "random": tr("Random k-fold"),
                        "spatial": tr("Spatial bands"),
                        "field": tr("Group field ({0})").format(fold_field),
                    }[cv_mode],
                    tr("Folds"): len(np.unique(assignments)),
                    tr("Random seed"): seed,
                }
            )
        progress(feedback, 12, tr("Valid observations: {0}.").format(n))
        if mode == "glr":
            alpha = decimal("NB_ALPHA")
            robust = boolean("ROBUST")
            if family == "nb":
                settings[tr("NB2 α (fixed)")] = alpha
            settings.update(
                {
                    tr("Robust standard errors"): yes_no(robust),
                    tr("Maximum IRLS iterations"): iters,
                    "IRLS-konvergenciatolerancia": tol,
                }
            )
            result = global_fit(
                design.x,
                sample.y,
                sample.offset,
                sample.values,
                terms,
                design,
                family,
                robust,
                level,
                iters,
                tol,
                alpha,
                threshold,
            )
            if assignments is not None:

                def estimator(values, observed, offset):
                    validate_y(observed, family)
                    cv_design = Design(values, intercept, scale)
                    beta, *_ = fit_weighted(
                        cv_design.x, observed, offset, np.ones(len(observed)), family, iters, tol, alpha
                    )
                    return lambda v, o: mean_response(cv_design.transform(v) @ beta + o, family)

                cv_fit, cv_stats, cv_report = cross_validate(
                    sample.values, sample.y, sample.offset, assignments, estimator, family, threshold, feedback
                )
                result.columns.update({"srl_cvfit": cv_fit, "srl_fold": assignments + 1})
                result.metrics.update({"CV " + key: value for key, value in cv_stats.items()})
                result.tables[tr("Cross-validation")] = cv_report
        elif local:
            adaptive = enum("BAND_MODE") == 0
            kernel = ["bisquare", "gaussian", "exponential"][enum("KERNEL")]
            search = ["golden", "grid", "manual"][enum("SEARCH")]
            criterion = ["aicc", "cv"][enum("CRITERION")]
            adjustment = ["enp", "bh", "raw"][enum("ADJUST")]
            full_df = enum("SIGMA_MODE") == 1
            spec = Bandwidth(
                adaptive,
                kernel,
                search,
                criterion,
                decimal("BANDWIDTH") if mode == "gwr" else 0.0,
                decimal("BW_MIN"),
                decimal("BW_MAX"),
                integer("GRID"),
            )
            if search != "manual":
                ignored = decimal("BANDWIDTH") > 0 if mode == "gwr" else bool(string("MANUAL_TERMS").strip())
                if ignored:
                    feedback.pushWarning(
                        tr(
                            "A manual bandwidth was given but Bandwidth is set to automatic search, so the manual value is ignored. Choose Manual value to use it."
                        )
                    )
            settings.update(
                {
                    "Kernel": KERNEL_NAMES[enum("KERNEL")],
                    tr("Neighbourhood"): tr("adaptive (neighbours)") if adaptive else tr("fixed (metres)"),
                    tr("Bandwidth"): SEARCH_NAMES[enum("SEARCH")],
                    tr("Criterion"): CRITERION_NAMES[criterion] if search != "manual" else None,
                    tr("Residual degrees of freedom in the Gaussian model"): (
                        ("n − 2 tr(S) + tr(SᵀS)" if full_df else "n − tr(S)") if family == "gaussian" else None
                    ),
                    tr("Given minimum"): spec.minimum or None,
                    tr("Given maximum"): spec.maximum or None,
                    tr("Local p correction"): {"enp": "ENP", "bh": "Benjamini–Hochberg", "raw": "nincs"}[adjustment],
                }
            )
            if mode == "gwr":
                settings.update({tr("Maximum IRLS iterations"): iters, "IRLS-konvergenciatolerancia": tol})
                result = gwr(
                    distance,
                    design.x,
                    sample.y,
                    sample.offset,
                    design,
                    terms,
                    family,
                    spec,
                    adjustment,
                    level,
                    iters,
                    tol,
                    threshold,
                    feedback,
                    full_df,
                )
            else:
                manual = []
                if search == "manual":
                    tokens = [v for v in re.split(r"[;\s]+", string("MANUAL_TERMS").strip()) if v]
                    try:
                        manual = [spec.validate_fixed(float(v), n, "MGWR.") for v in tokens]
                    except ValueError as ex:
                        raise ModelError(
                            tr("Give valid manual bandwidths separated by spaces or semicolons, with a decimal point. ")
                            + str(ex)
                        ) from ex
                    if len(manual) != len(terms):
                        raise ModelError(
                            tr("Exactly {0} bandwidths are needed ({1}), but {2} values were given.").format(
                                len(terms), ", ".join(terms), len(manual)
                            )
                        )
                    settings[tr("Manual bandwidths")] = ", ".join(f"{t} {v:g}" for t, v in zip(terms, manual))
                settings.update(
                    {
                        tr("Backfitting tolerance"): decimal("BACK_TOL"),
                        tr("Maximum iterations per stage"): integer("BACK_ITER"),
                    }
                )
                result = mgwr(
                    distance,
                    design.x,
                    sample.y,
                    design,
                    terms,
                    spec,
                    manual,
                    adjustment,
                    level,
                    integer("BACK_ITER"),
                    decimal("BACK_TOL"),
                    feedback,
                    full_df,
                )
        elif mode == "spatial":
            model = ["auto", "ols", "sar", "sem", "sac"][enum("SPATIAL_MODEL")]
            settings[tr("Model specification")] = SPATIAL_NAMES[enum("SPATIAL_MODEL")]
            result = spatial_fit(weights, design.x, sample.y, design, terms, model, level, feedback)
        elif mode == "explore":
            minimum = integer("MIN_SIZE")
            maximum = min(integer("MAX_SIZE"), len(x_names))
            if minimum > maximum:
                raise ModelError(tr("The minimum number of variables is larger than the possible maximum."))
            if sum(math.comb(len(x_names), size) for size in range(minimum, maximum + 1)) > 30000:
                raise ModelError(
                    tr(
                        "These settings would give more than 30 000 models. Narrow the candidates or the model size range."
                    )
                )
            moran_limit = decimal("MIN_MORAN")
            if moran_limit > 0 and weights is None:
                raise ModelError(tr("The Moran p filter needs a weights matrix."))
            settings.update(
                {
                    tr("Number of explanatory variables"): f"{minimum}–{maximum}",
                    tr("Minimum adjusted R²"): decimal("MIN_R2"),
                    "Maximum VIF": decimal("MAX_VIF"),
                    "Maximum HC3 p": decimal("MAX_P"),
                    "Minimum Jarque–Bera p": decimal("MIN_JB"),
                    "Minimum Moran p": moran_limit,
                }
            )
            result = exploratory(
                sample.values,
                sample.y,
                x_names,
                maximum,
                minimum,
                decimal("MIN_R2"),
                decimal("MAX_VIF"),
                decimal("MAX_P"),
                decimal("MIN_JB"),
                moran_limit,
                weights,
                permutations,
                seed,
                feedback,
            )
        else:
            method = ["forest", "xgb"][enum("ENGINE")]
            settings.update(
                {
                    tr("Method"): "Random Forest" if method == "forest" else "XGBoost",
                    tr("Classification"): yes_no(boolean("CLASSIFY")),
                    tr("Trees"): integer("TREES"),
                    tr("Tree depth"): integer("DEPTH"),
                    tr("Share of explanatory variables"): decimal("FEATURE_FRACTION"),
                    tr("Minimum leaf size"): integer("MIN_LEAF") if method == "forest" else None,
                    tr("Learning rate"): decimal("LEARNING") if method == "xgb" else None,
                    tr("Random seed"): seed,
                }
            )
            result = ensemble(
                sample.values,
                sample.y,
                x_names,
                method,
                boolean("CLASSIFY"),
                integer("TREES"),
                integer("DEPTH"),
                integer("MIN_LEAF"),
                decimal("FEATURE_FRACTION"),
                decimal("LEARNING"),
                integer("JOBS"),
                seed,
                feedback,
                assignments,
            )

        if weights is not None and "srl_resid" in result.columns:
            residual = result.columns.get("srl_innov", result.columns["srl_resid"])
            result.metrics.update(moran(residual, weights, permutations, seed, feedback))
            result.metrics[tr("Features without neighbours (W)")] = int(np.count_nonzero(weights.getnnz(axis=1) == 0))
            result.notes.append(
                tr(
                    "The exploratory Moran p-value comes from random permutations of the residuals or spatially filtered errors."
                )
            )
        if sample.skipped:
            result.notes.append(tr("Observations left out of the fit get empty result fields in the output layer."))
        if local:
            if adjustment == "enp":
                result.notes.append(
                    tr(
                        "The ENP-based correction multiplies the p-value by the effective number of parameters. In GWR the effective number of parameters is divided by the number of model terms. In MGWR every term has its own ENP. The multiplier is at least 1."
                    )
                )
            elif adjustment == "bh":
                result.notes.append(
                    tr("The Benjamini–Hochberg correction is applied to all local p-values of each coefficient.")
                )
            result.notes.append(
                tr(
                    "Local inference is conditional on the chosen model and bandwidth. −1 and +1 give the sign of a significant estimate, 0 marks a non-significant one."
                )
            )
        if cv_mode == "spatial":
            result.notes.append(
                tr(
                    "Spatial cross-validation builds contiguous bands along the main axis of the coordinates. For your own areal groups use the fold field option."
                )
            )

        if mode == "spatial":
            model_label = result.metrics[tr("Fitted specification")]
        elif mode == "ensemble":
            model_label = "Random Forest" if method == "forest" else "XGBoost"
        else:
            model_label = {
                "glr": GLR_TITLES[family],
                "gwr": GWR_TITLES.get(family),
                "mgwr": "MGWR",
                "explore": tr("Exploratory OLS"),
            }[mode]
        layer_name = f"{model_label} · {y_name} · {stamp}"
        preferred = local_field_names(terms) if local else {}
        if local and tr("Bandwidth (neighbours or m)") in result.metrics:
            result.metrics = {
                (
                    (tr("Bandwidth (neighbours)") if adaptive else tr("Bandwidth (m)"))
                    if key == tr("Bandwidth (neighbours or m)")
                    else key
                ): value
                for key, value in result.metrics.items()
            }
        settings[tr("Run started (local time)")] = stamp
        settings[tr("Output layer name")] = layer_name
        style = ["residual", "fitted", "coefficient", "none"][enum("STYLE")]
        coefficient = ""
        if local:
            field = string("STYLE_COEFFICIENT") if style == "coefficient" else ""
            if field and field not in x_names:
                raise ModelError(tr("The field chosen for the map must be one of the explanatory variables."))
            if field:
                coefficient = f"srl_b{x_names.index(field) + 1:02d}"
        progress(feedback, 86, tr("Writing output layers and report."))
        predicted_source = parameter("PREDICT", "Source") if mode in ("glr", "gwr", "mgwr", "ensemble") else None
        prediction = None
        if predicted_source:
            prediction_reader = (
                CoordinateReader(predicted_source, context, reader.crs, spherical, surface) if local else None
            )
            coefficient_only = local and boolean("COEF_ONLY")
            mapping = self.match(parameters, context)
            names = self.read_names(mapping, [*x_names, *([exposure] if exposure else [])])
            predictors = [] if coefficient_only else names[: len(x_names)]
            predicted_exposure = names[-1] if exposure and not coefficient_only else ""
            predicted_sample = read_sample(
                predicted_source, predictors, feedback, exposure=predicted_exposure, reader=prediction_reader
            )
            predicted_values = predicted_sample.values
            if coefficient_only:
                predicted_values = np.broadcast_to(design.mean, (len(predicted_sample.rows), len(x_names)))
            new_x = design.transform(predicted_values) if design is not None else predicted_values
            fit, extras = result.predict(new_x, predicted_sample.offset, predicted_sample.coords)
            new_cols = {} if coefficient_only else {"srl_fit": fit}
            if extras is not None:
                prefix = "b" if local else "prob"
                new_cols.update({f"srl_{prefix}{j:02d}": values for j, values in enumerate(extras.T)})
            if family == "logistic" and not coefficient_only:
                new_cols["srl_class"] = np.where(np.isfinite(fit), (fit >= threshold).astype(float), np.nan)
            prediction_aliases = labels_for(terms, new_cols)
            if mode == "ensemble" and tr("Probability fields") in result.tables:
                for field, label in result.tables[tr("Probability fields")][1]:
                    prediction_aliases[field] = tr("Class probability · {0:g}").format(label)
            if local and coefficient_only:
                failures = int(np.count_nonzero(~np.isfinite(extras).all(axis=1)))
            else:
                failures = int(np.count_nonzero(~np.isfinite(fit)))
            result.metrics[tr("Target features without a prediction")] = predicted_sample.skipped + failures
            if predicted_sample.skipped or failures:
                feedback.pushWarning(
                    tr("Some target records have no prediction because of missing data or a failed local fit.")
                )
            prediction = (predicted_sample, new_cols, prediction_aliases, coefficient_only)
        elif parameters.get("PREDICTIONS"):
            feedback.pushWarning(
                tr(
                    "A prediction output was set without a prediction layer, so no prediction was made. Choose a prediction layer to estimate new locations."
                )
            )

        aliases = labels_for(terms, result.columns)
        if mode == "ensemble" and tr("Probability fields") in result.tables:
            for field, label in result.tables[tr("Probability fields")][1]:
                aliases[field] = tr("Class probability · {0:g}").format(label)
        output, names = self.make_sink(
            parameters,
            "OUTPUT",
            context,
            source,
            sample,
            result.columns,
            feedback,
            aliases,
            style,
            layer_name,
            preferred,
            coefficient,
        )
        outputs = {"OUTPUT": output}
        prediction_fields = []
        if prediction:
            predicted_sample, new_cols, prediction_aliases, coefficient_only = prediction
            effective_parameters = dict(parameters)
            if not effective_parameters.get("PREDICTIONS"):
                effective_parameters["PREDICTIONS"] = QgsProcessingOutputLayerDefinition(
                    QgsProcessing.TEMPORARY_OUTPUT, context.project()
                )
            path, p_names = self.make_sink(
                effective_parameters,
                "PREDICTIONS",
                context,
                predicted_source,
                predicted_sample,
                new_cols,
                feedback,
                prediction_aliases,
                "coefficient" if coefficient_only else "fitted",
                " · ".join((model_label, tr("Coefficients") if coefficient_only else tr("Prediction"), y_name, stamp)),
                preferred,
                coefficient,
            )
            outputs["PREDICTIONS"] = path
            prediction_fields = [(mapped, prediction_aliases[key]) for key, mapped in p_names.items()]
        report_path = parameter("REPORT", "FileOutput")
        if report_path:
            write_text(
                report_path,
                make_report(
                    self.displayName(), result, self.with_selection(settings), names, aliases, prediction_fields
                ),
            )
            outputs["REPORT"] = report_path
        model_path = parameter("MODEL", "FileOutput") if mode == "glr" and parameters.get("MODEL") else ""
        if model_path:
            model_document = {
                "format": "Spatial Statistics Studio GLR",
                "version": 1,
                "family": family,
                "response": y_name,
                "predictors": x_names,
                "exposure": exposure,
                "intercept": intercept,
                "classification_threshold": threshold,
                "nb_alpha": decimal("NB_ALPHA") if family == "nb" else None,
                **result.model,
            }
            write_json(model_path, model_document)
            outputs["MODEL"] = model_path
        progress(feedback, 100, tr("Finished."))
        return outputs


class ApplyModel(Tool):
    def name(self):
        return "apply_glr"

    def displayName(self):
        return tr("Apply a saved GLR model (JSON)")

    def shortHelpString(self):
        return help_html(
            tr(
                "Predict onto a new layer with a GLR model saved earlier to a JSON file, without refitting. When you fit the model now this is not needed, because the Prediction layer parameter of the GLR / OLS tool predicts in the same run."
            ),
            [
                tr(
                    "In the GLR / OLS tool set the Reusable GLR model file in the Advanced Parameters and run the model."
                ),
                tr("Here choose the saved JSON file and the layer to predict onto."),
                tr("If the target layer uses other field names, fill in the field matching."),
            ],
            tr(
                "The srl_fit field of the output layer is the prediction. For a logistic model srl_class is the predicted class."
            ),
        )

    def helpUrl(self):
        return guide_url("outputs")

    def createInstance(self):
        return ApplyModel()

    def initAlgorithm(self, config=None):
        self.add(QgsProcessingParameterFile("MODEL", tr("Saved GLR model (JSON)"), extension="json"))
        self.source("INPUT", tr("Prediction layer (estimates for new locations)"))
        self.prediction_mapping()
        self.sink("OUTPUT", tr("Prediction output layer"))

    def processAlgorithm(self, parameters, context, feedback):
        return self.translate_errors(lambda: self.run_prediction(parameters, context, feedback))

    def run_prediction(self, parameters, context, feedback):
        stamp = run_stamp()
        path = self.parameterAsFile(parameters, "MODEL", context)
        try:
            model = json.loads(Path(path).read_text(encoding="utf-8"))
            predictors, family, exposure = model["predictors"], model["family"], model.get("exposure", "")
            intercept, threshold = model["intercept"], float(model["classification_threshold"])
            coefficients = np.asarray(model["coefficients"], dtype=float)
            if (
                model.get("format")
                not in ("Spatial Statistics Studio GLR", "Spatial Statistics Lab GLR", "Spatial Regression Lab GLR")
                or model["version"] != 1
                or family not in FAMILIES
                or not isinstance(predictors, list)
                or not predictors
                or any(not isinstance(v, str) or not v for v in predictors)
                or not isinstance(exposure, str)
                or not isinstance(intercept, bool)
                or not 0 <= threshold <= 1
                or coefficients.shape != (len(predictors) + int(intercept),)
                or not np.isfinite(coefficients).all()
            ):
                raise ValueError()
        except (KeyError, AttributeError, TypeError, ValueError) as ex:
            raise ModelError(tr("This JSON is not a compatible GLR model of this plugin.")) from ex
        source = self.parameterAsSource(parameters, "INPUT", context)
        if not source:
            raise ModelError(tr("Choose a valid prediction layer."))
        names = self.read_names(self.match(parameters, context), [*predictors, *([exposure] if exposure else [])])
        sample = read_sample(source, names[: len(predictors)], feedback, exposure=names[-1] if exposure else "")
        x = np.column_stack((np.ones(len(sample.rows)), sample.values)) if intercept else sample.values
        fit = mean_response(x @ coefficients + sample.offset, family)
        columns = {"srl_fit": fit}
        if family == "logistic":
            columns["srl_class"] = np.where(np.isfinite(fit), (fit >= threshold).astype(float), np.nan)
        output, _ = self.make_sink(
            parameters,
            "OUTPUT",
            context,
            source,
            sample,
            columns,
            feedback,
            labels_for([], columns),
            "fitted",
            tr("{0} · Prediction · {1}").format(GLR_TITLES[family], stamp),
        )
        if sample.skipped or not np.isfinite(fit).all():
            feedback.pushWarning(
                tr("Some target records have no finite prediction because of missing data or a numerical error.")
            )
        progress(feedback, 100)
        return {"OUTPUT": output}
