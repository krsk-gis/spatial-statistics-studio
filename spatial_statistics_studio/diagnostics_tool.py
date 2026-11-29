"""Processing tool that runs the built-in self-test."""

from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingOutputNumber,
    QgsProcessingParameterFileDestination,
)

from .i18n import tr
from .processing_provider import Tool, guide_url, help_html


class SelfTestTool(Tool):
    def name(self):
        return "self_test"

    def displayName(self):
        return tr("Self-test (check the installation)")

    def group(self):
        return tr("Diagnostics")

    def groupId(self):
        return "diagnostics"

    def createInstance(self):
        return type(self)()

    def helpUrl(self):
        return guide_url("self-test")

    def flags(self):
        # Runs the other tools one after the other, so it stays in the main thread.
        return super().flags() | QgsProcessingAlgorithm.Flag.FlagNoThreading

    def shortHelpString(self):
        return help_html(
            tr(
                "Runs every tool on the bundled sample data and compares the results with stored reference values. "
                "Use it after installing or updating QGIS, Python libraries or the plugin."
            ),
            [
                tr("Click Run. The test takes a few seconds."),
                tr("Open the HTML report. Every row should be Passed or Skipped."),
                tr("If a test fails, send the report to the maintainer."),
            ],
            tr("HTML report with the software environment and one row per test."),
        )

    def initAlgorithm(self, config=None):
        self.add(
            QgsProcessingParameterFileDestination(
                "REPORT", tr("HTML report"), fileFilter="HTML (*.html)", defaultValue=QgsProcessing.TEMPORARY_OUTPUT
            )
        )
        self.addOutput(QgsProcessingOutputNumber("FAILED", tr("Failed tests")))

    def processAlgorithm(self, parameters, context, feedback):
        from . import selftest

        rows = selftest.run_cases(feedback)
        path = self.parameterAsFileOutput(parameters, "REPORT", context)
        failed = selftest.report(rows, path)
        for name, status, detail, seconds in rows:
            (feedback.reportError if status == "fail" else feedback.pushInfo)(f"{status.upper():5} {name}: {detail}")
        return {"REPORT": path, "FAILED": failed}
