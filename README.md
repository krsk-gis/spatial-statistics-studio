# Spatial Statistics Studio

A QGIS plugin for spatial statistics: spatial regression, density-based and spatially constrained clustering, point pattern analysis, spatial autocorrelation, geostatistics (variogram and kriging) and multiscale (MAUP) grid analysis. Every tool runs in the QGIS Processing Toolbox, writes styled map layers and an interactive HTML report, and is available in English and Hungarian.

![Studio panel](docs/images/studio.png)

## Tools

| Group | Tools |
|---|---|
| Point pattern analysis | Standard deviational ellipse (ArcGIS Pro scaling by default), kernel density estimation (fixed or adaptive Gaussian), average nearest neighbour, Ripley K / L with CSR envelopes in a rectangle or polygon |
| Clustering | HDBSCAN with membership strength, GLOSH outlier score and condensed tree, OPTICS with an interactive reachability plot and Xi cluster hierarchy, parameter sensitivity analysis, per-cluster statistics and hulls, SCMC spatially constrained multivariate clustering (SKATER regionalisation, as in ArcGIS Pro) with automatic number of clusters, membership probability and box plots |
| Spatial autocorrelation | Spatial weights diagnostics, global Moran I and Geary C (analytical and permutation inference), local Moran I (LISA, GeoDa conventions), Getis–Ord Gi* |
| Geostatistics | Empirical variogram (Matheron or Cressie–Hawkins) with spherical, exponential, Gaussian and Matérn models, directional variograms, variogram map and anisotropy suggestion, trend removal, ordinary, simple and universal kriging with standard error raster, local or global neighbourhood, anisotropy and leave-one-out cross-validation |
| Multiscale analysis | Square or hexagonal grids of several sizes and four origin shifts, Moran I, Geary C, Gi* and LISA per scenario, area-based hot spot overlap |
| Regression | Exploratory OLS, GLR (OLS, logistic, Poisson, negative binomial), spatial autoregression (SAR, SEM, SAC), GWR / GWPR, MGWR, Random Forest and XGBoost |
| Diagnostics | Self-test of the installation |

The **Studio** panel lists the tools in methodological order, from descriptive and exploratory methods to explanatory models. It keeps a run history per project, compares runs, archives reports, and can be customised (colour themes, icon styles, text size, tool order, hidden tools, recent tools).

## Installation

Requires QGIS 3.40 or later, including QGIS 4 (Qt6). One ZIP serves both. NumPy and SciPy ship with QGIS. Random Forest needs scikit-learn and XGBoost needs the xgboost package, both optional.

* **From the QGIS plugin repository:** *Plugins ▸ Manage and Install Plugins*, search for *Spatial Statistics Studio*.
* **From a ZIP file:** download `Spatial_Statistics_Studio_vX.Y.Z.zip` from [Releases](https://github.com/krsk-gis/spatial-statistics-studio/releases), then *Plugins ▸ Manage and Install Plugins ▸ Install from ZIP*.

If an earlier version called *Spatial Statistics Lab* or *Spatial Regression Lab* is installed, uninstall it first.

## Quick start

1. Open the Studio from the toolbar icon. Its menu also loads three synthetic sample layers (urban microclimate grid, traffic accident points, air temperature stations).
2. Pick a tool, run it in the standard QGIS dialog. Only the settings most analyses need are visible, the rest are under *Advanced parameters*.
3. Open the HTML report with the button in the message bar. It contains the charts, tables, settings and methodological notes.

The full user and methods guide is bundled with the plugin (`guide_en.html`, `guide_hu.html`) and opens from the plugin menu.

![OPTICS reachability plot with the Xi cluster hierarchy](docs/images/optics_reachability.png)

![Gi* hot spots on a 500 m hexagonal grid](docs/images/maup_hexagons.png)

## Validation

The numerical results were checked against established libraries.

| Method | Reference |
|---|---|
| OLS, GLM families | statsmodels |
| GWR, MGWR | mgwr |
| SAR, SEM, SAC | spreg |
| HDBSCAN, OPTICS | scikit-learn, hdbscan |
| SCMC (SKATER) | spopt (PySAL) |
| Moran I, Geary C, LISA, Gi* | esda (PySAL) |
| Ripley K / L, nearest neighbour | pointpats (PySAL) |
| Variogram, kriging | PyKrige, GSTools |

Deterministic outputs match the references to numerical precision. Permutation-based p-values agree in distribution. The geostatistics core can be checked without QGIS with `python tests/geostat_reference_test.py` (needs PyKrige and GSTools).

## Self-test

*Diagnostics ▸ Self-test* runs every tool on the bundled sample data and compares the results with stored reference values (relative tolerance 10⁻⁶). Run it after updating QGIS or the plugin. If a test fails, please attach its HTML report to an [issue](https://github.com/krsk-gis/spatial-statistics-studio/issues).

![Self-test report](docs/images/self_test.png)

The same test runs from the QGIS Python console:

```python
from spatial_statistics_studio.selftest import run
run()
```

## Building the ZIP

```bash
python scripts/build_zip.py
```

The archive is written to `dist/` and contains the plugin folder only, as the QGIS plugin repository expects.

## Magyarul

A Spatial Statistics Studio QGIS-bővítmény térbeli regressziót, sűrűségalapú klaszterezést, pontmintázat-elemzést, térbeli autokorrelációt, geostatisztikát (variogram és krigelés) és többléptékű (MAUP) rácselemzést kínál a Processing eszköztárban. A felület, a jelentések és a módszertani útmutató magyarul is elérhetők, a nyelvet a QGIS beállítása határozza meg. Hibát az [Issues](https://github.com/krsk-gis/spatial-statistics-studio/issues) oldalon lehet bejelenteni, lehetőleg az önellenőrzés HTML-jelentésével együtt.

## Licence

GNU General Public License v2.0 or later, see [LICENSE](LICENSE).

## Author

Olivér Kriska, University of Szeged, Department of Human Geography · [gis@krsk.hu](mailto:gis@krsk.hu) · ORCID [0000-0003-3561-8153](https://orcid.org/0000-0003-3561-8153)
