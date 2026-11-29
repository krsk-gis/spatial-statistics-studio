"""Builds the plugin ZIP for the QGIS plugin repository: dist/Spatial_Statistics_Studio_v<version>.zip"""
import configparser
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "spatial_statistics_studio"
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".ts"}  # the compiled .qm translations are shipped, the .ts sources are not needed

meta = configparser.ConfigParser(interpolation=None)
meta.read(PLUGIN / "metadata.txt", encoding="utf-8")
version = meta["general"]["version"]
target = ROOT / "dist" / f"Spatial_Statistics_Studio_v{version}.zip"
target.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(PLUGIN.rglob("*")):
        if path.is_dir() or SKIP_DIRS & set(path.parts) or path.suffix in SKIP_SUFFIXES:
            continue
        archive.write(path, path.relative_to(ROOT))
print(target)
