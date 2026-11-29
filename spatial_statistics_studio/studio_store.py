"""Plain-Python helpers for Studio run records and report summaries."""

from html.parser import HTMLParser
from pathlib import Path
import csv
import json
import uuid
from datetime import datetime


class ReportTables(HTMLParser):
    """Read the first-party report's two-column summary and settings tables."""

    # Report headings in every interface language, including those of earlier versions.
    HEADINGS = {
        "Summary": "metrics",
        "Összefoglaló": "metrics",
        "Settings": "settings",
        "Beállítások": "settings",
        "Modellbeállítások": "settings",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.data = {"metrics": [], "settings": []}
        self.heading = None
        self.in_heading = False
        self.in_table = False
        self.in_cell = False
        self.row = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "h2":
            self.in_heading = True
            self.parts = []
            self.heading = None
        elif tag == "table":
            self.in_table = self.heading is not None
        elif self.in_table and tag == "tr":
            self.row = []
        elif self.in_table and tag == "td":
            self.in_cell = True
            self.parts = []

    def handle_data(self, text):
        if self.in_heading or self.in_cell:
            self.parts.append(text)

    def handle_endtag(self, tag):
        if tag == "h2" and self.in_heading:
            self.heading = self.HEADINGS.get("".join(self.parts).strip())
            self.in_heading = False
        elif tag == "td" and self.in_cell:
            self.row.append(" ".join("".join(self.parts).split()))
            self.in_cell = False
        elif tag == "tr" and self.in_table and len(self.row) == 2:
            self.data[self.heading].append(self.row[:])
        elif tag == "table" and self.in_table:
            self.in_table = False
            self.heading = None


def read_report(path):
    parser = ReportTables()
    try:
        with Path(path).open(encoding="utf-8") as stream:
            # Stream input; charts can contain large embedded JSON.
            for chunk in iter(lambda: stream.read(65536), ""):
                parser.feed(chunk)
        parser.close()
    except (OSError, UnicodeError, ValueError):
        return {"metrics": [], "settings": []}
    return parser.data


def new_record(algorithm, title, outputs, report=None):
    summary = read_report(report) if report else {"metrics": [], "settings": []}
    return {
        "id": uuid.uuid4().hex,
        "time": datetime.now().isoformat(timespec="seconds"),
        "algorithm": algorithm,
        "title": title,
        "outputs": outputs,
        **summary,
    }


def decode_records(raw):
    try:
        records = json.loads(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(records, list):
        return []
    return [
        r
        for r in records
        if isinstance(r, dict)
        and all(isinstance(r.get(k), str) for k in ("id", "time", "algorithm", "title"))
        and isinstance(r.get("outputs"), list)
        and all(
            isinstance(o, dict) and all(isinstance(o.get(k), str) for k in ("key", "value", "layer", "label"))
            for o in r["outputs"]
        )
        and all(
            isinstance(r.get(k), list)
            and all(isinstance(p, list) and len(p) == 2 and all(isinstance(x, str) for x in p) for p in r[k])
            for k in ("metrics", "settings")
        )
    ][:200]


def comparison(records):
    """Align identical report labels; never invent values or merge unlike measures."""
    rows = {}
    for i, rec in enumerate(records):
        for section in ("metrics", "settings"):
            counts = {}
            for label, value in rec[section]:
                counts[label] = counts.get(label, 0) + 1
                key = (section, label, counts[label])
                rows.setdefault(key, [""] * len(records))[i] = value
    return [
        (section, label if occurrence == 1 else f"{label} ({occurrence})", *values)
        for (section, label, occurrence), values in rows.items()
    ]


def export_comparison(path, records):
    # Prevent spreadsheet formula injection while preserving ordinary negative numbers.
    def safe(value):
        value = str(value)
        if value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
            try:
                float(value)
            except ValueError:
                return "'" + value
        return value

    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["section", "measure", *[safe(r["time"] + " · " + r["title"] + " · " + r["id"][:8]) for r in records]]
        )
        for row in comparison(records):
            writer.writerow([safe(v) for v in row])
