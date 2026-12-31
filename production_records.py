"""Maintain an Excel copy of the scanner's retained CSV history."""
import csv
import json
import logging
import os
import subprocess
import threading
import io
import tempfile
from datetime import date
from pathlib import Path

from flask import jsonify, request, send_file


def add_plate_size_column(path):
    """Upgrade the active log once. Historical size values remain blank."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if "plate_size" in header:
            return
        rows = list(reader)
    pending = path.with_suffix(".pending")
    try:
        with pending.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([*header, "plate_size"])
            for row in rows:
                if row:
                    writer.writerow([*row, ""])
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class ProductionRecords:
    def __init__(self, source, tally_lock):
        self.source = source
        self.tally_lock = tally_lock
        self.workbook = source.with_name("production.xlsx")
        self.root = Path(__file__).resolve().parent
        self.node = Path(os.getenv("PRODUCTION_EXCEL_NODE") or (
            Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe"
        ))
        self._exported = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._sync, daemon=True)

    def start(self):
        self._worker.start()
        self.refresh()

    def refresh(self):
        self._wake.set()

    def stop(self):
        self._stop.set()
        self._wake.set()

    def rows(self, include_reset_history=False):
        with self.tally_lock:
            paths = sorted(self.source.parent.glob(self.source.stem + "_*.csv"))
            if include_reset_history:
                paths = sorted(self.source.parent.glob(
                    "production-archive-*/" + self.source.stem + "_*.csv"
                )) + paths
            if self.source.exists():
                paths.append(self.source)
            records = {}
            for path in paths:
                with path.open(newline="", encoding="utf-8-sig") as handle:
                    for row in csv.DictReader(handle):
                        try:
                            if row["result"] not in ("correct", "overcount", "undercount", "recorded"):
                                continue
                            records[row["job_id"]] = [row["time"], row["job_id"],
                                int(row["count"]), int(row["expected"]) if row["expected"] else None, row["result"], row.get("plate_size") or None]
                        except (KeyError, TypeError, ValueError):
                            continue
        return sorted(records.values(), key=lambda row: row[0])

    def build_workbook(self, rows, destination):
        process = subprocess.run([str(self.node), str(self.root / "production_excel.mjs"), str(destination)],
                       input=json.dumps(rows).encode("utf-8"), capture_output=True,
                       check=False, timeout=90, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if process.returncode:
            raise RuntimeError(process.stderr.decode("utf-8", errors="replace")[-2000:])

    def export(self, rows):
        temp = self.workbook.with_name("production.pending.xlsx")
        temp.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.build_workbook(rows, temp)
            temp.replace(self.workbook)
            self._exported = rows
        finally:
            temp.unlink(missing_ok=True)

    def _sync(self):
        while not self._stop.is_set():
            self._wake.wait(30)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                rows = self.rows()
                if rows != self._exported or not self.workbook.is_file():
                    self.export(rows)
            except Exception:
                logging.exception("Production Excel copy could not be updated")

    def snapshot(self, target):
        rows = self.rows()
        today = date.today().isoformat()
        baseline_path = self.source.with_name("daily-display-baseline.json")
        try:
            baseline = json.loads(baseline_path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            baseline = {}
        excluded = set(baseline.get("jobs", ())) if baseline.get("date") == today else set()
        daily = [row for row in rows if row[0][:10] == today and row[1] not in excluded]
        return jsonify(total=len(rows), plates=sum(row[2] for row in rows),
                       daily_scans=len(daily),
                       daily_production=sum(row[2] for row in daily if row[2] == target),
                       daily_target=target,
                       recent=list(reversed(rows[-20:])),
                       excel=self.workbook.is_file(), excel_current=self._exported == rows)

    def download(self):
        start = request.args.get("from", "")
        end = request.args.get("to", "")
        if start or end:
            try:
                first = date.fromisoformat(start) if start else date.min
                last = date.fromisoformat(end) if end else date.max
                if first > last:
                    raise ValueError()
            except ValueError:
                return jsonify(error="Enter valid dates with From on or before To."), 400
            selected = []
            for row in self.rows(include_reset_history=True):
                try:
                    day = date.fromisoformat(row[0][:10])
                except (ValueError, TypeError):
                    continue
                if first <= day <= last:
                    selected.append(row)
            try:
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "production.xlsx"
                    self.build_workbook(selected, path)
                    content = io.BytesIO(path.read_bytes())
            except Exception:
                logging.exception("Could not generate dated production workbook")
                return jsonify(error="Could not generate the Excel download."), 503
            name = f"production_{first if start else 'earliest'}_to_{last if end else 'latest'}.xlsx"
            return send_file(content, download_name=name, as_attachment=True, max_age=0)
        if not self.workbook.is_file():
            return jsonify(error="The production workbook is being prepared."), 503
        return send_file(self.workbook, as_attachment=True, max_age=0)

