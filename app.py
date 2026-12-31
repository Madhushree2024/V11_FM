"""Local plate counter with a read-only LAN production dashboard."""
import argparse
import csv
import hashlib
import hmac
import json
import logging
import os
import shutil
import socket
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename
from werkzeug.serving import WSGIRequestHandler

from counter import Settings, count_image, count_video, metadata, read_stack_image
from hardware import COMMANDS, REPLAY_WINDOW_SECONDS, HardwareLink
from live import (LiveScan, MAX_FRAME_BYTES, MAX_SECONDS, TARGET_FPS,
                  read_capture_diagnostics, read_frame_metadata)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
ERRORS = Path(os.environ.get("ERRORS_DIR") or ROOT / "errors")
# Every finished scan is logged here so the page can show "N wrong out of M scans".
SCAN_LOG = Path(os.environ.get("SCAN_LOG") or ERRORS / "scan_log.csv")
tally_lock = threading.Lock()
from production_records import ProductionRecords, add_plate_size_column
production_records = ProductionRecords(SCAN_LOG, tally_lock)
_dashboard_change = threading.Event()


def notify_dashboard():
    global _dashboard_change
    with tally_lock:
        previous = _dashboard_change
        _dashboard_change = threading.Event()
        previous.set()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024
executor = ThreadPoolExecutor(max_workers=1)
cleanup_executor = ThreadPoolExecutor(max_workers=1)
jobs = {}
live_sessions = {}
closing_scans = set()
lock = threading.RLock()
hardware_link = HardwareLink()
ALLOWED = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
ALLOWED_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# A capturing scan with no frames for this long is treated as abandoned.
# Keep this below the ESP32's PC_ACK_TIMEOUT_MS so a dead scan clears before
# the controller gives up waiting for CMD:GO.
SCAN_DISCONNECT_SECONDS = 5
# How many finished scans (and their data folders) to keep.
KEEP_FINISHED_JOBS = 5


@app.context_processor
def versioned_assets():
    def asset_url(filename):
        digest = hashlib.sha256((ROOT / "static" / filename).read_bytes()).hexdigest()[:12]
        return url_for("static", filename=filename, v=digest)
    return {"asset_url": asset_url}


@app.after_request
def fresh_local_app(response):
    # This app is updated in place. Old camera scripts cannot safely consume
    # a newer live-response contract from a restarted server.
    if request.endpoint != "production_stream":
        response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return response


def close_scan(job_id, scan):
    try:
        scan.close()
    finally:
        with lock:
            closing_scans.discard(job_id)


def expire_disconnected_scans():
    """Called under lock. Schedule cleanup for abandoned camera scans."""
    for job_id, scan in list(live_sessions.items()):
        if jobs[job_id]["status"] != "capturing" or not scan.lock.acquire(blocking=False):
            continue
        try:
            if time.monotonic()-scan.last_received <= SCAN_DISCONNECT_SECONDS:
                continue
            live_sessions.pop(job_id, None)
            closing_scans.add(job_id)
            jobs[job_id].update(status="error", message="Camera scan disconnected. Start a new scan.")
            cleanup_executor.submit(close_scan, job_id, scan)
        finally:
            scan.lock.release()


def watch_disconnected_scans(stop):
    while not stop.wait(1):
        with lock:
            expire_disconnected_scans()


def prune_old_jobs(keep=KEEP_FINISHED_JOBS):
    """Called under lock. Return directories to delete after releasing it."""
    finished = [job_id for job_id, job in jobs.items()
                if job["status"] in {"complete", "error", "cancelled"}
                and job_id not in live_sessions and job_id not in closing_scans]
    expired = finished[:-keep] if keep else finished
    for job_id in expired:
        jobs.pop(job_id, None)
    return [DATA / job_id for job_id in expired]


def delete_job_data(directories):
    for directory in directories:
        shutil.rmtree(directory, ignore_errors=True)


def read_settings(payload):
    if not isinstance(payload, dict):
        raise ValueError("Settings must be an object.")
    settings = Settings(**{k: payload[k] for k in Settings.__dataclass_fields__ if k in payload})
    settings.validate()
    return settings


def job_directory(job_id):
    try:
        if str(uuid.UUID(job_id)) != job_id:
            raise ValueError()
    except ValueError:
        return None
    directory = DATA / job_id
    return directory if directory.is_dir() else None


@app.before_request
def local_requests_only():
    # Expose only the read-only dashboard. A LAN client can forge a Host header.
    if request.endpoint in {"dashboard", "production_stream"} and request.method in {"GET", "HEAD"}:
        return
    if request.remote_addr not in {"127.0.0.1", "::1"}:
        return jsonify(error="Scanner controls and files are local only."), 403
    host = request.host.split(":")[0]
    if host not in {"127.0.0.1", "localhost"}:
        return jsonify(error="Use http://127.0.0.1 to open this app."), 403
    if request.method == "POST" and request.headers.get("Origin"):
        from urllib.parse import urlsplit
        if urlsplit(request.headers["Origin"]).netloc != request.host:
            return jsonify(error="Please upload files from this app's own page."), 403


@app.get("/")
def home():
    return render_template("index.html")


@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(_error):
    return jsonify(error="File is too large. Choose a file under 1 GB."), 413


@app.post("/api/upload")
def upload():
    image = request.files.get("image")
    media = image if image is not None else request.files.get("video")
    is_image = image is not None
    suffix = Path(media.filename).suffix.lower() if media and media.filename else ""
    if suffix not in (ALLOWED_IMAGES if is_image else ALLOWED):
        return jsonify(error="Choose a JPG, PNG, WebP or BMP image, or an MP4, MOV, AVI, MKV or M4V video."), 400
    job_id = str(uuid.uuid4())
    directory = DATA / job_id
    directory.mkdir()
    filename = secure_filename(media.filename) or f"upload{suffix}"
    path = directory / (f"source{suffix}" if is_image else filename)
    try:
        media.save(path)
        info, frame = read_stack_image(path) if is_image else metadata(path)
        if not is_image and info["duration"] > 600:
            raise ValueError("Please use a clip of 10 minutes or less.")
        preview_width = min(960, frame.shape[1])
        preview = cv2.resize(frame, (preview_width, max(1, round(frame.shape[0] * preview_width/frame.shape[1]))),
                             interpolation=cv2.INTER_AREA if is_image else cv2.INTER_LINEAR)
        if not cv2.imwrite(str(directory / "preview.jpg"), preview):
            raise OSError("Cannot save the preview. Check available disk space.")
        media_type = "image" if is_image else "video"
        with lock:
            jobs[job_id] = {"status": "ready", "progress": 0, "path": path,
                            "message": "Ready to count", "name": filename, media_type: info}
        return jsonify(id=job_id, name=media.filename, preview=f"/files/{job_id}/preview.jpg",
                       **{media_type: info})
    except (ValueError, OSError, cv2.error) as exc:
        shutil.rmtree(directory, ignore_errors=True)
        return jsonify(error=str(exc)), 400


def process(job_id, settings):
    def progress(percent, message):
        with lock:
            jobs[job_id].update(progress=round(percent), message=message)
    try:
        (DATA / job_id / "error_name.txt").unlink(missing_ok=True)
        job = jobs[job_id]
        if "image" in job:
            result = count_image(job["path"], DATA / job_id, settings, progress, source_name=job["name"])
        else:
            result = count_video(job["path"], DATA / job_id, settings, progress)
        record_scan(job_id, result.get("count"))
        with lock:
            jobs[job_id].update(status="complete", result=result, progress=100)
    except Exception:
        logging.exception("Plate counting failed")
        with lock:
            jobs[job_id].update(status="error", message="Counting failed. Check the uploaded file and crop, then try again. See the terminal for details.")


@app.post("/api/jobs/<job_id>/count")
def start_count(job_id):
    try:
        settings = read_settings(request.get_json(silent=True) or {})
    except (TypeError, ValueError) as exc:
        return jsonify(error=f"Invalid settings: {exc}"), 400
    with lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify(error="Upload the file again to start a new session."), 404
        if job["status"] in {"processing", "queued"}:
            return jsonify(error="This file is already being counted."), 409
        expire_disconnected_scans()
        if any(other["status"] in {"processing", "queued", "capturing"} for other in jobs.values()):
            return jsonify(error="Another scan is active. Finish or cancel it first."), 409
        job.update(status="processing", progress=0, message="Starting…")
    executor.submit(process, job_id, settings)
    return jsonify(status="processing")


@app.post("/api/live/start")
def live_start():
    try:
        payload = request.get_json(silent=True) or {}
        settings = read_settings(payload)
        preview_enabled = payload.get("preview_enabled", True)
        if type(preview_enabled) is not bool:
            raise ValueError("Live count preview must be on or off.")
    except (TypeError, ValueError) as exc:
        return jsonify(error=f"Invalid settings: {exc}"), 400
    with lock:
        expire_disconnected_scans()
        if any(j["status"] in {"processing", "queued", "capturing"} for j in jobs.values()):
            return jsonify(error="Another scan is active. Finish or cancel it first."), 409
        job_id = str(uuid.uuid4())
        try:
            scan = LiveScan(DATA / job_id, settings, preview_enabled=preview_enabled)
        except OSError:
            logging.exception("Cannot create live session")
            return jsonify(error="Cannot create a local scan folder. Check disk space."), 500
        live_sessions[job_id] = scan
        jobs[job_id] = {"status": "capturing", "progress": 0, "message": "Scan both ends of the stack",
                        "path": DATA / job_id / "live_scan.avi"}
        expired = prune_old_jobs()
    if expired:
        cleanup_executor.submit(delete_job_data, expired)
    return jsonify(id=job_id, max_seconds=MAX_SECONDS, target_fps=TARGET_FPS)


@app.post("/api/live/<job_id>/frame")
def live_frame(job_id):
    received_at = time.monotonic()
    with lock:
        scan = live_sessions.get(job_id)
        if not scan or jobs[job_id]["status"] != "capturing":
            return jsonify(error="Live scan not found. Start a new scan."), 404
    if request.content_length and request.content_length > MAX_FRAME_BYTES:
        return jsonify(error="Camera frame is too large."), 413
    read_started = time.perf_counter()
    encoded = request.stream.read(MAX_FRAME_BYTES + 1)
    body_read_seconds = time.perf_counter() - read_started
    try:
        timing = read_frame_metadata(request.headers.get('X-Frame-Metadata'))
        answer = scan.add_frame(encoded, timing, received_at,
                                request.headers.get("X-Preview-Frame", type=int),
                                body_read_seconds=body_read_seconds)
    except (ValueError, cv2.error, OSError) as exc:
        return jsonify(error=str(exc)), 400
    with lock:
        job = jobs.get(job_id)
        if live_sessions.get(job_id) is scan and job["status"] == "capturing":
            job["received_frames"] = answer["received_frames"]
            if answer["result"] is not None:
                job["result"] = answer["result"]
    return jsonify(answer)


def complete_live_scan(job_id, scan, diagnostics, background):
    try:
        result = scan.finish(diagnostics)
    except (ValueError, cv2.error, OSError) as exc:
        if background:
            scan.close()
        with lock:
            jobs[job_id].update(status="error" if scan.closed else "capturing", message=str(exc))
            if scan.closed:
                live_sessions.pop(job_id, None)
        return {"error": str(exc)}, 400
    except Exception:
        logging.exception("Live scan finalization failed")
        scan.close()
        message = "The camera scan could not finish. Start a new scan."
        with lock:
            jobs[job_id].update(status="error", message=message)
            live_sessions.pop(job_id, None)
        return {"error": message}, 500
    record_scan(job_id, result.get("count"))
    with lock:
        jobs[job_id].update(status="complete", result=result, progress=100, message="Count complete")
        live_sessions.pop(job_id, None)
    return {"result": result}, 200


@app.post("/api/live/<job_id>/finish")
def live_finish(job_id):
    try:
        diagnostics = read_capture_diagnostics(request.get_json(silent=True)) if request.is_json else None
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    with lock:
        scan = live_sessions.get(job_id)
        if not scan or jobs[job_id]["status"] != "capturing":
            return jsonify(error="Live scan not found. Start a new scan."), 404
        jobs[job_id].update(status="processing", message="Finishing the camera scan…")
    if request.headers.get("Prefer") == "respond-async":
        executor.submit(complete_live_scan, job_id, scan, diagnostics, True)
        return jsonify(status="processing"), 202
    payload, code = complete_live_scan(job_id, scan, diagnostics, False)
    return jsonify(payload), code


@app.post("/api/live/<job_id>/cancel")
def live_cancel(job_id):
    with lock:
        scan = live_sessions.get(job_id)
        if not scan:
            return jsonify(error="Live scan not found."), 404
        if jobs[job_id]["status"] == "processing":
            return jsonify(error="This scan is already finishing."), 409
        jobs[job_id].update(status="cancelled", message="Live scan cancelled")
        live_sessions.pop(job_id, None)
        closing_scans.add(job_id)
    if request.headers.get("Prefer") == "respond-async":
        cleanup_executor.submit(close_scan, job_id, scan)
        return jsonify(status="cancelled")
    close_scan(job_id, scan)
    return jsonify(status="cancelled")


@app.get("/api/hardware/status")
def hardware_status():
    return jsonify(hardware_link.status())


@app.get("/api/hardware/stream")
def hardware_stream():
    """Server-sent events from the scanner controller.

    A fresh connection only sees events from now on, so an old HOMED can never
    start a scan. A reconnect (Last-Event-ID) replays what it missed, but only
    from the last few seconds.
    """
    if not hardware_link.enabled:
        return jsonify(error="Hardware support is disabled."), 404
    last_id = request.headers.get("Last-Event-ID", type=int)
    current = hardware_link.last_seq
    after = current if last_id is None or last_id > current else last_id

    def generate():
        position = after
        yield f"event: status\ndata: {json.dumps(hardware_link.status())}\n\n"
        if last_id is not None:
            for event in hardware_link.events_after(position, max_age=REPLAY_WINDOW_SECONDS):
                position = event["seq"]
                yield f"id: {position}\nevent: hw\ndata: {json.dumps(_public_event(event))}\n\n"
            position = max(position, current)
        while True:
            events = hardware_link.wait_for_events(position, 15)
            if not events:
                yield ": keepalive\n\n"
                continue
            for event in events:
                position = event["seq"]
                yield f"id: {position}\nevent: hw\ndata: {json.dumps(_public_event(event))}\n\n"

    response = Response(generate(), mimetype="text/event-stream")
    response.headers["X-Accel-Buffering"] = "no"
    return response


def _public_event(event):
    return {"seq": event["seq"], "type": event["type"], "detail": event["detail"],
            "age_ms": round((time.monotonic() - event["time"]) * 1000)}


@app.post("/api/hardware/command")
def hardware_command():
    payload = request.get_json(silent=True) or {}
    command = payload.get("cmd")
    if command not in COMMANDS:
        return jsonify(error="Unknown command."), 400
    if not hardware_link.send(command):
        return jsonify(error="Scanner controller is not connected."), 503
    return jsonify(ok=True)


@app.get("/api/jobs/<job_id>")
def status(job_id):
    with lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify(error="Session not found. Upload the video again."), 404
        payload = {k: v for k, v in job.items() if k != "path" and (k != "result" or job["status"] != "processing")}
    return jsonify(payload)


def record_scan(job_id, count):
    """Append one finished scan to the tally log. Never raises: counting must not fail over a log."""
    try:
        count = int(count)
        detected_at = time.strftime("%Y-%m-%d %H:%M:%S")
        size = current_size()
        with tally_lock:
            SCAN_LOG.parent.mkdir(exist_ok=True)
            new = not SCAN_LOG.exists() or SCAN_LOG.stat().st_size == 0
            if not new:
                add_plate_size_column(SCAN_LOG)
            with SCAN_LOG.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if new:
                    writer.writerow(["time", "job_id", "count", "expected", "result", "plate_size"])
                writer.writerow([detected_at, job_id, count, "", "recorded", size])
        production_records.refresh()
        notify_dashboard()
    except Exception:
        logging.exception("Could not write the scan tally")


_tally_cache = None
_count_histogram = {}


def read_tally():
    """Share one CSV snapshot across viewers, invalidating on append or reset."""
    global _tally_cache, _count_histogram
    with tally_lock:
        try:
            stat = SCAN_LOG.stat()
        except FileNotFoundError:
            stat = None
        key = (SCAN_LOG, stat and (stat.st_ino, stat.st_size, stat.st_mtime_ns))
        if _tally_cache is not None and _tally_cache[0] == key:
            return _tally_cache[1]
        totals = {"correct": 0, "overcount": 0, "undercount": 0, "recorded": 0}
        production = current = 0
        histogram = {}
        if stat:
            with SCAN_LOG.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row.get("result") not in totals:
                        continue
                    totals[row["result"]] += 1
                    try:
                        current = int(row["count"])
                    except (ValueError, TypeError, KeyError):
                        continue
                    production += current
                    key_count = str(current)
                    histogram[key_count] = histogram.get(key_count, 0) + 1
        _count_histogram = histogram
        snapshot = (totals, production, current)
        _tally_cache = (key, snapshot)
        return snapshot


def scan_stats():
    totals, _, _ = read_tally()
    total = sum(totals.values())
    return {"total": total}


@app.get("/api/production-history")
def production_history():
    return production_records.snapshot(stack_target())

app.add_url_rule("/api/production.xlsx", endpoint="production_excel", view_func=production_records.download)


@app.get("/api/viewer-ticket")
def viewer_ticket():
    directory = Path(os.environ.get("LOCALAPPDATA", str(ROOT))) / "PlateDashboard"
    try:
        key = (directory / "viewer.key").read_bytes().strip()
        host = (directory / "worker-host.txt").read_text().strip()
    except OSError:
        return jsonify(error="Viewer monitor unavailable"), 503
    if not key or host != "plate-production.late-ashboard.workers.dev":
        return jsonify(error="Viewer monitor unavailable"), 503
    expires = str(int(time.time()) + 90)
    signature = hmac.new(key, expires.encode(), hashlib.sha256).hexdigest()
    return jsonify(url=f"wss://{host}/observe?ticket={expires}.{signature}")


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html")


SIZE_FILE = ROOT / "plate_size.txt"


def current_size():
    try:
        return SIZE_FILE.read_text(encoding="utf8").strip() or "Not set"
    except FileNotFoundError:
        return os.environ.get("PLATE_SIZE") or "Not set"


@app.route("/api/plate-size", methods=["GET", "POST"])
def plate_size():
    if request.method == "POST":
        data = request.get_json(silent=True)
        value = data.get("plate_size") if isinstance(data, dict) else None
        if not isinstance(value, str) or len(value) > 48 or (value and not value.isprintable()):
            return jsonify(error="Enter up to 48 printable characters."), 400
        with tally_lock:
            tmp = SIZE_FILE.with_suffix(".tmp")
            tmp.write_text(value.strip(), encoding="utf8")
            tmp.replace(SIZE_FILE)
        notify_dashboard()
    return jsonify(plate_size=current_size())


TARGET_FILE = ERRORS / "dashboard-stack-size.txt"

@app.route("/api/verified-stack-size", methods=["GET", "POST"])
def verified_stack_size():
    if request.method=="POST":
        data=request.get_json(silent=True)
        size=data.get("size") if isinstance(data,dict) else None
        if type(size) is not int or not 1 <= size <= 10000:
            return jsonify(error="Enter a whole number from 1 to 10,000."),400
        with display_lock:
            TARGET_FILE.parent.mkdir(parents=True,exist_ok=True)
            temp=TARGET_FILE.with_suffix(".tmp")
            temp.write_text(str(size))
            temp.replace(TARGET_FILE)
        notify_dashboard()
    return jsonify(size=stack_target())

def stack_target():
    try:
        return int(TARGET_FILE.read_text())
    except (FileNotFoundError,ValueError):
        return 25

def production_snapshot():
    totals, production, current = read_tally()
    size = stack_target()
    return {"plate_size": current_size(),
            "verified_stack_size": size, "total_verified_target": _count_histogram.get(str(size),0),
            "total_production": production, "current_count": current,
            "total_stacks_verified": sum(totals.values()),
            "total_wrong": totals["overcount"] + totals["undercount"],
            "total_correct": totals["correct"]}


# The display baseline is independent of the scanner CSV and saved jobs.
DISPLAY_BASE = ERRORS / "display-base.json"
display_lock = threading.Lock()
DISPLAY_TOTALS = ("total_production", "total_correct", "total_wrong", "total_stacks_verified")


def shared_snapshot():
    with display_lock:
        data = production_snapshot()
        try:
            baseline = json.loads(DISPLAY_BASE.read_text(encoding="utf8"))
        except FileNotFoundError:
            return data
        baseline.setdefault("total_stacks_verified", baseline["total_correct"] + baseline["total_wrong"])
        if any(data[k] < baseline[k] for k in DISPLAY_TOTALS):
            return data
        for k in DISPLAY_TOTALS:
            data[k] -= baseline[k]
        size = str(data["verified_stack_size"])
        matches = data["total_verified_target"] - baseline.get("histogram",{}).get(size,0)
        data["total_verified_target"] = max(0,min(matches,data["total_stacks_verified"]))
        if data["total_stacks_verified"] == 0:
            data["current_count"] = 0
        return data


@app.post("/api/dashboard/reset")
def reset_display():
    if not request.is_json:
        return jsonify(error="JSON required"), 415
    with display_lock:
        data = production_snapshot()
        DISPLAY_BASE.parent.mkdir(parents=True, exist_ok=True)
        tmp = DISPLAY_BASE.with_suffix(".tmp")
        tmp.write_text(json.dumps({**{k: data[k] for k in DISPLAY_TOTALS}, "histogram": _count_histogram}), encoding="utf8")
        tmp.replace(DISPLAY_BASE)
    notify_dashboard()
    return jsonify(total=0)


@app.get("/stream")
def production_stream():
    snapshot = shared_snapshot if request.args.get("shared") == "1" else production_snapshot
    def events():
        try:
            while True:
                changed = _dashboard_change
                yield "data: " + json.dumps(snapshot()) + "\n\n"
                changed.wait(1)
        except (GeneratorExit, ConnectionError):
            return

    return Response(events(), content_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "Connection": "keep-alive",
                             "X-Accel-Buffering": "no"})


@app.get("/api/scan-stats")
def get_scan_stats():
    return jsonify(scan_stats())


@app.post("/api/scan-stats/reset")
def reset_scan_stats():
    """Start a new tally. The old log is kept under a dated name, never deleted."""
    with tally_lock:
        if SCAN_LOG.exists():
            SCAN_LOG.replace(SCAN_LOG.with_name(f"scan_log_{time.strftime('%Y%m%d_%H%M%S')}.csv"))
    with display_lock:
        DISPLAY_BASE.unlink(missing_ok=True)
    notify_dashboard()
    return jsonify(scan_stats())


@app.get("/files/<job_id>/<name>")
def download(job_id, name):
    directory = job_directory(job_id)
    if not directory or name not in {"masks.png", "instances.jpg", "phase.png", "preview.jpg", "numbered.jpg", "panorama.jpg", "numbered_hires.jpg", "panorama_hires.jpg", "result.json"}:
        return jsonify(error="File not found."), 404
    response = send_from_directory(directory, name, as_attachment=request.args.get("download") == "1")
    response.headers["Cache-Control"] = "no-store"
    return response


class DashboardHandler(WSGIRequestHandler):
    """Werkzeug adds Connection: close even when the SSE response sets keep-alive."""
    def send_header(self, keyword, value):
        if keyword.lower() == "connection" and self.path.partition("?")[0] == "/stream":
            if value.lower() == "keep-alive":
                self._dashboard_stream = True
            elif value.lower() == "close" and getattr(self, "_dashboard_stream", False):
                return
        super().send_header(keyword, value)


def lan_address():
    # A UDP connect selects the preferred interface without sending a packet.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect(("192.0.2.1", 80))
            return route.getsockname()[0]
    except OSError:
        return socket.gethostname()


from dino_review import install_reviews
install_reviews(app, ROOT, job_directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--serial-port", default="auto",
                        help="Scanner controller port (e.g. COM5 or /dev/ttyUSB0). Default: detect an ESP32.")
    parser.add_argument("--no-hardware", action="store_true", help="Disable the scanner controller link.")
    args = parser.parse_args()
    # On Windows the development server can share an occupied port. Avoid
    # opening a second hardware link or splitting frame requests across apps.
    with socket.socket() as probe:
        probe.settimeout(.5)
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            if not args.no_browser:
                webbrowser.open(f"http://127.0.0.1:{args.port}/")
            print(f"Port {args.port} is already in use. Leaving the running server unchanged.")
            raise SystemExit(0)
    # Leave CPU capacity for browser capture, serial I/O and Flask requests
    # while OpenCV runs capture and preview operations concurrently.
    cv2.setNumThreads(min(2, max(1, (os.cpu_count() or 1)//2)))
    if not args.no_hardware:
        hardware_link.requested_port = None if args.serial_port == "auto" else args.serial_port
        hardware_link.start()
    else:
        hardware_link.enabled = False
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    print(f"Plate Counter: http://127.0.0.1:{args.port}\n"
          f"Local dashboard: http://127.0.0.1:{args.port}/dashboard\n"
          f"LAN dashboard: http://{lan_address()}:{args.port}/dashboard\n"
          "Press Control+C to stop.", flush=True)
    production_records.start()
    stop_housekeeping = threading.Event()
    threading.Thread(target=watch_disconnected_scans, args=(stop_housekeeping,), daemon=True).start()
    try:
        app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True, request_handler=DashboardHandler)
    finally:
        production_records.stop()
        stop_housekeeping.set()
        hardware_link.stop()
