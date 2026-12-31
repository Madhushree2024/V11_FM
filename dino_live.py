"""One low-priority CPU model shared by previews and completed scans."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
gate = threading.Lock()
worker = None


def _query(jpeg, items, exclude=None):
    global worker
    if worker is None or worker.poll() is not None:
        runtime = Path(os.getenv("V11_FM_DINO_RUNTIME") or ROOT.parent / "V11_FM2" / "dino")
        env = os.environ.copy()
        env.update(PYTHONPATH=str(runtime / ".deps"), HF_HOME=str(runtime / "model-cache"),
                   HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        worker = subprocess.Popen([sys.executable, str(ROOT / "dino" / "preview_worker.py"),
                                   str(runtime.parent / "references")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                  | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    watchdog = threading.Timer(25, worker.kill)
    watchdog.daemon = True
    watchdog.start()
    try:
        worker.stdin.write(json.dumps([base64.b64encode(jpeg).decode("ascii"), items, exclude]) + "\n")
        worker.stdin.flush()
        reply = json.loads(worker.stdout.readline())
        if not isinstance(reply, list) or len(reply) != len(items):
            raise ValueError("DINOv2 did not score every candidate")
        return reply
    finally:
        watchdog.cancel()
        watchdog.join()


def review(jpeg, items, exclude=None):
    if not items:
        return []
    if not gate.acquire(timeout=3):
        raise TimeoutError("DINOv2 is busy")
    try:
        return _query(jpeg, items, exclude)
    finally:
        gate.release()


def submit(scan, result):
    paths = result.get("rim_paths") or []
    if (not paths or result.get("tracking_status") in ("incomplete", "unreliable")
            or not gate.acquire(blocking=False)):
        return
    try:
        items = [(n, paths[n-1]) for n in (result.get("uncertain_rims") or [])[:4]
                 if 1 <= n <= len(paths)]
        if not items:
            gate.release()
            return
        jpeg = (scan.preview_dir / "panorama.jpg").read_bytes()
        threading.Thread(target=review_preview, args=(scan, jpeg, items), daemon=True).start()
    except Exception:
        gate.release()


def review_preview(scan, jpeg, items):
    try:
        if not scan.stop_preview.is_set():
            values = _query(jpeg, items)
            if not scan.stop_preview.is_set():
                scan.dino_preview = {"lines": [n for (n, _), value in zip(items, values) if value > 0],
                                     "at": time.monotonic()}
    except (OSError, ValueError):
        pass
    finally:
        gate.release()
