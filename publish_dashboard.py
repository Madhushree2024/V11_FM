"""Publish only aggregate dashboard fields. Never forward inbound requests."""
import http.client
import json
import os
from pathlib import Path
import re
import time

ROOT = Path(os.environ["LOCALAPPDATA"]) / "PlateDashboard"
HOST = (ROOT / "worker-host.txt").read_text().strip()
if not re.fullmatch(r"plate-production\.[a-z0-9-]+\.workers\.dev", HOST):
    raise ValueError("Unexpected dashboard hostname")
KEY = (ROOT / "publish.key").read_text().strip()
fields = ("plate_size", "current_count", "total_production", "total_wrong", "total_correct")


def send(payload):
    client = http.client.HTTPSConnection(HOST, timeout=12)
    try:
        client.request("POST", "/publish", payload, {"Content-Type": "application/json",
            "User-Agent": "PlateDashboard/1.0", "Authorization": "Bearer " + KEY})
        return client.getresponse().status == 204
    finally:
        client.close()


def daily_snapshot():
    client = http.client.HTTPConnection("127.0.0.1", 8765, timeout=3)
    try:
        client.request("GET", "/api/production-history")
        response = client.getresponse()
        if response.status != 200:
            return {}
        data = json.load(response)
        target = data.get("daily_target")
        produced = data.get("daily_production")
        if type(target) is not int or target < 1 or type(produced) is not int or produced < 0:
            return {}
        return {"verified_stack_size": target, "daily_production": produced,
                "daily_verified_stacks": produced // target}
    finally:
        client.close()


def run():
    previous, deadline = None, 0
    daily, refresh_at = {}, 0
    while True:
        local = http.client.HTTPConnection("127.0.0.1", 8765, timeout=8)
        try:
            local.request("GET", "/stream?shared=1")
            events = local.getresponse()
            if events.status == 200:
                while line := events.readline(8192):
                    if not line.startswith(b"data:"):
                        continue
                    values = json.loads(line[5:])
                    if time.monotonic() >= refresh_at or values.get("verified_stack_size") != daily.get("verified_stack_size"):
                        try:
                            daily = daily_snapshot()
                        except (OSError, ValueError, TypeError, http.client.HTTPException):
                            daily = {}
                        refresh_at = time.monotonic() + 4
                    payload = json.dumps({**{k: values[k] for k in (*fields, "verified_stack_size", "total_verified_target") if k in values}, **daily}).encode()
                    if previous != payload or time.monotonic() >= deadline:
                        if not send(payload):
                            break
                        previous, deadline = payload, time.monotonic()+45
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
            pass
        finally:
            local.close()
        time.sleep(5)


if __name__ == "__main__":
    run()

