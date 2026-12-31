"""Start the local scanner and the outbound dashboard publisher at sign-in."""
import os
from pathlib import Path
import socket
import subprocess
import sys

root = Path(__file__).resolve().parent
folder = Path(os.environ["LOCALAPPDATA"]) / "PlateDashboard"
python = Path(sys.executable).with_name("python.exe")

def launch(script, *args):
    with (folder / (script + ".log")).open("ab") as log:
        subprocess.Popen([python, script, *args], cwd=root, stdout=log, stderr=log,
                         stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)

with socket.socket() as probe:
    probe.settimeout(2)
    if probe.connect_ex(("127.0.0.1", 8765)):
        launch("app.py", "--no-browser")
if (folder / "worker-host.txt").exists():
    launch("publish_dashboard.py")
