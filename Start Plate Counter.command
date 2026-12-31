#!/bin/zsh
set -e
cd "$(dirname "$0")"
trap 'echo "Startup failed. Read the error above."; read "reply?Press Enter to close."' ZERR
if ! command -v python3 >/dev/null 2>&1; then
  echo 'Install Python 3.11 or newer from python.org, then open this launcher again.'
  read 'reply?Press Enter to close.'
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
if ! .venv/bin/python -c 'import cv2,numpy,scipy,flask,serial,ultralytics' >/dev/null 2>&1; then
  echo 'First-time setup: downloading Python packages. Internet access is required.'
  .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python app.py
