# V11_FM · Industrial plate counter

V11_FM counts areca palm plate rims from uploaded media and live vertical camera scans. The production system uses a Flask server, browser camera capture, and an ESP32 carriage controller. See the technical report under docs/ for the capture architecture, detection pipeline, and measured bottleneck.

## Run locally

Use Python 3.11 and install requirements.txt in an isolated environment. Start with the scanner offline or use an unused port for offline replay. Run `python app.py --port 8769 --no-hardware --no-browser` and open http://127.0.0.1:8769/. The browser needs camera permission only for camera preview. Keep the camera closed when another scanner application is using it.

Use `python -m unittest discover -s tests` for Python tests and `node --test tests/camera_ui.test.mjs` for mocked camera UI tests. Historical production replays require their recordings. Some reference tests may need local assets or reflect legacy production behavior.

## Optional deployment assets

- YOLO26 validation uses the operator's trained local model in models/best.pt. Its weights are distributed separately. Check yolo_validation.py for model lookup and grayscale fallback.
- DINOv2 requires a local transformers runtime and model cache plus labeled reference panoramas. Set V11_FM_DINO_RUNTIME to the deployment's DINO directory. It must contain .deps and model-cache, with references/ in its parent. Supply dino/labels.json locally using labels.example.json as the format. Saved scan data and trained weights are excluded from this repository.
- The production workbook builder expects the configured Node runtime with @oai/artifact-tool. Set PRODUCTION_EXCEL_NODE to the local Node binary if needed.
- The optional shared dashboard Worker and publisher require account-specific configuration. Copy dashboard_worker/wrangler.example.toml to wrangler.toml, configure the Worker name and publishing hash, and provision the publishing and viewer credentials separately. No production credentials are included.

The deployed production application, camera, controller, and saved scan logs are managed separately from this source snapshot.
