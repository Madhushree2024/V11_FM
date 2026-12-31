"""Read-only public dashboard for Cloudflare Quick Tunnel. No scanner routes."""
import http.client
import json
import threading
import time
from pathlib import Path
from flask import Flask, Response

app = Flask(__name__, static_folder=None)
latest = (0, b'')
FIELDS = ('plate_size', 'total_production', 'current_count', 'total_wrong', 'total_correct')


def read_events():
    global latest
    while True:
        connection = http.client.HTTPConnection('127.0.0.1', 8765, timeout=6)
        try:
            connection.request('GET', '/stream')
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError('Scanner unavailable')
            while True:
                line = response.readline(8192)
                if not line:
                    break
                if line.startswith(b'data:'):
                    event = json.loads(line[5:])
                    if isinstance(event, dict) and isinstance(event.get('plate_size'), str) and all(
                            type(event.get(k)) is int for k in FIELDS[1:]):
                        latest = (time.monotonic(), json.dumps({k: event[k] for k in FIELDS}).encode())
        except (OSError, ValueError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(2)


@app.after_request
def headers(response):
    response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Content-Security-Policy'] = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"
    return response


@app.get('/')
@app.get('/dashboard')
def dashboard():
    return PAGE


@app.get('/snapshot')
def snapshot():
    stamp, data = latest
    if not data or time.monotonic() - stamp > 5:
        return Response(status=503)
    return Response(data, content_type='application/json')


# Quick Tunnels buffer SSE. Keep the original local EventSource page intact.
template = Path(__file__).with_name('templates').joinpath('dashboard.html').read_text(encoding='utf-8-sig')
PAGE = template.split('<script>', 1)[0] + """<script>
const dot = document.getElementById('dot');
const statusText = document.getElementById('statusText');
    function render(data = {}) {
      const stacks = data.total_stacks_verified ?? (
        Number.isInteger(data.total_correct) && Number.isInteger(data.total_wrong)
          ? data.total_correct + data.total_wrong : '--');
      const metrics = {
        plateSize: data.plate_size,
        totalPlatesProduced: data.total_plates_produced ?? data.total_production,
        totalStacksVerified: stacks,
        currentCountingProgress: data.current_counting_progress ?? data.current_count,
        totalWrong: data.total_wrong,
        totalCorrect: data.total_correct
      };
      for (const [id, value] of Object.entries(metrics))
        document.getElementById(id).textContent = value ?? '--';
    }
async function refresh() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 6000);
  try {
    const response = await fetch('/snapshot', {cache:'no-store', signal:controller.signal});
    if (!response.ok) throw Error();
    const data = await response.json();
    render(data);
    dot.classList.add('live');
    statusText.textContent='Live';
  } catch {
    dot.classList.remove('live');
    statusText.textContent='Reconnecting...';
    render();
  } finally {
    clearTimeout(timer);
    setTimeout(refresh, 1000);
  }
}
refresh();
</script></body></html>"""

if __name__ == '__main__':
    import logging
    logging.getLogger('werkzeug').setLevel(logging.WARNING)
    threading.Thread(target=read_events, daemon=True).start()
    app.run(host='127.0.0.1', port=18765, threaded=True, debug=False, use_reloader=False)

