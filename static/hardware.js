(() => {
  // Drives the live camera scan from the scanner controller (ESP32):
  //   HOMED  -> carriage is at the bottom: start recording, then send GO
  //   UPPER  -> carriage reached the top: finish the scan and show the count
  //   FAULT  -> controller stopped the motor: cancel the scan
  // Events arrive over server-sent events, which (unlike timers) are not
  // throttled when the browser window is minimized.
  //
  const label = document.getElementById('hardware-status');
  let source = null;
  let handshake = null;
  let stopReason = null;

  const FAULTS = {
    BOTH_SENSORS: 'Both sensors were active.',
    HOMING_TIMEOUT: 'The carriage never reached the bottom sensor.',
    UPPER_TIMEOUT: 'The carriage never reached the top sensor.',
    RETURN_TIMEOUT: 'The carriage never returned to the bottom sensor.',
    NO_PC_ACK: 'The camera was not ready in time.',
    PC_STOP: 'The scan was stopped.',
  };

  // The firmware allows 10 seconds total from HOMED to receipt of GO.
  const HANDSHAKE_MS = 9000;
  const COMMAND_TIMEOUT_MS = 1500;

  function log(...args) {
    console.log(`[hw ${new Date().toISOString().slice(11, 23)}]`, ...args);
  }

  function show(text, state) {
    if (!label) return;
    label.hidden = false;
    label.textContent = text;
    label.dataset.state = state;
  }

  function withTimeout(promise, ms, what) {
    let timer;
    const limit = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error(`${what} timed out.`)), Math.max(0, ms));
    });
    return Promise.race([promise, limit]).finally(() => clearTimeout(timer));
  }

  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));

  async function command(name, attempts = 1, isCurrent = () => true) {
    for (let i = 0; i < attempts; i++) {
      if (!isCurrent()) return false;
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), COMMAND_TIMEOUT_MS);
      try {
        await api('/api/hardware/command', {
          method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({cmd: name}),
          signal: controller.signal,
        });
        log('sent', name);
        return true;
      } catch (err) {
        log(`${name} failed (${i + 1}/${attempts}):`, err.message);
        // A lost HTTP response might already have delivered the command.
        if (err.status !== 503) return false;
      } finally {
        clearTimeout(timer);
      }
      if (i + 1 < attempts) await pause(250);
    }
    return false;
  }

  // Every open tab receives the same HOMED event. Claim it once, including
  // delayed deliveries, so a second tab cannot stop the first tab's scan.
  async function claimHome(seq, isCurrent) {
    if (!Number.isInteger(seq) || !navigator.locks) return isCurrent();
    if (document.hidden) await pause(200);
    return navigator.locks.request('scanner-home', () => {
      if (!isCurrent()) return false;
      const key = 'scanner-last-home';
      const [previous, time] = (localStorage.getItem(key) || '').split(',').map(Number);
      const now = Date.now();
      if (previous === seq && now - time < HANDSHAKE_MS) return false;
      localStorage.setItem(key, `${seq},${now}`);
      return true;
    });
  }

  async function onHomed(ageMs, seq) {
    const camera = window.cameraControl;
    if (!camera || handshake || ageMs >= HANDSHAKE_MS) return;
    const started = performance.now();
    const deadline = started + HANDSHAKE_MS - ageMs;
    stopReason = null;
    const cycle = handshake = {};
    const isCurrent = () => handshake === cycle && performance.now() < deadline;
    const wait = (promise, label) => withTimeout(promise, deadline - performance.now(), label);
    try {
      if (!await claimHome(seq, isCurrent) || !isCurrent()) return;
      log('HOMED: starting camera scan');
      const ready = await wait(camera.ensureReady(), 'Camera start');
      if (handshake !== cycle) return;
      if (!ready || !isCurrent()) {
        throw Error('The scanner is ready but the camera could not be started. Enable the camera and try again.');
      }
      $('error').hidden = true;
      const scanning = await wait(camera.startScan(isCurrent), 'Starting the scan');
      if (handshake !== cycle) return;
      if (!scanning) {
        const detail = $('error').hidden ? '' : $('error').textContent;
        throw Error(detail || 'Camera startup was interrupted. Check the camera connection.');
      }
      cycle.startedScan = true;
      const firstFrame = await wait(camera.firstFrame(), 'First camera frame');
      if (handshake !== cycle) return;
      if (!firstFrame || camera.phase() !== 'scanning') throw Error('The scanner received no camera frame.');
      const sent = await command('GO', 3, () => isCurrent() && camera.phase() === 'scanning');
      if (handshake !== cycle) return;
      if (!sent) {
        throw Error('Could not send GO to the scanner. Check the USB connection and try again.');
      }
      log(`GO sent ${Math.round(performance.now() - started)} ms after HOMED`);
      show('Hardware: scanning', 'busy');
    } catch (err) {
      if (handshake !== cycle) return;
      log('HOMED handler failed:', err.message);
      stopReason = err.message;
      error(err.message);
      void command('STOP');
      if (cycle.startedScan && camera.phase() === 'scanning') {
        await camera.cancelScan(err.message, true, false);
      }
    } finally {
      if (handshake === cycle) handshake = null;
    }
  }

  async function onUpper() {
    const camera = window.cameraControl;
    show('Hardware: returning to start', 'busy');
    log('UPPER: finishing scan');
    if (camera?.phase() === 'scanning') await camera.finishScan(true);
  }

  async function onFault(code) {
    const camera = window.cameraControl;
    const reason = (code==='PC_STOP' && stopReason) || FAULTS[code] || code || 'Unknown fault.';
    const text = `Scanner stopped: ${reason} Flip the switch off, check the machine, then try again.`;
    show(`Hardware: fault — ${reason} Switch off to reset.`, 'fault');
    if (camera && ['scanning', 'finishing'].includes(camera.phase())) await camera.cancelScan(text, true, false);
    else if (code !== 'PC_STOP') error(text);
  }

  function handle(event) {
    log('event', event.type, event.detail || '');
    const pending = handshake;
    if (['MOVING_UP', 'UPPER', 'FAULT', 'DONE', 'READY', 'HELLO', 'LINK'].includes(event.type)) handshake = null;
    switch (event.type) {
      case 'HOMED': void onHomed(event.age_ms || 0, event.seq).catch(err => log('HOMED handler failed:', err.message)); break;
      case 'UPPER': void onUpper().catch(err => log('UPPER handler failed:', err.message)); break;
      case 'MOVING_UP': show('Hardware: scanning', 'busy'); break;
      case 'FAULT': void onFault(event.detail).catch(err => log('fault handler failed:', err.message)); break;
      case 'DONE': show('Hardware: cycle complete. Switch off to re-arm', 'ready'); break;
      case 'READY': show('Hardware: ready. Switch on to start', 'ready'); break;
      case 'HELLO': show('Hardware: controller restarted', 'ready'); break;
      case 'LINK':
        if (event.detail.startsWith('connected')) {
          show('Hardware: connected', 'ready');
        } else {
          show('Hardware: disconnected', 'fault');
          if (pending?.startedScan && window.cameraControl?.phase() === 'scanning') {
            void window.cameraControl.cancelScan('Scanner disconnected during startup. Try again after reconnecting.', true, false);
          }
        }
        break;
    }
  }

  // A scan cancelled in the browser (button, camera lost, upload error) must
  // also stop the carriage.
  window.onScanCancelled = message => { stopReason = message; handshake = null; void command('STOP'); };

  async function connect() {
    let status;
    try { status = await api('/api/hardware/status'); } catch { return; }
    if (!status.enabled) return;
    show(status.connected ? 'Hardware: connected' : 'Hardware: waiting for the controller (USB)', status.connected ? 'ready' : 'fault');
    if (source) source.close();
    source = new EventSource('/api/hardware/stream');
    source.onopen = () => log('event stream open');
    source.addEventListener('status', e => {
      const s = JSON.parse(e.data);
      show(s.connected ? 'Hardware: connected' : 'Hardware: waiting for the controller (USB)', s.connected ? 'ready' : 'fault');
    });
    source.addEventListener('hw', e => handle(JSON.parse(e.data)));
    source.onerror = () => { log('event stream error, reconnecting'); show('Hardware: reconnecting…', 'fault'); };
  }

  window.addEventListener('pagehide', () => { if (source) source.close(); });
  void connect();
})();
