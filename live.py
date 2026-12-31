"""Continuous sampled camera capture with incremental panorama and background previews."""
import json
import logging
import shutil
import threading
import time
from collections import defaultdict
from pathlib import Path
from queue import Full, Queue

import cv2
import numpy as np

from adaptive_ridges import camera_config
from counter import (HIRES_NAMES, Settings, estimate_live_motion as estimate_motion, motion_is_ambiguous,
                     render_hires, render_scan)
from panorama import IncrementalPanorama

MAX_SECONDS = 120
TARGET_FPS = 30
MAX_FRAMES = MAX_SECONDS * TARGET_FPS
MAX_FRAME_BYTES = 2 * 1024 * 1024
RECORDING_QUEUE_SIZE = 6
SOURCE_CLOCKS = {'camera_capture', 'media_time'}
FRAME_CLOCKS = SOURCE_CLOCKS | {'presentation', 'browser_sample'}

# Detailed evidence stays in the stored/final result, outside /frame replies.
HEAVY_RESULT_KEYS = {'frame_timestamps_seconds', 'browser_frames', 'capture_diagnostics', 'rim_paths'}


def recover_camera_step(previous, current, x0, x1, shifts, before, now):
    """Recover a lost translation only on a timed gap during steady travel."""
    if not before or not now or len(shifts)<6 or before['clock'] != now['clock']:
        return None
    elapsed = now['timestamp_ms']-before['timestamp_ms']
    frames = now['id']-before['id']
    if not (3 <= frames <= 12 and 80 <= elapsed <= 450):
        return None
    recent = np.diff(shifts[-6:])
    speed = np.median(recent)
    if abs(speed)<3 or np.max(abs(recent-speed)) > .55*abs(speed):
        return None
    expected = speed*frames
    h = len(previous)
    offsets = []
    for top in (.06,.24,.42,.60):
        a = round(top*h)
        patch = previous[a:a+round(.27*h),x0:x1]
        if patch.std()<15:
            continue
        scores = cv2.matchTemplate(current[:,x0:x1],patch,cv2.TM_CCOEFF_NORMED).ravel()
        best = int(scores.argmax())
        delta = best-a
        if scores[best] >= .72 and abs(delta-expected)<.35*abs(expected):
            offsets.append(delta)
    if len(offsets)>=3 and np.ptp(offsets)<=.015*h:
        return float(np.median(offsets))
    return None


def read_frame_metadata(header):
    if header is None:
        return None
    data = json.loads(header)
    if not isinstance(data, dict) or type(data.get('id')) is not int or not 0 < data['id'] <= 2**53-1:
        raise ValueError('Invalid camera frame ID.')
    clock = data.get('clock')
    if not isinstance(clock, str) or clock not in FRAME_CLOCKS:
        raise ValueError('Invalid camera timestamp clock.')
    timing = {'id': data['id'], 'clock': clock}
    for key in ('timestamp_ms', 'presentation_ms'):
        value = data.get(key)
        if type(value) not in (int, float) or not 0 <= value <= 2**53-1:
            raise ValueError('Invalid camera frame timestamp.')
        timing[key] = value
    return timing


def read_capture_diagnostics(payload):
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError('Invalid browser capture diagnostics.')
    if 'capture_diagnostics' not in payload:
        return None
    data = payload['capture_diagnostics']
    if not isinstance(data, dict):
        raise ValueError('Invalid browser capture diagnostics.')
    method = data.get('method')
    if method not in ('video_frame_callback', 'timer'):
        raise ValueError('Invalid browser capture method.')
    counts = ('requests', 'slow_requests')
    durations = ('max_request_ms',)
    if method == 'video_frame_callback':
        counts += ('missed_presented_frames', 'repeated_frames', 'skipped_while_busy',
                   'skipped_for_rate_limit', 'long_source_gaps')
        durations += ('max_source_gap_ms',)
    elif 'skipped_while_busy' in data:
        counts += ('skipped_while_busy',)
    diagnostics = {'method': method}
    for key in counts:
        value = data.get(key)
        if type(value) is not int or not 0 <= value <= 2**53-1:
            raise ValueError('Invalid browser capture count.')
        diagnostics[key] = value
    for key in durations:
        value = data.get(key)
        if type(value) not in (int, float) or not 0 <= value <= 2**53-1:
            raise ValueError('Invalid browser capture duration.')
        diagnostics[key] = round(value, 2)
    for key in ('jpeg_encoding_ms', 'upload_queue_ms', 'request_round_trip_ms'):
        if key not in data:
            continue
        summary = data[key]
        fields = ('samples', 'mean', 'p95', 'max')
        if (not isinstance(summary, dict) or type(summary.get('samples')) is not int
                or not 1 <= summary['samples'] <= 2 * MAX_FRAMES
                or any(type(summary.get(field)) not in (int, float)
                       or not 0 <= summary[field] <= MAX_SECONDS * 1000 + 10000
                       for field in fields[1:])):
            raise ValueError('Invalid browser stage timing.')
        diagnostics[key] = {field: round(summary[field], 2) for field in fields}
    return diagnostics


class LiveScan:
    def __init__(self, directory, settings=None, *, replay=False, preview_enabled=True):
        self.settings = settings or Settings()
        self.settings.validate()
        self.directory = Path(directory)
        self.replay = replay
        self.frames_dir = self.directory / 'live_frames'
        self.frames_dir.mkdir(parents=True)
        self.preview_dir = self.directory / 'preview_work'
        self.lock = threading.RLock()
        self.started = self.last_received = time.monotonic()
        self.closed = self.finishing = False
        self.previous = self.shape = self.panorama = None
        self.recording_queue = self.recording_worker = self.recording_error = None
        self.recording_mode = None
        # Full-resolution copy of the stack for the zoom view. Only kept when the
        # camera sends frames larger than the 960px working size.
        self.hires = self.hires_box = self.hires_factor = None
        self.shifts, self.times, self.valid, self.moving = [], [], [], []
        self.ambiguous = []
        self.browser_frames = []
        self.duplicate_frame_requests = 0
        self.capture_diagnostics = None
        self.processing_times = defaultdict(list)
        self.latest = None
        self.preview_error = None
        self.dino_preview = None
        self.last_dino_preview = 0.0
        self.stop_preview = threading.Event()
        self.preview_ready = threading.Event()
        self.worker = None
        if preview_enabled and not self.replay:
            self.worker = threading.Thread(target=self._preview_loop, daemon=True)
            self.worker.start()

    def _start_recording(self, width, height, use_input_jpeg):
        path = str(self.directory/'live_scan.avi')
        codec = cv2.VideoWriter_fourcc(*'MJPG')
        writer = None
        raw_option = getattr(cv2, 'VIDEOWRITER_PROP_RAW_VIDEO', None)
        key_flag = getattr(cv2, 'VIDEOWRITER_PROP_KEY_FLAG', None)
        if use_input_jpeg and raw_option is not None and key_flag is not None:
            try:
                candidate = cv2.VideoWriter(path, cv2.CAP_FFMPEG, codec, TARGET_FPS,
                                            (width, height), [raw_option, 1])
                if candidate.isOpened():
                    writer = candidate
                else:
                    candidate.release()
            except cv2.error:
                pass  # Raw MJPEG is optional on older OpenCV builds and backends.
        self.recording_mode = 'jpeg_passthrough' if writer is not None else 'mjpeg_encoder'
        if writer is None:
            writer = cv2.VideoWriter(path, codec, TARGET_FPS, (width, height))
        if not writer.isOpened():
            writer.release()
            raise ValueError('Cannot create the local recording. Check disk space.')
        self.recording_queue = Queue(maxsize=RECORDING_QUEUE_SIZE)
        self.recording_worker = threading.Thread(
            target=self._record_frames, args=(writer, self.recording_queue), daemon=True)
        self.recording_worker.start()

    def _record_frames(self, writer, pending):
        try:
            while (item := pending.get()) is not None:
                if self.recording_error is None:
                    try:
                        started = time.perf_counter()
                        frame, jpeg = item
                        if self.recording_mode == 'jpeg_passthrough':
                            if jpeg is None:
                                ok, jpeg = cv2.imencode('.jpg', frame)
                                if not ok:
                                    raise OSError('Could not encode an AVI frame.')
                            writer.set(cv2.VIDEOWRITER_PROP_KEY_FLAG, 1)
                            writer.write(np.frombuffer(jpeg, dtype=np.uint8).reshape(1, -1))
                        else:
                            writer.write(frame)
                        self.processing_times['avi_write'].append(time.perf_counter() - started)
                    except Exception:
                        logging.exception('Writing a live recording frame failed')
                        self.recording_error = 'Cannot write the live recording. Check disk space.'
        finally:
            try:
                writer.release()
            except (cv2.error, OSError):
                logging.exception('Closing the live recording failed')
                self.recording_error = 'Cannot finalize the live recording. Check disk space.'

    def _finish_recording(self):
        with self.lock:
            worker = self.recording_worker
            if self.recording_queue is not None:
                self.recording_queue.put(None)
                self.recording_queue = None
        if worker is not None:
            worker.join()

    def add_frame(self, encoded, timing=None, received_at=None, preview_frame=None, *, body_read_seconds=None):
        """Accept a browser JPEG or a decoded AVI frame in offline replay mode."""
        received_at = time.monotonic() if received_at is None else received_at
        started = time.perf_counter()
        with self.lock:
            locked = time.perf_counter()
            if self.closed or self.finishing:
                raise ValueError('This live scan has ended. Start a new scan.')
            if self.recording_error:
                raise OSError(self.recording_error)
            if (not self.replay and time.monotonic()-self.started > MAX_SECONDS+5) or len(self.times) >= MAX_FRAMES:
                raise ValueError('The live scan limit has been reached. Finish this scan.')
            if not self.replay and (not encoded or len(encoded) > MAX_FRAME_BYTES):
                raise ValueError('Camera frame is empty or too large.')
            previous_timing = self.browser_frames[-1] if self.browser_frames else None
            if timing is not None and previous_timing is not None:
                same_clock = timing['clock'] == previous_timing['clock']
                same_source_time = (same_clock and timing['clock'] in SOURCE_CLOCKS
                                    and timing['timestamp_ms'] == previous_timing['timestamp_ms'])
                if timing['id'] == previous_timing['id'] or same_source_time:
                    self.duplicate_frame_requests += 1
                    return self.frame_response(duplicate=True, preview_frame=preview_frame)
                if (timing['id'] < previous_timing['id']
                    or timing['presentation_ms'] < previous_timing['presentation_ms']
                    or (same_clock and timing['timestamp_ms'] < previous_timing['timestamp_ms'])):
                    raise ValueError('Camera frames arrived out of order. Start a new scan.')
            decode_start = time.perf_counter()
            frame = encoded if self.replay else cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
            if frame is None or min(frame.shape[:2]) < 64 or max(frame.shape[:2]) > 1920:
                raise ValueError('Invalid camera frame. Use a camera view up to 1920 pixels per side.')
            h, w = frame.shape[:2]
            full = frame
            width = min(w, 960)
            height = round(h*width/w)
            width -= width % 2
            height -= height % 2
            if (width, height) != (w, h):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            input_jpeg = not self.replay and frame is full and encoded.startswith(b'\xff\xd8')
            decoded = time.perf_counter()
            if self.shape is not None and self.shape != (height, width):
                raise ValueError('Camera resolution changed. Finish or cancel, then start a new scan.')
            if self.shape is None:
                self.x0 = round(width*self.settings.left/100)
                self.x1 = round(width*self.settings.right/100)
                if not self.replay:
                    self._start_recording(width, height, input_jpeg)
                cv2.imwrite(str(self.directory/'preview.jpg'), frame)
                self.panorama = IncrementalPanorama(frame[:, self.x0:self.x1])
                self.shape = (height, width)
                if w > width * 1.2:
                    hx0, hx1 = round(w*self.settings.left/100), round(w*self.settings.right/100)
                    self.hires_box = (hx0, hx1, w, h)
                    self.hires_factor = w / width
                    self.hires = IncrementalPanorama(full[:, hx0:hx1])
            elif self.hires_box is not None and (w, h) != self.hires_box[2:]:
                raise ValueError('Camera resolution changed. Finish or cancel, then start a new scan.')
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion_start = time.perf_counter()
            motion, reliable = ((0., True) if self.previous is None else
                                estimate_motion(self.previous, gray, self.x0, self.x1))
            if (self.previous is not None and abs(motion)<1 and not self.settings.binary_mode
                    and not self.settings.rim_tracing):
                corrected = recover_camera_step(self.previous, gray, self.x0, self.x1,
                                                self.shifts, previous_timing, timing)
                if corrected is not None:
                    motion, reliable = corrected, True
                    logging.info("Camera gap recovered at frame %d: %.1f px", len(self.times), motion)
            motion_found = time.perf_counter()
            ambiguous = False
            changed = False
            if self.previous is not None:
                ambiguous = motion_is_ambiguous(self.previous, gray, self.x0, self.x1, motion)
                difference = cv2.absdiff(gray[:, self.x0:self.x1], self.previous[:, self.x0:self.x1])
                changed = float(np.mean(difference)) > 12 or abs(motion) > 1
            motion_checked = time.perf_counter()
            shift = (self.shifts[-1] if self.shifts else 0.) + motion
            self.panorama.add(frame[:, self.x0:self.x1], shift, len(self.times))
            if self.hires is not None:
                try:
                    hx0, hx1 = self.hires_box[:2]
                    self.hires.add(full[:, hx0:hx1], shift * self.hires_factor, len(self.times))
                except ValueError:
                    # Too long to hold at full size. The count is unaffected.
                    self.hires = None
            panorama_updated = time.perf_counter()
            if self.recording_queue is not None:
                packet = encoded if input_jpeg and self.recording_mode == 'jpeg_passthrough' else None
                try:
                    self.recording_queue.put((None, packet) if packet is not None else (frame, None), timeout=1)
                except Full:
                    self.recording_error = 'Recording could not keep up. Check disk activity and start a new scan.'
                    raise OSError(self.recording_error) from None
            recording_queued = time.perf_counter()
            self.previous = gray
            self.shifts.append(shift)
            self.last_received = max(self.last_received, received_at)
            self.times.append(self.last_received-self.started)
            self.browser_frames.append(timing)
            self.valid.append(reliable)
            self.moving.append(changed)
            self.ambiguous.append(ambiguous)
            if self.worker is not None:
                self.preview_ready.set()
            timings = self.processing_times
            if body_read_seconds is not None:
                timings['request_body_read'].append(body_read_seconds)
            timings['frame_lock_wait'].append(locked - started)
            timings['jpeg_decode_and_resize'].append(decoded - decode_start)
            timings['frame_setup'].append(motion_start - decoded)
            if len(self.times) > 1:
                timings['motion_estimation'].append(motion_found - motion_start)
                timings['ambiguity_check'].append(motion_checked - motion_found)
            timings['panorama_update'].append(panorama_updated - motion_checked)
            timings['recording_queue'].append(recording_queued - panorama_updated)
            timings['server_frame_total'].append(time.perf_counter() - started)
            return self.frame_response(preview_frame=preview_frame)

    def frame_response(self, duplicate=False, preview_frame=None):
        recent = self.times[-30:]
        duration = recent[-1]-recent[0]
        fps = (len(recent)-1)/duration if duration > 0 else 0.
        # Send a slim copy of the latest result. The per-frame lists grow with
        # the scan and would otherwise be re-sent with every frame request.
        latest = None
        estimate_frame = self.latest['sampled_frames'] if self.latest else 0
        if self.latest and preview_frame != estimate_frame:
            latest = {k: v for k, v in self.latest.items() if k not in HEAVY_RESULT_KEYS}
        return {'received_frames':len(self.times), 'elapsed':round(self.times[-1],1),
                'result':latest, 'estimate_frame':estimate_frame,
                'duplicate_frame':duplicate, 'received_fps':round(fps,1), 'preview_error':self.preview_error,
                'dino_preview': self.dino_preview if self.dino_preview and time.monotonic()-self.dino_preview['at'] < 6 else None}

    def _preview_loop(self):
        last_update = 0.
        interval = 1.
        while not self.stop_preview.is_set():
            self.preview_ready.wait()
            if self.stop_preview.wait(max(0, interval-(time.monotonic()-last_update))):
                break
            started = time.monotonic()
            try:
                result = self.snapshot(provisional=True)
                now = time.monotonic()
                if now - self.last_dino_preview >= 5 and result.get('video', {}).get('fps', 0) >= 25:
                    from dino_live import submit
                    self.last_dino_preview = now
                    submit(self, result)
                with self.lock:
                    if not self.closed and not self.stop_preview.is_set():
                        self.latest = result
                        self.preview_error = None
            except Exception as exc:
                with self.lock:
                    self.preview_error = str(exc)
            last_update = time.monotonic()
            self.processing_times['live_preview'].append(last_update - started)
            # Back off when renders get slower, so they never pile up and starve frame handling.
            interval = min(5., max(1., 3 * (last_update - started)))

    def snapshot(self, provisional):
        # Hold capture's lock only while taking a consistent in-memory copy.
        # Detection, encoding and file publication run outside that lock.
        with self.lock:
            if not self.times:
                raise ValueError('No camera frames have been received yet.')
            if provisional:
                # This snapshot includes frames received during the backoff.
                self.preview_ready.clear()
            height, width = self.shape
            times, shifts, valid, moving = self.times.copy(), self.shifts.copy(), self.valid.copy(), self.moving.copy()
            browser_frames = self.browser_frames.copy()
            diagnostics = self.capture_diagnostics
            duplicate_requests = self.duplicate_frame_requests
            panorama, endpoint, uncovered_rows = self.panorama.snapshot()
            hires_image = self.hires.snapshot()[0] if self.hires is not None else None
            hires_factor, hires_width = self.hires_factor, (self.hires_box[2] if self.hires_box else None)
            ambiguous_steps = sum(self.ambiguous[:endpoint+1] if endpoint else self.ambiguous)
        duration = times[-1]-times[0] if len(times)>1 else 0.
        actual_fps = (len(times)-1)/duration if duration>0 else 0.
        info = {'width':width, 'height':height, 'fps':round(actual_fps,3), 'frames':len(times), 'duration':round(duration,3)}
        output = self.preview_dir if provisional else self.directory
        calibration = None
        if not self.settings.binary_mode and not self.settings.rim_tracing:
            calibration = camera_config(panorama, width)
        result = render_scan(self.frames_dir, shifts, times, valid, info, self.settings,
                             output, 'live_scan.avi', panorama=panorama, endpoint=endpoint, write_report=False,
                             ridge_config=calibration, validate_instances=not provisional)
        hires_scale = None
        if hires_image is not None:
            try:
                hires_scale = render_hires(hires_image, hires_factor, hires_width, self.settings,
                                           result['rim_tilt'], result['edge_rows'],
                                           result['uncertain_rims'], output, result.get('rim_paths'))
            except Exception:
                hires_scale = None  # The zoom image is an extra. Never lose the count over it.
        if hires_scale is None:
            for name in HIRES_NAMES:
                (output/name).unlink(missing_ok=True)
        result['hires_scale'] = hires_scale
        uncertain = sum(bool(m and not v) for m,v in zip(moving,valid))
        gaps = np.diff(times)
        moving_gaps = [float(gap) for gap,m in zip(gaps,moving[1:]) if m]
        capture_gaps = []
        moving_sample_intervals = []
        skipped_ids = 0
        for before, after, arrival_gap, moved in zip(browser_frames, browser_frames[1:], gaps, moving[1:]):
            interval = arrival_gap
            if before is not None and after is not None:
                key = 'timestamp_ms' if before['clock'] == after['clock'] else 'presentation_ms'
                interval = (after[key]-before[key])/1000
                capture_gaps.append(interval)
                skipped_ids += max(0, after['id']-before['id']-1)
            if moved:
                moving_sample_intervals.append(interval)
        tracking_status = 'tracking_ok'
        tracking_warnings = []
        if endpoint == 0:
            tracking_status = 'incomplete'
            if not provisional:
                tracking_warnings.append('Too little vertical travel was tracked. Recount while showing both ends of the stack.')
        if uncovered_rows:
            tracking_status = 'incomplete'
            tracking_warnings.append(f'The panorama has {uncovered_rows} missing rows. Recount with a slower, continuous scan.')
        if uncertain or any(gap > .25 for gap in moving_sample_intervals):
            tracking_status = 'unreliable'
            tracking_warnings.append('UNRELIABLE SCAN: tracking was lost or samples were too far apart during movement. Recount required.')
        if ambiguous_steps:
            tracking_status = 'unreliable'
            tracking_warnings.append('UNRELIABLE SCAN: more than one position matched some frames. Recount with a slower scan.')
        result.update(capture_mode='live_camera', pipeline_version='2.1-profiled-capture',
                      provisional=provisional, recording_fps=TARGET_FPS,
                      capture_target_fps=TARGET_FPS, frame_timestamps_seconds=times,
                      tracking_status=tracking_status, uncertain_motion_steps=uncertain,
                      ambiguous_motion_steps=ambiguous_steps, uncovered_panorama_rows=uncovered_rows,
                      duplicate_frame_requests=duplicate_requests, skipped_frame_ids=skipped_ids,
                      largest_browser_sample_interval_seconds=round(max(capture_gaps),3) if capture_gaps else None,
                      largest_frame_interval_seconds=round(float(gaps.max()),3) if len(gaps) else 0.,
                      largest_moving_frame_interval_seconds=round(max(moving_gaps,default=0),3))
        if not provisional:
            result['browser_frames'] = browser_frames
            result['capture_diagnostics'] = diagnostics
            if self.recording_mode is not None:
                result['recording_mode'] = self.recording_mode
            result['processing_timings_ms'] = {
                step: {'samples': len(values), 'mean': round(1000 * float(np.mean(values)), 2),
                       'p95': round(1000 * float(np.percentile(values, 95)), 2),
                       'max': round(1000 * max(values), 2)}
                for step, values in self.processing_times.items() if values
            }
            if diagnostics:
                missed = diagnostics.get('missed_presented_frames', 0)
                repeated = diagnostics.get('repeated_frames', 0)
                long_gaps = diagnostics.get('long_source_gaps', 0)
                if missed or repeated or long_gaps or duplicate_requests:
                    tracking_warnings.append(f'Browser frame timing found {missed} missed presentations, {long_gaps} long source intervals, and {repeated+duplicate_requests} repeated frames.')
                if diagnostics['slow_requests']:
                    tracking_warnings.append(f"{diagnostics['slow_requests']} frame requests exceeded the capture time budget. Longest round trip was {diagnostics['max_request_ms']:.0f} ms.")
                if dropped := diagnostics.get('skipped_while_busy', 0):
                    tracking_warnings.append(f'{dropped} camera frame(s) were skipped while encoding or upload was busy.')
                if diagnostics['slow_requests'] or diagnostics.get('skipped_while_busy', 0):
                    timings = result['processing_timings_ms']
                    stages = ('request_body_read', 'frame_lock_wait', 'jpeg_decode_and_resize',
                              'frame_setup', 'motion_estimation', 'ambiguity_check',
                              'panorama_update', 'recording_queue')
                    slowest = max((stage for stage in stages if stage in timings),
                                  key=lambda stage: timings[stage]['p95'])
                    label = slowest.replace('_', ' ')
                    tracking_warnings.append(
                        f"Slowest measured server step: {label} (95th percentile {timings[slowest]['p95']:.1f} ms).")
        result['warnings'][:0] = tracking_warnings
        if provisional:
            result['warnings'].insert(0,'Live estimate: finish after showing both ends of the stack.')
        if not self.replay:
            result['warnings'].append(f'The saved AVI plays sampled frames at {TARGET_FPS} fps; playback timing may differ from the scan.')
        (output/'result.json').write_text(json.dumps(result,indent=2))
        if provisional and not self.stop_preview.is_set():
            for name in ('numbered.jpg','panorama.jpg','phase.png') + HIRES_NAMES + ('result.json',):
                if not (output/name).exists():
                    continue
                temporary = self.directory/(name+'.publishing')
                shutil.copyfile(output/name,temporary)
                temporary.replace(self.directory/name)
        return result

    def finish(self, capture_diagnostics=None):
        with self.lock:
            if self.closed or self.finishing:
                raise ValueError('This live scan has ended. Start a new scan.')
            if len(self.times)<2:
                raise ValueError('Scan a little longer before finishing.')
            self.capture_diagnostics = capture_diagnostics
            self.finishing = True
        self.stop_preview.set()
        self.preview_ready.set()
        if self.worker is not None:
            self.worker.join()
        try:
            self._finish_recording()
            if self.recording_error:
                raise OSError(self.recording_error)
            return self.snapshot(provisional=False)
        finally:
            self.close()

    def close(self):
        with self.lock:
            self.closed = True
            self.stop_preview.set()
            self.preview_ready.set()
            self.previous = None
        self._finish_recording()
        if self.worker is not None and threading.current_thread() is not self.worker:
            self.worker.join()
        shutil.rmtree(self.frames_dir,ignore_errors=True)
        shutil.rmtree(self.preview_dir,ignore_errors=True)
