"""Replay a saved live scan and compare detected rims with a physical count."""

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from counter import Settings, detect_edges
from live import LiveScan, read_capture_diagnostics, read_frame_metadata


def compare_rims(expected_rows, detected_rows, tolerance):
    """Match as many reference rims as possible, preferring the closest rows."""
    distances = np.abs(np.asarray(expected_rows, dtype=int)[:, None] - detected_rows)
    invalid_cost = (tolerance + 1) * min(distances.shape) + 1
    pairs = linear_sum_assignment(np.where(distances <= tolerance, distances, invalid_cost))
    matches = [(int(i), int(j)) for i, j in zip(*pairs) if distances[i, j] <= tolerance]
    found_refs, found_detections = set(i for i, _ in matches), set(j for _, j in matches)
    extra = [j for j in range(len(detected_rows)) if j not in found_detections]
    return {
        'matches': [{'reference_row': expected_rows[i], 'detected_row': detected_rows[j]}
                    for i, j in matches],
        'missed_rows': [row for i, row in enumerate(expected_rows) if i not in found_refs],
        'extra_rows': [detected_rows[j] for j in extra],
        'possible_double_counts': [detected_rows[j] for j in extra
                                   if any(distances[i, j] <= tolerance for i in found_refs)],
    }


def replay_recording(recording, output, source, expected_count=None, reference=None,
                     adjustments=None, tolerance=5):
    if not isinstance(source, dict) or (reference is not None and not isinstance(reference, dict)):
        raise ValueError('The session report and rim reference must be JSON objects.')
    if expected_count is not None and expected_count < 1:
        raise ValueError('The independently counted total must be positive.')
    if tolerance < 0:
        raise ValueError('Rim matching tolerance must be nonnegative.')
    if (reference is not None or adjustments) and expected_count is None:
        raise ValueError('Supply the independently counted total with --expected-count.')
    if adjustments and reference is None:
        raise ValueError('Mark the visible reference rims before comparing detector settings.')
    settings = Settings(**{**source.get('settings', {}), 'shadow_strength': 0})
    settings.validate()
    candidate = replace(settings, **adjustments) if adjustments else None
    if candidate:
        candidate.validate()

    times = source.get('frame_timestamps_seconds')
    browser_frames = source.get('browser_frames')
    if times is not None and (not isinstance(times, list) or not times
                              or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in times)
                              or any(b < a for a, b in zip(times, times[1:]))):
        raise ValueError('The session report has invalid frame timestamps.')
    if browser_frames is not None and (not isinstance(browser_frames, list) or times is None
                                       or len(browser_frames) != len(times)):
        raise ValueError('Browser frame metadata must correspond to the saved arrival timestamps.')
    diagnostics = source.get('capture_diagnostics')
    if diagnostics is not None:
        diagnostics = read_capture_diagnostics({'capture_diagnostics': diagnostics})

    video = cv2.VideoCapture(str(recording))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or (times is None and (not math.isfinite(fps) or fps <= 0)):
            raise ValueError('Could not open the recording with a usable timeline.')
        output.mkdir(parents=True)
        scan = LiveScan(output, settings, replay=True)
        try:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                index = len(scan.times)
                if times is not None and index >= len(times):
                    raise ValueError('The recording has more frames than the session report.')
                offset = times[index] if times is not None else index/fps
                timing = browser_frames[index] if browser_frames is not None else None
                if timing is not None:
                    timing = read_frame_metadata(json.dumps(timing))
                response = scan.add_frame(frame, timing, scan.started + offset)
                if response['duplicate_frame']:
                    raise ValueError('The session report assigns duplicate metadata to a recorded frame.')
            if times is not None and len(scan.times) != len(times):
                raise ValueError('The decoded frame count differs from the session report.')
            if len(scan.times) < 2:
                raise ValueError('The recording must contain at least two frames.')
            panorama, _, _ = scan.panorama.snapshot()
            result = scan.finish(diagnostics)
        finally:
            if not scan.closed:
                scan.close()
    finally:
        video.release()

    panorama_hash = hashlib.sha256(panorama).hexdigest()
    baseline = {'count': result['count'], 'rows': result['edge_rows']}
    report = {'recording': str(recording), 'expected_count': expected_count,
              'panorama_sha256': panorama_hash, 'tracking_status': result['tracking_status'],
              'timing_source': 'saved_session' if times is not None else 'nominal_video_rate',
              'baseline': baseline, 'warnings': result['warnings'].copy()}
    if times is None:
        report['warnings'].append('No original arrival timestamps were supplied. Playback timing cannot recover capture gaps.')
    if reference is not None:
        if reference.get('panorama_sha256') != panorama_hash:
            raise ValueError('The reference marks belong to a different replay panorama.')
        rows = reference.get('visible_rim_rows')
        if (not isinstance(rows, list) or len(rows) > expected_count
                or any(type(row) is not int or not 0 <= row < panorama.shape[0] for row in rows)
                or any(b <= a for a, b in zip(rows, rows[1:]))):
            raise ValueError('Reference rows must be unique, sorted, inside the panorama, and within the physical count.')
        report['unlocated_physical_rims'] = expected_count - len(rows)
        report['rim_tolerance_px'] = tolerance
        baseline.update(compare_rims(rows, baseline['rows'], tolerance))
        if candidate:
            peaks, _ = detect_edges(panorama, candidate, scan.shape[1] / 1920.)
            candidate_rows = peaks.tolist()
            report['candidate'] = {'settings': adjustments, 'count': len(candidate_rows), 'rows': candidate_rows,
                                   **compare_rims(rows, candidate_rows, tolerance)}
    (output / 'rim_review.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path, help='saved live_scan.avi')
    parser.add_argument('--output', required=True, type=Path, help='new output directory')
    parser.add_argument('--session-report', type=Path, help='original result.json with settings and capture timing')
    parser.add_argument('--expected-count', type=int, help='independent physical count of this stack')
    parser.add_argument('--reference', type=Path, help='JSON with panorama_sha256 and visible_rim_rows')
    parser.add_argument('--tolerance', type=int, default=5, help='maximum row distance for a match in panorama pixels')
    parser.add_argument('--brightness', type=int, help='candidate bright-rim threshold')
    parser.add_argument('--prominence', type=float, help='candidate edge contrast')
    parser.add_argument('--min-gap', type=int, help='candidate minimum rim spacing')
    parser.add_argument('--trace-rims', action='store_true', help='compare rim tracing with the saved detector settings')
    args = parser.parse_args()
    try:
        source = json.loads(args.session_report.read_text(encoding='utf-8')) if args.session_report else {}
        reference = json.loads(args.reference.read_text(encoding='utf-8')) if args.reference else None
        adjustments = {key: getattr(args, key) for key in ('brightness', 'prominence', 'min_gap')
                       if getattr(args, key) is not None}
        if args.trace_rims:
            adjustments.update(rim_tracing=True, binary_mode=False)
        report = replay_recording(args.recording, args.output, source, args.expected_count,
                                  reference, adjustments, args.tolerance)
    except (OSError, TypeError, ValueError, cv2.error) as exc:
        parser.exit(1, f'Error: {exc}\n')
    print(f"Replay count: {report['baseline']['count']} ({report['tracking_status']})")
    print(args.output / 'rim_review.json')


if __name__ == '__main__':
    main()
