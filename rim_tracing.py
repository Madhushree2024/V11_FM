"""Count curved rims by linking independent observations across the stack."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import find_peaks


LANES = 20
MAX_MISSED_LANES = 3


@dataclass(frozen=True)
class RimTrace:
    row: int
    points: tuple
    votes: int
    uncertain: bool


def _link_peaks(lanes, tolerance):
    """Link local ridge peaks left to right, using each observation once."""
    tracks = []
    active = []
    for lane, peaks in enumerate(lanes):
        active = [track for track in active if lane - track[-1][0] <= MAX_MISSED_LANES + 1]
        options = []
        for index, track in enumerate(active):
            last_lane, last_row = track[-1]
            step = lane - last_lane
            prediction = last_row
            if len(track) > 1:
                a, b = track[max(0, len(track) - 3)]
                velocity = (last_row - b) / (last_lane - a)
                prediction += np.clip(velocity, -tolerance, tolerance) * step
            reach = tolerance * (1 + .4 * (step - 1))
            low, high = np.searchsorted(peaks, [prediction - reach, prediction + reach])
            for choice in range(low, high):
                drift = abs(peaks[choice] - last_row)
                if drift <= tolerance * step:
                    cost = abs(peaks[choice] - prediction) + .25 * drift + step - 1
                    options.append((cost, index, choice))
        matched, used = set(), set()
        for _, index, choice in sorted(options):
            if index not in matched and choice not in used:
                active[index].append((lane, int(peaks[choice])))
                matched.add(index)
                used.add(choice)
        for choice, peak in enumerate(peaks):
            if choice not in used:
                track = [(lane, int(peak))]
                tracks.append(track)
                active.append(track)
    return tracks


def _seam_support(upper, lower, profiles, radius):
    """Measure separation only in lanes that independently saw both ridges."""
    shared = sorted(upper.keys() & lower.keys())
    if not shared:
        return 0.
    separated = 0
    for lane in shared:
        top, bottom = upper[lane], lower[lane]
        if bottom - top < 3:
            continue
        profile = profiles[lane]
        valley = profile[top + 1:bottom].min()
        shoulder = min(profile[top], profile[bottom])
        before = profile[max(0, top - radius):top + 1].min()
        after = profile[bottom:bottom + radius + 1].min()
        floor = max(before, after)
        if shoulder - valley >= max(9, .30 * (shoulder - floor)):
            separated += 1
    return separated / len(shared)


def trace_rims(image, settings, scale, tilt=0.):
    """Return one trace per visible band and the lane evidence used to count it."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if width < LANES or height < 5:
        return []
    pitch = max(3., settings.min_gap * scale)
    radius = max(12, round(4.5 * pitch))
    smooth = max(.85, min(2., .13 * pitch))
    floor_kernel = np.ones((2 * radius + 1, 1), dtype=np.uint8)
    columns = np.linspace(.04 * width, .96 * width, LANES + 1, dtype=int)
    centers = (columns[:-1] + columns[1:] - 1) / 2
    if tilt:
        matrix = np.float32([[1, 0, 0], [-tilt, 1, tilt * width / 2]])
        gray = cv2.warpAffine(gray, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    profiles, peaks, strengths = [], [], []
    for left, right in zip(columns, columns[1:]):
        raw = np.median(gray[:, left:right], axis=1).astype(np.float32)
        # Estimate texture before smoothing. Measuring noise on the smoothed
        # signal lets ordinary grain form weak but deceptively long paths.
        noise = float(np.median(np.abs(np.diff(raw))))
        profile = cv2.GaussianBlur(raw[:, None], (1, 9), smooth).ravel()
        floor = cv2.erode(profile[:, None], floor_kernel).ravel()
        threshold = np.maximum(max(7., 32 * settings.prominence, 3.8 * noise), .16 * (profile - floor))
        _, evidence = find_peaks(profile, prominence=threshold, plateau_size=(None, radius),
                                 width=(.65, 3.8 * pitch), wlen=2 * radius + 1)
        # Use the midpoint of the ridge shoulders. The brightest pixel can
        # jump between the upper and lower edges of a textured plate rim.
        middles = np.rint((evidence["left_ips"] + evidence["right_ips"]) / 2).astype(int)
        row_strengths = {}
        for row, prominence in zip(middles, evidence["prominences"]):
            row_strengths[row] = max(row_strengths.get(row, 0), prominence)
        profiles.append(profile)
        peaks.append(np.array(sorted(row_strengths), dtype=int))
        strengths.append(row_strengths)

    tolerance = max(5., .53 * pitch, .24 * width / LANES)
    tracks = _link_peaks(peaks, tolerance)
    candidates = []
    for track in tracks:
        observed = dict(track)
        first, last = track[0][0], track[-1][0]
        # A rim needs corroboration on both sides. A one-sided reflection can
        # be bright enough to generate a peak in several consecutive lanes.
        if len(track) < 11 or first > 5 or last < 14:
            continue
        xs = centers[list(observed)]
        ys = np.array(list(observed.values()))
        row = int(round(np.interp(width / 2, xs, ys)))
        if not 0 <= row < height:
            continue
        strength = np.median([strengths[lane][y] for lane, y in track])
        candidates.append((row, observed, len(track) * strength))

    kept = []
    for candidate in sorted(candidates, key=lambda item: item[0]):
        if kept and candidate[0] - kept[-1][0] < 2 * pitch:
            previous = kept[-1]
            if _seam_support(previous[1], candidate[1], profiles, radius) < .45:
                if candidate[2] > previous[2]:
                    kept[-1] = candidate
                continue
        kept.append(candidate)

    traces = []
    for row, observed, _ in kept:
        xs = centers[list(observed)]
        ys = np.array(list(observed.values())) + tilt * (xs - width / 2)
        points = tuple((int(round(x)), int(np.clip(round(y), 0, height - 1))) for x, y in zip(xs, ys))
        votes = sum(i in observed or i + 1 in observed for i in range(0, LANES, 2))
        traces.append(RimTrace(row, points, votes, len(observed) < .8 * LANES))
    return traces
