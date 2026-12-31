"""Conservative thin-rim search inside a gap bracketed by two established rims."""
from dataclasses import replace

import cv2
import numpy as np


def recover_thin_rims(image, traces, separation, rejected_rows=()):
    if len(traces) < 5:
        return traces, []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.GaussianBlur(gray, (9, 1), 0).astype(np.float32)
    height, width = gray.shape
    xs = np.unique(np.rint(np.linspace(.10 * width, .90 * width, 32)).astype(int))
    pitch = float(np.median(np.diff([t.row for t in traces])))
    clearance = max(float(separation), .55 * pitch, 10.)
    recovered = []
    for upper, lower in zip(traces, traces[1:]):
        gap = lower.row - upper.row
        if upper.uncertain or lower.uncertain or not 1.62 * pitch <= gap <= 2.45 * pitch:
            continue
        a = np.interp(xs, *zip(*upper.points))
        b = np.interp(xs, *zip(*lower.points))
        middle = (a + b) / 2
        offsets = np.arange(-round(.23 * pitch), round(.23 * pitch) + 1)
        centers = np.rint(middle + offsets[:, None]).astype(int)
        if centers.min() < 9 or centers.max() + 9 >= height:
            continue
        eligible = (centers - a >= clearance) & (b - centers >= clearance)
        responses = []
        strength = gray[centers, xs]
        for radius in (3, 5, 8):
            # Two independent drops reject one-sided steps. The narrow-scale
            # responses retain thin rims lost during broader smoothing.
            up = gray[centers-radius, xs]
            down = gray[centers+radius, xs]
            responses.append(strength - np.maximum(up, down))
        response = np.max(responses, axis=0)
        supported = eligible & (strength >= 42) & (response >= np.maximum(11, .18*strength))
        vote = supported.mean(axis=1)
        best = int(np.argmax(vote))
        if vote[best] < .875 or np.median(response[best]) < 17:
            continue
        # Ambiguous competing tracks stay in scan details as gaps to review.
        competing = np.flatnonzero((vote >= .80) & (np.abs(offsets-offsets[best]) > 7))
        if len(competing):
            continue
        ys = centers[best]
        row = int(np.median(ys))
        if any(abs(row - rejected) < max(8, separation) for rejected in rejected_rows):
            continue
        recovered.append(replace(upper, row=row, points=tuple(zip(xs.tolist(), ys.tolist())),
                                 votes=round(10*vote[best]), uncertain=True))
    return sorted([*traces, *recovered], key=lambda t:t.row), [int(t.row) for t in recovered]
