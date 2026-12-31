"""DINOv2 final veto, restricted to uncertain paths on weak plate faces."""
import logging

import cv2
import numpy as np

from dino_live import review
log = logging.getLogger(__name__)


def filter_surface_paths(image, traces):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.GaussianBlur(gray, (15, 3), 0)
    height, width = gray.shape
    xs = np.linspace(.08*width, .92*width, 32).astype(int)
    ys = [np.rint(np.interp(xs, *zip(*t.points))).astype(int).clip(0,height-1)
          for t in traces]
    candidates = []
    for i, trace in enumerate(traces):
        if not trace.uncertain or not 0 < i < len(traces)-1:
            continue
        y = ys[i]
        if traces[i-1].uncertain or traces[i+1].uncertain:
            continue
        if np.min(np.minimum(y-ys[i-1], ys[i+1]-y)) < 24:
            continue
        p = gray[np.clip(y+np.arange(-20,21)[:,None],0,height-1),xs].astype(float)
        peak = p[20]
        adjacent = np.minimum(gray[ys[i-1],xs], gray[ys[i+1],xs])
        drop = peak-np.maximum(p[:20].min(axis=0),p[21:].min(axis=0))
        face = (adjacent >= 165) & (peak < .74*adjacent) & (drop < .31*peak)
        if np.mean(face) >= .68:
            candidates.append((i, trace.points))
    if not candidates:
        return traces, []
    try:
        ok, jpeg = cv2.imencode(".jpg", image)
        if not ok:
            return traces, []
        values = review(jpeg.tobytes(), candidates)
        rejected = {i for (i, _), value in zip(candidates, values) if value > .10}
    except (OSError, ValueError, TypeError):
        log.warning("Final DINOv2 review unavailable. Preserving the detected count.")
        return traces, []
    return ([t for i,t in enumerate(traces) if i not in rejected],
            [{"line":i+1,"row":int(traces[i].row)} for i in sorted(rejected)])
