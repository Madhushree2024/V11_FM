"""Count visible plate rims in a vertical scan of a single stack.

Optical flow maps overlapping frames into one stack coordinate system. Only
the first pass to the furthest extent is composed, so a return scan cannot
double the count. All image distances in settings refer to a 1920px-wide video.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

from rim_bands import find_rim_bands, reconcile_rim_bands
from rim_tracing import trace_rims
from adaptive_ridges import adaptive_ridges


@dataclass
class Settings:
    left: float = 38.75
    right: float = 78
    brightness: int = 200
    min_gap: int = 21
    prominence: float = 0.25
    sample_fps: float = 5.0
    shadow_strength: float = 1.0
    line_ratio: float = 0.2  # share of the vertical sample lines that must see a rim (0.2 = 2 of 10); 0 = flag only
    # Black/white mode: every pixel at or below `threshold` becomes black,
    # every pixel above it becomes white, and ONLY the white is counted.
    binary_mode: bool = True
    threshold: int = 221
    rim_tracing: bool = False

    @property
    def fixed_threshold(self):
        return self.binary_mode and not self.rim_tracing

    def validate(self):
        if type(self.rim_tracing) is not bool:
            raise ValueError("Rim tracing must be true or false.")
        if not 0 <= self.line_ratio <= 1:
            raise ValueError("Line agreement must be between 0 and 1.")
        if not 0 <= self.shadow_strength <= 1:
            raise ValueError("Shadow darkening must be between 0 and 1.")
        if not 0 <= self.left < self.right <= 100 or self.right - self.left < 8:
            raise ValueError("Choose a stack region at least 8% of the frame width.")
        if not 1 <= self.threshold <= 254:
            raise ValueError("Black/white threshold must be between 1 and 254.")
        if not 1 <= self.brightness <= 254:
            raise ValueError("Brightness must be between 1 and 254.")
        if not 5 <= self.min_gap <= 300:
            raise ValueError("Minimum spacing must be between 5 and 300 pixels.")
        if not 0.01 <= self.prominence <= 0.9:
            raise ValueError("Sensitivity must be between 0.01 and 0.9.")
        if not 1 <= self.sample_fps <= 15:
            raise ValueError("Sampling must be between 1 and 15 frames per second.")


def metadata(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open this video. Try an MP4 encoded with H.264.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok or not np.isfinite(fps) or fps <= 0:
            raise ValueError("This video has no readable frames or valid frame rate.")
        h, w = frame.shape[:2]
        return {"fps": fps, "frames": frames, "duration": frames / fps,
                "width": w, "height": h}, frame
    finally:
        cap.release()


def _flow_motion(previous, current, x0, x1):
    h, w = previous.shape
    mask = np.zeros_like(previous)
    margin = max(3, int((x1 - x0) * .14))
    mask[int(h * .14):int(h * .88), x0 + margin:x1 - margin] = 255
    points = cv2.goodFeaturesToTrack(previous, 300, .01, 5, mask=mask)
    if points is None or len(points) < 8:
        return 0., False
    tracked, status, errors = cv2.calcOpticalFlowPyrLK(
        previous, current, points, None, winSize=(31, 31), maxLevel=3)
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, tracked, None, winSize=(31, 31), maxLevel=3)
    delta = (tracked - points).reshape(-1, 2)
    consistency = np.linalg.norm((back - points).reshape(-1, 2), axis=1)
    good = ((status.ravel() > 0) & (back_status.ravel() > 0)
            & (consistency < 2.0) & (np.abs(delta[:, 0]) < w * .025)
            & (np.abs(delta[:, 1]) < h * .25))
    if np.count_nonzero(good) < 8:
        return 0., False
    vertical = delta[good, 1]
    median = float(np.median(vertical))
    inliers = np.abs(vertical - median) < max(3., h * .012)
    return float(np.median(vertical[inliers])), bool(np.mean(inliers) > .55)


def _alignment_score(previous, current, x0, x1, dx, dy):
    h, w = previous.shape
    dx, dy = int(round(dx)), int(round(dy))
    left, right = max(x0, -dx), min(x1, w-dx)
    top, bottom = max(0, -dy), min(h, h-dy)
    if bottom-top < h*.20 or right-left < 20:
        return 0.
    a = cv2.resize(previous[top:bottom,left:right], (80,120)).astype(np.float32)
    b = cv2.resize(current[top+dy:bottom+dy,left+dx:right+dx], (80,120)).astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    denominator = float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.sum(a*b)/denominator) if denominator > 1 else 0.


def _wide_template_motion(previous, current, x0, x1):
    """Resolve repeated-rim aliases using agreement of independent texture strips."""
    h, w = previous.shape
    margin = max(3, int((x1-x0)*.18))
    left, right = x0+margin, x1-margin
    max_dx, max_dy, patch_h = max(3,round(w*.03)),round(h*.60),round(h*.20)
    estimates = []
    for fraction in (.22,.50,.78):
        y = round(h*fraction-patch_h/2)
        sx, ex = max(0,left-max_dx),min(w,right+max_dx)
        sy, ey = max(0,y-max_dy),min(h,y+patch_h+max_dy)
        patch = previous[y:y+patch_h,left:right]
        if patch.std()<12:
            continue
        scores = cv2.matchTemplate(current[sy:ey,sx:ex],patch,cv2.TM_CCOEFF_NORMED)
        _,score,_,position = cv2.minMaxLoc(scores)
        if score<.75:
            continue
        px,py = position
        scores[max(0,py-8):py+9,:] = -1
        uniqueness = score-float(scores.max(initial=-1))
        estimates.append((px+sx-left,py+sy-y,score,uniqueness))
    if not estimates:
        return None
    best = max(estimates,key=lambda item:item[2])
    consistent = [e for e in estimates if abs(e[1]-best[1])<4 and abs(e[0]-best[0])<4]
    if len(consistent)>=2 and np.mean([e[3] for e in consistent])>.035:
        return np.median(np.array(consistent)[:,:2],axis=0)
    return None


def _fast_vertical_motion(previous, current, x0, x1):
    """Find a short vertical translation when two independent strips agree."""
    height = previous.shape[0]
    width = min(56, x1 - x0)
    if width < 20:
        return None
    before = cv2.resize(previous[:, x0:x1], (width, height), interpolation=cv2.INTER_AREA)
    after = cv2.resize(current[:, x0:x1], (width, height), interpolation=cv2.INTER_AREA)
    patch_height = round(.20 * height)
    separation = max(4, round(.015 * height))
    estimates = []
    for center in (.28, .72):
        top = round(center * height - patch_height / 2)
        strip = before[top:top + patch_height]
        if strip.std() < 8:
            return None
        # Search the full height so a periodic stack can reveal a competing match.
        scores = cv2.matchTemplate(after, strip, cv2.TM_CCOEFF_NORMED).ravel()
        best = int(np.argmax(scores))
        score = float(scores[best])
        if score < .94 or abs(best - top) > .20 * height:
            return None
        offset = 0.
        if 0 < best < len(scores) - 1:
            left, right = float(scores[best - 1]), float(scores[best + 1])
            curvature = 2 * score - left - right
            if curvature > 1e-6:
                offset = .5 * (right - left) / curvature
        scores[max(0, best - separation + 1):best + separation] = -1
        if score - float(scores.max()) < .04:
            return None
        estimates.append(best + offset - top)
    dy = sum(estimates) / 2
    if abs(estimates[0] - estimates[1]) <= 1.5 and _alignment_score(previous, current, x0, x1, 0, dy) >= .94:
        return dy
    return None


def estimate_motion(previous, current, x0, x1):
    """Fast optical flow, checked against image agreement; SIFT handles wide jumps."""
    dy, reliable = _flow_motion(previous, current, x0, x1)
    score = _alignment_score(previous,current,x0,x1,0,dy)
    if reliable and score >= .96:
        return dy, True
    coarse = _wide_template_motion(previous,current,x0,x1)
    if coarse is not None:
        dx, coarse_dy = coarse
        agreement = _alignment_score(previous,current,x0,x1,dx,coarse_dy)
        if agreement >= .80 and agreement > score+.08:
            return float(coarse_dy), True
    if reliable and score >= .82:
        return dy, True
    h, w = previous.shape
    margin = max(3, int((x1-x0)*.12))
    left, right = x0+margin, x1-margin
    detector = cv2.SIFT_create(nfeatures=500, contrastThreshold=.025, edgeThreshold=20)
    ka, da = detector.detectAndCompute(previous[:,left:right],None)
    kb, db = detector.detectAndCompute(current[:,left:right],None)
    if da is not None and db is not None and len(db)>=2:
        pairs = cv2.BFMatcher().knnMatch(da,db,k=2)
        matches = [pair[0] for pair in pairs if len(pair)==2 and pair[0].distance < .7*pair[1].distance]
        if len(matches)>=6:
            delta = np.array([(kb[m.trainIdx].pt[0]-ka[m.queryIdx].pt[0],
                               kb[m.trainIdx].pt[1]-ka[m.queryIdx].pt[1]) for m in matches])
            delta = delta[(np.abs(delta[:,0])<w*.04)&(np.abs(delta[:,1])<h*.75)]
            if len(delta)>=6:
                best = max(delta,key=lambda d: np.sum(np.linalg.norm(delta-d,axis=1)<4))
                inliers = delta[np.linalg.norm(delta-best,axis=1)<4]
                if len(inliers)>=6 and len(inliers)/len(delta)>.5:
                    dx, wider_dy = np.median(inliers,axis=0)
                    wider_score = _alignment_score(previous,current,x0,x1,dx,wider_dy)
                    if wider_score >= .65 and (not reliable or wider_score > score+.03):
                        return float(wider_dy), True
    # Preserve a best-effort estimate but explicitly reject poor image agreement.
    return dy, bool(reliable and score>=.65)


def _recover_vertical_jump(previous, current, x0, x1):
    """Verify large frame jumps with distinct matches at several stack heights."""
    h, w = previous.shape
    margin = round((x1 - x0) * .09)
    if x1 - x0 < 80 or h < 120:
        return None
    patch_h = round(.176 * h)
    estimates = []
    for y in np.linspace(.093 * h, .685 * h, 5).round().astype(int):
        patch = previous[y:y+patch_h, x0+margin:x1-margin]
        if patch.std() < 12:
            continue
        scores = cv2.matchTemplate(current[:, x0:x1], patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, row) = cv2.minMaxLoc(scores)
        dx, dy = x - margin, row - y
        if best < .80 or abs(dx) > .03*w or not .04*h <= abs(dy) <= .20*h:
            continue
        # Repeated rims must not give an equally plausible alternate shift.
        window = max(4, round(.02*h))
        scores[max(0, row-window):row+window+1] = -1
        if best - scores.max() >= .06:
            estimates.append((dx, dy, best))
    if len(estimates) < 3:
        return None
    matches = np.asarray(estimates)
    dx, dy = np.median(matches[:, :2], axis=0)
    close = (abs(matches[:, 1]-dy) <= .012*h) & (abs(matches[:, 0]-dx) <= .01*w)
    if close.sum() < 3 or matches[close, 2].mean() < .85:
        return None
    dx, dy = np.median(matches[close, :2], axis=0)
    if _alignment_score(previous, current, x0, x1, dx, dy) >= .68:
        return float(dy)
    return None


def _texture_jump(previous, current, x0, x1):
    """Match local texture despite sideways drift and changes in lighting."""
    h = len(previous)
    if h < 160 or x1 - x0 < 180:
        return None
    top, bottom = h // 3, round(.63 * h)
    margin = max(5, round(.02 * h))
    def texture(frame):
        crop = frame[:, x0:x1].astype(np.float32)
        smooth = cv2.GaussianBlur(crop, (3, 3), 1)
        return smooth - cv2.GaussianBlur(smooth, (0, 0), 5)
    source, target = texture(previous), texture(current)
    matches = []
    for a, b in zip(np.array_split(source, 3, axis=1), np.array_split(target, 3, axis=1)):
        patch = a[top:bottom, margin:-margin]
        if patch.shape[1] < 32 or patch.std() < 2:
            return None
        scores = cv2.matchTemplate(b, patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv2.minMaxLoc(scores)
        radius = max(4, h // 80)
        scores[max(0, y-radius):y+radius+1] = -1
        if peak < .45 or peak - scores.max() < .2:
            return None
        matches.append((x - margin, y - top))
    dx, dy = np.asarray(matches).T
    shift = float(np.median(dy))
    if np.ptp(dx) <= 4 and np.ptp(dy) <= max(4, h*.01) and .04*h <= abs(shift) <= .20*h:
        return shift
    return None


def estimate_live_motion(previous, current, x0, x1):
    """Use the fast path on well-supported motion, then fall back to full tracking."""
    dy = _fast_vertical_motion(previous, current, x0, x1)
    if dy is not None:
        return dy, True
    dy, reliable = estimate_motion(previous, current, x0, x1)
    if not reliable:
        # A long camera step can change illumination across the frame.
        # Confirm the displacement independently in the reverse direction
        # and in several horizontal regions before accepting such a step.
        h = previous.shape[0]
        if .04*h <= abs(dy) <= .20*h and _alignment_score(previous,current,x0,x1,0,dy) >= .55:
            reverse, supported = _flow_motion(current, previous, x0, x1)
            if supported and abs(reverse + dy) < 1.5:
                bounds = np.linspace(x0, x1, 4, dtype=int)
                regions = [_flow_motion(previous, current, a, b)
                           for a, b in zip(bounds, bounds[1:])]
                if sum(ok and abs(local - dy) < 2 for local, ok in regions) >= 2:
                    return dy, True
        recovered = _texture_jump(previous, current, x0, x1)
        if recovered is not None:
            return recovered, True
        recovered = _recover_vertical_jump(previous, current, x0, x1)
        if recovered is not None:
            return recovered, True
    return dy, reliable


def motion_is_ambiguous(previous, current, x0, x1, dy):
    """Check whether a distinct vertical shift explains the same frame pair."""
    height = previous.shape[0]
    shift = round(dy)
    top = max(0, -shift)
    bottom = min(height, height-shift)
    patch_height = min(round(height*.40), bottom-top)
    if patch_height < round(height*.20):
        return False
    start = (top+bottom-patch_height)//2
    width = min(96, x1-x0)
    patch = cv2.resize(previous[start:start+patch_height, x0:x1], (width, patch_height),
                       interpolation=cv2.INTER_AREA)
    if patch.std() < 8:
        return False
    search = cv2.resize(current[:, x0:x1], (width, height), interpolation=cv2.INTER_AREA)
    scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED).ravel()
    selected = start+shift
    if scores[selected] < .85:
        selected = int(np.argmax(scores))
    score = float(scores[selected])
    separation = max(4, round(height*.015))
    scores[max(0, selected-separation+1):selected+separation] = -1
    return score >= .85 and float(scores.max()) >= max(.85, score-.025)


def darken_shadow_gaps(image, strength=0.65, scale=0.5):
    """Darken low tones for review, preserving local ridges and brighter pixels.

    This is a display enhancement, not a plate segmentation mask. Detection and
    motion estimation must keep using the original pixels so a dark glossy rim
    cannot be removed from the counting evidence by this adjustment.
    """
    if strength == 0:
        return image.copy()
    # Work in strips with a halo for both morphology passes and dilation, so
    # a long scan does not need several full-panorama floating-point buffers.
    size = max(3, round(41 * scale)) | 1
    # Valley reach: how far above/below a pixel a brighter rim may sit.
    reach = max(6, round(40 * scale))
    halo = size + reach
    result = image.copy()
    for start in range(0, len(image), 512):
        end = min(len(image), start + 512)
        top, bottom = max(0, start - halo), min(len(image), end + halo)
        patch = image[top:bottom]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        # Protect faint horizontal ridges, plus their edges and small breaks.
        background = cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((size, 1), np.uint8))
        ridge = ((gray.astype(np.int16) - background.astype(np.int16)) >= 6).astype(np.uint8)
        protected = cv2.dilate(ridge, np.ones((3, 5), np.uint8)) > 0
        inner = slice(start - top, end - top)
        original = image[start:end]
        # All channels must be dark. Fade smoothly to zero at 96, preserving
        # midtones, highlights, and their color exactly before JPEG encoding.
        tone = original.max(axis=2).astype(np.float32)
        amount = np.clip(strength * 1.25 * np.clip((96.0 - tone) / 96.0, 0, 1), 0, 1)
        # Valley rule: a pixel is a gap only if brighter material lies both
        # above AND below it. A dim rim always has a dark gap on at least one
        # side, so it is never a valley, even when it is brighter than 96.
        up = cv2.dilate(gray, np.ones((reach + 1, 1), np.uint8), anchor=(0, reach))
        down = cv2.dilate(gray, np.ones((reach + 1, 1), np.uint8), anchor=(0, 0))
        both = np.minimum(up, down).astype(np.float32)
        depth = (both - gray.astype(np.float32)) / np.maximum(both, 1.0)
        valley = np.clip(strength * 1.25 * (depth - .25) / .75, 0, 1)
        valley[both < 60] = 0
        amount = np.maximum(amount, valley[inner])
        amount[protected[inner]] = 0
        result[start:end] = np.rint(original.astype(np.float32) * (1 - amount[..., None])).astype(np.uint8)
    return result


def binarize(image, threshold=128):
    """Pure black/white mask: 0..threshold -> 0 (dark), threshold+1..255 -> 255 (counted)."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.where(gray > threshold, 255, 0).astype(np.uint8)


def binary_view(image, threshold=128):
    """The same black/white mask as a 3-channel image, for the shared pipeline."""
    return cv2.cvtColor(binarize(image, threshold), cv2.COLOR_GRAY2BGR)


def local_contrast_rims(gray, settings, scale, surface_regions):
    """Recover narrow rims from local contrast rather than absolute brightness.

    Vertical top-hat filtering retains thin, sloping and curved light ridges.
    Limited horizontal repair tolerates small interruptions without guessing
    across large hidden sections. Broad support and narrow per-column thickness
    reject local glare and filled plate surfaces.
    """
    height, width = gray.shape
    window = max(7, round(settings.min_gap * scale)) | 1
    # Bound temporary contrast buffers for tall panoramas. The halo covers
    # both opening passes, the vertical mean, and the support neighborhood.
    evidence = np.zeros_like(gray)
    threshold = max(8., 60 * settings.prominence)
    halo = window + 2
    for start in range(0, height, 512):
        end = min(height, start + 512)
        top, bottom = max(0, start-halo), min(height, end+halo)
        # Smooth along the rim without blurring away its vertical thinness.
        smooth = cv2.GaussianBlur(gray[top:bottom], (5, 1), 0)
        background = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, np.ones((window, 1), np.uint8))
        contrast = cv2.subtract(smooth, background)
        # Require a ridge above darker material on BOTH vertical sides.
        # A single transition into unfilled panorama padding is not a rim.
        side_kernel = np.zeros((window, 1), np.float32)
        side_kernel[:window//2] = 1.0 / (window//2)
        above = cv2.filter2D(smooth, cv2.CV_32F, side_kernel)
        below = cv2.filter2D(smooth, cv2.CV_32F, side_kernel[::-1])
        surrounding = np.maximum(above, below)
        local = ((contrast >= threshold)
                 & (smooth.astype(np.float32) - surrounding >= threshold)).astype(np.uint8)
        # Allow one-pixel vertical variation across neighboring columns, and
        # discard isolated grain before repairing small horizontal breaks.
        nearby = cv2.dilate(local, np.ones((3, 1), np.uint8))
        support = cv2.blur(nearby.astype(np.float32), (7, 1))
        local[support < .65] = 0
        evidence[start:end] = local[start-top:end-top]
    repair = max(1, round(6 * scale))
    linked = cv2.morphologyEx(evidence, cv2.MORPH_CLOSE, np.ones((1, 2 * repair + 1), np.uint8))
    # Join one-pixel stair steps in very thin irregular rims, not vertical gaps.
    linked = cv2.dilate(linked, np.ones((1, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(linked, connectivity=8)
    left, right = int(width * .28), int(width * .72)
    candidates = []
    for component, (x, y, band_width, band_height, area) in enumerate(stats[1:], 1):
        if x > width * .20 or x + band_width < width * .80 or band_width < width * .65:
            continue
        if band_height > width * .35:
            continue
        region = labels[y:y+band_height, x:x+band_width] == component
        # Validate real pixels, not just the morphological bridge or bounding box.
        supported = region & (evidence[y:y+band_height, x:x+band_width] > 0)
        thickness = supported.sum(axis=0)
        if np.count_nonzero(thickness) < width * .75:
            continue
        if np.percentile(thickness[thickness > 0], 90) > max(3, round(16 * scale)):
            continue
        ys, xs = np.nonzero(supported)
        xs = xs + x
        ys = ys + y
        central = (xs >= left) & (xs < right)
        if len(np.unique(xs[central])) < (right-left) * .75:
            continue
        central_rows = ys[central]
        row = int(round(np.median(central_rows)))
        # The legacy end-surface validator collapses connected grain peaks to
        # one outer rim. Do not reintroduce its internal texture as extra plates.
        if any(top <= row < bottom for top, bottom in surface_regions):
            continue
        candidates.append((row, int(central_rows.min()), int(central_rows.max())))
    return candidates


def estimate_rim_slope(gray, limit=.4, step=.01):
    """Global rim slope in rows per column: the shear that sharpens the row profile most."""
    height, width = gray.shape
    source = gray.astype(np.float32)
    best_score, best_slope = -1.0, 0.0
    for slope in np.arange(-limit, limit + 1e-9, step):
        matrix = np.float32([[1, 0, 0], [-slope, 1, slope * width / 2]])
        sheared = cv2.warpAffine(source, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=0)
        profile = sheared[:, int(width * .1):int(width * .9)].mean(axis=1)
        score = float(np.var(np.diff(profile)))
        if score > best_score:
            best_score, best_slope = score, float(slope)
    return best_slope


def seam_fraction(gray, upper, lower, slope, samples=120):
    """Share of columns where a dark seam separates two rim rows, following the tilt.

    Returns None when the rims are too faint to judge."""
    height, width = gray.shape
    columns = np.unique(np.linspace(0, width - 1, min(samples, width)).astype(int))
    shift = slope * (columns - width / 2)
    top = np.clip(np.rint(upper + shift).astype(int), 0, height - 1)
    bottom = np.clip(np.rint(lower + shift).astype(int), 0, height - 1)
    inset = max(1, int(round(.3 * (lower - upper))))
    seams = judged = 0
    for column, y0, y1 in zip(columns, top, bottom):
        brightness = int(min(gray[max(0, y0 - 2):y0 + 3, column].max(),
                             gray[max(0, y1 - 2):y1 + 3, column].max()))
        if brightness < 40:
            continue
        judged += 1
        between = int(gray[min(y0 + inset, height - 1):max(y1 - inset, y0 + inset) + 1, column].min())
        if between < .6 * brightness and brightness - between > 15:
            seams += 1
    return seams / judged if judged >= len(columns) * .4 else None


def merge_split_rims(rows, gray, settings, scale):
    """Merge two rows that sit on one rim.

    A tilted rim with a ragged edge can produce two detections a few pixels
    apart, and a horizontal-row test cannot tell them from two touching rims.
    Following the tilt, two rims have a dark seam between them along most of
    the width; one rim does not."""
    rows = sorted(int(row) for row in rows)
    limit = settings.min_gap * scale
    if len(rows) < 2 or min(np.diff(rows)) >= limit:
        return rows
    slope = estimate_rim_slope(gray)
    merged = [rows[0]]
    for row in rows[1:]:
        previous = merged[-1]
        if row - previous < limit:
            fraction = seam_fraction(gray, previous, row, slope)
            if fraction is not None and fraction < .30:
                merged[-1] = int(round((previous + row) / 2))
                continue
        merged.append(row)
    return merged


def _collapse_binary_splits(rows, mask, luminance, settings, scale):
    """Consolidate nearby white candidates when their apparent seam is shallow."""
    if len(rows) < 2:
        return rows
    limit = max(4, round(2 * settings.min_gap * scale))
    if np.min(np.diff(rows)) > limit:
        return rows
    height, width = mask.shape
    columns = np.unique(np.linspace(.08 * width, .92 * width, min(width, 120)).astype(int))
    gray = luminance[:, columns]
    white = mask[:, columns] > settings.threshold
    radius = max(2, round(6 * scale))
    kept = [rows[0]]
    for lower in rows[1:]:
        upper = kept[-1]
        spacing = lower - upper
        if 1 < spacing <= limit:
            inset = max(1, min(radius, spacing // 4))
            upper_band = slice(max(0, upper - inset), upper + inset + 1)
            lower_band = slice(lower - inset, min(height, lower + inset + 1))
            upper_visible = white[upper_band].any(axis=0)
            lower_visible = white[lower_band].any(axis=0)
            jointly_visible = upper_visible & lower_visible
            if np.mean(jointly_visible) >= .40:
                upper_peak = gray[upper_band].max(axis=0).astype(np.float32)
                lower_peak = gray[lower_band].max(axis=0).astype(np.float32)
                shoulder = np.minimum(upper_peak, lower_peak)
                valley = gray[upper + inset:lower - inset + 1].min(axis=0)
                above = gray[max(0, upper - limit):upper + 1].min(axis=0)
                below = gray[lower:min(height, lower + limit + 1)].min(axis=0)
                background = np.maximum(above, below)
                separated = shoulder - valley >= np.maximum(12., .32 * (shoulder - background))
                # A coherent dark seam is positive evidence for two plates.
                # Keep both when even a substantial minority see that seam.
                if np.mean(separated[jointly_visible]) < .40:
                    middle = (upper + lower) // 2
                    support = (upper_visible.mean(), lower_visible.mean())
                    if white[middle].mean() >= .75 * max(support):
                        kept[-1] = middle
                    elif support[1] > support[0]:
                        kept[-1] = lower
                    continue
        if spacing != 0:
            kept.append(lower)
    return kept


def _filter_binary_reflections(candidates, labels, stats, end_components, scale):
    """Check each bright branch on its own, even when it touches a real rim."""
    width = labels.shape[1]
    if width < 20:
        return [row for row, _ in candidates]
    groups = {}
    for row, component in sorted(candidates):
        groups.setdefault(component, []).append(row)
    kept, band_shapes = [], []
    edge = max(1, round(width * .20))
    for component, rows in groups.items():
        if component in end_components:
            kept.extend(rows)
            continue
        x, y, band_width, height, _ = stats[component]
        boundaries = [y, *((a + b + 1) // 2 for a, b in zip(rows, rows[1:])), y + height]
        for row, top, bottom in zip(rows, boundaries, boundaries[1:]):
            depth = np.count_nonzero(labels[top:bottom, x:x + band_width] == component, axis=0)
            if len(rows) > 1:
                # A narrow bridge can make a short reflection inherit the full
                # width of the neighboring rim. Test the branch above the bridge.
                covered = np.zeros(width, dtype=bool)
                covered[x:x + band_width] = depth > 0
                if covered.mean() < .60 or min(covered[:edge].mean(), covered[-edge:].mean()) < .22:
                    continue
            middle = float(np.median(depth[round(.35 * band_width):round(.65 * band_width)]))
            shoulder_lo, shoulder_hi = round(.05 * band_width), round(.17 * band_width)
            shoulders = (np.median(depth[shoulder_lo:shoulder_hi]),
                         np.median(depth[band_width - shoulder_hi:band_width - shoulder_lo]))
            band_shapes.append((row, middle, max(shoulders)))

    typical = np.median([depth for _, depth, _ in band_shapes]) if len(band_shapes) >= 4 else 0
    for row, depth, shoulder in band_shapes:
        # A broad flare usually thickens at the center and fades on both sides.
        # Require strong taper and a thickness outlier among neighboring bands.
        if not (typical > 0 and depth >= max(12 * scale, 1.9 * typical) and shoulder < .65 * depth):
            kept.append(row)
    return sorted(kept)


def _detect_edges_flat(panorama, settings, scale, luminance=None):
    gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
    width = gray.shape[1]
    level = settings.threshold if settings.binary_mode else settings.brightness
    profile = (gray[:, int(width * .28):int(width * .72)] > level).mean(axis=1)
    smooth = max(3, round(9 * scale))
    profile = np.convolve(profile, np.ones(smooth) / smooth, mode="same")
    peaks, properties = find_peaks(
        profile, height=.25, prominence=settings.prominence,
        distance=max(3, round(settings.min_gap * scale)))
    # A central brightness peak alone can be a reflection on a plate's face.
    # Require a connected bright band extending across most of the crop.
    # Conversely, separate curved rims can merge in the averaged profile; an
    # independent wide component is evidence of an additional real rim.
    bright = (gray > level).astype(np.uint8)
    # Repair tiny horizontal breaks in a rim without filling vertical gaps
    # between nearby plates or connecting surface reflections vertically.
    gap_radius = max(1, round(2 * scale))
    connected = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE, np.ones((1, 2 * gap_radius + 1), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(connected, connectivity=8)
    # Total width is insufficient: a large one-sided reflection can span 65%
    # of the crop while never reaching the opposite side of the stack.
    spans_sides = ((stats[:, cv2.CC_STAT_LEFT] <= width * .20)
                   & (stats[:, cv2.CC_STAT_LEFT] + stats[:, cv2.CC_STAT_WIDTH] >= width * .80))
    wide = set(np.flatnonzero((stats[:, cv2.CC_STAT_WIDTH] >= width * .65)
                             & spans_sides)) - {0}
    accepted, represented, candidate_components = [], set(), []
    half = max(1, smooth // 2)
    left, right = int(width * .28), int(width * .72)
    for peak in peaks:
        local = labels[max(0, peak-half):peak+half+1, left:right]
        ids, counts = np.unique(local[local > 0], return_counts=True)
        if not len(ids):
            continue
        dominant = int(ids[np.argmax(counts)])
        if dominant in wide:
            accepted.append(int(peak))
            candidate_components.append(dominant)
            represented.add(dominant)
    # A bright textured end plate can connect several surface streaks into one
    # wide region, so width alone cannot reject its internal peaks. At a stack
    # end, use the boundary facing the remaining rims instead. Measure the
    # boundary per column to retain sloping rims that smear the row profile.
    replacements = {}
    for component in represented:
        _, y, _, band_height, _ = stats[component]
        if band_height <= width * .35:
            continue
        other_rows = [row for row, label in zip(accepted, candidate_components)
                      if label != component]
        if not other_rows:
            continue
        if min(other_rows) >= y + band_height:
            direction = 1  # Top plate: its lower boundary faces the stack.
        elif max(other_rows) < y:
            direction = -1  # Bottom plate: use its upper boundary.
        else:
            continue
        columns, boundary = [], []
        for column in range(left, right):
            rows = np.flatnonzero(labels[y:y+band_height, column] == component)
            if len(rows):
                columns.append(column)
                boundary.append(y + int(rows[-1] if direction > 0 else rows[0]))
        if len(columns) < (right-left) * .65:
            continue
        boundary = np.asarray(boundary)
        columns = np.asarray(columns)
        if np.percentile(boundary, 95)-np.percentile(boundary, 5) > width * .35:
            continue
        # A genuine outside rim must transition from bright material to a
        # darker gap across most of the measurement strip.
        offset = max(2, round(6 * scale))
        inside = np.clip(boundary-direction*offset, 0, gray.shape[0]-1)
        outside = np.clip(boundary+direction*offset, 0, gray.shape[0]-1)
        contrast = gray[inside, columns].astype(float)-gray[outside, columns]
        if np.mean(contrast > max(20, 255 * settings.prominence * .5)) < .65:
            continue
        replacements[component] = int(round(np.median(boundary)-direction*half))
    candidates = [(row, label) for row, label in zip(accepted, candidate_components)
                  if label not in replacements]
    candidates.extend((row, label) for label, row in replacements.items())
    for component in sorted(wide - represented):
        x, y, band_width, band_height, area = stats[component]
        # Do not promote large illuminated surfaces or background glare into
        # rims. Existing profile peaks may still identify a rim attached to one.
        if band_height > width * .35 or area < band_width * max(1, scale * 2):
            continue
        ys, xs = np.nonzero(labels[y:y+band_height, left:right] == component)
        if len(np.unique(xs)) < (right-left) * .65:
            continue
        # Median of the curve in the measurement strip rather than the whole
        # component's centroid, which shifts with rim curvature near the sides.
        row = int(round(y + np.median(ys)))
        if profile[max(0, row-half):row+half+1].max(initial=0) < .25:
            continue
        candidates.append((row, component))
    if settings.binary_mode:
        accepted = _filter_binary_reflections(candidates, labels, stats, replacements, scale)
    else:
        accepted = [row for row, _ in candidates]
    surface_regions = [(int(stats[c, cv2.CC_STAT_TOP]),
                        int(stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT]))
                       for c in wide if stats[c, cv2.CC_STAT_HEIGHT] > width * .35]
    # Release full-image label buffers before the local-contrast pass.
    del labels, connected, bright
    if not settings.binary_mode:
        # Grey-level recovery paths. In black/white mode they are off: a pixel is
        # either white (counted) or black (ignored), nothing in between.
        legacy = accepted.copy()
        for row, low, high in local_contrast_rims(gray, settings, scale, surface_regions):
            if not any(low-half <= previous <= high+half for previous in legacy):
                accepted.append(row)
        bands = find_rim_bands(gray, settings, scale, surface_regions)
        accepted = reconcile_rim_bands(accepted, bands, gray, settings, scale)
    accepted = merge_split_rims(accepted, gray, settings, scale)
    if luminance is not None:
        accepted = _collapse_binary_splits(accepted, gray, luminance, settings, scale)
    return np.asarray(accepted, dtype=int), profile

EXPOSURE_TARGET = 245
EXPOSURE_FULL = 225
EXPOSURE_MAX_GAIN = 3.5


def normalize_exposure(panorama):
    """Lift a dim recording so rims reach the brightness the detector expects.

    The detector's absolute brightness limit assumes well lit rims. A dim or
    low-contrast clip would otherwise lose rims below it. A clip whose rims
    already reach EXPOSURE_FULL is returned unchanged."""
    gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
    high = float(np.percentile(gray, 99.5))
    if high >= EXPOSURE_FULL or high < 20:
        return panorama
    gain = min(EXPOSURE_MAX_GAIN, EXPOSURE_TARGET / high)
    return cv2.convertScaleAbs(panorama, alpha=gain)


TILT_MIN = .03


def panorama_tilt(panorama):
    """Rim slope (rows per column) of a composed panorama; 0 when it is nearly flat."""
    gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
    slope = estimate_rim_slope(gray)
    return slope if abs(slope) >= TILT_MIN else 0.


def shear_flat(image, slope):
    """Shear so tilted rims become horizontal. Rows are unchanged at the center column."""
    height, width = image.shape[:2]
    pad = int(np.ceil(abs(slope) * width / 2)) + 2
    padded = cv2.copyMakeBorder(image, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=0)
    matrix = np.float32([[1, 0, 0], [-slope, 1, slope * width / 2]])
    flat = cv2.warpAffine(padded, matrix, (width, height + 2 * pad),
                          flags=cv2.INTER_LINEAR, borderValue=0)
    return flat, pad


# A dim rim is accepted when it is bright enough relative to the stack's own
# typical rim, not only when it clears the absolute brightness limit.
RATIO_ACCEPT = .60        # minimum brightness, as a share of the typical rim
RATIO_SEAM_DEPTH = .30    # how far the dark seam must fall between it and a neighbor
RATIO_MAX_THICKNESS = 2.2 # times the typical rim thickness, to keep plate faces out
RATIO_MIN_SPAN = .65      # share of the stack width the band must cross


def _band_width(profile, row, level):
    above = below = row
    while above > 0 and profile[above] >= level * .5:
        above -= 1
    while below < len(profile) - 1 and profile[below] >= level * .5:
        below += 1
    return below - above


def accept_ratio_rims(image, rows, settings, scale):
    """Add rims that are dimmer than the absolute limit but clear against the stack.

    Returns the rows including any accepted ones, sorted. `image` and `rows` are
    in the same (de-tilted) coordinates."""
    rows = np.asarray(rows, dtype=int)
    if len(rows) < 3:
        return rows
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    width = gray.shape[1]
    strip = gray[:, int(width * .28):int(width * .72)].astype(np.float32)
    profile = np.convolve(strip.mean(axis=1), np.ones(5) / 5, mode="same")
    levels = np.array([profile[max(0, r - 4):r + 5].max() for r in rows])
    typical = float(np.median(levels))
    if typical < 60:
        return rows
    typical_width = float(np.median([_band_width(profile, r, l) for r, l in zip(rows, levels)]))
    limit = RATIO_ACCEPT * typical
    candidates, _ = find_peaks(profile, height=limit, prominence=.30 * typical,
                               distance=max(3, int(settings.min_gap * scale * .6)))
    accepted = list(rows)
    for peak in candidates:
        current = np.array(sorted(accepted))
        if np.min(np.abs(current - peak)) < settings.min_gap * scale:
            continue
        level = float(profile[peak])
        if _band_width(profile, peak, level) > RATIO_MAX_THICKNESS * typical_width:
            continue
        band = gray[max(0, peak - 2):peak + 3]
        lit = band.max(axis=0) >= limit * .8
        edge = max(1, int(width * .2))
        # Like any rim it must cross the stack, reaching both sides.
        if lit.mean() < RATIO_MIN_SPAN or lit[:edge].mean() < .4 or lit[-edge:].mean() < .4:
            continue
        deep = True
        neighbors = []
        if (current < peak).any():
            neighbors.append(int(current[current < peak][-1]))
        if (current > peak).any():
            neighbors.append(int(current[current > peak][0]))
        for neighbor in neighbors:
            lo, hi = sorted((peak, neighbor))
            reference = max(1., min(level, float(profile[max(0, neighbor - 4):neighbor + 5].max())))
            if 1. - float(profile[lo:hi + 1].min()) / reference < RATIO_SEAM_DEPTH:
                deep = False
        if deep:
            accepted.append(int(peak))
    return np.array(sorted(accepted), dtype=int)


def detect_edges(panorama, settings, scale, slope=None):
    """Detect rims after removing the stack's tilt, so touching tilted rims stay separate.

    Returned rows are at the panorama's center column. Pass `slope` to reuse an estimate.
    In black/white mode the image is first reduced to pure black and white at
    `settings.threshold`, and only the white regions are counted."""
    if settings.rim_tracing:
        tilt = panorama_tilt(panorama) if slope is None else slope
        traces = trace_rims(panorama, settings, scale, tilt)
        return np.array([trace.row for trace in traces], dtype=int), panorama.mean(axis=(1, 2))
    if not settings.binary_mode:
        tilt = panorama_tilt(panorama) if slope is None else slope
        ridges = adaptive_ridges(panorama, settings, scale, tilt)
        return np.array([r.row for r in ridges], dtype=int), panorama.mean(axis=(1, 2))
    luminance = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
    panorama = binary_view(luminance, settings.threshold)
    if slope is None:
        slope = panorama_tilt(panorama)
    if not slope:
        return _detect_edges_flat(panorama, settings, scale, luminance)
    flat, pad = shear_flat(panorama, slope)
    luminance, _ = shear_flat(luminance, slope)
    rows, profile = _detect_edges_flat(flat, settings, scale, luminance)
    rows = rows - pad
    keep = (rows >= 0) & (rows < panorama.shape[0])
    return rows[keep], profile[pad:pad + panorama.shape[0]]

UNCERTAIN_SPACING = 1.6   # times the minimum rim spacing
UNCERTAIN_SEAM_DEPTH = .45
UNCERTAIN_THICKNESS = 1.5  # times the typical rim thickness


LINE_COUNT = 10        # vertical sample lines across the stack region
LINE_FLAG_RATIO = .40  # rims seen by fewer than 40% of the lines (under 4 of 10) are marked ? for review


def rim_line_votes(panorama, rows, tilt, settings, scale, lines=LINE_COUNT):
    """How many of the vertical sample lines see each rim.

    The lines are evenly spaced across the stack region. Each one reads the
    brightness straight down the stack and looks for rim bands. A rim that most
    lines agree on is well supported. A rim only one or two lines see is
    probably a reflection, a break, or a rim on a bright plate face."""
    rows = np.asarray(rows, dtype=int)
    if not len(rows):
        return []
    gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
    if settings.fixed_threshold:
        # Apply the cutoff before tilt interpolation, including for raw input.
        gray = cv2.threshold(gray, settings.threshold, 255, cv2.THRESH_BINARY)[1]
    flat, pad = shear_flat(gray, tilt) if tilt else (gray, 0)
    flat = flat.astype(np.float32)
    width = flat.shape[1]
    votes = [0] * len(rows)
    if settings.fixed_threshold:
        # White has a known intensity even when the center is entirely dark.
        typical = 255.
    else:
        centre = flat[:, int(width * .28):int(width * .72)].mean(axis=1)
        typical = float(np.median([centre[max(0, row + pad - 4):row + pad + 5].max() for row in rows]))
        if typical < 20:
            return votes
    tolerance = max(6, int(settings.min_gap * scale * .45))
    distance = max(3, int(settings.min_gap * scale * .6))
    order = np.argsort(rows)
    targets = rows[order] + pad
    for k in range(lines):
        x = int(width * (k + .5) / lines)
        column = np.convolve(flat[:, max(0, x - 2):x + 3].mean(axis=1), np.ones(3) / 3, mode="same")
        if settings.binary_mode:
            peaks, _ = find_peaks(column, height=.35 * typical, prominence=.22 * typical, distance=distance)
        else:
            # Keep local-contrast recovery for dim grayscale peaks.
            peaks, properties = find_peaks(column, prominence=8, distance=distance)
            peaks = peaks[properties["prominences"] >= .20 * column[peaks]]
        # Credit each observed peak to its nearest rim only. Taking the unique
        # matches also lets each vertical line vote at most once for each rim.
        above = np.searchsorted(targets, peaks).clip(0, len(targets) - 1)
        below = (above - 1).clip(0)
        nearest = np.where(abs(peaks - targets[below]) <= abs(peaks - targets[above]), below, above)
        for match in np.unique(nearest[abs(peaks - targets[nearest]) <= tolerance]):
            votes[order[match]] += 1
    return votes


def draw_line_ticks(image, factor=1.):
    """Draw the ten vertical sample lines (dashed, full height) plus end ticks.

    These are the lines that read the stack; a rim is judged by how many of
    them see it. They are drawn on the saved numbered images so they can be seen."""
    height, width = image.shape[:2]
    length = max(6, int(10 * factor))
    color = (230, 230, 120)
    thickness = max(1, int(factor))
    dash, gap = max(6, int(8 * factor)), max(6, int(8 * factor))
    for k in range(LINE_COUNT):
        x = int(width * (k + .5) / LINE_COUNT)
        for y in range(0, height, dash + gap):
            cv2.line(image, (x, y), (x, min(height - 1, y + dash)), color, thickness)
        cv2.line(image, (x, 0), (x, length), color, thickness + 1)
        cv2.line(image, (x, height - 1), (x, height - 1 - length), color, thickness + 1)


def rim_confidence(panorama, rows, tilt, settings, scale):
    """Numbers (1-based) of the rims most worth checking by eye.

    A rim is flagged when a neighbor is unusually close, or when the dark seam
    between it and a neighbor is shallow. Those are the cases where two rims
    can merge into one or one rim can split in two."""
    rows = [int(row) for row in rows]
    if len(rows) < 2:
        return []
    gray = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
    if tilt:
        flat, pad = shear_flat(gray, tilt)
    else:
        flat, pad = gray, 0
    width = flat.shape[1]
    profile = flat[:, int(width * .28):int(width * .72)].astype(np.float32).mean(axis=1)
    profile = np.convolve(profile, np.ones(3) / 3, mode="same")
    flagged = set()
    # A band much thicker than the others can be two rims merged into one.
    widths = []
    for row in rows:
        y = row + pad
        peak = profile[max(0, y - 6):y + 7].max()
        above = below = y
        while above > 0 and profile[above] >= peak * .5:
            above -= 1
        while below < len(profile) - 1 and profile[below] >= peak * .5:
            below += 1
        widths.append(below - above)
    typical = float(np.median(widths))
    flagged.update(i + 1 for i, band in enumerate(widths) if band > UNCERTAIN_THICKNESS * typical)
    for i in range(len(rows) - 1):
        top, bottom = rows[i] + pad, rows[i + 1] + pad
        spacing = bottom - top
        level = min(profile[max(0, top - 2):top + 3].max(), profile[max(0, bottom - 2):bottom + 3].max())
        seam = profile[top:bottom + 1].min() if bottom > top else level
        depth = 1. - seam / level if level > 1 else 0.
        if spacing < settings.min_gap * scale * UNCERTAIN_SPACING or depth < UNCERTAIN_SEAM_DEPTH:
            flagged.update((i + 1, i + 2))
    return sorted(flagged)

HIRES_NAMES = ("numbered_hires.jpg", "panorama_hires.jpg")


def write_hires(path, shifts, endpoint, info, settings, tilt, peaks, uncertain, output, paths=None):
    """Rebuild the scan from the source video at full resolution for zooming.

    The working panorama is built at 960px width to keep counting fast, which
    softens fine detail. This composes the same strips, at the same positions,
    from the original frames, so a zoomed view shows the real detail. The
    working images and the count are not touched. Returns the scale (full size
    over working size), or None when the source is no larger than the working
    size and a second image would add nothing."""
    work_width = min(info["width"], 960)
    factor = info["width"] / work_width
    if factor < 1.2:
        return None
    work_height = round(info["height"] * work_width / info["width"])
    height, full_width = info["height"], info["width"]
    x0, x1 = round(full_width * settings.left / 100), round(full_width * settings.right / 100)
    positions = np.asarray(shifts, dtype=np.float64) * factor
    center = height // 2
    radius = max(30, round(work_height * .112)) * factor
    radius = int(round(radius))
    selected = positions[:endpoint + 1]
    low = min(0, int(np.floor(-np.max(selected))))
    high = max(height, int(np.ceil(height - np.min(selected))) + 1)
    if (high - low) * (x1 - x0) > 120_000_000:
        return None
    panorama = np.zeros((high - low, x1 - x0, 3), dtype=np.uint8)
    weights = np.zeros(high - low, dtype=np.float32)
    stride = max(1, round(info["fps"] / settings.sample_fps))
    moving = endpoint > 0
    first = last = None
    cap = cv2.VideoCapture(str(path))
    try:
        index = sample = 0
        while sample <= endpoint and cap.grab():
            if index % stride:
                index += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                return None
            crop = frame[:, x0:x1]
            if sample == 0:
                first = crop.copy()
            if moving:
                ys = np.arange(center - radius, center + radius + 1)
                ys = ys[(ys >= 0) & (ys < height)]
                target = ys - int(round(positions[sample])) - low
                quality = 1. - np.abs(ys - center) / (radius + 1)
                choose = quality > weights[target]
                panorama[target[choose]] = crop[ys[choose]]
                weights[target[choose]] = quality[choose]
            if sample == endpoint:
                last = crop.copy()
            sample += 1
            index += 1
    finally:
        cap.release()
    if first is None or last is None:
        return None
    if not moving:
        panorama[-low:height - low] = first
    else:
        forward = positions[endpoint] > 0
        ys = np.arange(center, height) if forward else np.arange(0, center)
        panorama[ys - low] = first[ys]
        ys = np.arange(0, center) if forward else np.arange(center, height)
        target = ys - int(round(positions[endpoint])) - low
        uncovered = weights[target] == 0
        panorama[target[uncovered]] = last[ys[uncovered]]
    return render_hires(panorama, factor, info["width"], settings, tilt, peaks, uncertain, output, paths)


def render_hires(panorama, factor, full_width, settings, tilt, peaks, uncertain, output, paths=None):
    """Write the clean and numbered full-resolution images. Returns the scale or None."""
    if settings.fixed_threshold:
        clean = binary_view(panorama, settings.threshold)
    else:
        if not settings.rim_tracing:
            panorama = normalize_exposure(panorama)
        clean = darken_shadow_gaps(panorama, settings.shadow_strength, full_width / 1920.)
    if not cv2.imwrite(str(Path(output) / "panorama_hires.jpg"), clean, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        return None
    annotated = clean.copy()
    thick = 1  # thin lines, so a zoomed-in edge is not hidden under them
    for number, y in enumerate(peaks, 1):
        y = float(y) * factor
        color = (0, 150, 255) if number in uncertain else (40, 65, 240)
        text = f"{number}?" if number in uncertain else str(number)
        rise = tilt * (annotated.shape[1] - 12 * factor) / 2
        if paths is not None:
            points = np.rint(np.asarray(paths[number - 1]) * factor).astype(np.int32)
            cv2.polylines(annotated, [points], False, color, thick, cv2.LINE_AA)
        else:
            cv2.line(annotated, (int(6 * factor), int(round(y - rise))),
                     (annotated.shape[1] - int(6 * factor), int(round(y + rise))), color, thick)
        label_row = paths[number - 1][0][1] * factor if paths is not None else y
        label_y = max(int(15 * factor), int(label_row) - int(5 * factor))
        cv2.putText(annotated, text, (int(8 * factor), label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    .55 * factor, (0, 0, 0), 4 * thick, cv2.LINE_AA)
        cv2.putText(annotated, text, (int(8 * factor), label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    .55 * factor, color, thick, cv2.LINE_AA)
    draw_line_ticks(annotated, factor)
    if not cv2.imwrite(str(Path(output) / "numbered_hires.jpg"), annotated, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        return None
    return float(factor)


def render_scan(frame_dir, shifts, times, valid, info, settings, output, source_name,
                progress=None, panorama=None, endpoint=None, *, write_report=True, source_path=None,
                source_image=None, ridge_config=None, validate_instances=True):
    """Compose and detect a sampled scan; shared by file and live-camera inputs."""
    progress = progress or (lambda percent, message: None)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    width = min(info["width"], 960)
    height = round(info["height"] * width / info["width"])
    scale = width / 1920.
    x0, x1 = round(width * settings.left / 100), round(width * settings.right / 100)
    if panorama is None:
        # Compose the first traversal to the furthest observed point, avoiding
        # return-pass drift and duplicate coverage. Both scan directions work.
        positions = np.asarray(shifts)
        endpoint = int(np.argmax(np.abs(positions)))
        if np.max(np.abs(positions)) < height * .12:
            endpoint = 0
        selected = positions[:endpoint + 1]
        center = height // 2
        radius = max(30, round(height * .112))
        low = min(0, int(np.floor(-np.max(selected))))
        high = max(height, int(np.ceil(height - np.min(selected))) + 1)
        if high - low > 100000 or (high - low) * (x1-x0) > 60_000_000:
            raise ValueError("Scan is too long to compose safely. Use a shorter clip.")
        panorama = np.zeros((high-low, x1-x0, 3), dtype=np.uint8)
        weights = np.zeros(high-low, dtype=np.float32)
        progress(80, "Combining overlapping views into one stack…")
        first = cv2.imread(str(Path(frame_dir) / "000000.png"))
        if endpoint == 0:
            panorama[-low:height-low] = first
        else:
            for i, shift in enumerate(selected):
                frame = cv2.imread(str(Path(frame_dir) / f"{i:06d}.png"))
                ys = np.arange(center-radius, center+radius+1)
                ys = ys[(ys >= 0) & (ys < height)]
                target = ys - round(shift) - low
                quality = 1. - np.abs(ys-center) / (radius+1)
                choose = quality > weights[target]
                panorama[target[choose]] = frame[ys[choose]]
                weights[target[choose]] = quality[choose]
            # Initial half of the stack never crosses the center line.
            ys = np.arange(center, height) if positions[endpoint] > 0 else np.arange(0, center)
            panorama[ys-low] = first[ys]
            # The far half of the final view also never crosses the center.
            # Fill only uncovered rows so the endpoint does not disturb the
            # better aligned center slices already composed above.
            last = cv2.imread(str(Path(frame_dir) / f"{endpoint:06d}.png"))
            ys = np.arange(0, center) if positions[endpoint] > 0 else np.arange(center, height)
            target = ys - round(positions[endpoint]) - low
            uncovered = weights[target] == 0
            panorama[target[uncovered]] = last[ys[uncovered]]
    progress(92, "Finding and numbering plate edges…")
    raw_panorama = None
    if settings.fixed_threshold:
        # Keep the original luminance for checking gaps between white candidates.
        raw_panorama = panorama
        panorama = binary_view(panorama, settings.threshold)
    tilt = panorama_tilt(panorama)
    validation_image = None
    traces = None
    if not settings.fixed_threshold:
        if settings.rim_tracing:
            traces = trace_rims(panorama, settings, scale, tilt)
        else:
            ridge_details = {}
            if validate_instances:
                validation_image = panorama
            phase_images = []
            traces = adaptive_ridges(panorama, settings, scale, tilt, config=ridge_config,
                                     diagnostics=ridge_details, phase_output=phase_images)
            if phase_images and cv2.imwrite(str(output / "phase.png"), phase_images[0]):
                ridge_details["phase_map"] = "phase.png"
            if ridge_config:
                ridge_details["camera_config"] = ridge_config
            panorama = normalize_exposure(panorama)
        peaks = np.array([trace.row for trace in traces], dtype=int)
        votes = [trace.votes for trace in traces]
    else:
        peaks, _ = detect_edges(raw_panorama if raw_panorama is not None else panorama, settings, scale, tilt)
        votes = rim_line_votes(panorama, peaks, tilt, settings, scale)
    review_panorama = (panorama.copy() if settings.fixed_threshold
                       else darken_shadow_gaps(panorama, settings.shadow_strength, scale))
    if not cv2.imwrite(str(output / "panorama.jpg"), review_panorama):
        raise OSError("Cannot save the panorama. Check available disk space.")
    # The clean image is already saved. Reuse its buffer for annotations.
    annotated = review_panorama
    rejected = []
    if settings.line_ratio > 0 and len(peaks):
        # Accept a rim for the final count only if enough of the sample lines agree on it.
        needed = int(np.ceil(settings.line_ratio * LINE_COUNT - 1e-9))
        keep = np.array([v >= needed for v in votes])
        rejected = [{"row": int(p), "votes": int(v)} for p, v, k in zip(peaks, votes, keep) if not k]
        peaks = peaks[keep]
        votes = [v for v, k in zip(votes, keep) if k]
        if traces is not None:
            traces = [trace for trace, accepted in zip(traces, keep) if accepted]
    validation = None
    if validation_image is not None:
        from yolo_validation import check
        traces, validation = check(validation_image, traces, output, ridge_details["min_line_separation"])
        ridge_details["yolo"] = validation
        # Veto surface-like paths before searching the remaining gaps. Run only
        # on finalized Adaptive Grayscale results.
        from dino_final import filter_surface_paths
        traces, removed = filter_surface_paths(review_panorama, traces)
        if removed:
            ridge_details["dino_final_suppressed"] = removed
        from final_rim_pass import recover_thin_rims
        excluded = [entry["row"] for entry in validation.get("suppressed", []) + removed]
        traces, recovered = recover_thin_rims(
            validation_image, traces, ridge_details["min_line_separation"], excluded
        )
        if recovered:
            ridge_details["thin_rims_recovered"] = recovered
        peaks = np.array([t.row for t in traces],dtype=int)
        votes = [t.votes for t in traces]
    paths = None
    gaps_to_review = []
    if traces is not None:
        paths = [trace.points for trace in traces]
        uncertain = [i for i, trace in enumerate(traces, 1) if trace.uncertain]
        if len(peaks) >= 5:
            spacings = np.diff(peaks)
            gaps_to_review = (np.flatnonzero(spacings > 1.75 * np.median(spacings)) + 1).tolist()
    else:
        uncertain = rim_confidence(panorama, peaks, tilt, settings, scale)
    weak = [i + 1 for i, v in enumerate(votes) if v < LINE_FLAG_RATIO * LINE_COUNT]
    uncertain = sorted(set(uncertain) | set(weak))
    for number, y in enumerate(peaks, 1):
        # Rims worth a second look are drawn in orange with a question mark.
        color = (0, 150, 255) if number in uncertain else (40, 65, 240)
        text = f"{number}?" if number in uncertain else str(number)
        rise = tilt * (annotated.shape[1] - 12) / 2
        if paths is not None:
            cv2.polylines(annotated, [np.asarray(paths[number - 1], dtype=np.int32)], False, color, 1, cv2.LINE_AA)
        else:
            cv2.line(annotated, (6, int(round(y - rise))), (annotated.shape[1]-6, int(round(y + rise))), color, 1)
        label_row = paths[number - 1][0][1] if paths is not None else y
        label_y = max(15, int(label_row)-5)
        cv2.putText(annotated, text, (8, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(annotated, text, (8, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, color, 1, cv2.LINE_AA)
    hires_scale = None
    is_image = source_image is not None
    if is_image and info["width"] / width >= 1.2:
        left = round(info["width"] * settings.left / 100)
        right = round(info["width"] * settings.right / 100)
        try:
            hires_scale = render_hires(source_image[:, left:right], info["width"] / width,
                                       info["width"], settings, tilt, peaks, uncertain, output, paths)
        except (cv2.error, OSError):
            pass
    elif source_path is not None:
        try:
            hires_scale = write_hires(source_path, shifts, endpoint, info, settings, tilt,
                                      peaks, uncertain, output, paths)
        except Exception:
            hires_scale = None  # The zoom image is an extra. Never lose the count over it.
    warnings = []
    if validation and validation["status"] in ("unavailable","no_masks"):
        warnings.append("YOLO validation unavailable or no masks found. Grayscale count retained.")
    reliability = sum(valid[1:]) / max(1, len(valid)-1)
    if not is_image and reliability < .85:
        warnings.append("Motion tracking was uncertain in parts of this clip. Review every numbered edge.")
    if not is_image and endpoint == 0:
        warnings.append("Very little vertical movement was detected. The count covers the visible view only.")
    if not len(peaks):
        warnings.append("No clear plate rims were found. Check the crop and brightness setting.")
    if uncertain:
        warnings.append("Check these rims first (marked ? in the image): "
                        + ", ".join(str(number) for number in uncertain) + ".")
    if rejected:
        warnings.append(f"{len(rejected)} rim(s) seen by fewer than {int(np.ceil(settings.line_ratio * LINE_COUNT - 1e-9))} of {LINE_COUNT} lines were left out of the count.")
    if gaps_to_review:
        warnings.append("Check for faint or hidden rims after these rim numbers: "
                        + ", ".join(map(str, gaps_to_review)) + ".")
    subject = "image" if is_image else "scan"
    warnings.append(f"Count covers visible plate rims. Confirm the {subject} shows both ends of one stack.")
    if settings.fixed_threshold:
        method = (f"Black/white threshold: pixels 0-{settings.threshold} dark, "
                  f"{settings.threshold+1}-255 white; rim coverage, shape and separating seams are checked")
        if not is_image:
            method += " (tilt-corrected, motion-aligned, first traversal only)"
    else:
        method = "Adaptive grayscale rims with band and seam validation, local-contrast line votes and one rim per line peak"
        if not is_image:
            method += "; first traversal only"
    result = {"count": int(len(peaks)), "source": source_name,
              "settings": asdict(settings), "warnings": warnings, "edge_rows": peaks.tolist(),
              "panorama_height": int(panorama.shape[0]),
              "method": method,
              "detector_version": "2.7" if settings.fixed_threshold else "2.5",
              "rim_tilt": round(float(tilt), 3), "uncertain_rims": uncertain, "line_votes": votes, "line_count": LINE_COUNT,
              "rejected_rims": rejected, "hires_scale": hires_scale}
    if is_image:
        result.update(image=info, capture_mode="still_image")
    else:
        result.update(video=info, tracking_reliability=round(reliability, 3),
                      scan_end_seconds=round(times[endpoint], 2), sampled_frames=len(shifts),
                      pipeline_version="2.0-fast-capture")
    if paths is not None:
        result.update(rim_paths=paths, gaps_to_review=gaps_to_review)
        if settings.rim_tracing:
            result.update(detector_version="3.0",
                          method="Continuous rim tracing across independent image strips with local contrast and seam checks")
        else:
            result.update(ridge_details=ridge_details,
                          method="Adaptive grayscale with raw ridge validation and fitted path separation")
    draw_line_ticks(annotated)
    if not cv2.imwrite(str(output / "numbered.jpg"), annotated):
        raise OSError("Cannot save the numbered image. Check available disk space.")
    if write_report:
        (output / "result.json").write_text(json.dumps(result, indent=2))
    progress(100, "Count complete")
    return result


def read_stack_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read this image. Choose a JPG, PNG, WebP or BMP file.")
    height, width = image.shape[:2]
    if width < 64 or height < 64:
        raise ValueError("Choose an image at least 64 pixels wide and high.")
    if max(width, height) >= 32_000 or width * height > 50_000_000:
        raise ValueError("Choose an image no larger than 50 megapixels with both sides under 32,000 pixels.")
    return {"width": width, "height": height}, image


def count_image(path, output, settings, progress=None, source_name=None):
    """Count all visible rims using the same crop and detector as a video scan."""
    settings.validate()
    info, image = read_stack_image(path)
    width = min(info["width"], 960)
    if width < info["width"]:
        height = max(1, round(info["height"] * width / info["width"]))
        working = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    else:
        working = image
    left = round(width * settings.left / 100)
    right = round(width * settings.right / 100)
    return render_scan(output, [0.], [0.], [True], info, settings, output,
                       source_name or Path(path).name, progress=progress,
                       panorama=working[:, left:right], endpoint=0, source_image=image)


def _count_pass(path, output, settings, progress, info):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    width = min(info["width"], 960)
    height = round(info["height"] * width / info["width"])
    scale = width / 1920.
    x0, x1 = round(width * settings.left / 100), round(width * settings.right / 100)
    stride = max(1, round(info["fps"] / settings.sample_fps))
    shifts, times, valid = [], [], []
    cap = cv2.VideoCapture(str(path))
    progress(1, "Reading video and following the stack…")
    with tempfile.TemporaryDirectory(prefix="plate-frames-") as temp:
        try:
            index, previous = 0, None
            while cap.grab():
                if index % stride:
                    index += 1
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("A sampled video frame could not be decoded.")
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                motion, reliable = (0., True) if previous is None else estimate_motion(previous, gray, x0, x1)
                shifts.append((shifts[-1] if shifts else 0.) + motion)
                times.append(index / info["fps"])
                valid.append(reliable)
                if not cv2.imwrite(str(Path(temp) / f"{len(shifts)-1:06d}.png"), frame[:, x0:x1]):
                    raise ValueError("Cannot save temporary frames. Check available disk space.")
                previous = gray
                if len(shifts) % 5 == 0:
                    progress(min(75, 2 + 73 * index / max(info["frames"], 1)),
                             f"Following the stack · {times[-1]:.0f} / {info['duration']:.0f} seconds")
                index += 1
        finally:
            cap.release()
        if not shifts:
            raise ValueError("No video frames could be read.")
        return render_scan(temp, shifts, times, valid, info, settings, output, Path(path).name, progress,
                                  source_path=path)


RETRY_RELIABILITY = .85
RETRY_SAMPLE_FPS = (10., 15.)


def count_video(path, output_dir, settings=None, progress=None):
    """Count plates in a clip, re-reading at a higher sampling rate if tracking is poor.

    A fast camera moves farther between samples than the tracker can follow.
    Sampling more often shrinks that step, so retry and keep the best-tracked scan."""
    settings = settings or Settings()
    settings.validate()
    progress = progress or (lambda percent, message: None)
    info, _ = metadata(path)
    if info["duration"] > 600:
        raise ValueError("Please use a clip of 10 minutes or less.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = _count_pass(path, output, settings, progress, info)
    if result["tracking_reliability"] >= RETRY_RELIABILITY:
        return result
    best = result
    for fps in RETRY_SAMPLE_FPS:
        if fps <= settings.sample_fps or fps > info["fps"] + 1e-6:
            continue
        progress(1, "Tracking was uncertain, so the clip is being re-read more often…")
        retry_settings = replace(settings, sample_fps=fps)
        with tempfile.TemporaryDirectory(prefix="plate-retry-") as scratch:
            candidate = _count_pass(path, scratch, retry_settings, progress, info)
            if candidate["tracking_reliability"] >= best["tracking_reliability"] + .02:
                for name in ("panorama.jpg", "numbered.jpg", "phase.png", "instances.jpg", "masks.png", "result.json") + HIRES_NAMES:
                    if (Path(scratch) / name).exists():
                        shutil.copyfile(Path(scratch) / name, output / name)
                best = candidate
        if best["tracking_reliability"] >= RETRY_RELIABILITY:
            break
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--left", type=float, default=38.75)
    parser.add_argument("--right", type=float, default=78)
    parser.add_argument("--brightness", type=int, default=200)
    parser.add_argument("--min-gap", type=int, default=21)
    parser.add_argument("--threshold", type=int, default=221,
                        help="black/white cutoff: pixels at or below it are black, above it white (default 221)")
    detector = parser.add_mutually_exclusive_group()
    detector.add_argument("--grey-mode", action="store_true", help="use the adaptive grayscale detector")
    detector.add_argument("--trace-rims", action="store_true", help="trace each rim across the stack")
    args = parser.parse_args()
    options = Settings(left=args.left, right=args.right, brightness=args.brightness, min_gap=args.min_gap,
                       threshold=args.threshold, binary_mode=not (args.grey_mode or args.trace_rims),
                       rim_tracing=args.trace_rims)
    try:
        result = count_video(args.video, args.output, options, lambda p, m: print(f"{p:.0f}% {m}", flush=True))
        print(f"\nPlate count: {result['count']}\nResults: {args.output.resolve()}")
    except (ValueError, OSError, cv2.error) as exc:
        parser.exit(1, f"Error: {exc}\n")
