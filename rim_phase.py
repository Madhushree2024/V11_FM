"""Multiscale quadrature evidence on tilt-corrected camera strips."""
import cv2
import numpy as np
from scipy.fft import fft, ifft, fftfreq, next_fast_len


def phase_map(image, wavelengths=(4, 8, 16, 32), angle=25):
    """Directional log-Gabor phase congruency. Output is H x W in [0,1]."""
    h, w = image.shape[:2]
    # Average along the rim before vertical filtering. Retain opposing colour
    # changes even where two surfaces have identical grayscale luminance.
    cols = min(w, 128)
    small = cv2.resize(image, (cols, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    if small.ndim == 3:
        y, cr, cb = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb))
        channels = [y] + [c for c in (cr, cb) if np.ptp(c) > 5]
    else:
        channels = [small]
    result = np.zeros((h, cols), np.float32)
    pad = int(max(wavelengths))
    n = next_fast_len(h+2*pad)
    freq = fftfreq(n).astype(np.float32)
    filters = []
    for length in wavelengths:
        log_radius = np.log(np.maximum(abs(freq)*length, 1e-6))
        filters.append((2*(freq > 0)*np.exp(-.5*(log_radius/.53)**2)).astype(np.float32))
    for channel in channels:
        smooth = cv2.GaussianBlur(channel, (0, 0), max(.7, 3*cols/w), sigmaY=.7)
        dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)*cols/w
        dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        # Steer to horizontal boundaries (vertical normals) after deskew.
        vertical = cv2.blur(dy*dy, (5, 5))
        horizontal = cv2.blur(dx*dx, (5, 5))
        orient = vertical / (vertical + horizontal / np.tan(np.radians(angle))**2 + 1e-5)
        spectrum = fft(np.pad(smooth, ((pad,n-h-pad),(0,0)), mode="reflect"), axis=0)
        responses = [ifft(spectrum*f[:,None], axis=0)[pad:pad+h] for f in filters]
        vector = sum(responses)
        unit = vector.conj() / (abs(vector)+1e-6)
        energy = np.zeros_like(smooth)
        amplitude = np.zeros_like(smooth)
        for r in responses:
            aligned = r*unit
            energy += aligned.real - abs(aligned.imag)
            amplitude += abs(r)
        noise = np.maximum(1., 2.5*np.median(abs(responses[0]), axis=0))
        pc = np.clip((energy-noise)/(amplitude+1e-6), 0, 1)
        np.maximum(result, pc*orient, out=result)
    return cv2.resize(result, (w,h))


def boundary_evidence(a, b, profiles, phase, minimum, cfg):
    """Check dark depth relative to local shoulders and a continuous seam."""
    rows, valid, contrast, dark = [], [], [], []
    for k, raw in enumerate(profiles.T):
        top, bottom = round(a.curve[k]), round(b.curve[k])
        if top < 0 or bottom >= len(raw) or bottom-top < 4:
            continue
        span = bottom-top
        margin = max(1, round(.15*span))
        y = top+margin+int(np.argmin(raw[top+margin:bottom-margin+1]))
        shoulder = min(raw[top], raw[bottom])
        drop = shoulder-raw[y]
        depth = drop/max(1., shoulder)
        edge = min(phase[top:y+1,k].max(), phase[y:bottom+1,k].max())
        rows.append(y-(top+bottom)/2)
        valid.append(drop >= cfg["min_prominence"] and depth >= .18 and
                     (edge >= cfg["phase_threshold"] or depth >= .55))
        contrast.append(drop)
        dark.append(depth)
    if len(rows) < .75*profiles.shape[1]:
        return False, False
    deviations = abs(np.array(rows)-np.median(rows))
    support = np.asarray(valid) & (deviations <= max(3, .3*minimum))
    continuity = cv2.morphologyEx(support.astype('uint8')[:,None], cv2.MORPH_CLOSE,
                                  np.ones((2+1,1),np.uint8)).mean()
    distinct = support.mean() >= .6 and continuity >= cfg["boundary_continuity"]
    duplicate = (support.mean() < .25 and continuity < .5 and
                 np.median(dark) < cfg["valley_ratio"] and
                 np.median(contrast) < max(2*cfg["min_prominence"], .3*min(a.prominence,b.prominence)))
    return distinct, duplicate

