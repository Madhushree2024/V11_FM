"""Count curved rims by linking independent observations across the stack."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import find_peaks


from rim_phase import phase_map, boundary_evidence
from rim_bands import find_rim_bands
from rim_tracing import LANES, MAX_MISSED_LANES, RimTrace, _seam_support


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
                prediction += .5 * np.clip(velocity, -tolerance, tolerance) * step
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


# Distances are working-image pixels. None derives a distance from the scan.
RIDGE_CONFIG = {
    "phase_enabled": True, "phase_wavelengths": (4, 8, 16, 32),
    "phase_angle": 25, "phase_threshold": .32, "boundary_continuity": .75,
    "valley_ratio": .16, "duplicate_check": True,
    "smooth_kx": 17, "smooth_ky": 3, "tophat_height": 151,
    "min_raw_intensity": 54, "min_prominence": 12,
    "min_band_distance": None, "min_line_separation": None,
    "max_band_thickness": 72, "max_gap": 64, "slope_tolerance": .035,
    "camera_gap_check": False, "recover_pairs": True, "recover_last_pair": True,
}


def _ridges(raw, score, distance, cfg, prominence):
    """Bound the raw prominence search on both sides, then center the shoulders."""
    radius = cfg["max_band_thickness"]
    indices, evidence = find_peaks(
        raw, height=cfg["min_raw_intensity"], prominence=prominence,
        distance=distance, width=(.8, radius), wlen=2 * radius + 1)
    observations = {}
    for i, peak in enumerate(indices):
        left, right = evidence["left_ips"][i], evidence["right_ips"][i]
        row = round((left + right) / 2)
        drop = evidence["prominences"][i]
        # A shallow notch inside a bright plateau is not a second ridge.
        if drop < .12 * raw[peak]:
            continue
        if raw[row] < cfg["min_raw_intensity"] or raw[row] < raw[peak] - .45 * drop:
            continue
        weight = float(drop * score[peak])
        if row not in observations or weight > observations[row][0]:
            observations[row] = (weight, right - left, drop)
    # Centering can move two peaks closer together. Keep the better-supported
    # center before assigning observations to tracks.
    selected = {}
    blocked = np.zeros(len(raw), dtype=bool)
    for row in sorted(observations, key=lambda y: -observations[y][0]):
        if not blocked[row]:
            blocked[max(0, row - distance + 1):row + distance] = True
            selected[row] = observations[row]
    return selected


def _robust_slope(xs, ys):
    # Theil-Sen median ignores isolated bad lane assignments.
    a, b = np.triu_indices(len(xs), 1)
    return float(np.median((ys[b] - ys[a]) / (xs[b] - xs[a])))


@dataclass
class _Fit:
    observed: dict
    strength: float
    thickness: float
    prominence: float
    slope: float
    curve: np.ndarray = None
    weak: bool = False
    recovered: bool = False
    paired_upper: bool = False


def _fit_tracks(tracks, centers, evidence, cfg, tilt, height):
    fits = []
    for track in tracks:
        # A tilted band can leave the frame before the outermost lanes.
        start, end = track[0][0], track[-1][0]
        edge = track[-1][1] + tilt * (centers[-1] - centers.mean())
        if len(track) < 11 or start > 3 or (end < 16 and 0 <= edge < height):
            continue
        observed = dict(track)
        xs = centers[list(observed)]
        ys = np.array(list(observed.values()))
        strength, thickness, drop = np.median([evidence[k][y] for k, y in track], axis=0)
        fits.append(_Fit(observed, len(track) * strength, thickness, drop, _robust_slope(xs, ys)))
    if not fits:
        return []
    trusted = [f for f in fits if len(f.observed) >= 16 and f.prominence >= 1.5 * cfg["min_prominence"]]
    dominant = np.median([f.slope for f in trusted or fits])
    limit = cfg["slope_tolerance"]
    for fit in fits:
        xs = centers[list(fit.observed)]
        ys = np.array(list(fit.observed.values()))
        slope = np.clip(fit.slope, dominant - limit, dominant + limit)
        # Keep local curvature, but remove the residual linear drift so
        # partially observed tracks cannot fan out at the ends.
        residual = ys - fit.slope * xs
        curve = np.interp(centers, xs, residual)
        curve = cv2.GaussianBlur(curve[None, :], (3, 1), .75).ravel()
        curve += slope * (centers - centers.mean()) + fit.slope * centers.mean()
        fit.curve = curve
        fit.weak = len(xs) < 16 or fit.prominence < 1.5 * cfg["min_prominence"]
    return sorted(fits, key=lambda f: np.median(f.curve))


def _recover_plateaus(smoothed, settings, scale, centers, profiles, score, fits, cfg, prominence):
    """Recover fragmented wide tracks using coherent seams across the strip."""
    radius = cfg["max_band_thickness"]
    bands = find_rim_bands(np.rint(smoothed).astype(np.uint8), settings, scale)
    for band in bands:
        top = np.interp(centers, band["columns"], band["tops"])
        bottom = np.interp(centers, band["columns"], band["bottoms"])
        thickness = float(np.median(bottom - top))
        if not 10 <= thickness <= radius:
            continue
        curve = (top + bottom) / 2
        if any(np.median(abs(f.curve - curve)) < thickness * .55 for f in fits):
            continue
        observed, strengths, drops = {}, [], []
        for k, y in enumerate(np.rint(curve).astype(int)):
            raw = profiles[:, k]
            if not 0 < y < len(raw) - 1 or raw[y] < cfg["min_raw_intensity"]:
                continue
            drop = raw[y] - max(raw[max(0, y-radius):y].min(), raw[y+1:y+radius+1].min())
            if drop < max(prominence, .12 * raw[y]):
                continue
            observed[k] = y
            strengths.append(drop * score[y, k])
            drops.append(drop)
        if len(observed) < 14 or min(observed) > 3 or max(observed) < 16:
            continue
        slope = _robust_slope(centers, curve)
        limit = cfg["slope_tolerance"]
        curve -= (slope - np.clip(slope, -limit, limit)) * (centers - centers.mean())
        fits.append(_Fit(observed, len(observed) * np.median(strengths), thickness,
                         np.median(drops), slope, curve, weak=True, recovered=True))
    fits.sort(key=lambda f: np.median(f.curve))


def _suppress(fits, profiles, distance, cfg, phase=None):
    # The median limits the influence of isolated missing-band gaps.
    gaps = np.array([np.median(b.curve - a.curve) for a, b in zip(fits, fits[1:])])
    gaps = gaps[gaps >= distance]
    pitch = float(np.median(gaps)) if len(gaps) else distance
    separation = cfg["min_line_separation"]
    if separation is None:
        # Uneven stacks may contain large blank regions. Bound the estimate
        # by the close spacings to avoid erasing genuine neighbors.
        close = min((np.median(b.curve - a.curve) for a, b in zip(fits, fits[1:])
                     if _seam_support(a.observed, b.observed, profiles, cfg["max_band_thickness"]) >= .7),
                    default=pitch)
        separation = max(distance, min(.65 * pitch, .82 * close))
    minimum = int(np.ceil(separation))
    kept = []
    for fit in fits:
        while kept:
            prev = kept[-1]
            delta = fit.curve - prev.curve
            seam = _seam_support(prev.observed, fit.observed, profiles, cfg["max_band_thickness"])
            if (phase is not None and cfg["duplicate_check"] and seam < .45
                    and minimum <= np.median(delta) <= 2.2*minimum):
                distinct, _ = boundary_evidence(prev, fit, profiles.T, phase, minimum, cfg)
                if distinct:
                    seam = .6
            if np.median(delta) >= minimum and seam >= (.20 if prev.recovered and fit.recovered else .45):
                # Maintain clearance across the entire drawing, including ends.
                if delta.min() < minimum:
                    fit.weak = True
                    fit.curve = np.maximum(fit.curve, prev.curve + minimum)
                if seam < .70:
                    prev.weak = fit.weak = True
                break
            if prev.strength >= fit.strength:
                fit = None
                break
            kept.pop()
        if fit is not None:
            kept.append(fit)
    return kept, minimum


def _offset_seam(fit, previous, following, profiles, centers, minimum, typical, cfg, ratio):
    """Find a narrow upper rim joined to a much thicker lower rim."""
    if fit.thickness < max(1.7 * typical, 2.5 * minimum):
        return None
    evidence = []
    for k, raw in enumerate(profiles.T):
        y = round(fit.curve[k])
        start = max(0, y - round(.75 * fit.thickness))
        if previous is not None:
            start = max(start, round(previous.curve[k]) + minimum)
        if y >= len(raw) or start >= y:
            continue
        bright = np.flatnonzero(raw[start:y] >= .86 * cfg["min_raw_intensity"])
        if not len(bright) or bright[0] < 2:
            continue
        a = start + bright[0]
        lo, hi = a + round(.4 * minimum), min(y, a + round(1.1 * minimum))
        if lo >= hi:
            continue
        seam = lo + np.argmin(raw[lo:hi])
        peak = raw[a:seam].max()
        drop = min(peak, raw[seam+1:seam+minimum].max()) - raw[seam]
        if peak >= cfg["min_raw_intensity"] and drop >= max(12, .4 * cfg["min_prominence"]):
            evidence.append((k, a, seam, drop))
    if len(evidence) < .55 * LANES:
        return None
    lanes, starts, seams, drops = np.array(evidence).T
    lanes = lanes.astype(int)
    xs = centers - centers.mean()
    slope = _robust_slope(xs[lanes], seams)
    intercept = np.median(seams - slope * xs[lanes])
    good = abs(seams - intercept - slope * xs[lanes]) <= 2.5
    support = lanes[good]
    if (abs(slope) > cfg["slope_tolerance"] or len(support) < .55 * LANES
            or len(set(support//2)) < ratio*10
            or (drops[good] >= max(40, cfg["min_prominence"])).sum() < .3*LANES
            or support[-1] - support[0] < 13):
        return None
    width = np.median((seams - starts)[good])
    seam_line = intercept + slope * xs
    upper = seam_line - width / 2
    lower = seam_line + (fit.thickness - width) / 2
    if (np.min(lower-upper) < minimum or lower.max() >= len(profiles)
            or upper.min() < 0 or (previous and np.min(upper-previous.curve) < minimum)
            or (following and np.min(following.curve-lower) < minimum)):
        return None
    result = []
    for curve, thickness in ((upper, width), (lower, fit.thickness-width)):
        rows = np.rint(curve).astype(int).clip(0, len(profiles)-1)
        if np.sum(profiles[rows, np.arange(LANES)] >= cfg["min_raw_intensity"]) < .65*LANES:
            return None
        result.append(_Fit({k: rows[k] for k in support}, fit.strength/2, thickness,
                           fit.prominence, slope, curve, weak=True, recovered=True))
    return result


def _recover_pair(fit, previous, following, local, profiles, centers, minimum,
                  typical, cfg, prominence, ratio):
    """Test one original band without moving either neighbor."""
    radius = cfg["max_band_thickness"]
    candidates = []
    for k, raw in enumerate(profiles.T):
        y = round(fit.curve[k])
        lo, hi = max(0, y - radius), min(len(raw), y + radius + 1)
        if previous is not None:
            lo = max(lo, round(previous.curve[k] + minimum / 2))
        if following is not None:
            hi = min(hi, round(following.curve[k] - minimum / 2) + 1)
        if not lo <= y < hi:
            continue
        strip = raw[lo:hi]
        # Bridge only narrow dips for measuring the outside edges. All seam
        # depths and both daughter intensities are measured on the raw profile.
        peak = strip[max(0, y-lo-minimum//2):y-lo+minimum//2+1].max()
        cutoff = max(cfg["min_raw_intensity"], .48 * peak)
        gap = max(3, round(.30 * minimum)) | 1
        mask = cv2.morphologyEx((strip >= cutoff).astype(np.uint8)[:, None],
                                cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8)).ravel()
        if not mask[y-lo]:
            continue
        dark = np.flatnonzero(mask == 0) + lo
        before, after = dark[dark < y], dark[dark > y]
        if not len(before) or not len(after):
            continue
        a, b = before[-1] + 1, after[0]
        # A partial fit can cover only one side of a much wider envelope.
        # For confident fits, require anomalous width before looking for a seam.
        if not fit.weak and b - a <= 1.7 * typical and b - a <= .7 * radius:
            continue
        if b - a < max(8, 1.85 * minimum) or b - a > radius:
            continue
        margin = max(3, round(.32 * (b-a)))
        seam = a + margin + int(np.argmin(raw[a+margin:b-margin]))
        upper, lower = (a + seam) / 2, (seam + b - 1) / 2
        shoulder = min(raw[round(upper)], raw[round(lower)])
        drop = shoulder - raw[seam]
        if shoulder < cutoff or drop < max(prominence, .16 * shoulder):
            continue
        if min(raw[round(upper)] - raw[a-1], raw[round(lower)] - raw[b]) < prominence:
            continue
        candidates.append((k, upper, lower, seam, drop / shoulder))
    if len(candidates) < 12:
        return None
    # Require the same seam on both sides. A few deep points establish that
    # the shallow portion is a continuation of a gap rather than surface grain.
    lanes, upper, lower, seams, depth = np.array(candidates).T
    lanes = lanes.astype(int)
    xs = centers[lanes] - centers.mean()
    slope = float(np.median(local)) if local else 0.
    limit = cfg["slope_tolerance"]
    slope = np.clip(_robust_slope(xs, seams), slope - limit, slope + limit)
    residual = seams - slope * xs
    good = abs(residual - np.median(residual)) <= max(3, .22 * minimum)
    support = lanes[good]
    votes = len(set(support // 2))
    # On saturated wide faces the seam may be washed out in the middle.
    # Require a straight continuous valley and strong drops on BOTH edges.
    edge_gap = (cfg["camera_gap_check"] and fit.thickness > 1.7 * typical
                and len(support) >= .75 * LANES and np.median(abs(residual[good] - np.median(residual))) <= 2
                and all(np.count_nonzero(depth[good][side] >= .37) >= 2
                        for side in (support < 5, support >= LANES - 5)))
    if (len(support) < 12 or support[0] > 4 or support[-1] < 15
            or votes < ratio * 10 or (not edge_gap and np.count_nonzero(depth[good] >= .55) < 4)):
        return None
    curves = [np.median((rows - slope * xs)[good]) + slope * (centers - centers.mean())
              for rows in (upper, lower)]
    if (np.min(curves[1] - curves[0]) < minimum or
            (previous is not None and np.min(curves[0] - previous.curve) < minimum) or
            (following is not None and np.min(following.curve - curves[1]) < minimum)):
        return None
    return [_Fit(dict(zip(support, np.rint(rows[good]).astype(int))), fit.strength / 2,
                 fit.thickness / 2, fit.prominence, slope, curve, weak=True, recovered=True)
            for rows, curve in zip((upper, lower), curves)]


def camera_config(image, frame_width):
    """Use the calibrated spacing only for bright stacks at the scanner resolution."""
    if frame_width != 960:
        return None
    sample = cv2.cvtColor(image[::4, ::4], cv2.COLOR_BGR2GRAY)
    if np.mean(sample >= 200) < .08:
        return None
    return dict(smooth_kx=25, min_raw_intensity=110, min_line_separation=18,
                max_band_thickness=96, camera_gap_check=True)


def _camera_gap(previous, current, profiles, centers, minimum, cfg, ratio):
    """Look above a weak lower rim for a second bright ridge partly joined by glare."""
    if not current.weak or np.median(current.curve - previous.curve) < 4 * minimum:
        return None
    observations = {}
    deep = 0
    for k, raw in enumerate(profiles.T):
        y = round(current.curve[k])
        lo = max(round(previous.curve[k]) + minimum, y - cfg["max_band_thickness"], 0)
        if y >= len(raw) or y - lo < 3 * minimum:
            continue
        # Follow the first bright run after a dark gap. Ignore narrow glints.
        bright = raw[lo:y] >= max(cfg["min_raw_intensity"], .55 * raw[y])
        starts = np.flatnonzero(np.diff(bright.astype(int)) == 1) + lo + 1
        starts = [x for x in starts if x <= y - 2*minimum and
                  raw[x:x+minimum//2].min() >= cfg["min_raw_intensity"]]
        if not starts:
            continue
        start = starts[0]
        low = max(start + minimum//2, y - 2*minimum)
        high = y - minimum//2
        seam = low + int(np.argmin(raw[low:high]))
        upper = (start + seam) // 2
        shoulder = min(raw[upper], raw[y])
        if shoulder < cfg["min_raw_intensity"] or y - upper < minimum:
            continue
        if raw[start-minimum//2:start].min() > .55 * shoulder:
            continue
        if shoulder - raw[seam] < max(cfg["min_prominence"], .16 * shoulder):
            continue
        observations[k] = upper
        deep += int(raw[seam] < .45 * shoulder)
    if len(observations) < 12 or deep < 4:
        return None
    lanes = np.array(list(observations))
    xs = centers[lanes] - centers.mean()
    ys = np.array(list(observations.values()))
    slope = np.clip(_robust_slope(xs, ys), -cfg["slope_tolerance"], cfg["slope_tolerance"])
    intercept = np.median(ys - slope * xs)
    good = abs(ys - slope * xs - intercept) <= .65 * minimum
    support = lanes[good]
    if (len(support) < 12 or support[0] > 4 or support[-1] < 15
            or len(set(support // 2)) < ratio * 10):
        return None
    curve = intercept + slope * (centers - centers.mean())
    if min(np.min(curve - previous.curve), np.min(current.curve - curve)) < minimum:
        return None
    return _Fit({k: observations[k] for k in support}, current.strength, current.thickness,
                current.prominence, slope, curve, weak=True, recovered=True)


def _isolated_camera_band(upper, lower, profiles, centers, minimum, cfg, ratio):
    """Join fragmented peaks only within an isolated bright region between dark gaps."""
    if np.median(lower.curve - upper.curve) < 5 * minimum:
        return None
    floor = cfg["min_raw_intensity"]
    rows, widths = {}, []
    for k, raw in enumerate(profiles.T):
        start = max(0, round(upper.curve[k]))
        stop = min(len(raw), round(lower.curve[k]))
        # Locate the outside valleys, ignoring texture inside a porous band.
        dark = np.flatnonzero(raw[start:stop] < .45 * floor) + start
        if len(dark) < 6:
            continue
        left, right = dark[0], dark[-1]
        bright = np.flatnonzero(raw[left:right] >= floor) + left
        if len(bright) < 3:
            continue
        a, b = bright[0], bright[-1]
        width = b - a + 1
        y = (a+b)//2
        if (width > cfg["max_band_thickness"] or len(bright) < .8*width
                or raw[y] < floor or min(y-start, stop-y) < minimum):
            continue
        rows[k] = y
        widths.append(width)
    if len(rows) < 15:
        return None
    lanes = np.array(list(rows))
    xs = centers[lanes] - centers.mean()
    ys = np.array(list(rows.values()))
    thickness = np.median(widths)
    # Side glare can widen only one shoulder. Compare the two edge fits
    # against the center fit and keep the most consistent supported line.
    offsets = (np.array(widths) - thickness) / 2
    models = []
    for samples in (ys, ys - offsets, ys + offsets):
        slope = _robust_slope(xs, samples)
        intercept = np.median(samples - slope * xs)
        predicted = slope * xs + intercept
        aligned = abs(samples - predicted) <= max(4, .22 * thickness)
        bright = profiles[np.rint(predicted).astype(int).clip(0, len(profiles)-1), lanes] >= floor
        good = aligned & bright
        models.append((good.sum(), slope, intercept, good))
    _, slope, intercept, good = max(models, key=lambda model: model[0])
    if abs(slope) > .15:
        return None
    support = lanes[good]
    if (len(support) < 14 or support[0] > 3 or support[-1] < 16
            or len(set(support // 2)) < ratio * 10):
        return None
    curve = intercept + slope * (centers - centers.mean())
    if np.min(curve-upper.curve) < minimum or np.min(lower.curve-curve) < minimum:
        return None
    return _Fit({k: rows[k] for k in support}, 0., thickness, 0., slope, curve,
                weak=True, recovered=True)


def _narrow_camera_rim(upper, lower, profiles, centers, minimum, cfg, ratio):
    """Verify a narrow ridge close to a neighbor without moving either fit."""
    gap = lower.curve - upper.curve
    if gap.min() < 2*minimum or np.median(gap) >= 5*minimum:
        return None
    rows, widths, drops = {}, [], []
    floor = cfg["min_raw_intensity"]
    for k, raw in enumerate(profiles.T):
        start, stop = round(upper.curve[k]), round(lower.curve[k])
        if start < 0 or stop > len(raw):
            continue
        peaks, props = find_peaks(raw[start:stop], height=.55*floor, width=(2, minimum),
                                  prominence=max(cfg["min_prominence"], .5*floor))
        for i in np.argsort(-props["prominences"]):
            y = start + peaks[i]
            drop = props["prominences"][i]
            # Allow a broader shoulder only when the peak is bright enough
            # to remain distinct despite light spilling across the seam.
            bright = raw[y] >= 1.4*floor
            if props["widths"][i] > .55*minimum and not bright:
                continue
            if min(y-start, stop-y) < .65*minimum or drop < (.65 if bright else .8)*raw[y]:
                continue
            rows[k] = y
            widths.append(props["widths"][i])
            drops.append(drop)
            break
    if len(rows) < .75*LANES or np.median(drops) < .72*floor:
        return None
    lanes = np.array(list(rows))
    ys = np.array(list(rows.values()))
    xs = centers - centers.mean()
    slope = _robust_slope(xs[lanes], ys)
    if abs(slope) > .15:
        return None
    line = np.median(ys - slope*xs[lanes]) + slope*xs
    curve = np.clip(line, upper.curve + minimum, lower.curve - minimum)
    support = lanes[abs(ys - curve[lanes]) <= 4]
    if len(support) < .75*LANES or len(set(support//2)) < max(9, ratio*10):
        return None
    return _Fit({k: rows[k] for k in support}, 0., np.median(widths), np.median(drops),
                slope, curve, weak=True, recovered=True)


def _dim_gap_tracks(upper, lower, profiles, centers, minimum, cfg, ratio):
    """Search large blank intervals for dim ridges bounded by near-black valleys."""
    if np.median(lower.curve - upper.curve) < 5 * minimum:
        return []
    lanes, evidence = [], []
    for k, raw in enumerate(profiles.T):
        start = max(0, round(upper.curve[k]))
        stop = min(len(raw), round(lower.curve[k]))
        rows = {}
        peaks, props = find_peaks(raw[start:stop], distance=minimum, height=54,
                                  prominence=max(40, cfg["min_prominence"]), width=(2, 2*minimum))
        for i, peak in enumerate(peaks):
            y = peak + start
            drop = props["prominences"][i]
            if min(y-start, stop-y) < minimum or drop < .8 * raw[y]:
                continue
            row = round(start + (props["left_ips"][i] + props["right_ips"][i]) / 2)
            rows[row] = (drop, props["widths"][i], drop)
        evidence.append(rows)
        lanes.append(np.array(sorted(rows), dtype=int))
    tracks = _link_peaks(lanes, max(7., .55 * minimum))
    fits = _fit_tracks(tracks, centers, evidence, cfg, 0., len(profiles))
    accepted = []
    for fit in fits:
        if len(fit.observed) < .8 * LANES or len({k//2 for k in fit.observed}) < ratio*10:
            continue
        if fit.prominence < .85 * cfg["min_raw_intensity"]:
            continue
        previous = accepted[-1] if accepted else upper
        if np.min(fit.curve-previous.curve) < minimum or np.min(lower.curve-fit.curve) < minimum:
            continue
        fit.weak = fit.recovered = True
        accepted.append(fit)
    if len(accepted) == 1:
        fit = accepted[0]
        # A broad, continuous bright rim can be lost beside a textured
        # face. Exclude thin reflections from the face itself.
        if (len(fit.observed) >= .85*LANES and fit.thickness >= minimum/2
                and fit.prominence >= 1.2*cfg["min_raw_intensity"]):
            # Require a textured, sub-threshold surface above the candidate.
            face_votes = 0
            for k, raw in enumerate(profiles.T):
                start = max(0, round(upper.curve[k]) + minimum)
                stop = round(fit.curve[k]) - minimum
                region = raw[start:stop]
                if (len(region) >= minimum and region.std() >= 5
                        and 20 <= np.percentile(region, 90) < cfg["min_raw_intensity"]):
                    face_votes += 1
            if face_votes >= .5*LANES:
                return accepted
    # The main detector already evaluated isolated bright candidates. Otherwise
    # reopen a gap if it contains a genuinely dim path missed by that gate.
    for fit in accepted:
        ys = np.rint(fit.curve).astype(int).clip(0, len(profiles)-1)
        if np.median(profiles[ys, np.arange(LANES)]) < cfg["min_raw_intensity"]:
            return accepted
    return []


def _reject_dark_texture(fits, profiles, diagnostics):
    """Use well-supported rims as a local exposure reference for dark grain."""
    levels = []
    for fit in fits:
        rows = np.rint(fit.curve).astype(int).clip(0, len(profiles)-1)
        levels.append(float(np.median(profiles[rows, np.arange(LANES)])))
    bright = [i for i, (fit, level) in enumerate(zip(fits, levels))
              if len(fit.observed) >= .8*LANES and fit.prominence >= 100 and level >= 120]
    if len(bright) < 3:
        return fits
    reference = np.median([levels[i] for i in bright])
    top = min(np.median(fits[i].curve) for i in bright)
    bottom = max(np.median(fits[i].curve) for i in bright)
    kept = []
    for fit, level in zip(fits, levels):
        # True dim rims still have strong two-sided prominence relative
        # to their own brightness, even when most of the strip is black.
        if (not top <= np.median(fit.curve) <= bottom and level < .5*reference
                and fit.prominence < min(.3*reference, .8*level)):
            if diagnostics is not None:
                diagnostics.setdefault("dark_texture_rows", []).append(round(np.median(fit.curve)))
            continue
        kept.append(fit)
    return kept


def _attached_highlight(fit, neighbors, profiles, minimum, floor):
    """A weak, thin highlight can ride on the face of a recovered porous rim."""
    if fit.recovered or not fit.weak or fit.thickness > .65*minimum:
        return False
    for other in neighbors:
        if (not other.recovered or other.thickness < 2.5 * fit.thickness
                or other.prominence < 2 * fit.prominence
                or np.median(abs(other.curve - fit.curve)) >= 2 * minimum):
            continue
        # Check the actual grayscale valley across the strip. A real close
        # pair retains a dark seam even when the thinner rim is faint.
        attached = 0
        for raw, y, z in zip(profiles.T, fit.curve, other.curve):
            start, stop = sorted((round(y), round(z)))
            if 0 <= start < stop < len(raw) and raw[start:stop+1].min() >= .75 * floor:
                attached += 1
        if attached >= .8 * LANES:
            return True
    return False


def _partial_edge(fit, neighbors, minimum):
    """Reject short highlight fragments along a much thicker recovered face."""
    if (fit.recovered or not fit.weak or len(fit.observed) >= .8 * LANES
            or fit.thickness >= .5 * minimum):
        return False
    for other in neighbors:
        if not other.recovered or other.thickness < 3 * fit.thickness:
            continue
        gap = np.median(abs(other.curve - fit.curve))
        if gap < 2 * minimum and gap <= other.thickness + fit.thickness:
            return True
    return False


def _validate_neighbors(fits, profiles, phase, minimum, cfg, diagnostics):
    """Collapse competing paths on the same face, preserving the stronger path."""
    kept = []
    for fit in fits:
        while kept:
            prev = kept[-1]
            # A verified offset seam can be invisible in the middle lanes.
            if fit.paired_upper or np.median(fit.curve-prev.curve) > 2.2*minimum:
                break
            distinct, duplicate = boundary_evidence(prev, fit, profiles, phase, minimum, cfg)
            if distinct or not duplicate:
                break
            if prev.strength >= fit.strength:
                rejected, fit = fit, None
            else:
                rejected = kept.pop()
            if diagnostics is not None:
                diagnostics.setdefault("duplicate_rows", []).append(round(np.median(rejected.curve)))
            if fit is None:
                break
        if fit is not None:
            kept.append(fit)
    return kept


def adaptive_ridges(image, settings, scale, tilt=0., config=None, *, diagnostics=None, phase_output=None):
    """Trace raw grayscale ridges, with optional pixel-scale overrides."""
    unknown = set(config or {}) - RIDGE_CONFIG.keys()
    if unknown:
        raise ValueError(f"Unknown ridge settings: {sorted(unknown)}")
    cfg = {**RIDGE_CONFIG, **(config or {})}
    for name in ("smooth_kx", "smooth_ky"):
        if cfg[name] < 1 or cfg[name] % 2 != 1:
            raise ValueError(f"{name} must be positive and odd")
    for name in ("min_band_distance", "min_line_separation", "max_band_thickness"):
        if cfg[name] is not None and cfg[name] < 1:
            raise ValueError(f"{name} must be at least one pixel")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape
    if width < LANES + 2 or height < 5:
        return []
    distance = max(3, int(np.ceil(cfg["min_band_distance"] or settings.min_gap * scale)))
    if tilt:
        matrix = np.float32([[1, 0, 0], [-tilt, 1, tilt * width / 2]])
        gray = cv2.warpAffine(gray, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    smoothed = cv2.GaussianBlur(gray.astype(np.float32), (cfg["smooth_kx"], cfg["smooth_ky"]), 0, sigmaY=.70)
    columns = np.linspace(.04 * width, .96 * width, LANES + 1, dtype=int)
    centers = (columns[:-1] + columns[1:] - 1) / 2
    profiles = np.stack([np.median(smoothed[:, l:r], axis=1)
                         for l, r in zip(columns, columns[1:])], axis=1)
    phase = None
    if not 0 < cfg["phase_angle"] < 90 or len(cfg["phase_wavelengths"]) < 2 or min(cfg["phase_wavelengths"]) < 2:
        raise ValueError("Use an angle between 0 and 90 and at least two wavelengths >= 2")
    if cfg["phase_enabled"]:
        source = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE) if tilt else image
        response = phase_map(source, cfg["phase_wavelengths"], cfg["phase_angle"])
        phase = np.stack([response[:, l:r].mean(axis=1)
                          for l, r in zip(columns, columns[1:])], axis=1)
        if phase_output is not None:
            if tilt:
                response = cv2.warpAffine(response, cv2.invertAffineTransform(matrix), (width,height))
            phase_output.append(np.rint(response*255).astype(np.uint8))
    window = max(cfg["tophat_height"], cfg["max_band_thickness"] + cfg["max_gap"] + 1) | 1
    hat = cv2.morphologyEx(profiles, cv2.MORPH_TOPHAT, np.ones((window, 1), np.uint8))
    score = (.6 * profiles + .4 * hat) / 255.
    if phase is not None:
        # Reward edge evidence near either shoulder without relaxing the raw floor.
        nearby = cv2.dilate(phase, np.ones((13,1),np.uint8))
        score *= 1 + .12*nearby
    prominence = max(cfg["min_prominence"], max(0, settings.prominence - .25) * 100)
    if cfg["min_band_distance"] is None:
        # Closely packed pairs can be nearer than the nominal spacing. Use
        # only strong, repeated observations to lower the pitch estimate.
        typical = np.median(profiles, axis=1)
        peaks = find_peaks(typical, height=cfg["min_raw_intensity"],
                           prominence=max(30, prominence), distance=4)[0]
        if len(peaks) >= 2:
            distance = min(distance, max(3, int(.9 * np.diff(peaks).min())))
        distance = min(distance, max(4, round(.15 * cfg["max_band_thickness"])))
    evidence = [_ridges(raw, hybrid, distance, cfg, prominence)
                for raw, hybrid in zip(profiles.T, score.T)]
    peaks = [np.array(sorted(rows), dtype=int) for rows in evidence]
    tracks = _link_peaks(peaks, max(6.5, .60 * distance, .24 * width / LANES))
    fits = _fit_tracks(tracks, centers, evidence, cfg, tilt, height)
    # Only inspect unresolved broad regions. Narrow grain cannot trigger this pass.
    if any(width >= 10 and not any(abs(f.curve[k] - y) <= width * .55 for f in fits)
           for k, lane in enumerate(evidence) for y, (_, width, _) in lane.items()):
        _recover_plateaus(smoothed, settings, scale, centers, profiles, score, fits, cfg, prominence)
    if not cfg["camera_gap_check"]:
        fits = _reject_dark_texture(fits, profiles, diagnostics)
    kept, minimum = _suppress(fits, profiles.T, distance, cfg, phase)
    if diagnostics is not None:
        diagnostics.update(min_line_separation=minimum, min_band_distance=distance,
                           tophat_height=window)
    if not kept:
        return []
    # Half-prominence shoulders already center continuous plateaus. Never
    # invent extra rims without a measured valley. Flag wide blobs for review.
    typical = np.median([f.thickness for f in kept])
    if cfg["recover_pairs"]:
        # Freeze the original pitch, thickness and slope evidence. Each original
        # fit gets one chance to split. Never revisit a newly recovered line.
        refined = []
        recovered = []
        for i, fit in enumerate(kept):
            following = kept[i+1] if i+1 < len(kept) else None
            if following is None and not cfg["recover_last_pair"]:
                refined.append(fit)
                continue
            neighbors = kept[max(0, i-4):i] + kept[i+1:i+5]
            local = [f.slope for f in neighbors if not f.weak]
            pair = _recover_pair(fit, refined[-1] if refined else None, following, local,
                                 profiles, centers, minimum, typical, cfg, prominence,
                                 settings.line_ratio)
            if pair is None and cfg["camera_gap_check"]:
                pair = _offset_seam(fit, refined[-1] if refined else None, following,
                                    profiles, centers, minimum, typical, cfg, settings.line_ratio)
            if pair is None:
                if cfg["camera_gap_check"] and refined:
                    extra = _camera_gap(refined[-1], fit, profiles, centers, minimum,
                                        cfg, settings.line_ratio)
                    if extra is None:
                        extra = _isolated_camera_band(refined[-1], fit, profiles, centers,
                                                      minimum, cfg, settings.line_ratio)
                    if extra is None:
                        extra = _narrow_camera_rim(refined[-1], fit, profiles, centers,
                                                   minimum, cfg, settings.line_ratio)
                    extras = [extra] if extra is not None else _dim_gap_tracks(
                        refined[-1], fit, profiles, centers, minimum, cfg, settings.line_ratio)
                    for extra in extras:
                        refined.append(extra)
                        if diagnostics is not None:
                            diagnostics.setdefault("camera_gap_rows", []).append(round(np.median(extra.curve)))
                refined.append(fit)
            else:
                recovered.append(i + 1)
                pair[1].paired_upper = True
                refined.extend(pair)
        if diagnostics is not None and recovered:
            diagnostics["recovered_source_rims"] = recovered
            if recovered[-1] == len(kept):
                diagnostics["last_pair_recovered"] = True
        kept = refined
    if cfg["camera_gap_check"]:
        # Evaluate against the same snapshot so one rejection cannot cascade.
        retained = []
        for i, fit in enumerate(kept):
            neighbors = kept[max(0, i-1):i] + kept[i+1:i+2]
            # Clearance correction can push a weak edge onto a dark face.
            # Recheck the actual drawn path before crediting its original votes.
            shadow = False
            if fit.weak and not fit.recovered and fit.thickness < minimum / 2:
                ys = np.rint(fit.curve).astype(int).clip(0, height-1)
                shadow = np.median(profiles[ys, np.arange(LANES)]) < cfg["min_raw_intensity"]
            if (shadow or _partial_edge(fit, neighbors, minimum)
                    or _attached_highlight(fit, neighbors, profiles, minimum, cfg["min_raw_intensity"])):
                if diagnostics is not None:
                    diagnostics.setdefault("partial_edge_rows", []).append(round(np.median(fit.curve)))
            else:
                retained.append(fit)
        kept = retained
    if phase is not None and cfg["duplicate_check"]:
        kept = _validate_neighbors(kept, profiles, phase, minimum, cfg, diagnostics)
    traces = []
    for fit in kept:
        row = round(np.interp(width / 2, centers, fit.curve))
        if not 0 <= row < height:
            continue
        ys = np.rint(fit.curve + tilt * (centers - width / 2)).astype(int)
        points = tuple((int(round(x)), int(y)) for x, y in zip(centers, ys) if 0 <= y < height)
        if len(points) < 2:
            continue
        votes = sum(i in fit.observed or i + 1 in fit.observed for i in range(0, LANES, 2))
        wide = fit.thickness > 1.7 * typical or fit.thickness > .7 * cfg["max_band_thickness"]
        traces.append(RimTrace(row, points, votes, bool(fit.weak or wide)))
    return traces
