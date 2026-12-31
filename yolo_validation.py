"""Optional final-only instance validation for Adaptive Grayscale 2.5."""
from dataclasses import replace
from pathlib import Path
import hashlib
import os
import threading

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

WEIGHTS = Path(__file__).resolve().parent / 'models' / 'best.pt'
DIGEST = 'e3debe60e65e2a01a1bad5191d03bf5c5ff7fc8eb78175df06b263e93e4b0928'
_model = None
_lock = threading.Lock()


def predict(image):
    global _model
    with _lock:
        if _model is None:
            if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != DIGEST:
                raise ValueError('Unexpected segmentation checkpoint')
            from ultralytics import YOLO
            model = YOLO(str(WEIGHTS))
            if model.task != 'segment':
                raise ValueError('Expected instance segmentation')
            _model = model
        result = _model.predict(image, imgsz=1280, conf=.35, iou=.65, retina_masks=True,
                                verbose=False, save=False)[0]
        if result.masks is None:
            return []
        return [(m.cpu().numpy().astype(bool), float(c), int(k))
                for m, c, k in zip(result.masks.data, result.boxes.conf, result.boxes.cls)]


def saturated_ridges(gray, kept, instances, info, xs, clearance, pitch):
    """Search bright gaps for multiple distinct plates, including near weak anchors."""
    used = {m['instance'] for m in info['matches']+info['suppressed'] if 'instance' in m}
    limits = {m['row'] for m in info['matches'] if m['confidence'] >= .60}
    # Freeze original gaps so multiple unused masks can support adjacent bands.
    gaps = [(a,b) for a,b in zip(kept,kept[1:]) if a.row in limits and b.row in limits
            and b.row-a.row >= max(2*clearance,1.45*pitch)]
    for j,(mask,conf,cls) in sorted(enumerate(instances,1),key=lambda t:-t[1][1]):
        if j in used or conf < .75:
            continue
        column = mask[:,xs]
        if column.any(axis=0).mean() < .9:
            continue
        top = column.argmax(axis=0)
        bottom = len(gray)-1-column[::-1].argmax(axis=0)
        center = np.median((top+bottom)/2)
        for a,b in gaps:
            if not a.row < center < b.row:
                continue
            u = np.interp(xs,*zip(*a.points))
            v = np.interp(xs,*zip(*b.points))
            offsets = []
            mid = (u+v)/2
            for k,x in enumerate(xs):
                start = max(top[k],int(u[k]+clearance))
                stop = min(bottom[k],int(v[k]-clearance))
                if stop-start<10:
                    continue
                bright = gray[start:stop+1,x] >= 230
                edges = np.flatnonzero(np.diff(np.r_[False,bright,False]))
                runs = edges.reshape(-1,2)
                if len(runs):
                    lo,hi = max(runs,key=lambda r:r[1]-r[0])
                    if hi-lo>=10:
                        offsets.append(start+(lo+hi-1)/2-mid[k])
            if len(offsets)<.85*len(xs):
                continue
            shift = np.median(offsets)
            yy = np.rint(mid+shift).astype(int)
            support = float((mask[yy,xs] & (gray[yy,xs]>=230)).mean())
            if support < .9 or np.mean(abs(offsets-shift)<=6)<.8:
                continue
            row = int(np.median(yy))
            pos = int(np.searchsorted([t.row for t in kept],row))
            if not 0<pos<len(kept):
                continue
            upper,lower = kept[pos-1],kept[pos]
            grid = np.unique(np.r_[xs,np.asarray(upper.points)[:,0],np.asarray(lower.points)[:,0]])
            line = np.rint(np.interp(grid,xs,yy)).astype(int)
            valid = True
            for neighbor,sign in [(upper,-1),(lower,1)]:
                if np.min(sign*(np.interp(grid,*zip(*neighbor.points))-line))<clearance:
                    valid=False
                    break
                ends = np.rint(np.interp(xs,*zip(*neighbor.points))).astype(int)
                drops = [int(gray[y,x])-int(gray[min(y,z):max(y,z)+1,x].min())
                         for x,y,z in zip(xs,yy,ends)]
                if np.mean(np.array(drops)>=40)<.75 or np.median(drops)<75:
                    valid=False
                    break
            if valid:
                kept.insert(pos,replace(a,row=row,points=tuple(zip(grid.tolist(),line.tolist())),
                                        votes=round(10*support),uncertain=True))
                info['matches'].append(dict(row=row,instance=j,confidence=round(conf,3),
                                            coverage=round(float(mask[yy,xs].mean()),3),class_id=cls))
                info['recovered'].append(dict(row=row,instance=j,support=round(support,3),
                                              reason='separate bright plateau with two valleys'))
            break


def offset_ridges(gray, kept, instances, info, xs, clearance, pitch):
    """Follow a bright rim that changes height within one unused mask."""
    from scipy.ndimage import median_filter
    used = {m['instance'] for m in info['matches']+info['suppressed'] if 'instance' in m}
    anchors = {m['row'] for m in info['matches'] if m['confidence'] >= .7}
    for j,(mask,conf,cls) in sorted(enumerate(instances,1),key=lambda p:-p[1][1]):
        if j in used or conf < .70:
            continue
        col = mask[:,xs]
        if col.any(axis=0).mean() < .9:
            continue
        center = np.median((col.argmax(axis=0)+len(gray)-1-col[::-1].argmax(axis=0))/2)
        pos = int(np.searchsorted([t.row for t in kept],center))
        if not 0 < pos < len(kept):
            continue
        a,b = kept[pos-1:pos+1]
        if a.uncertain or b.uncertain or a.row not in anchors or b.row not in anchors:
            continue
        if len(kept)>=5 and b.row-a.row < 1.4*pitch:
            continue
        u,v = [np.rint(np.interp(xs,*zip(*t.points))).astype(int) for t in (a,b)]
        centers = np.full(len(xs),np.nan)
        for k,(x,lo,hi) in enumerate(zip(xs,u,v)):
            profile = gray[lo:hi+1,x]
            edges = np.flatnonzero(np.diff(np.r_[False,profile>=200,False]))
            candidates = []
            for start,end in edges.reshape(-1,2):
                y = (start+end-1)//2
                if (7<=end-start<=35 and min(y,hi-lo-y)>=clearance and mask[lo+y,x]
                        and start>0 and end<len(profile) and profile[y]>=220
                        and max(profile[:start].min(),profile[end:].min())<100):
                    candidates.append(lo+y)
            if len(candidates)==1:
                centers[k]=candidates[0]
        valid = np.isfinite(centers)
        if valid.mean()<.85:
            continue
        yy = median_filter(np.interp(xs,xs[valid],centers[valid]),size=3,mode='nearest').round().astype(int)
        support = float(np.mean(valid & (abs(yy-centers)<=4) & mask[yy,xs]))
        # Allow one break between internally consistent stretches.
        jumps = abs(np.diff((yy-(u+v)/2)[valid]))
        if support<.85 or np.sum(jumps>6)>1 or jumps.max()>24:
            continue
        grid = np.unique(np.r_[xs,np.asarray(a.points)[:,0],np.asarray(b.points)[:,0]])
        line = np.rint(np.interp(grid,xs,yy)).astype(int)
        if min((line-np.interp(grid,*zip(*a.points))).min(),
               (np.interp(grid,*zip(*b.points))-line).min())<clearance:
            continue
        row=int(np.median(yy))
        if not a.row<row<b.row:
            continue
        kept.insert(pos,replace(a,row=row,points=tuple(zip(grid.tolist(),line.tolist())),
                                votes=round(10*support),uncertain=True))
        info['matches'].append(dict(row=row,instance=j,confidence=round(conf,3),
                                    coverage=round(float(mask[yy,xs].mean()),3),class_id=cls))
        info['recovered'].append(dict(row=row,instance=j,support=round(support,3),
                                      reason='offset bright ridge with separate dark valleys'))


def recover(gray, kept, instances, info, xs, separation):
    """Search unused masks between established rims, never extrapolate past the stack."""
    if len(kept) < 2:
        return
    used = {m['instance'] for m in info['matches']}
    used.update(m['instance'] for m in info['suppressed'] if 'instance' in m)
    anchors = {m['row'] for m in info['matches'] if m['confidence'] >= .6}
    pitch = float(np.median(np.diff([t.row for t in kept])))
    clearance = max(1, separation, .48*pitch if len(kept) >= 5 else 0)
    saturated_ridges(gray, kept, instances, info, xs, clearance, pitch)
    used.update(m['instance'] for m in info['matches'])
    for number, (mask, conf, cls) in sorted(enumerate(instances, 1), key=lambda p: -p[1][1]):
        if number in used or conf < .65:
            continue
        columns = mask[:, xs]
        valid = columns.any(axis=0)
        if valid.mean() < .8:
            continue
        centers = (columns.argmax(axis=0) + len(gray)-1-columns[::-1].argmax(axis=0))/2
        row = np.median(centers[valid])
        pos = int(np.searchsorted([t.row for t in kept], row))
        if not 0 < pos < len(kept):
            continue
        upper, lower = kept[pos-1:pos+1]
        if upper.uncertain or lower.uncertain or upper.row not in anchors or lower.row not in anchors:
            continue
        if len(kept) >= 5 and lower.row-upper.row < 1.4*pitch:
            continue
        def path(t, x):
            return np.interp(x, *zip(*t.points))
        # Use the neighbors' curvature as a template. Each strip votes for a
        # bright run only if it has separate valleys before both neighbors.
        a, b = path(upper, xs), path(lower, xs)
        mid = (a+b)/2
        offsets = []
        for k, x in enumerate(xs):
            if not valid[k]:
                continue
            lo, hi = int(np.ceil(a[k]+clearance)), int(np.floor(b[k]-clearance))
            if lo > hi:
                continue
            profile = gray[:, x].astype(float)
            candidates = np.flatnonzero(columns[lo:hi+1, k])+lo
            if not len(candidates):
                continue
            y = candidates[np.argmax(profile[candidates])]
            peak = profile[y]
            top = profile[max(round(a[k]), y-26):y+1].min()
            bottom = profile[y:min(round(b[k]), y+26)+1].min()
            drop = peak-max(top,bottom)
            if peak < 85 or drop < max(30, .30*peak) or abs(top-bottom) > .45*peak:
                continue
            left = right = y
            while left > 0 and profile[left-1] >= peak-drop/2:
                left -= 1
            while right+1 < len(profile) and profile[right+1] >= peak-drop/2:
                right += 1
            center = (left+right)//2
            if 4 <= right-left+1 <= 40 and lo <= center <= hi and mask[center,x]:
                offsets.append(center-mid[k])
        if len(offsets) < .8*len(xs):
            continue
        shift = np.median(offsets)
        support = float(np.count_nonzero(np.abs(offsets-shift) <= 4)/len(xs))
        if support < .8:
            continue
        grid = np.unique(np.r_[xs, np.asarray(upper.points)[:,0], np.asarray(lower.points)[:,0]])
        u, v = path(upper,grid), path(lower,grid)
        line = np.rint((u+v)/2+shift).astype(int)
        if np.any(np.minimum(line-u,v-line) < clearance):
            continue
        yy = line[np.searchsorted(grid,xs)]
        coverage = float(mask[yy,xs].mean())
        if coverage < .8 or np.mean(gray[yy,xs] >= 80) < .75:
            continue
        # Recovery is less certain than a primary ridge. A mask can cover an
        # exposed face in the gap, giving dim texture two apparent valleys.
        neighbor_level = np.minimum(gray[np.rint(a).astype(int), xs],
                                    gray[np.rint(b).astype(int), xs])
        levels = gray[yy, xs].astype(float)
        if np.mean((neighbor_level >= 180) & (levels < .60 * neighbor_level)
                   & (levels < 145)) >= .80:
            info['suppressed'].append(dict(row=int(np.median(yy)), instance=number,
                                           reason='dim gap candidate between bright rims'))
            continue
        row = int(np.median(yy))
        if not upper.row < row < lower.row:
            continue
        trace = replace(upper, row=row, points=tuple(zip(grid.tolist(),line.tolist())),
                        votes=round(10*support), uncertain=True)
        kept.insert(pos, trace)
        info['matches'].append(dict(row=row, instance=number, confidence=round(conf,3),
                                    coverage=round(coverage,3), class_id=cls))
        info['recovered'].append(dict(row=row, instance=number, support=round(support,3),
                                      reason='continuous ridge between two valleys'))
    offset_ridges(gray,kept,instances,info,xs,clearance,pitch)
    info['matches'].sort(key=lambda m: m['row'])


def weak_face(gray, xs, above, center, below):
    """A segmentation mask can span the face of a plate as well as its rim."""
    if np.min(np.minimum(center-above, below-center)) < 30:
        return False
    adjacent = np.minimum(gray[above,xs],gray[below,xs])
    if np.mean(adjacent >= 200) < .8:
        return False
    profile = gray[center+np.arange(-24,25)[:,None], xs].astype(float)
    peak = profile[24]
    # A genuinely dim rim can still have a continuous two-sided dark seam.
    drop = peak-np.maximum(profile[:24].min(axis=0),profile[25:].min(axis=0))
    median = np.median(profile,axis=1)
    return (np.median(peak) < .78*np.median(adjacent)
            and np.mean(drop >= .30*peak) < .4
            and min(median[:24].min(),median[25:].min()) > .6*median[24]
            and np.mean(peak >= profile.max(axis=0)-15) < .7)


def validate(image, traces, instances, separation=18):
    info = dict(status='ok', candidates=len(traces), instances=len(instances),
                suppressed=[], recovered=[], matches=[], review=[])
    if not instances or not traces:
        info['status'] = 'no_masks' if traces else 'no_rims'
        return traces, info
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.GaussianBlur(gray, (15, 3), 0)
    h, w = gray.shape
    xs = np.linspace(.08*w, .92*w, 32).astype(int).clip(0,w-1)
    ys = np.array([np.rint(np.interp(xs, *zip(*t.points))) for t in traces],int).clip(0,h-1)
    cover = np.array([mask[ys, xs].mean(axis=1) for mask,_,_ in instances]).T
    scores = cover * np.array([c for _,c,_ in instances])
    # Prefer the stronger grayscale candidate when two paths share a mask.
    quality = np.array([.8 + .01*t.votes + .1*(not t.uncertain) for t in traces])
    weights = np.where(cover >= .55, scores * quality[:,None], 0.)
    rows, cols = linear_sum_assignment(-weights)
    matched = {int(i):int(j) for i,j in zip(rows,cols) if weights[i,j] > 0}
    reliable = [i for i,j in matched.items() if scores[i,j] >= .65]
    levels = gray[ys, xs].astype(float)
    offsets = np.arange(-14, 15)
    profiles = gray[np.clip(ys[:, None, :] + offsets[None, :, None], 0, h-1), xs].astype(float)
    drops = levels - np.maximum(profiles[:, :14].min(axis=1), profiles[:, 15:].min(axis=1))
    anchors_with_edges = [i for i, j in matched.items()
                          if scores[i, j] >= .48 and np.mean((levels[i] >= 165) & (drops[i] >= 32)) >= .75]
    kept = []
    for i, t in enumerate(traces):
        if i in matched:
            j = matched[i]
            if (t.uncertain and i-1 in reliable and i+1 in reliable
                    and not traces[i-1].uncertain and not traces[i+1].uncertain
                    and np.min(np.minimum(ys[i]-ys[i-1], ys[i+1]-ys[i])) >= 24):
                profile = gray[ys[i]+np.arange(-20,21)[:,None], xs].astype(float)
                level = profile[20]
                adjacent = np.minimum(gray[ys[i-1],xs], gray[ys[i+1],xs])
                drop = level - np.maximum(profile[:20].min(axis=0), profile[21:].min(axis=0))
                face = (adjacent >= 160) & (level < .72*adjacent) & (drop < .28*level)
                if np.mean(face) >= .80:
                    info['suppressed'].append(dict(row=int(t.row), instance=j+1,
                                                   reason='dim interior plate face without rim separation'))
                    continue
            if (t.uncertain and 0 < i < len(traces)-1
                    and any(n in matched and scores[n,matched[n]] >= .55 and not traces[n].uncertain
                            for n in (i-1,i+1))
                    and weak_face(gray, xs, ys[i-1], ys[i], ys[i+1])):
                info['suppressed'].append(dict(row=int(t.row), instance=j+1,
                                               reason='weak ridge on textured plate face'))
                continue
            info['matches'].append(dict(row=int(t.row), instance=j+1, confidence=round(instances[j][1],3),
                                        coverage=round(float(cover[i,j]),3), class_id=instances[j][2]))
        else:
            # A porous face above the first true rim can look like a dim
            # ridge. Require an uncertain first path, a strong next rim and
            # sustained face texture on both sides of the first path.
            if (i == 0 and t.uncertain and len(reliable) >= 4 and 1 in reliable
                    and not traces[1].uncertain and cover[i].max() < .35
                    and np.min(ys[i]) >= 25
                    and np.min(ys[1]-ys[i]) >= 32):
                window = gray[ys[i]+np.arange(-25,26)[:,None],xs].astype(float)
                levels = window[25]
                adjacent = gray[ys[1],xs].astype(float)
                upper = window[:21].min(axis=0)
                lower = window[30:].min(axis=0)
                face = ((adjacent >= 180) & (levels < .75*adjacent)
                        & (upper > .60*levels) & (lower > .60*levels))
                if np.mean(face) >= .75:
                    info['suppressed'].append(dict(row=int(t.row), reason='first path on textured plate face'))
                    continue
            # An unmatched outer trace on a lit face can be much brighter
            # than dark grain. Require flat surroundings and no stable crest.
            if (t.uncertain and len(reliable) >= 3 and i in (0,len(traces)-1)
                    and np.min(ys[i]) >= 24 and np.max(ys[i])+24 < h
                    and np.min(abs(ys[i]-ys[1 if i == 0 else i-1])) >= 25):
                window = gray[ys[i]+np.arange(-24,25)[:,None],xs].astype(float)
                levels = window[24]
                drop = levels-np.maximum(window[:24].min(axis=0),window[25:].min(axis=0))
                if (np.median(levels) < 200
                        and np.median(window,axis=1).min() > .75*np.median(levels)
                        and np.mean(drop >= .25*levels) < .20
                        and np.mean(levels >= window.max(axis=0)-15) < .5):
                    info['suppressed'].append(dict(row=int(t.row), reason='unmatched flat outer face'))
                    continue
            # A dim mark can be promoted to a confident trace by local contrast
            # alone. Demand weak raw separation and two brighter, independently
            # supported boundaries before discarding it.
            above = max((j for j in anchors_with_edges if j < i), default=None)
            below = min((j for j in anchors_with_edges if j > i), default=None)
            if above is not None and below is not None:
                reference = np.minimum(levels[above], levels[below])
                face = ((levels[i] < .49 * reference) & (levels[i] < 120)
                        & (drops[i] < 23))
                near_edge = min(t.row - traces[above].row, traces[below].row - t.row) <= 45
                shallow_crest = np.median(drops[i]) < 10
                threshold = .65 if cover[i].max() < .30 or (near_edge and (t.uncertain or shallow_crest)) else .80
                nearly_flat = (near_edge and shallow_crest and np.median(levels[i]) < 105
                               and np.mean((levels[i] < 120) & (drops[i] < 23)) >= .80)
                if np.mean(face) >= threshold or nearly_flat:
                    info['suppressed'].append(dict(row=int(t.row),
                        reason='unsupported dim surface between strong rims'))
                    continue
            # A bright face can carry an unmatched shallow line directly
            # beside a real rim, even when that rim is marked uncertain.
            if (t.uncertain and 0 < i < len(traces)-1 and len(reliable) >= 3
                    and cover[i].max() < .45
                    and np.min(np.minimum(ys[i]-ys[i-1], ys[i+1]-ys[i])) >= 24):
                offsets = np.arange(-20, 21)[:, None]
                profile = gray[ys[i]+offsets, xs].astype(float)
                level = profile[20]
                valleys = np.maximum(profile[:20].min(axis=0), profile[21:].min(axis=0))
                weak_face_columns = (level >= 110) & (valleys >= .78 * level) & (level-valleys < 25)
                for neighbor in (i-1, i+1):
                    j = matched.get(neighbor)
                    if j is None or scores[neighbor,j] < .50:
                        continue
                    rim_profile = gray[ys[neighbor]+offsets, xs].astype(float)
                    rim = rim_profile[20]
                    rim_drop = rim - np.maximum(rim_profile[:20].min(axis=0),
                                                rim_profile[21:].min(axis=0))
                    if np.mean(weak_face_columns & (rim >= level+32)
                               & (rim_drop >= 35)) >= .75:
                        break
                else:
                    neighbor = None
                if neighbor is not None:
                    info['suppressed'].append(dict(row=int(t.row), retained=int(traces[neighbor].row),
                                                   reason='unmatched shallow line on bright plate face'))
                    continue
            # Interior grain must lie inside an otherwise ordinary pitch.
            if (t.uncertain and len(reliable) >= 4 and cover[i].max() < .1
                    and i-1 in reliable and i+1 in reliable
                    and traces[i+1].row-traces[i-1].row <= 1.2*np.median(np.diff([p.row for p in traces]))):
                levels = gray[ys[i], xs].astype(float)
                floors = [max(gray[a:y+1,x].min(), gray[y:b+1,x].min())
                          for x,a,y,b in zip(xs,ys[i-1],ys[i],ys[i+1])]
                if np.mean((levels < 75) & (levels-floors < 12)) >= .9:
                    info['suppressed'].append(dict(row=int(t.row), reason='unsupported interior grain'))
                    continue
            # Only reject unsupported outer grain with independent signs of
            # weak local contrast and a well-established stack in this scan.
            if (t.uncertain and len(reliable) >= 3 and cover[i].max() < .1
                    and (i < min(reliable) or i > max(reliable))):
                level = gray[ys[i], xs].astype(float)
                valleys = [max(gray[max(0,y-18):y+1,x].min(),gray[y:y+19,x].min())
                           for x,y in zip(xs,ys[i])]
                if np.mean((level < 90) & (level-np.array(valleys) < 22)) >= .85:
                    info['suppressed'].append(dict(row=int(t.row), reason='unsupported dark texture'))
                    continue
            duplicate = False
            for n in (i-1, i+1):
                if n not in matched or not t.uncertain:
                    continue
                j = matched[n]
                if instances[j][1] < .75 or min(cover[i,j], cover[n,j]) < .8:
                    continue
                if np.count_nonzero(cover[i] >= .35) > 1 or abs(t.row-traces[n].row)>42:
                    continue
                top, bottom = np.minimum(ys[i],ys[n]), np.maximum(ys[i],ys[n])
                # Demand a continuous mask and no dark valley between the paths.
                bridge = []
                for x,a,b in zip(xs,top,bottom):
                    raw = gray[a:b+1,x]
                    peak = float(min(raw[0],raw[-1]))
                    bridge.append(instances[j][0][a:b+1,x].all() and peak >= 55 and
                                  peak-float(raw.min()) < max(10,.16*peak))
                if np.mean(bridge) >= .85 and traces[n].votes >= t.votes:
                    duplicate = True
                    info['suppressed'].append(dict(row=int(t.row), retained=int(traces[n].row),
                                                   instance=j+1, reason='shared mask without valley'))
                    break
            if duplicate:
                continue
            info['review'].append(int(t.row))

        kept.append(t)
    recover(gray, kept, instances, info, xs, separation)
    return kept, info


def save_mask_layer(instances, info, output, kept):
    """Render the final numbered associations without modifying the traces."""
    rims = {int(t.row): (i, t.uncertain) for i,t in enumerate(kept, 1)}
    verified = {m['instance']: rims[m['row']] for m in info['matches']}
    h, w = instances[0][0].shape
    layer = np.zeros((h, w, 4), np.uint8)
    badges = []
    for number, (mask, confidence, _) in enumerate(instances, 1):
        if not mask.any():
            continue
        matched = number in verified
        if matched:
            rim, uncertain = verified[number]
            layer[mask] = (95, 210, 35, 65) if rim % 2 else (158, 197, 15, 45)
        rows = np.flatnonzero(mask.any(axis=1))
        prefix = (str(rim) + ('?' if uncertain else '')) if matched else 'U'
        badges.append((int(np.median(rows)), matched, f'{prefix}  {confidence:.0%}'))
    # Draw outlines after all fills so overlaps do not erase unverified regions.
    for number, (mask, _, _) in enumerate(instances, 1):
        if number not in verified:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(layer, contours, -1, (255, 120, 20, 240), 2)
    layer[:, :min(38, w//5)] = 0  # Keep the rim numbers clear.
    occupied = []
    for y, matched, label in sorted(badges):
        color = (50, 88, 4, 235) if matched else (165, 71, 10, 245)
        y = max(9, min(h-10, y))
        x = max(0,w-80)
        while x >= 116 and any(abs(y-r)<19 and x==col for r,col in occupied):
            x -= 78
        occupied.append((y,x))
        cv2.rectangle(layer, (x,y-8), (x+76,y+8), color, -1)
        cv2.putText(layer, label, (x+3,y+5), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (255,255,255,255), 1, cv2.LINE_AA)
    if cv2.imwrite(str(output/'masks.png'),layer):
        info['mask_layer']='masks.png'


def check(image, traces, output, separation=18):
    if os.environ.get('PLATE_YOLO','1') == '0' or not traces:
        return traces, {'status':'disabled' if traces else 'no_rims'}
    try:
        instances = predict(image)
        kept, info = validate(image, traces, instances, separation)
        if instances:
            overlay = image.copy()
            for j,(mask,conf,_) in enumerate(instances,1):
                color = (255,190,0) if j%2 else (80,230,100)
                contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cv2.drawContours(overlay,contours,-1,color,1)
                    x,y,w,h=cv2.boundingRect(max(contours,key=cv2.contourArea))
                    cv2.putText(overlay,f'{j} {conf:.2f}',(x+4,y+h//2),0,.45,color,1,cv2.LINE_AA)
            if cv2.imwrite(str(output/'instances.jpg'),overlay):
                info['overlay']='instances.jpg'
            try:
                save_mask_layer(instances, info, output, kept)
            except Exception as exc:
                info['mask_error'] = type(exc).__name__
        return kept, info
    except Exception as exc:
        return traces, {'status':'unavailable','error':type(exc).__name__}

